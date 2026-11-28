"""Evidence fields, conflicts, citation checks and the hash-chained ledger (docs/RAG.md §6).

Numbers are extracted by rules, never generated (H6).
"""
import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

# "$(5.26)" is negative; "Q2" and "FY18" are not numbers; "$2.10 beat" is not billions
_NUM = (r"(?P<neg>\$\s?\(|\(\$|-\$?)?\$?\s?(?<![\w.])(?P<v>\d+(?:,\d{3})*(?:\.\d+)?)\)?"
        r"\s?(?P<u>billion|million|bn|mn|b|m|%|percent|cents?)?(?![a-z\d])")
METRICS = {
    "eps": [re.compile(r"(?:\beps\b|earnings per (?:diluted |basic )?share)[^.$\d]{0,40}" + _NUM, re.I),
            re.compile(r"(?P<neg>-)?\$\s?(?P<v>\d+\.\d+)(?P<u>)\s(?:per|a)\s(?:diluted\s|basic\s)?share", re.I),
            re.compile(r"(?<![\w.])(?P<neg>)(?P<v>\d+)\s(?P<u>cents?)\s(?:per|a)\s(?:diluted\s|basic\s)?share", re.I)],
    "revenue": [re.compile(r"\b(?:revenues?|sales)\b[^.$\d]{0,25}" + _NUM, re.I)],
}
# A value is "reported" only when nothing around it says otherwise. Precision first: a missed figure
# costs a check, a mislabelled one raises a false conflict.
FORWARD = re.compile(r"\b(?:expects?|is expected|are expected|was expected|estimated to|projected|forecast\w*|"
                     r"predict\w*|to (?:report|post|earn|have earned|print|announce|say)|"
                     r"will (?:likely )?(?:report|post|print|earn)|calling for|sees?|guid\w*|outlook|anticipat\w*)\b", re.I)
ESTIMATE = re.compile(r"estimat|expect|consensus|analyst|\best\b|wall street|street", re.I)
COMPARE = re.compile(r"\b(?:vs\.?|versus|beats?|beating|miss(?:es|ed|ing)?|tops?|topping|exceed(?:s|ed|ing)?|"
                     r"better than|worse than|compared? (?:with|to)|against|from)\b", re.I)
PRIOR = re.compile(r"last year|a year (?:ago|earlier)|year[- ]ago|prior[- ]year|previous (?:year|quarter)|"
                   r"same (?:quarter|period)|\byoy\b|\by/y\b", re.I)
OTHER = re.compile(r"annual|full[- ]year|fiscal|\bfy\s?\d|per year|trailing|ttm|"  # not this quarter
                   r"(?:increased|decreased|rose|fell|grew|declined|jumped|up|down|gained|dropped|climbed|by)\s*$", re.I)
SEGMENT = re.compile(r"\b(?:product|segment|international|organic|cloud|services?|online|e-?commerce|digital|"
                     r"retail|wholesale|domestic|division|unit|business|franchise|hiv|iphone|advertising|"
                     r"comparable|same-store|store)\s+(?:net\s+)?(?:revenues?|sales)\b", re.I)
NOT_EPS = re.compile(r"dividend|distribution|book value|ffo|offering|price|trad(?:ed|ing)|stock|52-week|"
                     r"target|buyback|repurchase", re.I)  # other per-share amounts
EARNINGS_WORD = re.compile(r"earn|eps|profit|income", re.I)
MAX_NUMBERS = 6  # a sentence with more figures is a table (past quarters, estimates side by side)
TOL = 0.02
NUMBER_IN_CLAIM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_ABBREV = r"(?<!\bvs\.)(?<!\bInc\.)(?<!\bCo\.)(?<!\bEst\.)(?<!Corp\.)(?<!\bU\.S\.)"


def sentences(text: str) -> list[str]:
    return re.split(_ABBREV + r"(?<=[.!?])\s+|\s\|\s", text)


def _kind(sent: str, m: re.Match) -> str:
    """'' for a reported value, else '_estimate', '_prior' or '_other'."""
    pre, post = sent[:m.start()], sent[m.end():m.end() + 30]
    clause = re.split(r"[,;:]|\s[—–-]\s", pre)[-1]  # never at a decimal point
    if c := COMPARE.search(clause):
        return "_prior" if c.group(0).lower() == "from" or PRIOR.search(clause + post) else "_estimate"
    if FORWARD.search(sent) or ESTIMATE.search(clause) or re.match(r"\W*(?:est\b|estimates?\b|consensus)", post, re.I):
        return "_estimate"
    if PRIOR.search(pre) or re.match(r"\W*(?:a year (?:ago|earlier)|yoy|y/y|last year|in the (?:year-ago|prior))", post, re.I):
        return "_prior"
    if OTHER.search(clause) or re.match(r"\W*(?:per year|a year\b(?! ago| earlier))", post, re.I):
        return "_other"
    return ""


def numbers(text: str, name: re.Pattern | None = None) -> list[dict]:
    """EPS/revenue values stated in sentences that match the company `name` (every sentence if None).

    Each value is tagged: '<metric>' when reported for the quarter, '<metric>_estimate' (forecasts,
    consensus, the figure after "beats"/"vs"), '<metric>_prior' (earlier periods) or '<metric>_other'
    (annual, segment, a change amount). Only reported values take part in conflicts.
    """
    out = []
    for sent in sentences(text):
        if (name is not None and not name.search(sent)) or len(NUMBER_IN_CLAIM.findall(sent)) > MAX_NUMBERS:
            continue
        for metric, rx in ((k, r) for k, rs in METRICS.items() for r in rs):
            for m in rx.finditer(sent):
                unit = (m.group("u") or "").lower()
                unit = {"b": "billion", "bn": "billion", "m": "million", "mn": "million", "cent": "cents"}.get(unit, unit)
                if unit in ("%", "percent"):  # a growth rate, not the figure
                    continue
                value = float(m.group("v").replace(",", "")) * (-1 if m.group("neg") else 1)
                kind = _kind(sent, m)
                clause = re.split(r"[,;:]", sent[:m.start()])[-1]
                if metric == "eps":
                    if NOT_EPS.search(clause + m.group(0)) or (rx is not METRICS["eps"][0] and not EARNINGS_WORD.search(clause)):
                        continue
                    if unit == "cents":
                        value, unit = round(value / 100, 4), ""
                    if unit:
                        continue
                elif unit not in ("billion", "million"):
                    continue
                elif SEGMENT.search(sent[max(0, m.start() - 40):m.end()]):
                    kind = kind or "_other"
                out.append({"metric": metric + kind, "value": value, "unit": unit})
    return out


def close(a: float, b: float, tol: float = TOL) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-9)


def flag_conflicts(items: list[dict]) -> None:
    """Reported (non-estimate) values of one ticker, metric and unit that disagree beyond TOL."""
    seen = {}
    for it in items:
        for n in it["numbers"]:
            if n["metric"] not in METRICS:  # estimates, prior periods, annual and segment figures
                continue
            key = (it["ticker"], n["metric"], n["unit"])
            for other, v in seen.get(key, []):
                if other != it["chunk_id"] and not close(v, n["value"]):
                    it["conflicts"].append({"other_chunk_id": other, "metric": n["metric"], "a": n["value"], "b": v})
            seen.setdefault(key, []).append((it["chunk_id"], n["value"]))


CONFIDENCE = {  # rule weights (docs/RAG.md §6); a ranking aid for agents, not a calibrated probability
    "filing": 0.9, "wire": 0.5, "per_copy": 0.05, "copies_max": 0.1, "verified": 0.3, "contradicted": -0.3,
    "conflict": -0.15, "hindsight": -0.1, "template": -0.05, "edited": -0.05,
}


def confidence(it: dict) -> float:
    """How far an agent may lean on one evidence item, in [0, 1]. Instruction-like text gets 0."""
    w, f = CONFIDENCE, it["flags"]
    if f["suspicious_instruction"]:
        return 0.0
    c = w[it["source_class"]] + min(w["copies_max"], w["per_copy"] * (it["cluster_size"] - 1))
    c += w.get(it.get("verification", {}).get("status"), 0.0)
    if any(x.get("source_class") != "filing" for x in it["conflicts"]):  # the filing case is counted above
        c += w["conflict"]
    c += sum(w[k] for k in ("hindsight", "template", "edited") if f[k])
    return round(min(1.0, max(0.0, c)), 2)


def best_span(text: str, qterms: set[str], max_chars: int = 400) -> str:
    """The sentence sharing the most query terms (first one on ties)."""
    sents = re.split(r"(?<=[.!?])\s+", text)
    words = [set(re.findall(r"[a-z0-9]+", s.lower())) for s in sents]
    best = max(range(len(sents)), key=lambda i: (len(qterms & words[i]), -i))
    return sents[best][:max_chars]


def validate_citations(claims: list[dict], items: list[dict]) -> list[dict]:
    """Check claims {"text", "cites": [chunk_id], "quote"?} against one retrieve() result.

    A claim is valid only if it cites at least one returned chunk, every cited chunk was
    returned, any quote appears verbatim in a cited chunk, and every number in the claim
    matches a number stated in the cited evidence.
    """
    by_id = {it["chunk_id"]: it for it in items}
    out = []
    for c in claims:
        cited = [by_id.get(i) for i in c.get("cites", [])]
        errors = []
        if not cited:
            errors.append("no citation")
        if any(x is None for x in cited):
            errors.append("cites a chunk that was not retrieved")
        cited = [x for x in cited if x]
        if c.get("quote") and not any(c["quote"] in x["text"] for x in cited):
            errors.append("quote not found in cited text")
        stated = [float(v.replace(",", "")) for v in NUMBER_IN_CLAIM.findall(c["text"])]
        known = [n["value"] for x in cited for n in x["numbers"]]
        known += [float(v.replace(",", "")) for x in cited for v in NUMBER_IN_CLAIM.findall(x["text"])]
        if any(not any(close(v, k, 1e-6) for k in known) for v in stated):
            errors.append("number not in cited evidence")
        out.append({**c, "valid": not errors, "errors": errors})
    return out


@contextmanager
def _exclusive(lock: Path):
    """Cross-process lock on a side file; the OS releases it if the holder dies."""
    with open(lock, "a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.005)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
            yield  # released when the file closes


class Ledger:
    """Append-only JSONL; each record carries the previous record's hash, so edits and deletions show.

    Any number of Ledger objects and processes may share one file: each append takes a lock and
    chains onto the last record actually on disk.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()
        self.lock = self.path.with_name(self.path.name + ".lock")

    @staticmethod
    def _hash(rec: dict) -> str:
        return hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()

    def _last(self) -> dict | None:
        with open(self.path, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(0, size - (1 << 20)))  # records are a few kB
            lines = f.read().splitlines()
        return json.loads(lines[-1]) if lines else None

    def append(self, rec: dict) -> dict:
        with _exclusive(self.lock):
            last = self._last()
            rec = {**rec, "seq": last["seq"] + 1 if last else 0, "prev": last["hash"] if last else "0" * 64}
            rec["hash"] = self._hash(rec)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        return rec

    def extend(self, recs) -> None:
        """Append many records under one lock, chained in order."""
        with _exclusive(self.lock):
            last = self._last()
            seq, prev = (last["seq"] + 1, last["hash"]) if last else (0, "0" * 64)
            with open(self.path, "a", encoding="utf-8") as f:
                for rec in recs:
                    rec = {**rec, "seq": seq, "prev": prev}
                    rec["hash"] = prev = self._hash(rec)
                    f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
                    seq += 1


def verify_ledger(path: Path) -> bool:
    prev = "0" * 64
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        rec = json.loads(line)
        h = rec.pop("hash")
        if rec["seq"] != i or rec["prev"] != prev or Ledger._hash(rec) != h:
            return False
        prev = h
    return True
