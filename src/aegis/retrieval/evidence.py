"""Evidence fields, conflicts, citation checks and the hash-chained ledger (docs/RAG.md §6).

Numbers are extracted by rules, never generated (H6).
"""
import hashlib
import json
import re
from pathlib import Path

_NUM = r"\$?\s?(-?\d+(?:,\d{3})*(?:\.\d+)?)\s?(billion|million|bn|mn|b|m|%)?(?![a-z])"  # "$2.10 beat" is not billions
METRICS = {  # group 1 = value, group 2 = unit
    "eps": [re.compile(r"(?:eps|earnings per (?:diluted |basic )?share)[^.$\d]{0,40}" + _NUM, re.I),
            re.compile(r"\$\s?(\d+\.\d+)()\s(?:per|a)\s(?:diluted\s|basic\s)?share", re.I)],
    "revenue": [re.compile(r"(?:revenue|sales)[^.$\d]{0,25}" + _NUM, re.I)],
}
ESTIMATE = re.compile(r"estimate|expect|consensus|forecast|guid|outlook|analyst", re.I)
NOT_EPS = re.compile(r"dividend|distribution|book value|ffo|offering|price", re.I)  # other per-share amounts
TOL = 0.02
NUMBER_IN_CLAIM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+|\s\|\s", text)


def numbers(text: str, name: re.Pattern | None = None) -> list[dict]:
    """EPS/revenue values stated in sentences that match the company `name` (every sentence if None).

    A value in the same clause as an estimate word is tagged '<metric>_estimate'.
    """
    if name is not None:
        text = " ".join(s for s in sentences(text) if name.search(s))
    out = []
    for metric, rx in ((k, r) for k, rs in METRICS.items() for r in rs):
        for m in rx.finditer(text):
            clause = re.split(r"[.;]", text[max(0, m.start() - 40):m.start()])[-1] + m.group(0)
            if metric == "eps" and NOT_EPS.search(clause):
                continue
            unit = (m.group(2) or "").lower()
            unit = {"b": "billion", "bn": "billion", "m": "million", "mn": "million"}.get(unit, unit)
            out.append({"metric": metric + ("_estimate" if ESTIMATE.search(clause) else ""),
                        "value": float(m.group(1).replace(",", "")), "unit": unit})
    return out


def close(a: float, b: float, tol: float = TOL) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-9)


def flag_conflicts(items: list[dict]) -> None:
    """Reported (non-estimate) values of one ticker, metric and unit that disagree beyond TOL."""
    seen = {}
    for it in items:
        for n in it["numbers"]:
            if n["metric"].endswith("_estimate"):
                continue
            key = (it["ticker"], n["metric"], n["unit"])
            for other, v in seen.get(key, []):
                if other != it["chunk_id"] and not close(v, n["value"]):
                    it["conflicts"].append({"other_chunk_id": other, "metric": n["metric"], "a": n["value"], "b": v})
            seen.setdefault(key, []).append((it["chunk_id"], n["value"]))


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


class Ledger:
    """Append-only JSONL; each record carries the previous record's hash, so edits and deletions show."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
        self.prev = json.loads(lines[-1])["hash"] if lines else "0" * 64
        self.seq = len(lines)

    @staticmethod
    def _hash(rec: dict) -> str:
        return hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()

    def append(self, rec: dict) -> dict:
        rec = {**rec, "seq": self.seq, "prev": self.prev}
        rec["hash"] = self._hash(rec)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        self.prev, self.seq = rec["hash"], self.seq + 1
        return rec


def verify_ledger(path: Path) -> bool:
    prev = "0" * 64
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        rec = json.loads(line)
        h = rec.pop("hash")
        if rec["seq"] != i or rec["prev"] != prev or Ledger._hash(rec) != h:
            return False
        prev = h
    return True
