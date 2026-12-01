"""Evidence fields, conflicts, citation checks and the hash-chained ledger (docs/RAG.md §6).

Numbers are extracted by rules, never generated (H6); the rules live in pitrag.finance.numbers.
"""
import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

TOL = 0.02
NUMBER_IN_CLAIM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def close(a: float, b: float, tol: float = TOL) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-9)


def flag_conflicts(items: list[dict]) -> None:
    """Reported (non-estimate) values of one ticker, metric and unit that disagree beyond the 2% tolerance."""
    from pitrag.finance.numbers import METRICS  # the one core -> finance import; deferred to avoid a cycle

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


def read_ledger(path: Path) -> str:
    """The ledger's text, read under the lock appends take, so a record being written is never half read."""
    path = Path(path)
    with _exclusive(path.with_name(path.name + ".lock")):
        return path.read_text(encoding="utf-8")


def verify_ledger(path: Path, text: str | None = None) -> bool:
    """Whether the hash chain holds; `text`, when given, is the ledger's content (see read_ledger)."""
    prev = "0" * 64
    text = Path(path).read_text(encoding="utf-8") if text is None else text
    for i, line in enumerate(text.splitlines()):
        rec = json.loads(line)
        h = rec.pop("hash")
        if rec["seq"] != i or rec["prev"] != prev or Ledger._hash(rec) != h:
            return False
        prev = h
    return True
