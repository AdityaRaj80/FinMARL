"""T8: do the pitrag-backed AEGIS retriever and the ledger of the old one agree? (reports/pitrag_equivalence.md)

    python scripts/build_rag.py tables && python scripts/build_rag.py sec-index   # schema 2 index first
    python scripts/pitrag_equivalence.py [--n 200] [--report reports/pitrag_equivalence.md]

Takes a fixed sample (numpy default_rng(20261201)) of non-cached ledger records, re-runs each with ledger=None and a
fresh cache, and compares [chunk_id, score] exactly. Verification status and confidence are compared apart: a
rebuilt filings index may legitimately change them, so they are reported but never fail the check.
Exit code: 0 when every sampled call is identical, 1 on any difference, 2 when the index or ledger is missing.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SEED = 20261201


def read_ledger(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def sample(records: list[dict], n: int) -> list[dict]:
    """n non-cached records, drawn with the fixed seed (all of them when fewer exist)."""
    pool = [r for r in records if not r.get("cached")]
    if len(pool) <= n:
        return pool
    pick = np.random.default_rng(SEED).choice(len(pool), size=n, replace=False)
    return [pool[i] for i in sorted(pick.tolist())]


def _why(old: list, new: list) -> str | None:
    if len(old) != len(new):
        return f"length {len(old)} -> {len(new)}"
    for i, (o, n) in enumerate(zip(old, new)):
        if o[0] != n[0]:
            return f"rank {i}: chunk {o[0]} -> {n[0]}"
        if o[1] != n[1]:
            return f"rank {i}: score {o[1]!r} -> {n[1]!r} (chunk {o[0]})"
    return None


def compare(records: list[dict], retriever) -> dict:
    """Re-run each record on `retriever`. identical counts exact [chunk_id, score] matches; diffs lists the rest
    (with errors); meta_diffs lists status/confidence changes on calls whose chunks and scores matched."""
    identical, diffs, meta = 0, [], []
    for rec in records:
        head = {k: rec.get(k) for k in ("ticker", "cutoff", "view", "query", "k", "holdout")}
        try:
            items = retriever.retrieve(rec["ticker"], rec["cutoff"], rec["view"], rec["query"], k=rec["k"],
                                       holdout=bool(rec.get("holdout")))
        except Exception as e:  # a call that now fails is a difference, not a crash
            diffs.append({**head, "why": f"error: {type(e).__name__}: {e}"})
            continue
        new = [[i["chunk_id"], i["score"], i["verification"]["status"], i["confidence"]] for i in items]
        old = rec["results"]
        why = _why([o[:2] for o in old], [n[:2] for n in new])
        if why:
            diffs.append({**head, "why": why})
            continue
        identical += 1
        changed = [(o[0], o[2:4], n[2:4]) for o, n in zip(old, new) if o[2:4] != n[2:4]]
        if changed:
            meta.append({**head, "changes": [{"chunk": c, "old": o, "new": n} for c, o, n in changed]})
    return {"total": len(records), "identical": identical, "diffs": diffs, "meta_diffs": meta}


def render(out: dict, n_ledger: int, n_cached: int) -> str:
    t = out["total"]
    lines = ["# pitrag equivalence (spec T8)", "",
             f"Ledger records {n_ledger:,} ({n_cached:,} cached, skipped). Sampled {t} (seed {SEED}).", "",
             f"**{out['identical']}/{t} identical** on [chunk_id, score].", ""]
    if out["diffs"]:
        lines += ["## Differences", ""] + [
            f"- {d['ticker']} {d['cutoff']} {d['view']} k={d['k']} holdout={d['holdout']} `{d['query']}`: {d['why']}"
            for d in out["diffs"]] + [""]
    lines += [f"## Verification status / confidence changes: {len(out['meta_diffs'])} call(s) (informational)", ""]
    for m in out["meta_diffs"]:
        lines.append(f"- {m['ticker']} {m['cutoff']} {m['view']} `{m['query']}`: "
                     + "; ".join(f"{c['chunk']} {c['old']} -> {c['new']}" for c in m["changes"]))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    from aegis.retrieval import index  # imported late so a missing dependency does not hide the usage text
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--db", default=str(index.DB))
    ap.add_argument("--ledger", default=str(index.RAG / "ledger.jsonl"))
    ap.add_argument("--report", default=str(ROOT / "reports" / "pitrag_equivalence.md"))
    a = ap.parse_args(argv)
    for what, p in (("index", a.db), ("ledger", a.ledger)):
        if not Path(p).exists():
            print(f"{what} not found: {p}. This check needs the real data/rag; build it with "
                  f"`python scripts/build_rag.py tables` (and `sec-index`).", file=sys.stderr)
            return 2
    from aegis.retrieval.search import Retriever
    records = read_ledger(Path(a.ledger))
    picked = sample(records, a.n)
    with tempfile.TemporaryDirectory() as tmp:  # a fresh cache: nothing is answered from an earlier run
        r = Retriever(db=Path(a.db), cache=Path(tmp) / "cache.sqlite", ledger=None)
        try:
            out = compare(picked, r)
        finally:  # Windows cannot delete the temp dir while the cache or index file is open
            r.cache.close()
            r.con.close()
    text = render(out, len(records), sum(bool(x.get("cached")) for x in records))
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(text, encoding="utf-8")
    print(text.splitlines()[4])
    return 0 if not out["diffs"] and out["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
