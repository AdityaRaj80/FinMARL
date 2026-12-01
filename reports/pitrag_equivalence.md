# pitrag equivalence (spec T8)

**Not run: the real index (data/rag) is not on the development machine.**

`scripts/pitrag_equivalence.py` is implemented and its comparison logic is tested on a synthetic ledger and fixture
index (`tests/test_pitrag_equivalence.py`). It exits with code 2 and a clear message when the index or ledger is missing.

## What the owner must run (on the machine that holds data/rag)

The index schema is now 2, and old schema-1 indexes are refused with `SchemaError`. Rebuild first (vectors survive,
keyed by text hash), then run the check:

```
python scripts/build_rag.py tables
python scripts/build_rag.py sec-index
python scripts/pitrag_equivalence.py
```

This overwrites this file with the real result.

## What it does

Reads `data/rag/ledger.jsonl`, takes a fixed sample of 200 non-cached records (`numpy.random.default_rng(20261201)`),
and re-runs each with `ledger=None` and a fresh temporary cache. Calls recorded with `holdout=True` are re-run with
`holdout=True`. `[chunk_id, score]` lists are compared exactly.

## Expected result

`200/200 identical`. Otherwise every difference is listed with its cause (length, chunk at a rank, score, or an error).
Verification status and confidence changes are listed separately as informational, since the filings rebuild may change
them; they do not fail the check. Exit code: 0 identical, 1 any difference, 2 index or ledger missing.
