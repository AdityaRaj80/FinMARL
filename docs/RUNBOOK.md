# Runbook

How to set up, rebuild and check each part of the project. **Every change gets a dated
entry below**, newest last, recording what changed and why, the commands, how to verify
it, and the files it touched. Paths are relative to the repo root. Everything runs on D:.

## Machine setup (Windows, D: only)

```powershell
# caches and temp outside C:
$env:PIP_CACHE_DIR = "D:\Projects\finmarl-cache\pip"
$env:HF_HOME       = "D:\Projects\finmarl-cache\hf"
$env:TMP = $env:TEMP = "D:\Projects\finmarl-cache\tmp"

python -m venv .venv
# cu126 build: this laptop's driver (576.28) supports CUDA <= 12.9, so cu130 wheels cannot see the GPU
.\.venv\Scripts\python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python -m pip install -r requirements-news.txt -r requirements-rag.txt
.\.venv\Scripts\python -m pytest -q
```

The licensed data lives in `data/` (gitignored) and is never committed.

---

## Change log

### 2026-11-28 — Working copy on D:, branch `feat/rag`

- **What / why:** cloned `AdityaRaj80/FinMARL` into `D:\Projects\gannd faad FinMarl` on top of
  the local `data/` folder, created a project venv and moved the pip, Hugging Face and temp caches to D:.
  RAG (status Step 4) is developed on `feat/rag`, so the parallel work on Steps 1–3 stays separate.
  The pinned `torch==2.13.0` comes from the cu126 index. The cu128 index stops at 2.11, and the
  cu130 build reports `cuda.is_available() == False` with driver 576.28 (CUDA 12.9).
  Check with `python -c "import torch; print(torch.cuda.is_available())"`.
- **Commands:** see Machine setup above. Then `git checkout -b feat/rag`.
- **graphify:** `graphify claude install` (adds the `## graphify` section to `CLAUDE.md` and a
  PreToolUse hook in `.claude/settings.json`), `.graphifyignore` excludes `data/`, `.venv/` and
  `graphify-out/`, then a full `/graphify .` build into `graphify-out/`. After code changes run
  `graphify update .`.
- **Verify:** `python -m pytest -q` passes. `graphify-out/graph.json` exists.
- **Files:** `docs/RUNBOOK.md`, `CLAUDE.md`, `.claude/settings.json`, `.graphifyignore`, `.gitignore`
  (the graphify files and `CLAUDE.md` are local tooling and gitignored).

### 2026-11-28 — Point-in-time RAG, gate R0 (status Step 4)

- **What / why:** a new package `src/aegis/retrieval/`, written fresh. The earlier prototype in
  `C:\Users\ASUS\Projects\gaand_fad_project` was used only as a reference. The design is in
  [docs/RAG.md](RAG.md). Differences from that prototype, found while checking it:
  - **Edit rule:** the repo's own rule (`news.eligible_headlines`) treats a snapshot edited after
    its decision as later information. The prototype delayed only the body, and only for
    `edited_after_1h`. Now the headline and the body both wait for the decision after `updated_utc`.
    This affects 1,134 articles.
  - **Frozen holdout:** `retrieve()` refuses cutoffs after 2022-12-31 unless `holdout=True`
    (it reuses `aegis.data.check_dev_cutoff`).
  - **Incomplete embeddings:** the prototype index had embedded only 450,560 of 983,056 chunks,
    and almost none of the long body chunks. Vectors are now keyed by chunk text hash and imported,
    and the rest are embedded, resumably.
  - **New pieces:** a citation validator (`evidence.validate_citations`) and a hash-chained,
    append-only evidence ledger (`evidence.Ledger`, `verify_ledger`).
  - **Safer inputs:** tickers are checked against the universe, and all SQL values are bound.
  - **Better company matching:** per-issuer aliases replace the "first word of the issuer name"
    rule, which matched "General" and "Bank". A one-letter ticker (C) only counts as `NYSE: C` or `$C`.
  - **SEC contact:** the contact comes from the `SEC_USER_AGENT` environment variable, never from code.
  - **No reranker:** the prototype's bake-off showed no gain from it.
- **Commands** (venv active, repo root):
  ```powershell
  python scripts/build_rag.py tables            # docs, chunks, postings -> data/rag/aegis_rag.duckdb
  python scripts/build_rag.py import-vectors    # reuse bge-base vectors from data/rag/rag.duckdb
  python scripts/build_rag.py embed             # embed the remaining texts on the GPU (resumable)
  $env:SEC_USER_AGENT = "AEGIS research <contact email>"
  python scripts/build_rag.py sec-fetch         # 8-K Item 2.02 releases -> data/external/sec/filings
  python scripts/build_rag.py sec-index         # -> data/rag/aegis_filings.duckdb
  python scripts/build_rag.py eval --limit 300  # 2016-2022 earnings events only
  ```
- **Verify:** `python -m pytest -q tests/test_retrieval.py`. These are the gate R0 tests: future
  documents, point-in-time scoring, late edits, duplicate clusters, prompt injection, determinism,
  conflicts, filing check, citations, ledger tampering, the holdout guard and input validation.
- **Build results (2026-11-28):**
  - `tables`: 265,556 docs, 983,056 chunks and 255,585 story clusters in 447 s. 1,134 articles are
    delayed by a late edit, and 6 are flagged as instruction-like.
  - `import-vectors`: 443,639 of 972,837 unique texts reused.
  - `sec-fetch`: the 701 releases already in `data/` were kept and the missing 530 fetched, giving
    1,231 releases for 25 tickers, 2015-01 to 2026-10. `sec-index` reads both timestamp styles in
    the manifest.
  - The filing check finds EPS in 86.4% of releases and revenue in 76.6%. Apple Q1 FY22: $2.10 is
    verified and $2.55 contradicted.
  - `embed --batch 32`: the remaining 488,238 texts in about 75 min (about 110 texts/s, under 1 GB
    of GPU memory). All 972,837 unique chunk texts now have a vector.
  - `eval --limit 300` (286 events with a silver label, `event` view, k = 8):

    | Search | hit@8 | MRR | nDCG@8 |
    |---|---|---|---|
    | keyword (BM25) | 0.993 | 0.750 | 0.705 |
    | hybrid (BM25 + bge-base, RRF) | 0.997 | 0.807 | 0.750 |

    The prototype reported MRR 0.716 / 0.787 on its own sample; the labels are silver
    (earnings-word headlines within 12 h of the 8-K), so read these as relative, not absolute.
  - Tests: `tests/test_retrieval.py` 14 passed, including the real-index test. The full suite has
    118 passed and 1 failed. The failure is `test_integration_real_data.py::test_backtest_weekly_pnl_equals_the_labels_of_the_held_stocks`:
    `data/processed/riskfree.parquet` is missing from the local `data/` copy. It isn't caused by this
    change (data pipeline, Steps 1–3).
- **Fixed while checking on real data:**
  - The EPS pattern missed "earnings per diluted share", so every real release was `unverifiable`.
  - `embed --batch 128` filled the 4 GB GPU and ran at about 68 texts/s, so the default is now 32.
- **Files:** `src/aegis/retrieval/{__init__,corpus,index,evidence,search,sec}.py`, `scripts/build_rag.py`,
  `tests/test_retrieval.py`, `docs/RAG.md`, `requirements-rag.txt`.
