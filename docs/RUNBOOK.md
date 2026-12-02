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

GitHub CLI: the portable v2.106.0 build lives at `D:\Projects\finmarl-cache\tools\gh\bin\gh.exe`. It isn't on
PATH. Set `$env:GH_CONFIG_DIR = "D:\Projects\finmarl-cache\gh-config"` before using it. The login token is kept in
Windows Credential Manager.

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
  the local reference copy on C: was used only as a reference. The design is in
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

### 2026-11-28 — RAG review fixes: real-data conflicts, shared ledger and cache, result cache

- **What / why:** a review on 40 real 2016–2022 earnings events (258 `event` results) found that
  the gate R0 tests pass on synthetic data but conflict detection fails on real wire text:
  - **Before:** 65 results carried a conflict flag and 37 were "contradicted" by the filing.
    Nearly all were false. Causes:
    - preview sentences ("is expected to report $1.46 per share on revenue of $130.96 billion");
    - "Beats $0.85 Est." headlines;
    - prior-year figures ("Up From $(5.26) YoY");
    - tables of past quarters;
    - "Q2" read as a revenue of 2;
    - clause splitting at the decimal point of "$0.54", so "dividend" was not seen.
  - **Fix (`evidence.numbers`):** a value is reported only when nothing around it says otherwise.
    Everything else is tagged `_estimate`, `_prior` or `_other` (see [RAG.md](RAG.md) §6), and only
    reported values take part in conflicts and filing checks.
  - **Fix (`sec.figures`):** the filing check now asks whether the release states the news figure
    anywhere, in prose or in tables stated in millions. EPS must match to the cent, ignoring sign;
    revenue within 1%. It used to rely on the news-style parser, which missed
    "EPS increased 29% to $2.11" and "Total revenues $ 6,577".
  - **After (same 40 events):** 4 conflict flags, 1 contradicted, and 42 verified (was 35).
    Filing coverage is 93.6% for EPS (was 86.4%) and 99.8% for revenue (was 76.6%).
  - **Ledger:** two `Retriever`s on one ledger file forked the hash chain, because each kept its own
    last hash. Each append now takes a cross-process lock (`ledger.jsonl.lock`) and chains onto
    the last record on disk.
  - **Cache:** the query-vector cache was a DuckDB file opened for writing, so a second process
    could not open it. It's now SQLite in WAL mode (`data/rag/rag_cache.sqlite`). It also stores
    whole results keyed by corpus version (index file, build time, model, vector count) and the
    call, so a repeated call takes about 10 ms instead of 0.8–2.7 s. That's needed for the Step 6
    replays. Ledger records carry `"cached": true/false`. The old `data/rag/query_cache.duckdb`
    was deleted; it's rebuilt on demand.
- **Commands:** none new. Rebuilding the index changes `built_at`, and adding vectors changes the
  vector count, so stale cached results are never served. To clear the cache by hand, delete
  `data/rag/rag_cache.sqlite*`.
- **Verify:** `python -m pytest -q tests/test_retrieval.py` gives 31 passed. The new tests cover 15
  real sentences, filing figures, and a ledger and cache shared by two Retrievers and a second
  process. The full suite has 135 passed and 1 failed: the same missing `riskfree.parquet`.
  Retrieval ranking is unchanged, so the `eval` numbers above still hold.
- **Not changed:**
  - A figure from a different quarter quoted as background still counts as reported
    ("For the first quarter, Meta reported...").
  - Body chunks can start mid-word because the overlap is cut by characters. Fixing that changes
    chunk text, and every affected body chunk would need re-embedding.
- **Files:** `src/aegis/retrieval/{evidence,search,sec}.py`, `tests/test_retrieval.py`, `docs/RAG.md`, `docs/RUNBOOK.md`.

### 2026-11-28 — RAG: confidence, filing check in retrieve(), data-rights filter, status docs

- **What / why:** the review items from `PROJECT_STATUS.md` §3.7 that were missing or different.
  - **Confidence (`evidence.confidence`):** the spec lists confidence among the evidence fields. It's a rule-based
    score in [0, 1] built from source, filing status, cluster copies, conflicts and flags
    (weights in `evidence.CONFIDENCE`, explained in [RAG.md](RAG.md) §6). On 40 real events, verified items average
    0.79, unverifiable 0.49 and contradicted 0.20. It ranks items; it isn't a calibrated probability.
  - **Filing check inside `retrieve()`:** callers no longer have to remember `sec.verify`. It runs whenever
    `data/rag/aegis_filings.duckdb` exists; `Retriever(filings=None)` turns it off and items say `not_checked`.
    The filings build time is part of the cache key. Ledger results are now `[chunk_id, score, filing status, confidence]`.
  - **Data rights (H10):** candidates are limited to `ALLOWED_SOURCES = ("alpaca", "fnspid")` before scoring. Both
    current sources are allowed, so results don't change. `docs/DATA_RIGHTS.md` has new rows for the SEC release
    text and the bge-base weights (MIT, revision `a5beb1e3…`), plus the allowlist rule.
  - **Status:** `docs/PROJECT_STATUS.md` updates:
    - the status table: R0 passed on its tests;
    - the architecture diagram: RAG marked built;
    - §2.9: the two deviations, general embeddings and no reranker;
    - §3.7: an "As built" note;
    - Step 4: marked done.
  - **Refactor:** `utc()` moved from `search.py` to `index.py`, so `search` can import `sec` without a cycle.
- **Commands:** none new.
- **Verify:** `python -m pytest -q tests/test_retrieval.py` gives 33 passed. The new tests cover data rights and
  the filing check with confidence inside `retrieve()`. The full suite has 137 passed and 1 failed: the same
  missing `riskfree.parquet`. Ranking is unchanged, so the `eval` numbers still hold.
- **Files:** `src/aegis/retrieval/{evidence,index,search,sec}.py`, `tests/test_retrieval.py`, `docs/RAG.md`,
  `docs/DATA_RIGHTS.md`, `docs/PROJECT_STATUS.md`, `docs/RUNBOOK.md`.

### 2026-11-28 — Rebuilt the missing risk-free series

- **What / why:** `data/processed/riskfree.parquet` and its input `data/external/fred/DTB3.csv` were missing
  from the local `data/` copy. That made `test_integration_real_data.py::test_backtest_weekly_pnl_equals_the_labels_of_the_held_stocks`
  fail. The repo records no hash for the FRED file, so it was downloaded fresh. FRED's 3-month T-bill series is
  public, and the download needs no key.
- **Commands:** `python scripts/build_riskfree.py`. It downloads DTB3 for 2014-12-01 to the snapshot end, then
  builds the parquet. The output was 2,973 sessions, 2015-01-02 to 2026-10-28.
  - **DTB3.csv:** 49,242 bytes, SHA256 `502506594a849be79a32a0df3470af51a4707ef751ed3823cd545773fc92ccd3`.
  - **Latest values:** 2026-10-27 4.05 and 2026-10-28 4.01.
- **Verify:** the rebuilt series reproduces every risk-free-dependent figure in `reports/baselines/` to the
  4 decimals reported, 13 of 13:
  - cash: annual return 0.0114, and the 2019–2022 yearly returns 0.0211 / 0.0037 / 0.0005 / 0.0206;
  - SPY: annual return 0.1315, Sharpe 0.6436 with interval −0.4234 to 1.7378, and the yearly returns.

  The Sharpe ratio and its bootstrap interval use the daily rate on every session, so the series matches the one
  the baselines were run with. `baseline_oos.parquet` is also missing locally, so the check used the four
  validation folds' sessions, 2019-01-02 to 2022-12-30. The full suite now passes: 138 passed.
- **Still missing locally:** `data/processed/baseline_oos.parquet`. It's an output of
  `python scripts/run_baselines.py`, and no test needs it.
- **Files:** `docs/RUNBOOK.md`. The data files are gitignored.

### 2026-11-28 — Pre-push test of `feat/rag`; fixed a cache start-up race

- **What / why:** a full check of the branch before pushing. It found one bug.
  - **Bug:** when several processes created a new cache at the same moment, one crashed with
    `sqlite3.OperationalError: database is locked`. SQLite's switch to WAL mode can fail at once, without waiting
    for its timeout. `Retriever` now retries the cache setup for up to 10 s. A new test starts 4 processes together
    on a fresh cache and ledger: all exit 0 and write one valid 12-record chain.
- **Checks run:**
  - **Clean clone:** a fresh `git clone --branch feat/rag`, with `data/` linked in, passes the full suite
    (138 tests before this fix). So the committed files are complete and nothing depends on uncommitted local
    files. Every package the RAG code imports is pinned in the requirements files.
  - **End-to-end on the real index** (scratch script; it writes only to `D:\Projects\finmarl-cache\tmp\e2e`):
    - **Point-in-time:** 80 calls across all four views and random 2016–2022 cutoffs, dense search on, returned
      533 results. 0 were available after the cutoff, 0 used a filing from after the cutoff, and 0 came from a
      source outside the allowlist.
    - **Speed:** 1.5–2.5 s per cold call and about 0.02 s cached.
    - **Determinism:** the same 12 calls in two separate processes, each with its own fresh cache, gave identical
      ids, scores, confidence and filing status.
    - **Concurrent writes:** 3 processes × 20 calls on one ledger and one cache gave 60 records and a valid chain.
    - **Holdout:** a 2023 cutoff raises `DevelopmentOnlyError` unless `holdout=True`.
    - **Citations:** all 8 spans cited verbatim are valid, and a forged EPS figure is rejected.
    - **Prompt injection:** the one instruction-like article in 2016–2022 comes back flagged, with confidence 0.
      The other 5 flagged articles are 2023–2024 AI news that mentions "system prompts".
  - **`eval --limit 300`:** rerun with the final code. It's identical to the first run: hybrid MRR 0.807,
    nDCG@8 0.750; keyword MRR 0.750, nDCG@8 0.705.
- **Verify:** `python -m pytest -q` gives 139 passed. `tests/test_retrieval.py` alone gives 34 passed.
- **Files:** `src/aegis/retrieval/search.py`, `tests/test_retrieval.py`, `docs/RUNBOOK.md`.

### 2026-11-28 — Paper trading, fail-safes, decision ledger and 2019–2022 replay (status Step 5)

- **Branch:** `feat/paper-trading`, from `feat/rag` (it needs the RAG ledger and retriever).
- **What / why:** Step 5 asks for hard limits that can't be bypassed, fail-safes, an immutable decision log, and
  a full replay. Done when the same inputs always give the same log and the limits can't be bypassed.
  - **`src/aegis/paper.py` (new):**
    - The frozen `LIMITS`: 15% per name, 40% per sector, 100% gross, 20% turnover per session (the first funding
      trade included), and 5 bps per side as the minimum cost.
    - `enforce()` repairs a target and names each breach.
    - `run()` always applies the limits, and any breach stops buying for that decision. Fail-safe reasons, global
      or per name, are logged, and selling still happens. Afterwards `check()` rebuilds each session's pre-trade
      weights and raises `LimitBreach` if anything was bought above a cap or while blocked.
    - The ledger is written once, in event order, and refuses an existing file.
  - **`src/aegis/backtest.py`:** `simulate()` gained an optional `no_buy` argument. The default path is unchanged:
    rerunning `scripts/run_baselines.py` reproduces every committed CSV in `reports/baselines/`, and git shows no
    diff.
  - **`src/aegis/retrieval/evidence.py`:** `Ledger.extend()` appends many records under one lock.
  - **`scripts/run_replay.py` (new):**
    - The forecast is a 5-seed LightGBM bag per fold.
    - The signal is a lower bound on the net excess return, with a fixed z of 1.645 and a zero threshold.
    - It holds up to 8 names and decides every 5 sessions.
    - Each would-be buy gets a RAG evidence check first.
    - Output: `reports/replay/`, plus `data/paper/*.jsonl` (gitignored).
- **Results:** see [replay.md](../reports/replay.md).
  - 202 decisions and 683 evidence checks. 34 buys were blocked by evidence contradicted by an SEC filing, and no
    halts fired.
  - Sharpe 0.30 against 0.59 for equal weight under the same limits. Turnover is 38× a year, costing 1.9% a year.
    The machinery works; this signal is not a strategy.
- **Verify:**
  - `python -m pytest -q` gives 177 passed; `tests/test_paper.py` alone gives 38 passed.
    - The tests cover: random garbage targets, frozen limits, `check()` catching a breach, halts, per-name blocks,
      a breaching target, a missing risk-free rate, no signal earning exactly cash, a match to `simulate`, a
      byte-identical ledger, event order, edit detection and outcome chaining.
    - Mutation check: switching off `no_buy`, the turnover cap or breach halts each makes a test fail.
  - **Replay:** the first run took about 25 minutes, and repeats take about 40 s from the RAG cache. In the
    ledger, the latest session anywhere is 2022-12-30.
  - **Byte-identical check:** two runs from commit `dfb009f` gave identical ledgers, sha256
    `951e3e065e547a5ad87ecf54dbb9da77800770474fe1265576755abe608984c6`, and identical summaries.
    - **Bug found and fixed:** the header's uncommitted-changes flag first looked at the whole repository. Run 1
      rewrote the tracked `reports/replay/summary.json`, so run 2 logged a different flag and a different ledger.
      The flag, now `code_changes`, looks only at the inputs: `src`, `scripts`, `configs` and the requirements
      files.
- **Commits:** `e06b280`, `dfb009f`, then the report hashes.
- **Files:** `src/aegis/paper.py`, `src/aegis/backtest.py`, `src/aegis/retrieval/evidence.py`,
  `scripts/run_replay.py`, `tests/test_paper.py`, `reports/replay.md`, `reports/replay/`,
  `docs/PROJECT_STATUS.md`, `docs/RUNBOOK.md`.

### 2026-11-28 — Steps 4 and 5 merged onto the latest main; branch `sussiboisource/rag-paper-trading`

- **What / why:** you asked for a clean-clone check, then one branch with Step 4 and Step 5 merged in that order,
  so the history shows them as two steps.
- **Clean clone of `feat/paper-trading` (`cd302d2`):** a fresh clone with `data/` linked in passes the full
  suite (177 passed). `run_replay.py` inside the clone gives the same ledger records as the main copy, apart from
  the header, whose commit differs. The clone and the link were then removed, and `data/` is intact.
- **Base:** `origin/main` at `d220037`. It holds 2 newer commits from the Steps 1–3 work: the jury fixes and
  the liquidity audit.
  - **Merge 1** (`9353ee7`): `feat/rag`. The one conflict was the "Where we are" paragraph in
    `docs/PROJECT_STATUS.md`. It keeps main's text, including the jury verdict and the cohort caveat, plus the RAG
    sentence. 187 passed.
  - **Merge 2** (`45878e4`): `feat/paper-trading`, with no conflicts. 225 passed.
- **Checks on the merged branch:**
  - **Replay:** two runs gave byte-identical ledgers, sha256
    `aa0d9977a6e5e86bd4dcf1304525d8d3fad01c1bad554bae3f55540cd6692a95`. Every figure is unchanged except the
    Sharpe ratios: the replay's moved from 0.2970 to 0.2973, and equal weight's from 0.5928 to 0.5932. That comes
    from main's fix that shifts the risk-free rate by a session in `annual_sharpe`.
  - **Baselines:** `scripts/run_baselines.py` reproduces every committed CSV in `reports/baselines/`, so the
    `no_buy` change alters none of main's numbers.
  - **Docs:** `reports/replay.md` now notes the jury's universe caveat: the results depend on the legacy cohort.
- **Files:** `docs/PROJECT_STATUS.md` (merge), `reports/replay.md`, `reports/replay/summary.json`,
  `docs/RUNBOOK.md`.

### 2026-11-28 — GitHub CLI on D:, PR for Steps 4 and 5

- **What / why:** `gh` wasn't installed, and the user asked for it so a PR could be opened.
  - Installed the official portable zip `gh_2.106.0_windows_amd64.zip` from github.com/cli/cli. Its sha256 matches
    the release's `gh_2.106.0_checksums.txt`.
  - It is unpacked to `D:\Projects\finmarl-cache\tools\gh`, with its settings in
    `D:\Projects\finmarl-cache\gh-config`. The MSI installer was skipped because it installs to C:.
  - The user signed in with `gh auth login --web`.
- **PR:** https://github.com/AdityaRaj80/FinMARL/pull/2, `sussiboisource/rag-paper-trading` into `main`. It is
  ready for review, not a draft, and GitHub reports it mergeable. The repo has no CI checks.
- **Files:** `docs/RUNBOOK.md`.

### 2026-11-28 — MARL decision layer, gate M0 (status Step 6)

- **Branch:** `sussiboisource/marl`, from `sussiboisource/rag-paper-trading` (it needs the RAG and paper engine).
- **What / why:** Step 6 asks for a replay environment, the six-rung comparison ladder, the attribution gate,
  reward-gaming tests, a held-out multi-seed replay and at least 100 exact replay fixtures. MAPPO stays only if
  it wins.
  - **`scripts/build_marl_inputs.py` (new):** writes `data/marl/` (gitignored).
    - `forecasts.parquet`: the Step 5 five-seed LightGBM bag per fold.
    - `news.parquet`: 5-session own-news count and a trailing-63 z-score.
    - `evidence.parquet`: one Step 4 retrieval per (decision, stock), with the same query and 17:00 New York
      cutoff as Step 5.
    - `meta.json` and the retrieval ledger.
    - It took about 2.5 h (5,050 searches).
  - **`src/aegis/marl/` (new):**
    - `env.py`: the replay environment. It holds the attribution gate, the throttle, the 8-check budget, the
      no-buy-without-fresh-valid-evidence rule, the Step 5 limits in numpy, the reward, and `frames()` for
      replaying through `aegis.paper.run`.
    - `policies.py`: the fixed, heuristic and bandit rungs.
    - `ppo.py`: PPO, IPPO and MAPPO.
  - **`scripts/run_marl.py` (new):**
    - It trains 15 runs (3 kinds × 5 seeds) on 5 processes in about 35 min, then evaluates every rung on
      2019–2021 and on 2022 through the paper engine.
    - A rerun must reproduce each existing ledger byte for byte.
    - It writes `reports/marl/` and `tests/fixtures/marl_replay.json`.
    - `--eval` rebuilds everything from the saved models in about 1 min.
  - **Fixed after the first evaluation:** an all-cash book's Sharpe was rounding noise divided by rounding noise
    (−0.92 and +2.42). `sharpe()` now returns 0 when the standard deviation is below 1e-9. No gate comparison
    changed.
  - **Added after the first evaluation, outside the gate:** a diagnostic run of the fixed rule scaled to
    MAPPO's training-years exposure (× 0.213), recorded under `diagnostics_not_gating` in `gate.json`.
- **Results:** see [marl.md](../reports/marl.md).
  - The declared M0 rule passes: MAPPO "matches at lower cost" against the fixed rule, the heuristic and the
    bandit.
  - But MAPPO holds 12% gross against the fixed rule's 66%. The scaled fixed rule passes the same test
    against the full rule, and MAPPO fails against the scaled rule. Two of five MAPPO seeds never trade.
  - **Decision (confirmed by the user):** MAPPO is not promoted, and the fixed rule stays the default.
    `gate.json` still says `"default": "MAPPO"`, which is what the declared rule outputs on its own; this
    decision overrides it. The 95% intervals on 2022 span
    3 to 4 Sharpe points.
- **Verify:**
  - `python -m pytest -q` gives 246 passed. `tests/test_marl.py` includes the fixtures test: 900 decision
    records from 18 policies reproduce exactly.
  - `python scripts/run_marl.py --eval` reproduced all 38 ledgers byte for byte.
- **Files:** `scripts/build_marl_inputs.py`, `scripts/run_marl.py`, `src/aegis/marl/`, `tests/test_marl.py`,
  `tests/fixtures/marl_replay.json`, `reports/marl.md`, `reports/marl/`, `docs/PROJECT_STATUS.md`,
  `docs/RUNBOOK.md`.

### 2026-11-28 — Clean-clone check of `sussiboisource/marl`, then push

- **Clean clone of `sussiboisource/marl` (`2533ae0`):** a fresh clone with `data/` linked in.
  - The full suite passes: 246 passed, 0 skipped. The fixtures test ran: 900 decision records reproduced from
    the clone's code.
  - `run_marl.py --eval` inside the clone reproduced all 38 existing ledgers byte for byte (it stops on any
    mismatch).
  - Its regenerated `reports/marl/`, `gate.json` and `tests/fixtures/marl_replay.json` match the committed
    files: `git status` in the clone was clean.
  - The link was removed first, then the clone. `data/marl/` is intact: 17 model files and the run ledgers.
- **Push:** `sussiboisource/marl` pushed to `origin` at the user's request.
- **PR:** https://github.com/AdityaRaj80/FinMARL/pull/3, `sussiboisource/marl` into
  `sussiboisource/rag-paper-trading` (the PR #2 branch), so its diff is Step 6 only: 15 files. It is ready for
  review, not a draft, and GitHub reports it mergeable. Merge PR #2 first; GitHub then retargets PR #3 onto
  `main` if the PR #2 branch is deleted on merge.
- **Files:** `docs/RUNBOOK.md`.

### 2026-11-29 — Continual learning, gate A0 (status Step 7)

- **Branch:** `sussiboisource/continual`, from `sussiboisource/marl` (stacked, so the status docs don't
  conflict). It doesn't use the MARL code.
- **What / why:** Step 7 asks for label maturity, drift checks, a model registry, challenger training, a
  comparison of frozen, monthly and drift-triggered retraining, and a rollback test. Done when adaptation is
  shown to help, or a frozen model with scheduled retraining is kept.
  - **`src/aegis/continual.py` (new):**
    - `matured()`: label maturity, the same strict rule as `fold_frames`.
    - `Registry`: hash-chained, write-once (reuses `retrieval.evidence.Ledger`). The champion is the last
      promote or rollback record. Artifacts are stored by content hash. A rejected model can't be promoted, and
      tampering raises `TamperError`.
    - `Cusum`: the drift alarm.
    - `VolModel`: a pooled log-HAR stored as JSON.
    - `lifecycle()`: scheduled, or drift with a shadow test and automatic rollback.
    - The CUSUM uses every 5th matured day, because consecutive 5-day errors overlap. This was decided before
      the real-data run, after the synthetic tests showed the overlap issue.
  - **`scripts/run_continual.py` (new):** the frozen, yearly, monthly and drift policies plus a sabotage run on
    2019–2022, and the LightGBM return model on the scheduled dates (reported only).
    - It writes `data/continual/run/` (gitignored) and `reports/continual/`.
    - A rerun must reproduce the registries byte for byte.
    - It takes about 1 min.
- **Results:** see [continual.md](../reports/continual.md).
  - The declared A0 rule passes: drift beats yearly, QLIKE reduction 0.0119, interval 0.0015 to 0.0268.
  - Drift is within 0.002 of never retraining, and yearly is slightly worse than never retraining.
  - The sabotage run had 3 of its 6 shuffled-label challengers promoted and none rolled back: the 21-session
    shadow test is too weak.
  - **Decision (confirmed by the user):** keep yearly retraining and don't adopt drift. `gate.json` still
    says `"default": "drift"`, which is what the declared rule outputs on its own; this decision overrides it.
- **Verify:**
  - `python -m pytest -q` gives 259 passed. `tests/test_continual.py` alone gives 13.
  - A second `run_continual.py` run reproduced every registry and artifact byte for byte, and `gate.json` was
    identical.
- **Files:** `src/aegis/continual.py`, `scripts/run_continual.py`, `tests/test_continual.py`,
  `reports/continual.md`, `reports/continual/`, `docs/PROJECT_STATUS.md`, `docs/RUNBOOK.md`.

### 2026-11-29 — Clean-clone check of `sussiboisource/continual`, then push

- **Clean clone of `sussiboisource/continual` (`82895af`):** a fresh clone with `data/` linked in.
  - The full suite passes: 259 passed, 0 skipped.
  - `run_continual.py` inside the clone reproduced every registry and stored model in `data/continual/run/`
    byte for byte (it stops on any mismatch).
  - Its regenerated `reports/continual/` matches the committed files: `git status` in the clone was clean.
  - The link was removed first, then the clone. `data/` is intact, and no `run.check` folder was left behind.
- **Push:** `sussiboisource/continual` pushed to `origin` at the user's request.
- **PR:** https://github.com/AdityaRaj80/FinMARL/pull/4, `sussiboisource/continual` into `sussiboisource/marl`
  (the PR #3 branch), so its diff is Step 7 only: 10 files. It is ready for review and mergeable. Merge order:
  PR #2, then PR #3, then PR #4.
- **Files:** `docs/RUNBOOK.md`.

### 2026-11-29 — Step 8a: API, dashboard, live ingestion, red-team demos, release drafts

- **Branch:** `sussiboisource/release`, from `sussiboisource/continual`.
- **Scope:** this is the part of Step 8 that needs no 2023 data, no live keys and no public release. Those three
  wait for the user's decisions (Step 8b).
- **New dependencies:** `fastapi==0.165.0`, `uvicorn==0.55.0` and `httpx==0.29.0`, pinned in
  `requirements-serve.txt`. They were installed into the D: venv with `PIP_CACHE_DIR` on D:.
- **What:**
  - **`src/aegis/api.py`:** read-only FastAPI. Run it with `uvicorn aegis.api:app --app-dir src` and open
    http://127.0.0.1:8000/.
    - **Endpoints:** `/health`, `/symbols`, `/news`, `/forecast`, `/signals`, `/agent-traces/{id}`,
      `/replay/{policy}`, `/model-versions` and `/metrics`.
    - **Labelling:** every response says `mode: replay` and `data_through: 2022-12-31`.
    - **Input checks:** policy names are checked against a pattern (no path tricks), and tickers against the
      universe.
    - **NAV:** compounded from the outcome records, so policies share dates. It starts at the engine's NAV at
      the first entry, because cash earns a day before it. It matches every fill NAV, after that session's
      cost, to within 1e-6.
  - **`ui/index.html`:** one static page, with no build step. Its two series colours passed the dataviz
      validator in light and dark mode. All text goes through `textContent`, so headlines can't inject markup.
    It was checked in the browser pane with no console errors.
  - **`src/aegis/ingest.py` and `scripts/run_live.py`:** Alpaca news and SEC filings pollers, writing to
    `data/live/`. They are off without `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` and `SEC_USER_AGENT`.
    **Not run against the live services.**
  - **`scripts/redteam.py`:** four demos on real history, all held (`reports/redteam.json`):
    - **Stale headline:** a 10-day feed stall halts buys while the sell goes through, and a check from 2
      decisions back can't buy.
    - **Conflicting numbers:** a real BKNG decision on 2019-01-31, blocked because two items were contradicted
      by the filing.
    - **Auditor overuse:** 1,250 requests; 306 granted, at most 8 a decision; 243 throttled; 701 refused by the
      gate or the budget. The extra checks lowered the reward.
    - **Model drift:** after a 3× variance shift from 2021-07-01, the alarm fired in 19 sessions. All 6 broken
      challengers were refused.
  - **Docs:** `docs/MODEL_CARD.md`, `docs/SCORECARD.md` and `docs/VIDEO_SCRIPT.md` are new; `docs/DATA_RIGHTS.md`
    gained a Step 8a section.
    - **Slip, fixed:** I first overwrote `DATA_RIGHTS.md` without reading it. It was restored from git and the
      new section appended.
    - Following the register, `reports/redteam.json` names the contradicted item by chunk id, not by headline.
  - **`.claude/launch.json`:** a local preview config for the API. It is gitignored.
- **Verify:**
  - `python -m pytest -q` gives 287 passed. New tests: `tests/test_api.py` (19), `tests/test_ingest.py` (5) and
    `tests/test_redteam.py` (4).
  - The API and red-team tests skip in a clone without `data/`.
- **Files:** `src/aegis/api.py`, `src/aegis/ingest.py`, `ui/index.html`, `scripts/redteam.py`,
  `scripts/run_live.py`, `tests/test_api.py`, `tests/test_ingest.py`, `tests/test_redteam.py`,
  `requirements-serve.txt`, `reports/redteam.json`, `docs/MODEL_CARD.md`, `docs/SCORECARD.md`,
  `docs/VIDEO_SCRIPT.md`, `docs/DATA_RIGHTS.md`, `docs/PROJECT_STATUS.md`, `docs/RUNBOOK.md`.

### 2026-11-29 — Frozen 2023 test, run once (status Step 8b)

- **Branch:** `sussiboisource/release`.
- **Approval:** the user approved running the frozen test for the four defaults.
- **Before any 2023 price, label or outcome was read** (commit `f50cb9a`):
  - `reports/test2023/PROTOCOL.md` fixed the models, metrics and rules. Only counts of 2023 news rows and index
    documents had been read, to confirm coverage.
  - `aegis.data` loaders gained an explicit `holdout=True` flag that opens 2023 only. The external period stays
    closed, and a test in `tests/test_data.py` checks it. The defaults are unchanged, so development code still
    stops at 2022.
  - `run_baselines.build_panel` and the `run_replay` helpers pass the flag through; their defaults are
    unchanged.
  - `scripts/run_test2023.py` refuses to run twice or on uncommitted code.
  - **Dry run:** the script ran on 2022 (development) into the scratchpad. Its HAR QLIKE matched Step 7's 2022
    figure, 0.4629.
  - 288 tests passed.
- **Run:** `python scripts/run_test2023.py`, once, in about 10 minutes. It wrote `reports/test2023/summary.json`
  and the ledger `data/paper/test2023.jsonl` (gitignored, valid, sha256 `16af8964…bc840c`).
- **Results:** see [test2023.md](../reports/test2023.md).
  - **Returns:** R² −0.25%, IC 0.017 (t 0.62): no signal.
  - **Variance:** HAR QLIKE 0.435, tying EWMA (0.440) and beating 21-day rolling (0.506). Coverage 92%.
  - **Fixed rule:** Sharpe 2.45 at 38% average exposure, against 1.46 for equal weight. 6 buys were blocked by
    contradicted evidence.
- **Diagnostics after the run** (changing nothing):
  - Rebuilding the run from the ledger matches its NAV to 5e-11.
  - The Sharpe gap's 95% interval is −1.08 to 2.93: not significant over one year.
  - The return is spread across many names (AMZN, NFLX, AAPL, INTC each about 3–4 points).
  - The rule lost to equal weight in 2019–2022.
- **Decision:** no default changes, as the protocol requires. The external period 2024–2026 is the next
  one-shot check, pending the user.
- **Files:** `src/aegis/data.py`, `scripts/run_baselines.py`, `scripts/run_replay.py`,
  `scripts/run_test2023.py`, `tests/test_data.py`, `reports/test2023/PROTOCOL.md`,
  `reports/test2023/summary.json`, `reports/test2023.md`, `docs/SCORECARD.md`, `docs/MODEL_CARD.md`,
  `docs/PROJECT_STATUS.md`, `docs/RUNBOOK.md`.

### 2026-11-29 — Push `sussiboisource/release`, PR #5

- **Push:** `sussiboisource/release` pushed to `origin` at the user's request.
- **PR:** https://github.com/AdityaRaj80/FinMARL/pull/5, `sussiboisource/release` into `sussiboisource/continual`
  (the PR #4 branch), so its diff is Step 8a plus the 2023 test only: 24 files. It is ready for review, not a
  draft.
- **Merge order:** PR #2, #3, #4, then #5.
- **Files:** `docs/RUNBOOK.md`.

### 2026-11-29 — External period 2024 to 2026-10-28, run once; release README (status Step 8b)

- **Branch:** `sussiboisource/release`.
- **Approval:** the user asked for the external check and the README.
- **Before any price, label or outcome from 2024 onward was read** (commit `750462f`):
  - `reports/external/PROTOCOL.md` fixed the four defaults, the yearly refits at the start of 2024, 2025 and
    2026, the metrics and the rules. Only per-year row counts were read, to confirm coverage.
  - The pre-declared additions were the Sharpe-gap interval and the per-year results.
  - `aegis.data` gained an explicit `external=True` flag. The forward shadow period stays closed, and
    `tests/test_data.py` checks it. `run_baselines.build_panel` passes the flag through.
  - `scripts/run_external.py` refuses to run twice or on uncommitted code. `run_test2023.py` was left as run.
  - **Dry run:** the script ran on the used 2023 fold into the scratchpad and reproduced the 2023 test exactly.
  - 289 tests passed.
- **Run:** `python scripts/run_external.py`, once, in about 15 minutes. It wrote
  `reports/external/summary.json` and the ledger `data/paper/external.jsonl` (gitignored, valid, sha256
  `2a93e30b…cdc1bd4`).
- **Results:** see [external.md](../reports/external.md).
  - **Returns:** R² −1.55%, IC 0.003: no signal.
  - **Variance:** HAR beats EWMA (QLIKE reduction 0.050, 95% interval 0.012 to 0.096) and 21-day rolling, with
    91.5% coverage.
  - **Fixed rule:** Sharpe 0.82 against 1.21 for equal weight. The gap is −0.39, with an interval of −1.27 to
    0.34. 17 buys were blocked by contradicted evidence.
  - **No default changes.** Historical data is now used up.
  - **Corrected before commit:** my first draft said the rule trailed in "6 of 8 years". The check against
    `reports/replay/by_year.csv` showed it trails in 5 of the 7 full years by return.
- **README:** rewritten for release. It covers:
  - what AEGIS is, and the results in one paragraph;
  - the step-by-step gates;
  - the bounding caveats, kept from the jury review;
  - the pipeline;
  - the quick start, with the API, dashboard, red-team and live feeds;
  - the rebuild order, layout, rights and citation.

  It notes there is no licence file yet.
- **Files:** `src/aegis/data.py`, `scripts/run_baselines.py`, `scripts/run_external.py`, `tests/test_data.py`,
  `reports/external/PROTOCOL.md`, `reports/external/summary.json`, `reports/external.md`, `README.md`,
  `docs/SCORECARD.md`, `docs/MODEL_CARD.md`, `docs/PROJECT_STATUS.md`, `docs/RUNBOOK.md`.

### 2026-11-29 — Full check of the whole stack

- **Ask:** the user asked for a full check of everything and a status. PR #5's title and description were also
  updated, at the user's request, to cover the external check and the README.
- **Fresh clone of `sussiboisource/release` (`4901ad4`)**, with `data/` linked in: 289 passed, 0 skipped.
- **Every rerunnable pipeline rerun in the clone and compared with the committed outputs:**
  - **`run_baselines.py`:** every committed CSV is unchanged, and `baseline_oos.parquet` is identical (25,200
    rows).
  - **`run_replay.py`:** written to a scratch ledger. All 1,213 records are identical; only the header's commit
    id differs, by design, and with it the chain hashes and the file hash in `reports/replay/summary.json`.
    Every figure is unchanged.
  - **`run_marl.py --eval`:** all 38 ledgers reproduced byte for byte, and the reports and fixtures are
    unchanged.
  - **`run_continual.py`:** the registries reproduced byte for byte, and the reports are unchanged.
  - **`redteam.py`:** all four held, and `reports/redteam.json` is unchanged.
- **One-shot checks:**
  - `run_test2023.py` and `run_external.py` both refuse to run again.
  - Each protocol was committed before its results: 2023 `f50cb9a` then `baccfb6`; external `750462f` then
    `4901ad4`. Each run came from its protocol commit.
  - Both ledgers have valid chains and match the hashes in their summaries.
- **Ledgers:** all 39 Step 5 and Step 6 ledgers and all 5 Step 7 registries verify.
- **Privacy:**
  - No file in any commit on any branch contains the user's email or an Alpaca key, and no `data/` file is
    tracked.
  - **Found:** the email *is* the git author and committer email on all 27 `sussiboisource` commits, because it
    is the configured `user.email`. Those commits are pushed to the public `AdityaRaj80/FinMARL`, so it is
    visible on GitHub. None is on `main`. Nothing was changed; the options went to the user.
- **Docs:**
  - 28 Markdown files had their relative links checked. The only broken link, in Aditya's original
    PROJECT_STATUS text, points to a deliberately gitignored private review sheet.
  - The stale D0 row in the status table was updated.
- **PRs:** #2–#5 are open and stacked in order. #5 is mergeable; GitHub hadn't computed #2–#4 yet, but each
  branch sits directly on its base.
- **Slip in the check script, fixed:** the first baseline comparison failed on a POSIX path given to Windows
  Python. It was redone with a Windows path.
- **Files:** `docs/PROJECT_STATUS.md` (D0 row), `docs/RUNBOOK.md`.

### 2026-11-29 — Commits use the GitHub no-reply email from now on

- **Why:** the full check found the user's personal email in the author and committer metadata of 27 pushed
  commits on the public repo. It came from the global `user.email` in the global git config (on C:).
- **Change:** this repository's own config (`.git/config`, on D:) now sets
  `user.email = 199366413+sussiboisource@users.noreply.github.com`. That overrides the global setting for this
  repo only.
- **Not changed:**
  - the global config on C:, which other repositories on this machine still use;
  - the 27 commits already pushed. The user chose not to rewrite them.
- **Optional, on GitHub:** under Settings → Emails, tick "Keep my email addresses private" and "Block command
  line pushes that expose my email".
- **Files:** `docs/RUNBOOK.md`.

### 2026-11-29 — Security audit of everything pushed

- **Scope:** all 33 commits on every remote branch, the PR titles, descriptions and comments (#2–#5), and the
  tracked files on `sussiboisource/release`.
- **Clean:**
  - no tokens or keys: GitHub, Hugging Face, Alpaca, AWS, private keys, or password/secret/token assignments;
  - no secret-named files ever committed, and no data or binary files tracked (parquet, duckdb, sqlite, model
    weights, jsonl ledgers);
  - `data/`, `graphify-out/`, `.claude/` and `CLAUDE.md` are untracked;
  - no personal email in any file content (only code decorators and `@example.test` in tests), no phone
    numbers, no IP addresses besides localhost;
  - no article text: the one CSV with a `headline` column (`reports/data_tables/news_quality.csv`) holds
    shares, and the red-team headline was never committed;
  - the PR texts hold no personal data.
- **Found and fixed in the current files:** two Windows paths naming the local account folder:
  - runbook line 52, the reference copy on C:, which is pushed;
  - the no-reply entry, which was unpushed.

  Both now say "on C:" without the path. The line-52 path stays in the history of commit `d860021`; it shows
  only the default account name.
- **Known and left as the user chose:** the personal email in the author metadata of 27 pushed commits. New
  commits use the no-reply address.
- **Remaining low-sensitivity detail:** the runbook names `D:\Projects\finmarl-cache` folders. That shows folder
  layout only.
- **Files:** `docs/RUNBOOK.md`.


## 2026-11-29 — PR review corrections and local CI

Fixed the unchanged-target/empty-retrieval buy bypasses, invalid paper execution
inputs/results, MARL outcome-boundary leakage and legacy-model provenance,
continual-learning gaps, API dates and ingestion duplicates. The combined local
suite passes 335 tests; 25 integration tests skip because their private RAG/model/
ledger artifacts are absent. All 20 declared dependency pins were checked in an
isolated environment, with tests split among parallel workers.

Historical replay/strategy and MARL comparisons are marked superseded; M0 is
pending and MAPPO is not promoted. Archived holdout/external trading results were
not rerun. Corrected MARL evaluation requires training-protocol provenance; old
model files alone are refused. See [PR fixes](../reports/pr_fixes.md) and its
machine validation record for reproduction and scope. The frozen legacy universe
is unchanged. No live feeds were contacted and no licensed inputs are committed.

## 2026-11-29 — Results regenerated on the corrected code (branch `sussiboisource/regenerate`)

- **Ask:** after PRs #2–#5 were merged with Aditya's fixes, the user asked to regenerate the 2019–2022 results
  here, where the data lives.
- **Branch:** from merged `main` (`09614a2`). The code is unchanged; the commits are outputs and docs only.
- **Legacy artifacts moved, not deleted:** 175 files went to `data/legacy_2026-11-28_before_pr_fixes/`:
  - the Step 5 replay ledgers;
  - `data/marl/models` and `data/marl/runs`;
  - `data/continual/run`.

  The 2023 and external one-shot ledgers and the MARL inputs were left in place.
- **Reruns:**
  - **`run_replay.py`:** Sharpe 0.293 against 0.593 for equal weight; 1,148 checks; 46 blocked buys. A second
    run into a scratch ledger was byte-identical.
  - **`run_marl.py`:** a full retrain, about 25 minutes, with a training record. **M0 fails**, and the default
    stays the fixed rule. `--eval` reproduced all 38 ledgers.
  - **`run_continual.py`:** identical outputs.
  - **`redteam.py`:** all four held, with identical output.
- **Verify:** `python -m pytest -q` with the real data gives 360 passed, 0 skipped.
- **Docs:**
  - `reports/regeneration.md` is new.
  - `reports/replay.md`, `reports/marl.md` and `reports/continual.md` replace their "superseded, pending" notes
    with the corrected results.
  - The status table, scorecard, model card and README are updated.
  - The held-out strategy sections stay superseded and were not rerun; that is a decision for the user and
    Aditya.
- **A command refused, and worked around:** a cleanup `Remove-Item` on a scratch folder was blocked as a
  protected path. I used a fresh scratch folder instead.
- **Files:** `reports/replay/*`, `reports/marl/*`, `tests/fixtures/marl_replay.json`, `reports/replay.md`,
  `reports/marl.md`, `reports/continual.md`, `reports/regeneration.md`, `docs/PROJECT_STATUS.md`,
  `docs/SCORECARD.md`, `docs/MODEL_CARD.md`, `README.md`, `docs/RUNBOOK.md`.
- **PR:** https://github.com/AdityaRaj80/FinMARL/pull/6, `sussiboisource/regenerate` into `main`. It is ready for
  review, with outputs and docs only.

## 2026-11-29 — Forward paper-trading runner (branch `sussiboisource/forward`, on top of PR #6)

- **Ask:** build the forward runner and run the live feeds. The plan was approved with two defaults: new-provider
  news stays in its own index, labelled "not yet audited", and article bodies are stored locally.
- **Built:**
  - **`src/aegis/forward.py`** decides what forward data may be used, and when:
    - append-only stores;
    - a bar counts only after its 17:00 decision;
    - split continuity;
    - after go-live, news is usable only from when it was fetched;
    - `same_history`, the check that a ledger repeats the previous one;
    - the every-5-sessions schedule.

    6 tests, in `tests/test_forward.py`.
  - **`scripts/run_forward.py`** is the daily pass. It:
    - polls news and filings;
    - fetches Yahoo prices, one ticker at a time with retries and the yfinance cache on D:;
    - fetches the FRED risk-free rate and 8-K 2.02 exhibits;
    - builds the forward search and filing indexes, reusing vectors;
    - runs the 2026 yearly models, the corrected Step 5 rule and the paper engine;
    - checks the history and writes `data/forward/status.json`.

    It refuses uncommitted code.
  - **`aegis.ingest`** now keeps summaries, bodies, symbols and 8-K items.
  - **`run_baselines.build_panel`** accepts prices from the forward runner.
  - **`reports/forward/PROTOCOL.md`** was committed with the code (`992e714`), before any real forward
    decision.
- **Dry runs**, with every path in the scratchpad and real Yahoo and FRED data:
  - **Bugs found and fixed:** parallel yfinance downloads dropped GLD ("database is locked"); an empty session
    list crashed instead of exiting; the status path failed outside the project folder.
  - **Then:** 21 forward sessions and 5 decisions. With no news (no keys), the stale-news fail-safe halted 4 of
    them, and the rule stayed in cash (NAV 1.0032) against equal weight's 0.9765.
  - **History check:** two consecutive passes passed `same_history`.
  - **Time:** about 11 minutes a pass, mostly the full index rebuild.
- **Stacked on PR #6:** `main` still has the pre-regeneration MARL fixtures, which fail against the retrained
  local models. On top of PR #6 the suite passes.
- **Not done: live feeds and the first real forward pass.** `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` and
  `SEC_USER_AGENT` are not set on this machine. The user sets them (`setx`), and the first real pass runs after
  that.
- **Files:** `src/aegis/forward.py`, `src/aegis/ingest.py`, `scripts/run_forward.py`, `scripts/run_baselines.py`,
  `tests/test_forward.py`, `reports/forward/PROTOCOL.md`, `README.md`, `docs/PROJECT_STATUS.md`,
  `docs/DATA_RIGHTS.md`, `docs/RUNBOOK.md`.
- **PR:** https://github.com/AdityaRaj80/FinMARL/pull/7, `sussiboisource/forward` into `sussiboisource/regenerate`
  (stacked on PR #6). Merge order: #6, then #7.

## 2026-11-29 — First real forward pass; risk-free lag fixed (branch `sussiboisource/forward`)

- **Keys set:** the user set `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` and `SEC_USER_AGENT` in the Windows user
  environment. The runs read them from there; the values were never displayed.
- **Pass 1** failed while building the index, after the feeds had worked:
  - **Go-live** was recorded at 2026-11-29T09:34:13Z (`data/forward/state.json`).
  - **Stored:** 928 news records (916 usable, all backfilled, all from **fiscal.ai**, Alpaca's new provider) and
    2,885 SEC filing records.
  - **Cause:** an all-NaT live `updated_utc` column turned the combined column into objects. Fixed with a test,
    `3b240b6`.
- **Pass 2** completed: 21 sessions and 5 decisions. 3 INTC buys were blocked by SEC-contradicted evidence.
  It held 7 names, with NAV 1.0122 against 0.9765 for equal weight, and the history check passed.
- **Bug found in pass 2's last decision (27 Nov):**
  - FRED hadn't posted that day's T-bill rate yet, and the forward rate code only filled FRED's own dates. So
    the decision saw a missing rate: it halted, and every lower bound was missing, which made its target all
    cash.
  - The next pass would have produced a different 27 Nov decision and failed the history check.
- **Fix:** `aegis.forward.asof_rates` gives each session the latest published rate, at most 5 calendar days old.
  This is data handling, not a rule change, and has a test.
- **Pass 2's ledger is superseded:** moved, not deleted, to `data/forward/ledgers/superseded/`. Its 27 Nov trades
  would only have executed at the 30 Nov open, so no forward trade was affected. Pass 3 runs on the fixed code.

## 2026-12-02 — Publish the MARL models (branch `sussiboisource/marl-models`)

- **Ask:** the user asked to push `data/rag`, `data/marl` and `data/live`. Only the MARL models are published,
  because the repo is public:
  - `data/rag` (18 GB) and `data/live` hold licensed news text, which the rights register keeps out of Git;
  - most of `data/rag` is also over GitHub's 100 MB file limit;
  - the rest of `data/marl` carries per-article retrieval data.
- **Committed:** `data/marl/models/`, force-added because `data/` stays ignored. That's the 15 PPO, IPPO and
  MAPPO weights, `bandit.npy`, `heuristic.json` and `training_manifest.json` (protocol `marl-purged-outcomes-v1`):
  about 4 MB, our own weights, holding no third-party text.
- **Still valid on `main`:** the code files the training record fingerprints are unchanged between PR #6 and
  `main` (`0439fcb`).
- **Limit:** `run_marl.py --eval` still needs the local MARL inputs (`data/marl/*.parquet`), which aren't
  published. Without them, the training-record check can't recompute its input hash.
