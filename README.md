# FinMARL / AEGIS

AEGIS is a research prototype that forecasts 25 large US stocks, checks the news it relies on against SEC
filings, and paper trades under hard risk limits. It also tests
whether learned multi-agent reinforcement learning (MARL) and continual retraining improve on simple rules.

**It is not investment advice, and not for trading real money.**

## Results in one paragraph

The PR review fixed evidence bypasses and a MARL training-window leak ([fixes](reports/pr_fixes.md)).
The 2019–2022 replay, MARL and continual results were then regenerated on the corrected code
([regeneration](reports/regeneration.md)). The held-out *strategy* figures (2023, 2024–2026) remain the superseded
ones and were not rerun.

- **Engineering checks:** synthetic regressions cover point-in-time retrieval, evidence-gated buys,
  finite execution results, purged training windows and missing-input recovery.
- **Integration checked:** with the real data, the full suite passes (360 tests, none skipped), and all four
  red-team demos hold.
- **One durable positive:** the 5-day volatility forecast (pooled HAR) beats the simple references out of
  sample through October 2026.
- **No return signal:** prices alone don't give a reliable return signal, and news adds no demonstrated
  forecast value.
- **No trading edge:** the corrected 2019–2022 replay trails equal weight, with Sharpe 0.29 against 0.59.
- **No learned policy promoted:** retrained with the corrected boundary, MAPPO fails gate M0.
  Yearly retraining remains the default.

## Status and results

Each step has a pre-declared gate, and every default was fixed before the held-out data was read.

| Step | Question | Result | Shipping default |
|---|---|---|---|
| 1. Baselines (B0) | Do simple price models find a return signal? | No: every out-of-sample R² is negative | LightGBM returns, pooled HAR volatility |
| 2. Forecaster | Does a deep model (TFT, PatchTST) help? | TFT compared and calibrated; 2022 90% coverage 87.3%; not promoted | — |
| 3. News (N0) | Do FinBERT news features help? | Primary test failed; count and event features match the small gain | No news model |
| 4. RAG (R0) | Is evidence retrieval point-in-time and reliable? | Passed 33 tests; conflicts checked on 40 real events | Point-in-time RAG |
| 5. Paper trading | Can it trade reproducibly under limits? | Fail-open paths fixed; the corrected replay is byte-reproducible and trails equal weight (Sharpe 0.29 against 0.59) | Fixed rule |
| 6. MARL (M0) | Does MAPPO beat simple rules? | Retrained with purged outcomes: **fails** against the fixed rule and the heuristic | Fixed rule; no MAPPO promotion |
| 7. Continual (A0) | Does adaptive retraining help? | Barely beats never retraining; the shadow test let 3 of 6 sabotaged challengers through | Yearly retraining |
| 8a. Product | API, dashboard, live ingestion, red-team | Built; boundary/input regressions pass; full integration artifacts unavailable locally | — |
| 8b. Frozen 2023 test | Run once | Variance: HAR ties EWMA. Historical strategy results superseded; test not rerun | Unchanged |
| 8b. External 2024 to 2026-10 | Run once | Variance: HAR beats EWMA significantly. Historical strategy results superseded; period not rerun | Unchanged |

Details: the [scorecard](docs/SCORECARD.md), the [project status](docs/PROJECT_STATUS.md), and the reports
for each step:
- [baselines](reports/baselines.md), [forecasters](reports/forecasters.md), [calibration](reports/calibration.md),
  [news](reports/news.md);
- [RAG](docs/RAG.md), [replay](reports/replay.md), [MARL](reports/marl.md),
  [continual learning](reports/continual.md);
- [2023 test](reports/test2023.md), [external period](reports/external.md).

The open release items (Step 8b) are:
- rebuilding the corrected development replay and MARL evaluations;
- restoring the artifacts needed for full integration checks;
- running the live feeds;
- recording the demo video;
- settling the data rights;
- agreeing any public release with the repository owner.

## Caveats that bound every result

- **The historical cohort is selection-biased.** 60 past index members with available prices were left out by a
  current-sector lookup, and 111 had missing or insufficient cached Yahoo history. The local audit recovered
  complete 2015 OHLCV for 45, still provisional. All scores are conditional on the frozen legacy cohort. See the
  [jury findings](reports/jury_review.md) and the [local liquidity audit](reports/local_liquidity.md).
- **Some dates are unverified.** FNSPID has seven unresolved timestamp disagreements affecting 11 records, so
  the primary experiments use Alpaca news only. The publisher-date audit is still open: 118 of 120 sampled dates
  need independent evidence.
- **One price vendor.** Prices come from Yahoo, with no independent check.
- **Uncalibrated confidence.** Retrieval confidence is rule-based, not a calibrated probability.

## How it works

```text
prices, news, SEC filings (point-in-time, decided at 17:00 New York)
  -> price features -> forecasts: 5-day return (LightGBM) and variance (pooled HAR)
  -> lower bound = mean - 1.645 x spread - risk-free - round-trip cost
  -> top 8 positive lower bounds at 12.5%, decided every 5 sessions
  -> evidence check: point-in-time RAG, numbers checked against the SEC filing; contradicted -> no buy
  -> hard limits (15% name, 40% sector, 100% gross, 20% turnover a session, 5 bps cost floor) and fail-safes
  -> paper engine -> hash-chained decision ledger
```

- **MARL (Step 6):** an evidence agent and a risk allocator, trained with PPO, IPPO and MAPPO. They were
  evaluated against the same rules and limits, and not promoted.
- **Continual learning (Step 7):** label maturity, a hash-chained model registry, drift alarms, shadow
  promotion and rollback. It is built and tested, and yearly retraining is kept.

## Quick start

Python 3.12 or newer. On Windows, keep caches off C: as in the [runbook](docs/RUNBOOK.md).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-serve.txt   # includes the core, news and RAG requirements
python -m pytest -q
```

- **Tests without data:** the tests run on synthetic fixtures without the licensed data. Tests that need
  `data/` skip when it's missing.
- **GPU:** GPU support depends on the PyTorch wheel for your machine. The runbook records the CUDA 12.6 build
  used here.

With the local data in place:

```powershell
uvicorn aegis.api:app --app-dir src   # dashboard at http://127.0.0.1:8000/, API docs at /docs
python scripts/redteam.py             # the four red-team demos
```

- **Replay only:** the dashboard and API serve the replay of 2019–2022, labelled as such. They never present
  replayed data as live.
- **Live feeds are off by default.** To run them, set `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` and
  `SEC_USER_AGENT` in the environment, then run `python scripts/run_live.py --once`. They have only been tested
  offline so far.
- **Forward paper trading:** after 17:00 New York, `python scripts/run_forward.py` runs the defaults on every
  session since 2026-10-29. It needs the same three variables for news and filings. Its rules are in
  [reports/forward/PROTOCOL.md](reports/forward/PROTOCOL.md), and its daily status goes to
  `data/forward/status.json`. It is paper trading only: no orders are sent anywhere.

## Rebuilding the results

The rough order is below. Each report lists its exact command and runtime.

| Stage | Commands |
|---|---|
| Inputs | `build_universe.py`, `build_prices.py`, `build_riskfree.py`, `build_fnspid_subset.py`, `build_news.py`, `build_news_features.py`, `verify_inputs.py` |
| Forecasting | `run_baselines.py`, `run_forecasters.py --train`, `calibrate_forecasts.py`, `run_news.py` |
| Evidence | `build_rag.py tables / import-vectors / embed / sec-fetch / sec-index / eval` |
| Decisions | `run_replay.py` (Step 5), `build_marl_inputs.py` then `run_marl.py` (Step 6), `run_continual.py` (Step 7), `redteam.py` |
| One-shot checks | `run_test2023.py`, `run_external.py` |

- **Already run:** both one-shot checks have been run. Each refuses to run again, and their protocols are in
  `reports/test2023/` and `reports/external/`.
- **Development stops at 2022.** Development code can't read past 2022-12-31. The held-out periods open only
  through explicit `holdout` and `external` flags.

## Repository layout

```text
configs/   universe, splits (2016-2021 train, 2022 validation, 2023 test, 2024-2026 external), news, forecasters
src/aegis/ data access and guards, features, models, backtest and paper engine, retrieval/ (RAG),
           marl/ (environment, rules, PPO), continual.py, api.py, ingest.py
scripts/   builders, experiments, one-shot checks, red-team, live polling
tests/     point-in-time, leakage, limits, ledgers, incentives, API, ingestion (289 tests)
reports/   aggregate results for each step
docs/      status, runbook, RAG design, model card, scorecard, data rights, video script
ui/        the dashboard (one static page)
```

## Data, rights and privacy

- **What's committed:** code, configs, tests, docs and aggregate results. Prices, news text, filings, ledgers,
  model weights and caches stay in `data/`, which is gitignored.
- **Before you use anything:** read the [rights register](docs/DATA_RIGHTS.md) before obtaining or using the
  data or weights. Alpaca/Benzinga text, FNSPID (CC BY-NC 4.0) and FinBERT (CC BY-NC-SA 4.0) are for
  non-commercial research only.
- **Secrets:** API keys and the SEC contact are read only from environment variables, never from code or
  committed files.

## Citation

Dong, Fan and Peng (2024), *FNSPID: A Comprehensive Financial News Dataset in Time Series*, arXiv:2402.06698.
Araci (2019), *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*, arXiv:1908.10063.

There is no licence file yet; it is to be decided with the repository owner before any public release.
