# External period 2024-01-01 to 2026-10-28: protocol (fixed and committed before the run)

Written 2026-11-29. The run was approved by the user that day. Before this protocol was committed, no price,
label or outcome from 2024 onward had been read: only counts of rows, filings and index documents per year, to
confirm coverage. The frozen 2023 test was already done ([test2023.md](../test2023.md)), and it changed no
default.

## What is tested

The same four defaults as in 2023, with the same committed settings:

1. **Return forecast:** `lgbm_pooled` (LightGBM, B0 settings, seed 0).
2. **Variance forecast:** `har_pooled` (pooled log-HAR(1, 5, 22)).
3. **Decision rule:** the Step 5 fixed rule through the paper engine, with point-in-time RAG evidence checks.
4. **Retraining:** yearly, which is the default. Each model is refitted at the start of 2024, 2025 and 2026 on
   all labels whose window ended before that year (training from 2016). The 2023 data counts as ordinary
   history here: the yearly rule says to train on it, and the 2023 test changed nothing.

Nothing is tuned on this period.

## Data

- **Read:** prices, risk-free rate and news through 2026-10-28, through an explicit `external=True` flag. The
  forward shadow period, from 2026-10-29, stays closed, and a test in `tests/test_data.py` checks it. The RAG is
  queried at 17:00 New York cutoffs.
- **Source change:** FNSPID ends in 2023, so 2024 onward retrieval uses Alpaca news and SEC filings. The
  defaults don't use news features.
- **Scored:** decisions whose 5-session label ends by 2026-10-28.

## What is reported

- **Everything from the 2023 protocol,** for the whole period and for each year:
  - returns: R² against zero and against the training mean, IC and IC t;
  - variance: QLIKE and 90% coverage for HAR, EWMA and 21-day rolling, with HAR's QLIKE reduction against each
    (95% block bootstrap, block 21, 2,000 draws);
  - strategy: the fixed rule against equal weight under the same limits and costs, with evidence checks,
    blocked buys, halts and a hash-chained ledger in `data/paper/external.jsonl`.
- **Added before the run, because 2023 showed it is needed:**
  - the 95% block-bootstrap interval (block 21, 2,000 draws) of the Sharpe difference between the fixed rule
    and equal weight, on daily excess returns;
  - the fixed rule's and equal weight's return, Sharpe and average exposure for each year.

## Rules

- **One run.** The script refuses to start if the code or this protocol has uncommitted changes, or if an
  external ledger or summary already exists.
- **No changes after looking.** Results are reported as they come. No default is changed, retuned or rerun
  because of them.
- **Last untouched check.** This is the last untouched historical check. Anything learned here can only be
  tested again on the forward shadow period (paper trading on live data), not on history.
- **Dry run first.** Before the real run, the script is dry-run on the 2023 fold, which has already been used,
  with outputs in a scratch folder.
