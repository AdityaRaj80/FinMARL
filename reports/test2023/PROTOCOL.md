# Frozen 2023 test: protocol (fixed and committed before the run)

Written 2026-11-29. The test year was approved by the user that day. Before this protocol was committed, no
2023 price, label or outcome had been read: only counts of 2023 news rows and index documents, to confirm
coverage.

## What is tested

These are the four defaults that came out of Steps 1–7. Nothing else is tested. TFT, MAPPO and drift retraining
were not promoted, so they are not run on 2023.

1. **Return forecast:** `lgbm_pooled`, LightGBM with the B0 settings, seed 0.
2. **Variance forecast:** `har_pooled`, a pooled log-HAR(1, 5, 22).
3. **Decision rule:** the Step 5 fixed rule, run through the paper engine. That means:
   - a 5-seed LightGBM bag;
   - lower bound = mean − 1.645 × spread − risk-free − round-trip cost;
   - the top 8 positive lower bounds at 12.5% each, decided every 5 sessions;
   - a point-in-time RAG evidence check before each buy;
   - the frozen limits and fail-safes.
4. **Retraining:** yearly. The models above are the 2023 yearly retrain: fitted once on 2016–2022, using labels
   whose 5-session window ended before 2023-01-01. That is the same rule as the development folds.

Settings are exactly the committed development settings. Nothing is tuned on 2023.

## Data

- **Read:** prices, risk-free rate and news through 2023-12-31 only. Access goes through an explicit
  `holdout=True` flag, and the external period (2024 onward) stays closed (`tests/test_data.py`). The RAG is
  queried with `holdout=True` at 17:00 New York cutoffs in 2023.
- **Scored:** decisions in 2023 whose 5-session label ends by 2023-12-31. Late-December decisions have no
  outcome, because outcomes would need 2024 prices.

## What is reported

- **Returns:**
  - R² against zero and against the training mean;
  - mean daily Spearman IC, with a t-statistic on 5-day blocks.
- **Variance:**
  - QLIKE for `har_pooled`, EWMA and 21-day rolling variance;
  - the 90% coverage of ±1.645·√forecast around zero;
  - the daily QLIKE reduction of HAR against each simple reference, with a 95% circular block-bootstrap interval
    (block 21, 2,000 draws).
- **Strategy:**
  - the fixed rule against equal weight under the same limits and costs: annual return, volatility, Sharpe of
    daily excess returns, maximum drawdown, turnover and cost;
  - evidence checks, blocked buys and halts;
  - a hash-chained ledger in `data/paper/test2023.jsonl`.

## Rules

- **One run.** The script refuses to start if the code or this protocol has uncommitted changes, or if a 2023
  ledger or summary already exists.
- **No changes after looking.** Results are reported as they come out, good or bad. No default is changed,
  retuned or rerun because of 2023. Doing that would turn the test year into a validation year.
- **Any change needs fresh data.** A change prompted by these results would need a new untouched period. The
  2024–2026 external period would be the next one, also run once.
- **Where it was checked first.** Before the real run, the same script was dry-run on 2022, which is
  development data, with outputs in a scratch folder, to catch bugs. That dry run used no 2023 data.
