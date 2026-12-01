# Model card: AEGIS defaults (draft, Step 8a)

**PR review correction — 2026-11-29:** The 2019–2022 fixed-rule replay and the MARL comparison were regenerated on the corrected code ([regeneration](../reports/regeneration.md)): replay Sharpe 0.29 against 0.59 for equal weight, and M0 failed. The held-out strategy figures are still the superseded ones. Evidence bypasses and a training/evaluation boundary leak have been fixed. Forecast/variance figures are outside these defects. See [fixes and validation](../reports/pr_fixes.md).

## What ships

| Component | Model | Inputs | Output | Training |
|---|---|---|---|---|
| Return forecast | LightGBM regressor, pooled across 25 stocks (B0 settings, untuned) | Price features at the 17:00 New York decision | Mean 5-session log return, next open to open | Expanding window from 2016, retrained yearly on labels matured before the year starts |
| Variance forecast | Log-HAR(1, 5, 22), pooled | Daily, weekly and monthly realised variance | 5-session realised variance | Same schedule |
| Decision rule | Fixed: the 8 best positive lower bounds at 12.5% each, every 5 sessions | Both forecasts, the risk-free rate and costs | Target weights | Not learned |
| Evidence check | Point-in-time RAG with SEC filing verification | News and filings available at the cutoff | Valid, contradicted or unverifiable | Not learned |

Hard limits wrap everything and are never learned:
- 15% per name and 40% per sector;
- 100% gross;
- turnover of at most 20% per session;
- a cost floor of 5 bps a side.

## Intended use

Research and paper trading on a fixed 25-stock US universe. It is not investment advice, and not for trading
real money. MARL can never promote a model.

## Evaluation

Development folds 2019–2022 ([scorecard](SCORECARD.md)), plus the frozen 2023 test run once
([test2023.md](../reports/test2023.md)) and the 2024–2026 external period run once
([external.md](../reports/external.md)).

- **2023 test:** return R² −0.25% (IC 0.017, not significant). HAR QLIKE 0.435 with 92% coverage. The fixed
  rule's Sharpe was 2.45 against 1.46 for equal weight, but the gap is not significant over one year, and the
  rule lost to equal weight in development.
- **2024 to 2026-10 (external):**
  - returns: R² −1.55%, IC 0.003;
  - variance: HAR QLIKE 0.558, beating EWMA (0.608, significant) and 21-day rolling, with 91.5% coverage;
  - fixed rule: Sharpe 0.82 against 1.21 for equal weight.

- **Returns:** R² against zero is negative, and the mean daily IC is small (0.007 to 0.033 depending on the
  retraining schedule). Treat the mean forecast as noise plus a weak ranking signal.
- **Variance:** QLIKE 0.51 on 5-day realised variance. 90% interval coverage is about 90% on 2019–2022, and
  lowest in 2020 (87%).

## Known limits

- **Universe selection bias:** 111 index members lack history, and 60 more were excluded by the current-sector
  lookup. Results depend on this legacy cohort.
- **Single price vendor:** prices come from Yahoo, with no independent check.
- **News coverage:** 8 stocks have sparse news, handled with missing-data flags.
- **Regime sensitivity:** the 2020 crash dominates the differences between schedules.
- **Confidence scores** from retrieval are rule-based, not calibrated probabilities.

## Versions

Every decision records its model version in the hash-chained ledger. The API's `/model-versions` lists:
- the forecast folds;
- the Step 6 policy versions;
- the Step 7 volatility registry.
