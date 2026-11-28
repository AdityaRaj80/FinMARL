# External period 2024-01-01 to 2026-10-28: results (run once)

**Review correction — 2026-11-29:** Strategy/evidence-check results below are superseded by the pre-trade validation fix. Forecast/variance results are outside this defect. The external period was not rerun; archived trading figures do not validate the corrected strategy. See [PR fixes](pr_fixes.md).

The protocol was fixed and committed before the run ([PROTOCOL.md](external/PROTOCOL.md), commit `750462f`).
The run read data through 2026-10-28 only; nothing from the forward shadow period was read. The models were
refitted yearly, at the start of 2024, 2025 and 2026. Machine output is in
[`external/summary.json`](external/summary.json). The ledger is `data/paper/external.jsonl` (gitignored, hash
chain valid, sha256 `2a93e30b…cdc1bd4`).

**Verdict.** The external period agrees with development, and shows the 2023 result was a good year rather
than skill:

- **Return forecast:** no signal.
- **Variance forecast:** the default is now clearly better than both simple references. This is the project's
  one firm positive result.
- **Fixed rule:** it trails equal weight, with Sharpe 0.82 against 1.21. The gap is not significant, but its
  direction matches 2019–2022.
- **Defaults:** no default changes.

## Returns: `lgbm_pooled`

| Period | R² vs zero | R² vs training mean | Mean daily IC | IC t |
|---|---|---|---|---|
| 2024–2026 | −1.55% | −2.14% | 0.003 | 0.17 |
| 2024 | −0.69% | −1.44% | −0.009 | −0.47 |
| 2025 | −2.78% | −3.58% | 0.053 | 1.82 |
| 2026 (to 28 Oct) | −0.90% | −1.14% | −0.043 | −1.50 |

R² is negative in every year, and the IC changes sign from year to year. 2025's t of 1.82 is not significant
at the 5% level.

## Variance: 5-day realised variance

| Period | HAR QLIKE | EWMA | 21-day rolling | HAR 90% coverage |
|---|---|---|---|---|
| 2024–2026 | **0.558** | 0.608 | 0.668 | 91.5% |
| 2024 | 0.603 | 0.653 | 0.731 | 91.8% |
| 2025 | 0.617 | 0.691 | 0.724 | 91.5% |
| 2026 | 0.429 | 0.450 | 0.519 | 91.2% |

| HAR against | QLIKE reduction | 95% interval (block 21, 2,000 draws) |
|---|---|---|
| EWMA | 0.050 | 0.012 to 0.096 (**HAR better**) |
| 21-day rolling | 0.110 | 0.066 to 0.157 (**HAR better**) |

HAR wins every year. Over 2023 alone it only tied EWMA; over these three years it beats it with an interval
above zero. Coverage stays slightly conservative, at about 91.5% for a nominal 90%.

## Strategy: the fixed rule against equal weight, same limits and costs

| 2024 to 2026-10 | Fixed rule | Equal weight |
|---|---|---|
| Annual return | 17.7% | 23.4% |
| Annual volatility | 16.0% | 14.6% |
| Sharpe (daily excess returns) | 0.82 | 1.21 |
| Maximum drawdown | −18.3% | −18.4% |
| Turnover per year | 34× | 1.0× |
| Trading cost per year | 1.68% | 0.05% |
| Average invested | 58% | 100% |

| Year | Fixed rule return | Fixed rule Sharpe | Fixed rule invested | Equal weight return | Equal weight Sharpe |
|---|---|---|---|---|---|
| 2024 | 9.2% | 0.44 | 51% | 22.6% | 1.41 |
| 2025 | 22.4% | 0.93 | 52% | 27.6% | 1.15 |
| 2026 (to 28 Oct) | 18.3% | 1.03 | 73% | 15.2% | 1.25 |

- **The gap is pre-declared and not significant.** The Sharpe difference, fixed minus equal weight, is −0.39,
  with a 95% interval of −1.27 to 0.34.
- **Decisions:** 142 decisions and 403 evidence checks, with no halts.
- **Blocked buys:** 17 buys were blocked by evidence contradicted by an SEC filing.

## The whole record

| Period | Fixed rule Sharpe | Equal weight Sharpe | Status |
|---|---|---|---|
| 2019–2022 (development) | 0.30 | 0.59 | Development |
| 2023 (frozen test) | 2.45 | 1.46 | Run once, gap not significant |
| 2024 to 2026-10 (external) | 0.82 | 1.21 | Run once, gap not significant |

By return, the rule trails equal weight in 5 of the 7 full calendar years: 2019, 2020, 2021, 2024 and 2025.
It edges ahead in 2022 (−12.9% against −14.0%) and 2023. In 2026 so far it is ahead on return but behind on
Sharpe. Its one large win, 2023, sits inside a wide interval.

**Conclusion:**
- The forecasting, evidence and risk machinery works, and reproduces byte for byte.
- The variance model is a real, durable improvement over the simple references.
- There is no tradable return edge.

## What follows

- **Defaults:** nothing changes, as the protocol requires.
- **History is used up.** This was the last untouched historical period. Any further claim needs the forward
  shadow period: paper trading on live data from 2026-10-29, which needs the live feeds running.
