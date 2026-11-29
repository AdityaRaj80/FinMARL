# AEGIS scorecard (draft, Step 8a)

**PR review correction — 2026-11-29:** Bugs were fixed. The Step 5 and Step 6 rows below are **regenerated on the corrected code** ([regeneration](../reports/regeneration.md)). The held-out strategy figures (2023, 2024–2026) are still the superseded ones and were not rerun. No learned policy is promoted. Missing-input and API/ingestion fixes have synthetic regression coverage; real-history integration artifacts remain unavailable locally. See [fixes and validation](../reports/pr_fixes.md).

Every gate, its result, and what ships as the default. All figures are on development data, 2019–2022.
The frozen 2023 test ([test2023.md](../reports/test2023.md)) and the 2024–2026 external period
([external.md](../reports/external.md)) have each been run once for the four defaults, under protocols
committed before the run. Historical data is now used up; any further claim needs live paper trading.

| Step | Gate | Question | Result | Default that ships |
|---|---|---|---|---|
| 1 | B0 | Do simple price models find a return signal? | No reliable signal: out-of-sample R² is negative for every return model. For volatility, pooled HAR and LightGBM tie (QLIKE gap −0.008, 95% interval −0.035 to 0.022). | LightGBM (returns), pooled HAR (variance) |
| 2 | — | Does a deep forecaster help? | TFT compared and calibrated. Its 2022 90% coverage is 87.3% after rolling calibration, short of 90%. | Not promoted |
| 3 | N0 | Does news help forecasts? | The primary late-fusion test failed. Count and event features match FinBERT's small gain. | No news model |
| 4 | R0 | Is retrieval point-in-time and reliable? | Passed its 33 tests. Conflicts were checked on 40 real events. | Point-in-time RAG |
| 5 | — | Can the system paper trade reproducibly? | Yes: two corrected runs give byte-identical ledgers. The signal's Sharpe is 0.29, against 0.59 for equal weight, with 38× turnover a year costing 1.9% a year. 46 buys were blocked by SEC-contradicted evidence. | Fixed rule (machinery, not a strategy) |
| 6 | M0 | Does MAPPO beat simple rules? | **No.** With the corrected, purged training, MAPPO fails the declared rule against both the fixed rule (Sharpe gap −0.43) and the heuristic (−0.12). | Fixed rule; MAPPO not promoted |
| 7 | A0 | Does adapting beat scheduled retraining? | The declared rule passes (drift beats yearly), but drift is within 0.002 QLIKE of never retraining. The shadow test let 3 of 6 sabotaged challengers through. | Yearly retraining |
| 8a | — | Do the safeguards hold under attack? | All four red-team demos held: stale headline, conflicting earnings numbers, auditor overuse and model drift ([redteam.json](../reports/redteam.json)). | — |
| 8b | test | Frozen 2023, run once | Returns: no signal (R² −0.25%, IC 0.017, t 0.6). Variance: HAR ties EWMA and beats 21-day rolling. Fixed rule: Sharpe 2.45 against 1.46 for equal weight, but the gap's 95% interval is −1.08 to 2.93, and the rule lost to equal weight in 2019–2022. | Unchanged, as the protocol requires |
| 8b | external | 2024 to 2026-10, run once | Returns: no signal (R² −1.55%, IC 0.003). Variance: HAR beats EWMA (QLIKE reduction 0.050, 95% interval 0.012 to 0.096) and 21-day rolling, coverage 91.5%. Fixed rule: Sharpe 0.82 against 1.21 for equal weight (gap −0.39, interval −1.27 to 0.34). | Unchanged |
| 8b | D0 | Working demo and sanitised public repo | Open: needs a rights check and decisions on going public. | — |

## Honest summary

The engineering holds up:
- point-in-time data and retrieval;
- hard limits;
- hash-chained ledgers that reproduce byte for byte;
- safeguards that hold under attack.

The finance results are mostly negative or neutral:
- prices alone give no reliable return signal;
- news adds no demonstrated forecast value;
- learned agents and adaptive retraining don't beat the simple defaults once exposure and never retraining
  are accounted for;
- the fixed trading rule trails equal weight across 2019–2026, apart from a non-significant 2023;
- the one durable positive is the volatility forecast: pooled HAR beats the simple references out of
  sample, through 2026.

That is the result to report.

Sources: [baselines](../reports/baselines.md), [forecasters](../reports/forecasters.md),
[calibration](../reports/calibration.md), [news](../reports/news.md), [RAG](RAG.md),
[replay](../reports/replay.md), [MARL](../reports/marl.md), [continual learning](../reports/continual.md), [data rights](DATA_RIGHTS.md).
