# Forecast calibration and expected Sharpe — 2026-11-28

> Jury review (2026-11-28): the frozen stock cohort is selection-biased. An additional 60 historical constituents with usable 2015 prices were excluded through a current-member sector lookup, beyond 111 missing-history names. All results here are conditional on that legacy cohort, not an unbiased historical-universe evaluation. See [jury review](jury_review.md).

Calibration and expected-Sharpe estimation are implemented and evaluated on the
2019–2022 development forecasts. Rolling calibration improves interval coverage,
but **TFT still undercovers in 2022**. Nothing from the frozen 2023 test was used.

## Method and chronology

The first diagnostic fits one Student-t scale multiplier to earlier completed
folds by likelihood. The first fold stays unchanged. This did not improve TFT's
aggregate likelihood or coverage, so it is retained as a diagnostic, not selected
as the solution.

After that diagnostic, a rolling empirical interval calibration was added: at each
decision, use only earlier out-of-sample predictions whose five-session labels
have fully matured. Use at most 252 decision sessions, with a 126-session minimum.
The 90th percentile of normalised absolute errors sets the interval multiplier.
There is no current-outcome or future-outcome access. Before sufficient history
exists, scaling is the identity.

The rolling method was developed on these same development years. It is not an
independent holdout result. Overlapping labels, cross-stock dependence and changing
regimes prevent a blanket finite-sample coverage guarantee.

## Results

| Model / period | Raw 90% coverage | Rolling coverage | Raw NLL | Rolling NLL |
|---|---:|---:|---:|---:|
| TFT, all folds | 88.47% | 89.44% | -1.73751 | -1.73605 |
| TFT, 2022 | 84.51% | 87.30% | -1.51766 | -1.52432 |
| LightGBM, all folds | 89.13% | 90.09% | -1.73901 | -1.73651 |
| Pooled HAR, all folds | 89.75% | 89.95% | -1.73675 | -1.73152 |

Lower NLL is better. Wider intervals improve aggregate coverage at a small
likelihood cost. TFT's 2022 result improves but remains below both the nominal 90%
target and the original 88–92% acceptance band. Calibration is available as an
explicit alternative; it does not promote TFT or prove that its uncertainty is
reliable in every regime.

LightGBM and HAR use mean-zero Student-t distributions with six degrees of freedom
and scale derived from forecast variance. This differs from the Gaussian coverage
check in the older baseline report. TFT uses its own mean, scale and degrees of freedom.

## Expected Sharpe

Each development forecast now has an annualised, model-implied **log-return Sharpe
estimate**. The calculation uses the Student-t standard deviation
`scale * sqrt(nu / (nu - 2))`, the previous session's risk-free quote (a conservative availability rule), the known
calendar length of the holding period, and 5 bps of cost on each side.

This is a ranking approximation. A Student-t log-return has no finite exponential
moment, so the number is not an exact expected arithmetic-return Sharpe. It is
never substituted for realised portfolio Sharpe. All 24,600 scored rows have finite
estimates for all three models. Negative estimates for mean-zero models after
costs and risk-free return are expected.

## Outputs and checks

- [Scores](calibration/scores.csv), [prior-fold fits](calibration/parameters.csv),
  [daily rolling fits](calibration/rolling_parameters.csv),
  [expected-Sharpe summaries](calibration/expected_sharpe_summary.csv).
- Local forecasts: `data/processed/calibrated_oos.parquet`; the initial diagnostic
  is saved separately as `prior_fold_calibrated_oos.parquet`.
- Tests check Student-t scale recovery, cost arithmetic, and invariance to future
  or unmatured target changes. Every active calibration fit ends before its decision.

Reproduce with `python scripts/calibrate_forecasts.py`.

Jury note: scale inputs now preserve Student-t mixture mean and total variance. Quotes are conservatively lagged because the local risk-free table lacks release-time/vintage evidence; backtest cash accrual is not lagged by this change.
