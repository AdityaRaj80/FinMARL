# Independent jury review — 2026-11-28

**Verdict: conditional research prototype; no unqualified all-clear.** The jury
found real defects despite the initial 105 passing tests. Code/math repairs and
adversarial regressions are recorded below. One material historical-design issue
remains: the frozen stock cohort is selection-biased. Passing code checks cannot
repair that cohort or complete the 118 missing publisher-date checks.

## Jury and scope

Three independently instructed reviewers audited (1) data/provenance/timing,
(2) calibration/distributions/portfolio arithmetic, and (3) news/features/controls.
The lead integrated their findings, fixed shared modules, reran affected pipelines
and reconciled the evidence. Reviewers examined original modules as well as the
latest additions. They used targeted counterexamples, saved development outputs
and independent metric recomputation. No frozen 2023 market outcomes were used,
no news/price feeds were refreshed, and the frozen stock list was not changed.

## Confirmed findings

| Priority | Defect and evidence | Disposition |
|---|---|---|
| **P1, open in existing research** | Current-member sector labels silently removed **60 historical members with usable 2015 prices**, in addition to 111 missing-history members. Remaining selected names also use retrospective sector classifications. | Future selection requires a dated historical-sector file and rejects missing or future classifications. Existing cohort remains explicitly legacy/biased. [Evidence](reproducibility/universe_bias.csv), [summary](reproducibility/universe_audit.json). |
| P2 | Portfolio returns are indexed by interval end, while `rf_period` is indexed by interval start. Direct same-date subtraction gave a synthetic all-cash portfolio spurious excess return and Sharpe. | Shared `excess_returns()` shifts on the full session calendar before alignment; all runners use it. Constant excess has undefined Sharpe rather than a numerical explosion. Portfolio tables were recomputed. |
| P2 | Student-t scale RMS ignored both degrees-of-freedom-dependent variance and disagreement between seed means. For means ±0.1, scale 0.01, ν=6, old implied variance was 0.00015 versus mixture variance 0.01015. Cached PatchTST standard-deviation understatement reached about 9.8% at its worst point. | Shared ensembling now preserves mixture mean and total variance. News aggregation uses the same implementation. A single Student-t still approximates mixture shape; forecasts/calibration/news were rescored. |
| P2 | A `NaT` cutoff passed the future-date comparison, and risk-free slicing could return the whole table. | Missing cutoffs fail before any I/O. Synthetic tests cover all three development loaders; this was a guard bypass, not evidence that the completed experiments read frozen outcomes. |
| P2 | Future Alpaca arrivals suppressed 11 development FNSPID rows; future edits to known Alpaca headlines suppressed another 22. **33 canonical flags** were restored in total. | Deduplication requires both the counterpart and its stored headline version to be available by the FNSPID decision. Canonical flags and daily count metadata were repaired without reading market outcomes. **Zero primary Alpaca flags changed.** [Repair evidence](reproducibility/news_metadata_repair.json). |
| P2 | Positional review IDs could move verified date evidence to unrelated URLs if the sample order changed. | Date evidence is keyed to stable article identity; changed identities/conflicting evidence are rejected. The two existing corroborated dates remain attached to their original articles. |
| P2 | A partial input rebuild erased provenance for the untouched output. | Partial builds preserve component metadata and reject changed/unverified inputs or universe state. |
| P2 | Raw verification required an ignored private legacy manifest. | Verification uses the committed known-hash baseline and works before any private build manifest exists. |
| P2 | Stop predictions and derived feature artifacts could be reused after their inputs changed. | Consumers validate provenance and require regeneration on mismatch. Checkpoint, configuration, code, scoped data, annotation and output identities are checked. |
| P2 | Random embeddings were assigned by position in the entire text vocabulary, so adding future text could change earlier control vectors. | Null vectors are keyed independently by text and seed; future-append invariance is tested. |
| P2 | Some declared news settings were ignored in favour of hardcoded values. | Supported settings are wired into execution; unsupported designs fail explicitly. Default settings previously matched those constants. |
| P2 | Beating an overfitted no-news adaptation could have produced a green news gate while still losing to original TFT. | Registered primary contrast is separate from overall acceptance. Overall acceptance additionally requires original-TFT and fresh matched-control checks. |

Expected-Sharpe inputs now conservatively use the previous session's yield,
consistent with the project's availability contract. This is an availability
precaution: a same-day observation is not automatically a leak merely because it
was published after the market close, but the frozen table lacks verified release
timestamps and real-time vintages. The [Federal Reserve H.15 release page](https://www.federalreserve.gov/releases/H15/default.htm) documents the usual publication schedule; observation dates alone do not prove historical arrival times.

## Remaining limits

1. **Historical stock selection remains unresolved.** Dated historical-sector
   evidence, a solution for missing/delisted histories, and a separate cohort/model
   rerun are needed before an unbiased historical-universe claim. Supplying sector
   labels alone does not remove the 111-name history gap. Changing a selector does not repair existing models.
2. **FNSPID exact clocks remain unresolved.** Eleven restored records across seven
   June 2020 stories are stamped exactly eight hours earlier than Alpaca, changing
   their eligible session. Canonical restoration does not validate those dates.
   The one reopened earnings candidate became eligible after its cached SEC filing,
   so no newly confirmed earnings leak was found. The earlier unverified JPM row
   also remains unresolved. [Aggregate evidence](reproducibility/fnspid_clock_audit.json).
   Primary Alpaca-only experiments are unaffected; FNSPID intraday availability
   must not be treated as validated for future secondary models or retrieval.
3. **118 of 120 original date checks remain unverified.** Two dates have publisher
   metadata corroboration reviewed by an agent. These are not 120 human checks.
4. The event-label seed is agent-reviewed, not independently human-validated.
5. FinBERT history/training-corpus availability and retrospective edit censorship
   prevent interpreting the backtest as a historically deployable system.
6. Calibration is development research. Dependence and regime changes invalidate
   a blanket coverage guarantee; moment matching does not create exact mixture tails.
7. The news experiment is frozen-encoder late fusion. Full end-to-end news-conditioned
   TFT retraining was not performed and is not claimed.

Final validation and rescoring evidence are recorded in
[jury_validation.json](reproducibility/jury_validation.json). The corrected scores
and their interpretations are in the baseline, forecaster, calibration and news
reports. The verdict remains conditional even when the code checks pass.

## Final outcome

The expanded suite passes **146 tests**. Corrected forecaster and calibration math were independently reproduced by the mathematics reviewer. The news reviewer independently reproduced the corrected main scores and verified provenance; the lead separately reproduced all six matched-control gaps and bootstrap intervals. All matched checks are complete and the news gate is **false**. TFT remains the narrow deep-model choice, still below the full acceptance bar; calibration still undercovers in 2022; FinBERT/impact late fusion adds no demonstrated value. These conclusions remain conditional on the biased legacy stock cohort and the unresolved source-date evidence.
