# News features and gate N0 — 2026-11-28

> Jury review (2026-11-28): the frozen stock cohort is selection-biased. An additional 60 historical constituents with usable 2015 prices were excluded through a current-member sector lookup, beyond 111 missing-history names. All results here are conditional on that legacy cohort, not an unbiased historical-universe evaluation. See [jury review](jury_review.md).

**The primary FinBERT late-fusion experiment failed.** It worsened the frozen TFT
forecast and its matched price-only adaptation. A stock-aware impact head also
failed. A secondary LightGBM comparison shows a small news-feature gain, but simple
count/event features match it; incremental FinBERT sentiment value is unproven.
LightGBM and pooled HAR remain the defaults. No 2023 market outcomes were used.

## What was built

- Frozen `ProsusAI/finbert`, revision `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`,
  scored **83,328 unique headlines** for **113,663 eligible article/ticker rows**.
  Probabilities and 32 fixed projected CLS coordinates are cached by text/model key.
- Primary features use Alpaca only. Headlines are the sole text input; hindsight
  headlines and snapshots last edited after the decision are excluded. FNSPID
  remains separate. There are **50,350 ticker/session feature rows**, through 2022.
- Own-company and context channels carry sentiment, positive/negative shares,
  counts, past-only count normalisation, novelty, event counts, conflict flags and
  explicit missingness. Missing text is not classified as neutral.
- A Ridge impact head predicts the five-session stock log reaction after
  subtracting its past-estimated beta times SPY's reaction. It uses the frozen text
  coordinates, ticker, event category, novelty, volatility and beta. Its uncertainty
  is an in-training residual scale, not independently calibrated uncertainty.
- Thirty-six 2015–2017 headlines were reviewed by Codex for event categories.
  Eight rule labels were corrected (77.8% initial agreement). Public annotations
  contain hashes and labels; text remains private. This is a small agent-reviewed
  seed, not independent human validation or proof that an event occurred.

## Experiment

The design was fixed before the first news score in [news.yaml](../configs/news.yaml).
It uses the existing TFT checkpoints, frozen, with Ridge mean/log-variance
corrections fitted on the purged early-stopping year. The impact head is fitted
on earlier years, with its labels matured before the fusion period begins.

**This is late fusion, not an end-to-end TFT retrain with news covariates.** The
matched no-news head has the same price inputs and fitting dates. The original
unmodified TFT is also reported because the price-only adaptation itself overfits.
The early-stopping slice previously selected encoder epochs/configurations; the
scoring year is still separate from both encoder fitting and fusion-head fitting.

All four 2019–2022 folds use the existing three-seed frozen TFT ensemble. The real
Ridge heads are deterministic, so repeating their seed rows does not create new
independent fits or measure encoder seed variation. Randomised controls and
LightGBM use three seeds; the original encoder seed variation remains documented
in the forecaster comparison. Scores use 24,600 labelled rows and the existing
jury-corrected moment-matched ensembling convention. This approximates the ensemble by one Student-t
distribution rather than evaluating the exact mixture. The primary metric is the
daily mean of Student-t NLL plus QLIKE. Intervals use 20-session block bootstrap.

| Model | NLL | QLIKE | Primary loss | 90% coverage |
|---|---:|---:|---:|---:|
| Original TFT | -1.73751 | 0.48747 | -1.25004 | 88.47% |
| Matched no-news fusion | -1.66673 | 0.57442 | -1.09230 | 86.37% |
| FinBERT fusion | -1.66042 | 0.58973 | -1.07069 | 85.97% |
| Stock-aware impact fusion | -1.65557 | 0.59375 | -1.06182 | 85.80% |
| LightGBM price | -1.72027 | 0.50115 | -1.21912 | 88.73% |
| LightGBM news | -1.72134 | 0.49797 | -1.22337 | 88.75% |
| Pooled HAR | -1.73675 | 0.50954 | -1.22721 | 89.75% |

Lower losses are better. FinBERT minus no-news primary loss is **+0.02161**
(95% interval **+0.01191 to +0.03186**), so the predeclared primary gate fails.

## Controls and attribution

The impact experiment includes stock shuffles, past-only time shuffles and random
text coordinates with identical feature dimensions. Additional matched generic
FinBERT controls and the secondary LightGBM attribution checks are reported separately.
Those additional diagnostics were added after the first primary result, without
retuning any model settings.

- FinBERT is worse than its matched stock-shuffle, time-shuffle and count/event
  controls. Neither the semantic head nor stock-aware head earns promotion.
- LightGBM news improves on matched price-only loss by **-0.00425**
  (interval **-0.00743 to -0.00117**) and narrowly beats the stock/time shuffles.
- Its gap to the **count/event/novelty features without FinBERT sentiment** is
  **+0.00060** (interval **-0.00103 to +0.00227**). FinBERT probabilities add no
  demonstrated value beyond those simpler features. These are exploratory
  secondary comparisons, without a multiple-comparison-adjusted claim.

Dense, medium and sparse tiers were defined from 2016–2018 coverage only; their
memberships and separate results are in [tiers.csv](news/tiers.csv) and
[by_tier.csv](news/by_tier.csv). They do not establish a stable sentiment benefit.

## Strategies and limits

Backtests retain next-open execution, portfolio limits, turnover constraints and
costs from the original experiments. FinBERT weekly top-8 Sharpe is **0.41** versus
equal weight at approximately **0.62**. Its inverse-scale strategy is around **0.67**,
with a gap interval including zero. No new trading-value claim is supported.

This outcome rejects the tested late-fusion design, not every possible use of news.
Full encoder retraining, stronger event labels and independently validated impact
uncertainty remain possible research, rather than completed claims. FinBERT was
not actually available throughout the historical simulation; training-corpus
timing is not fully audited. Excluding late-edited snapshots is conservative
retrospective censorship, not a substitute for a versioned real-time news archive.
The frozen 2023 market holdout and later external evaluation remain unused.

## Reproduce and inspect

```powershell
python -m pip install -r requirements-news.txt
python scripts/download_finbert.py
python scripts/build_news_features.py
python scripts/run_news.py --prepare-stop
python scripts/run_news.py --run
python scripts/run_news_controls.py
```

This needs the private processed news/prices and existing TFT checkpoints.
The repository does not distribute those inputs. Interrupted FinBERT scoring
resumes from local shards; stop-prediction caches validate input/checkpoint hashes.

See [scores](news/scores.csv), [paired gaps](news/primary_gaps.csv),
[matched control gaps](news/matched_control_gaps.csv), [seed spread](news/per_seed.csv),
[strategy scores](news/strategy_scores.csv), [impact fit dates](news/impact_fit_audit.csv),
and [gate verdict](news/gate.json). Article-level outputs remain under ignored `data/`.

Jury rescoring rebuilt inference caches with model/config/code identities, recomputed mean/variance-preserving ensembles, aligned risk-free excess returns, and keyed null vectors independently of future headlines. Overall gate acceptance now additionally requires original-TFT and fresh matched-control checks; the registered adaptation contrast is reported separately. The cohort and source-date limitations in the jury review remain open.
