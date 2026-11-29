# MARL decision layer: gate M0 (status Step 6)

**Regenerated 2026-11-29 with the corrected code.** Aditya's review found that the training window let the last
2021 decisions earn rewards from early-2022 prices, inside the test year ([PR fixes](pr_fixes.md)). The code
now purges any decision whose outcome crosses the cutoff, and it refuses models without a training record.
Everything below comes from a fresh retraining on the corrected code, with its record in
`data/marl/models/training_manifest.json` (protocol `marl-purged-outcomes-v1`). The superseded models and
ledgers are kept, unused, in `data/legacy_2026-11-28_before_pr_fixes/`.

**Verdict.** Gate M0 **fails** on its pre-declared rule, which is unchanged. MAPPO is worse than both the fixed
rule and the stronger simple rung (the heuristic). The fixed rule stays the default, and MAPPO is not promoted.
That matches the decision already taken on the superseded run, which passed only on the letter of the rule,
by holding less.

Machine output: [`marl/gate.json`](marl/gate.json), [`marl/by_rung.csv`](marl/by_rung.csv),
[`marl/results.csv`](marl/results.csv), [`marl/training_curves.csv`](marl/training_curves.csv).

## What was built

Two agents, not four. ForecastManager was dropped: the forecast is precomputed and frozen. NewsScout's job
went into the evidence agent. Both actors are shared across the 25 stocks.

- **Evidence agent:** skip, or check.
  - A check runs the Step 4 point-in-time retrieval, with the 17:00 New York cutoff, precomputed for each of
    the 202 decisions × 25 stocks by `scripts/build_marl_inputs.py`.
  - **The attribution gate** grants a check only for a material reason: a buy candidate, a news burst
    (z ≥ 2), a held name whose last check found a conflict, or forecast drift above 0.5%.
  - **Throttle:** a repeat request while the last check is still fresh is refused and penalised.
  - **Budget:** 8 checks per decision.
- **Risk allocator:** hold, up 5%, down 5%, or flat.
  - A buy needs fresh, valid evidence.
  - Every target passes the frozen Step 5 limits.
  - Every evaluated episode is replayed through `aegis.paper.run`, which re-checks the limits and writes a
    hash-chained ledger. The environment's NAV must equal the paper engine's to 1e-12.
- **Reward:** excess log return net of costs, minus 0.5 × the increase in drawdown, minus 1.0 × trading cost,
  minus 0.5 bp per check, minus 1 bp per throttled request.
- **Data split:** train 2019–2021, held-out test 2022 (50 decisions). 2023 is never read. Since the
  corrected code, training uses only decisions whose whole outcome ends by 2021-12-31: 151 decisions, from
  2019-01-02 to 2021-12-22, with the last outcome on 2021-12-30.
- **Learned rungs** use the plan's starting settings, untuned: 8 parallel replays, 64 steps per rollout,
  150 updates, gamma 0.99, GAE 0.95, clip 0.2, learning rate 3e-4, 4 epochs, MLP [128, 128], 5 seeds each.
  Training took about 35 minutes on 5 processes.

## Held-out 2022

The rung table gives seed means. The gate compares the seed-averaged weekly return series, which works like
an equal-weight ensemble of the 5 seeds.

| Rung | Sharpe | Excess / yr | Max drawdown | Turnover / yr | Total cost | Checks | Gross |
|---|---|---|---|---|---|---|---|
| Fixed (Step 5 rule) | −0.68 | −15.8% | −30.8% | 34.8× | 2.54% | 153 | 66% |
| Heuristic bands (exit rank 20) | −1.00 | −25.2% | −39.0% | 18.2× | 1.35% | 85 | 74% |
| Contextual bandit | −1.31 | −25.6% | −29.8% | 2.6× | 1.81% | 323 | 95% |
| Single PPO (5 seeds) | −0.04 | −2.9% | −10.8% | 11.4× | 1.51% | 181 | 40% |
| IPPO (5 seeds) | −0.31 | −2.8% | −9.5% | 8.7× | 1.30% | 166 | 26% |
| MAPPO (5 seeds) | −0.50 | −9.1% | −13.0% | 3.4× | 0.86% | 133 | 42% |
| *Diagnostic: fixed × 0.669* | −0.67 | −11.1% | — | — | 2.04% | 154 | 44% |

**Seeds disagree.** MAPPO seeds 1 and 3 almost never trade, at 8% and 3% gross. Seeds 2 and 4 stay nearly fully
invested, at 89% and 95%. Their Sharpes run from −1.46 to +0.83. PPO runs from −0.90 to +1.30.

## Gate

The rule was fixed before the first evaluation and has not changed. MAPPO passes against a rung if either holds:
- **better at no more cost:** the 95% block-bootstrap interval (block 4, 2,000 draws) on the Sharpe difference
  is above zero, at no more cost;
- **matches at lower cost:** the interval includes zero, the difference is at least −0.10, and the cost is at
  most 80% of the rung's.

It must pass against the fixed rule and against the stronger of the heuristic and the bandit.

| MAPPO vs | Sharpe gap | 95% interval | Cost | Rung cost | Verdict |
|---|---|---|---|---|---|
| Fixed | −0.43 | −1.59 to 1.00 | 0.86% | 2.54% | **fails** |
| Heuristic (stronger simple rung) | −0.12 | −1.38 to 1.35 | 0.86% | 1.35% | **fails** |
| Bandit | +0.19 | −0.39 to 0.87 | 0.86% | 1.81% | matches at lower cost |

**Other comparisons, not part of the gate:**
- PPO and IPPO are *better at no more cost* than the bandit: intervals 0.08 to 1.94 and 0.12 to 1.87.
- PPO and IPPO *match at lower cost* against the fixed rule.
- Both fail against the heuristic.
- The single-agent and independent learners did at least as well as MAPPO, so coordinating through a central
  critic added nothing here.
- **Exposure check:** the fixed rule scaled down to MAPPO's training exposure (× 0.669) doesn't beat the full
  rule either. MAPPO fails against it (−0.44, −1.60 to 1.00).

## How it compares with the superseded run

| | Superseded (leaky training) | Corrected |
|---|---|---|
| MAPPO Sharpe, seed mean | −0.33 | −0.50 |
| MAPPO gross | 12% | 42% |
| M0 rule | Passed, through lower exposure only | **Fails** |
| Default | Fixed rule | Fixed rule |

The fixed rule, heuristic and evaluation period are identical in both runs. Only the learned policies and the
bandit, whose training window moved by one decision, changed.

## What does work

- The environment replays exactly through the paper engine. Saved fixtures cover 900 decision records, from
  18 policies × 50 decisions, and reproduce exactly (`tests/test_marl.py`).
- A rerun of the evaluation (`--eval`) from the saved models reproduced all 38 ledgers byte for byte and
  verified the training record.
- The full suite passes with the real data: 360 passed, including the 900 saved replay fixtures.
- The gate, throttle, budget, no-buy-without-evidence and limit rules are enforced and tested.
- The reward-gaming tests pass: churning loses to holding, and checks without a reason cost reward.

## Fixed during this step (first run)

The first evaluation reported a Sharpe for an all-cash book: −0.92 on 2022 and +2.42 on 2019–2021. A book that
stays in cash earns exactly the risk-free rate, so its weekly excess is rounding noise of about 1e-17, and
noise divided by noise gave those numbers. `sharpe()` in `scripts/run_marl.py` now returns 0 when the
standard deviation is below 1e-9. This changed MAPPO's seed-mean Sharpe from −0.69 to −0.33, and changed no
gate comparison.

## Reproduce

```text
python scripts/build_marl_inputs.py   # about 2.5 h: precomputed retrieval for 202 decisions × 25 stocks
python scripts/run_marl.py            # about 35 min: bandit, heuristic, 15 PPO runs, then the evaluation
python scripts/run_marl.py --eval     # about 1 min: rebuild every report from the saved models
python -m pytest tests/test_marl.py
```

`data/marl/` (inputs, models, ledgers) is gitignored.
