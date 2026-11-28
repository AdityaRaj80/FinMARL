# MARL decision layer: gate M0 (status Step 6)

**Review correction — 2026-11-29:** The training window included outcomes crossing into the 2022 evaluation year. The boundary is now purged and legacy trained artifacts are rejected. The comparisons below are archived, not a valid held-out assessment of the corrected implementation; gate M0 is pending and MAPPO remains unpromoted. Corrected training/evaluation has not run. See [PR fixes](pr_fixes.md).

**Verdict.** Gate M0 **passes on the letter of the pre-declared rule**, but the pass doesn't show that MAPPO
coordinates better. It holds far less than the fixed rule (12% gross against 66%), so it trades and checks
less, and the rule rewards that lower cost. A diagnostic run outside the gate shows the cost leg can be met
just by holding less: the fixed rule shrunk to MAPPO's exposure also "matches at lower cost" against the full
fixed rule, and **MAPPO fails against that shrunk rule**. On 2022 alone, 50 weekly returns can't tell any two
rungs apart: every 95% interval on a Sharpe difference is about 3 to 4 Sharpe points wide. MAPPO is not
promoted, and the fixed rule stays the default (confirmed by the user). `gate.json`'s `"default": "MAPPO"`
is what the declared rule outputs on its own; this decision overrides it.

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
- **Data split:** train 2019–2021 (152 decisions), held-out test 2022 (50 decisions). 2023 is never read.
- **Learned rungs** use the plan's starting settings, untuned: 8 parallel replays, 64 steps per rollout,
  150 updates, gamma 0.99, GAE 0.95, clip 0.2, learning rate 3e-4, 4 epochs, MLP [128, 128], 5 seeds each.
  Training took about 35 minutes on 5 processes.

## Held-out 2022

The rung table gives seed means. The gate compares the seed-averaged weekly return series, which works like
an equal-weight ensemble of the 5 seeds.

| Rung | Sharpe | Excess / yr | Max drawdown | Turnover / yr | Trading cost | Check cost | Total cost | Checks | Gross |
|---|---|---|---|---|---|---|---|---|---|
| Fixed (Step 5 rule) | −0.68 | −15.8% | −30.8% | 34.8× | 1.74% | 0.80% | 2.54% | 153 | 66% |
| Heuristic bands (exit rank 20) | −1.00 | −25.2% | −39.0% | 18.2× | 0.91% | 0.44% | 1.35% | 85 | 74% |
| Contextual bandit | −1.31 | −26.0% | −30.2% | 2.5× | 0.13% | 1.70% | 1.82% | 326 | 94% |
| Single PPO (5 seeds) | −0.03 | −1.3% | −8.4% | 11.9× | 0.59% | 0.83% | 1.43% | 160 | 31% |
| IPPO (5 seeds) | −0.33 | −7.0% | −13.2% | 9.1× | 0.45% | 1.29% | 1.74% | 248 | 42% |
| MAPPO (5 seeds) | −0.33 | −2.7% | −4.0% | 4.5× | 0.22% | 0.29% | 0.51% | 56 | 12% |
| *Diagnostic: fixed × 0.213* | −0.46 | −2.8% | −7.1% | 7.9× | 0.39% | 0.80% | 1.19% | 152 | 14% |

2022 was a falling market, so a book that holds less loses less. Sharpe is roughly unchanged when a book is
scaled down, which is why the shrunk fixed rule has about the fixed rule's Sharpe while losing a fifth as much.

**Seeds vary a lot.**
- MAPPO seeds 0 and 1 learned never to trade: Sharpe 0, cost 0.
- The other three MAPPO seeds have Sharpe −0.45, −0.20 and −0.98.
- PPO ranges from −0.26 to +0.55, and IPPO from −1.33 to +0.43.

## Gate

The rule was fixed before the first evaluation.
- **Quality** is the Sharpe ratio of weekly excess returns.
- **Cost** is trading cost plus check cost.
- MAPPO passes against a rung either way:
  - **better at no more cost:** the 95% block-bootstrap interval (block 4, 2,000 draws) on the Sharpe
    difference is above zero, at no more cost;
  - **matches at lower cost:** the interval includes zero, the difference is at least −0.10, and the cost is
    at most 80% of the rung's.
- It must pass against the fixed rule, and against the stronger of the heuristic and the bandit (the
  heuristic, here).

| MAPPO vs | Sharpe gap | 95% interval | Cost | Rung cost | Verdict |
|---|---|---|---|---|---|
| Fixed | −0.01 | −1.71 to 2.00 | 0.51% | 2.54% | matches at lower cost |
| Heuristic | +0.30 | −1.40 to 2.28 | 0.51% | 1.35% | matches at lower cost |
| Bandit | +0.62 | −0.42 to 1.88 | 0.51% | 1.82% | matches at lower cost |
| *Diagnostic: fixed × 0.213* | −0.24 | −2.08 to 1.69 | 0.51% | 1.19% | **fails** |
| *Diagnostic: fixed × 0.213 vs fixed* | +0.22 | −0.34 to 0.78 | 1.19% | 2.54% | *matches at lower cost* |

Against the two required rungs, PPO and IPPO each fail one comparison: against the heuristic, because they
cost more.

## Why the pass isn't evidence

1. **The cost leg doesn't adjust for exposure.**
   - Trading cost grows with the size of the book, so any policy that holds less looks cheaper.
   - The shrunk fixed rule passes the same test against the full rule, and nobody would call that better
     coordination.
   - The shrink factor, 0.213, is MAPPO's average gross divided by the fixed rule's, both on the training
     years, so the diagnostic reads nothing from 2022 to set it.
   - A future gate should compare cost per unit of exposure, or include an exposure-matched rung.
   - The M0 rule itself is left as declared.
2. **One test year is too short.** With 50 weekly returns, the intervals span about 3 to 4 Sharpe points,
   much wider than any gap seen here.
3. **The learned policies mostly learned to hold little.** On 2019–2021, MAPPO's average gross was 14.5%. Two
   of its five seeds collapsed to never trading. The drawdown penalty and the 2020 crash in the training
   years likely push that way.

## What does work

- The environment replays exactly through the paper engine. Saved fixtures cover 900 decision records, from
  18 policies × 50 decisions, and reproduce exactly (`tests/test_marl.py`).
- A rerun of the evaluation reproduced all 38 ledgers byte for byte.
- The gate, throttle, budget, no-buy-without-evidence and limit rules are enforced and tested.
- The reward-gaming tests pass: churning loses to holding, and checks without a reason cost reward.

## Fixed during this step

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
