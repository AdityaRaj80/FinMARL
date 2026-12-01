# Continual learning: gate A0 (status Step 7)

**Regenerated 2026-11-29 with the corrected code.** Missing outcomes no longer crash or stall the lifecycle, and scheduled training retries at the next eligible session ([PR fixes](pr_fixes.md)). Rerunning `scripts/run_continual.py` on the corrected code reproduced every figure below exactly: the committed `reports/continual/` files are unchanged. The fully observed 2019–2022 history never hit the missing-input cases. The pre-fix registries are kept, unused, in `data/legacy_2026-11-28_before_pr_fixes/`.

**Verdict.** Gate A0 **passes on the letter of the pre-declared rule**: drift-triggered retraining lowers
the volatility model's QLIKE against yearly retraining, and the 95% interval is above zero. But it shouldn't
be adopted yet, for two reasons:

- **Drift retraining is barely better than never retraining.** Its QLIKE is 0.4980, against 0.4996 for the
  frozen model. Yearly retraining (0.5099) is worse than both.
- **The promotion safeguard failed on real data.** A sabotage run fitted every challenger on shuffled labels,
  and 3 of its 6 challengers were promoted. None was rolled back. The shadow test decides on 21 sessions with
  no margin, so it catches grossly broken models (the tests show that) but not subtly worse ones.

Decision (confirmed by the user): keep scheduled yearly retraining as the default. That is the rule's own
fallback. `gate.json` still says `"default": "drift"`, which is what the declared rule outputs on its own;
this decision overrides it. Fix the promotion test before judging drift retraining again.

Machine output: [`continual/gate.json`](continual/gate.json), [`continual/scores.csv`](continual/scores.csv),
[`continual/events.csv`](continual/events.csv), [`continual/returns.csv`](continual/returns.csv).

## What was built

`src/aegis/continual.py`, with 13 tests in `tests/test_continual.py`:

- **Label maturity.** `matured(panel, asof)` keeps a row only if its 5-day label window ended before the
  decision day, which is the same strict rule as the development folds. Every model in the registry records
  its last label date, and a test checks that each one is earlier than its training date.
- **Registry.** Every model, promotion, rejection and rollback goes into one write-once, hash-chained ledger.
  - The champion is whatever the last promote or rollback names, so a switch is a single append: atomic, with
    no pointer file to fall out of step.
  - Artifacts are stored by content hash. A changed ledger line or a changed artifact raises `TamperError`.
  - A rejected model can't be promoted, and a rollback can only go to a model that was champion before.
- **Drift alarms** on matured results only:
  - a two-sided CUSUM (k 0.5, h 5) on the daily log error, standardised by the model's own training errors. It
    uses every 5th matured day, so its 5-day errors don't overlap;
  - rolling 63-session coverage of the 90% interval falling below 80%;
  - fewer than 20 stocks on a day blocks training that day.
- **Challenger lifecycle.**
  - A drift alarm trains a challenger on all matured history, at most once every 63 sessions.
  - The challenger runs in shadow, and is promoted only if its QLIKE over 21 matured sessions is lower.
  - The old champion stays in shadow as the fallback. If the new champion does worse over its next 21 matured
    sessions, it is rolled back automatically.
  - Failed challengers stay in the record.

## Comparison, 2019–2022 decisions (2023 not read)

The model is the default volatility model: a pooled log-HAR for 5-day realised variance. Every policy starts
from the same model, trained on 2016–2018, and always retrains on all matured history.

| Policy | QLIKE | 90% coverage | Models trained | Promoted | Rejected | Rolled back |
|---|---|---|---|---|---|---|
| Frozen (never retrained) | 0.4996 | 90.2% | 1 | 1 | 0 | 0 |
| Yearly (today's scheme) | 0.5099 | 90.5% | 4 | 4 | 0 | 0 |
| Monthly | 0.5036 | 90.9% | 48 | 48 | 0 | 0 |
| Drift-triggered | 0.4980 | 90.9% | 4 | 3 | 1 | 0 |
| *Sabotage (shuffled-label challengers)* | 0.5426 | 91.1% | 7 | 4 | 3 | 0 |

The first model is counted in each row as trained and promoted.

| QLIKE by year | Frozen | Yearly | Monthly | Drift | Sabotage |
|---|---|---|---|---|---|
| 2019 | 0.4838 | 0.4838 | 0.4794 | 0.4838 | 0.4838 |
| 2020 | 0.6391 | 0.6782 | 0.6592 | 0.6332 | 0.6529 |
| 2021 | 0.4016 | 0.4125 | 0.4111 | 0.4126 | 0.5306 |
| 2022 | 0.4725 | 0.4629 | 0.4631 | 0.4607 | 0.5013 |

Most of yearly's deficit against frozen comes from 2020.

## Gate

The rule was fixed before the first run.
- **Quality** is the daily mean QLIKE.
- An adaptive policy helps if two things hold:
  - the 95% circular block-bootstrap interval (block 21, 2,000 draws) of its daily QLIKE reduction against
    yearly retraining is above zero;
  - its coverage is no further from 90% than yearly's plus one point.
- A0 passes if monthly or drift helps.

| Against yearly | QLIKE reduction | 95% interval | Coverage gap from 90% (yearly 0.5 pt) | Helps |
|---|---|---|---|---|
| Monthly | 0.0062 | −0.0016 to 0.0155 | 0.9 pt | no |
| Drift-triggered | 0.0119 | 0.0015 to 0.0268 | 0.9 pt | **yes** |

Diagnostics, not gating:

| Comparison | Reduction | 95% interval |
|---|---|---|
| Yearly vs frozen | −0.0103 | −0.0250 to 0.0005 |
| Drift vs monthly | 0.0056 | −0.0032 to 0.0189 |

## Why the pass isn't enough

1. **Drift's edge over yearly is mostly from not retraining.**
   - Its QLIKE is within 0.002 of the frozen model's.
   - Yearly retraining is itself slightly worse than never retraining. The interval just reaches zero, so this
     isn't settled.
   - In practice, retraining a pooled HAR changes little; the model's lagged inputs already track the level of
     volatility.
2. **Its promotions were coin flips.** Drift's two real promotions won their shadow tests by 0.004 and 0.001
   QLIKE.
3. **The safeguard doesn't refuse subtly bad challengers.**
   - A HAR fitted on shuffled labels forecasts close to a constant variance. Over 21 sessions, that sometimes
     really does score better.
   - 3 of 6 such challengers were promoted, and their probation didn't trigger a rollback. The sabotage run
     ends 9% worse over the four years.
   - In the tests, a model forecasting a tenth of the variance is always refused, and a model that turns bad
     after promotion is rolled back. The machinery works; the test it applies is too weak.
   - A fix would be a longer shadow window, a promotion margin, or an interval on the shadow gap. Testing it on
     these same years would be a post-hoc choice, so it should be judged on data the comparison hasn't used.

## Return model (reported, not gated)

LightGBM 5-day return forecasts, refitted on each schedule's dates:

| Policy | Refits | R² vs zero | Mean daily IC | IC t |
|---|---|---|---|---|
| Frozen | 1 | −1.6% | 0.033 | 2.67 |
| Yearly | 4 | −4.1% | 0.007 | 0.39 |
| Monthly | 48 | −6.0% | −0.010 | −0.69 |

Every R² is negative, so none beats forecasting zero, in line with gate B0. More refits do worse here. That
suits noise-chasing more than adaptation.

## Reproduce

```text
python scripts/run_continual.py    # about 1 min; writes data/continual/run/ (gitignored) and reports/continual/
python -m pytest tests/test_continual.py
```

A rerun must reproduce every registry and artifact in `data/continual/run/` byte for byte, or the script
stops. The second run did reproduce them, and `gate.json` was identical.
