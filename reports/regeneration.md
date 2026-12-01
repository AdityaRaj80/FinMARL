# Regenerated results on the corrected code — 2026-11-29

[PR fixes](pr_fixes.md) corrected eight defects but could not regenerate results, because that checkout had no
data, models or RAG index. This rerun used the local data on the merged `main` (`09614a2`), with the corrected
code unchanged. The pre-fix artifacts were moved, not deleted, to `data/legacy_2026-11-28_before_pr_fixes/`, so
every script wrote fresh ledgers and registries.

## What was rerun

| Step | Script | Superseded | Corrected | Reproduced |
|---|---|---|---|---|
| 5 replay, 2019–2022 | `run_replay.py` | Sharpe 0.297; 683 checks; 34 blocked buys | **Sharpe 0.293** against 0.593 for equal weight; **1,148 checks; 46 blocked buys** | Two runs gave byte-identical ledgers |
| 6 MARL, test 2022 | `run_marl.py` (full retrain) | M0 passed only through lower exposure | **M0 fails** against the fixed rule and the heuristic; MAPPO not promoted | `--eval` reproduced all 38 ledgers byte for byte and verified the training record |
| 7 continual, 2019–2022 | `run_continual.py` | — | Every figure identical; `reports/continual/` unchanged | Registries written fresh |
| 8a red-team | `redteam.py` | All four held | All four held; `reports/redteam.json` unchanged | — |

Details: [replay.md](replay.md), [marl.md](marl.md), [continual.md](continual.md).

## What the corrections changed

- **Evidence bypass (Step 5).** 12 more buys were blocked once every positive target was revalidated, and
  checks rose by 68%. The strategy hardly moved: return 5.5% against 5.6%, Sharpe 0.29 against 0.30. It still
  trails equal weight.
- **Training-window leak (Step 6).** Purging the decision whose outcome crossed into 2022 leaves 151 training
  decisions. The fixed rule and heuristic results are identical, because they don't train.
  - The learned policies changed. MAPPO's seed-mean Sharpe fell from −0.33 to −0.50, and its gross exposure rose
    from 12% to 42%.
  - The gate moved from a pass that came only from holding less to a clear **fail**.
- **Missing-input recovery (Step 7).** The full 2019–2022 history never hit the missing-input cases, so nothing
  changed.

## Checks

- **Full suite with the real data:** 360 passed, 0 failed, 0 skipped. That includes the MARL replay-fixture test,
  which refuses the old models and passes with the new ones.
- **Determinism:** the corrected replay is byte-identical across two runs. The MARL evaluation reproduces every
  ledger from the saved models.

## Not rerun, by choice

The strategy sections of the frozen 2023 test and the 2024–2026 external period are still the superseded
figures. Both periods have been read once, so a rerun with the corrected code would be "corrected code on data
already seen", not an untouched test. Whether to run it, labelled that way, is a decision for the user and the
repository owner. The forecast and variance results from those periods are not affected by the defects.
