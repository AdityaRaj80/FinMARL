# PR fixes and local validation — 2026-11-29

PRs #2–#5 add RAG/paper trading, MARL, continual learning and a replay API/dashboard.
The review found eight correctness issues despite passing existing tests. The
fixes below are checked locally because there are no defined Actions workflows.

## Corrected behavior

- **Evidence before buying:** each positive desired weight receives a fresh
  retrieval check at every decision. A previously blocked unchanged target cannot
  skip validation on the next decision. Empty retrieval blocks buying. This
  conservative rule makes more retrieval calls than comparing desired weights;
  it covers pending purchases and rebalancing after price drift.
- **Finite execution:** nonpositive/nonfinite prices, invalid transaction costs
  and invalid cash growth are rejected. Nonfinite simulation results cannot pass
  the post-run limit checks or be written as a valid paper ledger.
- **MARL outcome boundary:** windows include only decisions whose complete
  realized reward ends within the requested years. Trading and replay use the
  same outcome endpoint. Future-only price changes cannot affect a purged
  training episode or the synthetic PPO training regression.
- **Legacy MARL artifacts:** evaluation requires provenance from the corrected
  training protocol; old model files cannot silently become a new assessment.
- **Missing inputs:** missing outcomes do not crash the continual-learning
  maturity loop or prevent later known outcomes from being processed. Scheduled
  retraining waits for an eligible session instead of being lost with an
  incomplete first session of the month/year.
- **API dates:** malformed/missing-date sentinels are rejected with 422 before
  data loading. Offset timestamps use the New York calendar date. An empty
  replay range returns 404.
- **Ingestion:** duplicate IDs within one fetched batch and across restarts
  are stored once, preserving the first observed record.

## Historical results

**Code fixes are not a fresh historical experiment.** The original local RAG
index, MARL models and paper/replay ledgers are unavailable in this checkout.
Corrected full replay and MARL experiments have not been regenerated.

The replay strategy, the MARL policy comparisons and the strategy sections of
the one-shot 2023/external reports retain their original figures as archived
evidence. They are explicitly marked **superseded** in their reports and machine
outputs. M0 has `passed: null`, promotion is disabled and MAPPO is not promoted.
The API/dashboard label archived replays and hide superseded MARL scores.

The forecast/variance sections of the 2023/external reports are outside the
evidence-check defect. The fully observed continual-learning scores were not
shown wrong by the missing-input defects, but were not freshly reproduced here.
No held-out or external experiment was rerun, and no new market outcomes were
read for these fixes. Future data validity claims need an explicit protocol;
correcting code does not make an already observed period untouched again.

The historical universe remains the frozen, selection-biased cohort described in
the [jury review](jury_review.md). These changes do not repair its selection or
establish a trading edge.

## Local checks

The final combined suite has **335 passing tests, 25 skips and no failures**,
including 71 new regression cases. All 83 Python files parse, dashboard JavaScript
passes its syntax check, and the diff has no whitespace errors. The skips require
the absent real RAG index, trained MARL models, replay ledgers and red-team inputs.

Final test counts, source hashes and the tested code state are recorded in
[pr_fixes/validation.json](pr_fixes/validation.json). Tests are split among
parallel workers with offline model settings and limited numerical-library
threads. Synthetic boundary tests run without the missing private artifacts;
integration tests that require those artifacts are reported as skips.

```powershell
python -m pip install -r requirements-serve.txt
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
python -m pytest -q
```

Daily data, models and private diagnostic logs remain under ignored `data/`.
