# Reproducibility check — 2026-11-28

The source paths, news ticker defaults, raw-file hashes and automated news timing
checks are repaired. The independent date audit remains partly open.

## Completed

- FNSPID builders and SEC date-check code now read from `FNSPID_data/`.
- Alpaca's default pull list comes from the 25-stock universe and its four aliases;
  canonicalisation also uses the configured alias map, including GOOG → GOOGL.
- Every byte of all three raw FNSPID files was rehashed. All three SHA256 values
  match the original manifest. The current local build manifest now has the
  corrected paths and hashes. Public evidence: [source_hashes.json](reproducibility/source_hashes.json).
- The incorrect “seven” surviving stocks was corrected to nine.
- [Data and model rights](../docs/DATA_RIGHTS.md) are recorded, including FinBERT's
  non-commercial weights licence and Alpaca's November provider change.
- Automated fixtures cover the NY decision cutoff, DST, weekends, holidays,
  half-days, date-only timestamps, duplicate exclusion and explicit missing news.
- The news loader refuses a requested cutoff after validation, before opening a file.

## Independent date review: 2 of 120 corroborated

The original 120-row sample contains 110 unique publisher URLs. The audit client
received 106 HTTP failures and four successful responses. Two responses exposed
usable `datePublished` metadata; both dates matched the stored FNSPID day and were
reviewed by Codex. The remaining **118 rows have no completed independent date check**.
This is metadata corroboration by an agent, not a claim of 120 human-reviewed articles.

The private checklist `reports/data_audit/manual_date_review.csv` preserves the
source URL, reported day, evidence, reviewer and verdict. Rerunning the tool keeps
existing reviews. No headline or URL from that checklist enters the public report.
[Machine-readable status](reproducibility/date_review_status.json).

Original pages or trustworthy archived copies are needed to finish these checks.
The pre-existing SEC earnings timing audit and the new synthetic timing tests
answer different questions and do not substitute for this missing evidence.

## Reproduce

```powershell
python scripts/verify_inputs.py
python scripts/review_dates.py           # preserves the existing private checklist
python scripts/review_dates.py --fetch   # attempts publisher metadata, requires network
python -m pytest -q
```

Raw data, model weights, article-level features and private review sheets remain
ignored by Git. The public repository contains implementation and aggregate evidence.

## Jury follow-up

The [independent jury](jury_review.md) found and repaired additional code/math issues. It reverified all three raw input hashes, restored 33 FNSPID canonical flags using publication/eligibility and stored-version timing, and kept the primary Alpaca flags unchanged. The raw verifier now uses committed known hashes and does not require a private legacy/current manifest. Partial builds preserve untouched component provenance; missing cutoffs and stale caches fail closed. Date reviews use stable article identities. The historical stock cohort remains selection-biased; 60 additional history-available names were omitted through current-member sector lookup. Code fixes do not repair that cohort or finish the 118 date checks.
