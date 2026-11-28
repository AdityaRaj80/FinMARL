"""Reproducible checklist for the original 120 FNSPID date-review rows.

This never labels automated checks as human review. The private CSV has editable
independent_date, verdict and reviewer fields; reruns preserve those fields.
"""

import json
import hashlib
import argparse
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/data_audit/manual_date_review.csv"
IDENTITY_COLUMNS = ["source_file", "canonical_ticker", "original_symbol", "published_raw", "title", "url"]
REVIEW_COLUMNS = ["independent_date", "verdict", "reviewer", "evidence_url", "note"]


def review_keys(frame):
    """Evidence belongs to an article identity, never its position in a sample."""
    missing = set(IDENTITY_COLUMNS) - set(frame)
    if missing:
        raise ValueError(f"Date-review identity columns are missing: {sorted(missing)}")
    values = frame[IDENTITY_COLUMNS].fillna("").astype(str)
    return values.apply(lambda row: hashlib.sha256(json.dumps(row.tolist(), ensure_ascii=True).encode()).hexdigest(), axis=1)


def restore_reviews(sample, old):
    sample = sample.copy()
    sample["review_key"] = review_keys(sample)
    old = old.copy()
    keys = review_keys(old)
    if "review_key" in old and not old.review_key.eq(keys).all():
        raise ValueError("Saved review identity fields changed; existing evidence must be reviewed again")
    old["review_key"] = keys
    duplicates = old[old.review_key.duplicated(keep=False)]
    if len(duplicates) and duplicates.groupby("review_key")[REVIEW_COLUMNS].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting saved reviews for the same article identity")
    old = old.drop_duplicates("review_key").set_index("review_key")
    for column in REVIEW_COLUMNS:
        sample[column] = sample.review_key.map(old[column]).fillna(sample[column])
    return sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="attempt public publisher date-metadata corroboration")
    args = parser.parse_args()
    sample = pd.read_csv(ROOT / "reports/data_audit/temporal_join_sample.csv")
    sample.insert(0, "review_id", np.arange(1, len(sample) + 1))
    sample["reported_day"] = pd.to_datetime(sample.published_raw.str.replace(" UTC", "", regex=False), utc=True).dt.strftime("%Y-%m-%d")
    sample["independent_date"] = ""
    sample["verdict"] = "pending_independent_source"
    sample["reviewer"] = ""
    sample["evidence_url"] = sample.url
    sample["note"] = "A headline date or eligibility check alone does not independently verify the publisher's date."
    sample["review_key"] = review_keys(sample)
    if OUT.exists():
        sample = restore_reviews(sample, pd.read_csv(OUT))
    evidence_path = ROOT / "data/interim/date_review_evidence.json"
    if args.fetch:
        def fetch(url):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "FinMARL academic date metadata audit"})
                with urllib.request.urlopen(request, timeout=12) as response:
                    text = response.read(2_000_000).decode("utf-8", errors="replace")
                    matches = re.findall(r'''["']datePublished["']\s*:\s*["']([^"']+)["']''', text, re.I)
                    return dict(url=url, status=response.status, date_published=list(dict.fromkeys(matches)))
            except Exception as error:
                return dict(url=url, status="unavailable", error=type(error).__name__, date_published=[])
        urls = list(dict.fromkeys(sample.url.dropna()))
        evidence = list(ThreadPoolExecutor(max_workers=4).map(fetch, urls))
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(json.dumps(evidence, indent=2))
    if evidence_path.exists():
        evidence = {row["url"]: row for row in json.loads(evidence_path.read_text())}
        sample["publisher_date_candidates"] = sample.url.map(lambda url: " | ".join(evidence.get(url, {}).get("date_published", [])))
        sample["publisher_fetch_status"] = sample.url.map(lambda url: str(evidence.get(url, {}).get("status", "not_fetched")))
    sample.to_csv(OUT, index=False)
    accepted = sample.verdict.eq("verified") & sample.independent_date.ne("") & sample.reviewer.ne("")
    destination = ROOT / "reports/reproducibility"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "date_review_status.json").write_text(json.dumps(dict(total=len(sample), independently_verified=int(accepted.sum()),
        pending=int((~accepted).sum()), status="complete" if accepted.all() else "open",
        checklist="reports/data_audit/manual_date_review.csv (private)",
        reason="Independent source evidence and a named reviewer are required; automated timing tests are separate."), indent=2))
    print(f"Date-review checklist: {accepted.sum()}/{len(sample)} independently verified; remaining checks preserved as pending.")


if __name__ == "__main__":
    main()
