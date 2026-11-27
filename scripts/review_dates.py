"""Reproducible checklist for the original 120 FNSPID date-review rows.

This never labels automated checks as human review. The private CSV has editable
independent_date, verdict and reviewer fields; reruns preserve those fields.
"""

import json
import argparse
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/data_audit/manual_date_review.csv"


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
    if OUT.exists():
        old = pd.read_csv(OUT).set_index("review_id")
        for col in ["independent_date", "verdict", "reviewer", "evidence_url", "note"]:
            sample[col] = sample.review_id.map(old[col]).fillna(sample[col])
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
