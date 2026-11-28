"""Repair cross-source canonical flags without refreshing data or reading market outcomes.

Reuses the existing news-session calendar. Raw article columns are copied unchanged
through Arrow batches; only dup_of/is_canonical and their aggregate counts change.
The previous local tables are backed up once under ignored data/.
"""

import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from build_news import ROOT, OUT, TABLES, cross_source_dups, daily_panel


def main():
    path = OUT / "news.parquet"
    cols = ["news_id", "source", "ticker", "headline", "published_utc", "eligible_at_utc", "eligible_session",
            "dup_of", "is_canonical", "relevance", "ts_precision", "has_body", "hindsight_title", "edited_after_1h", "updated_utc"]
    original = pd.read_parquet(path, columns=cols)
    repaired = cross_source_dups(original.copy())
    assert repaired.news_id.equals(original.news_id)
    assert repaired.loc[repaired.source == "alpaca", "is_canonical"].equals(original.loc[original.source == "alpaca", "is_canonical"])
    current_changed = repaired.is_canonical.ne(original.is_canonical)
    baseline_path = path.with_name("news_pre_jury.parquet")
    baseline = pd.read_parquet(baseline_path, columns=["news_id", "is_canonical"]) if baseline_path.exists() else original
    assert baseline.news_id.equals(repaired.news_id), "Repair baseline belongs to another snapshot"
    changed = repaired.is_canonical.ne(baseline.is_canonical)
    # Store only aggregate evidence publicly; article identifiers remain local.
    summary = dict(changed_rows=int(changed.sum()), changed_in_latest_pass=int(current_changed.sum()),
                   development_changed_rows=int((changed & (repaired.eligible_session <= "2022-12-31")).sum()),
                   primary_alpaca_changed_rows=int((changed & (repaired.source == "alpaca")).sum()), market_outcomes_read=False)
    daily_path = OUT / "news_daily.parquet"
    previous_daily = pd.read_parquet(daily_path)
    calendar = pd.DatetimeIndex(sorted(previous_daily.session.unique()))
    tickers = previous_daily.ticker.drop_duplicates().tolist()
    daily = daily_panel(repaired, calendar, tickers)
    keys = ["ticker", "session"]
    pd.testing.assert_frame_equal(previous_daily.set_index(keys)[["n_alpaca", "n_own_alpaca", "news_missing"]].sort_index(),
                                  daily.set_index(keys)[["n_alpaca", "n_own_alpaca", "news_missing"]].sort_index())
    temporary = path.with_name("news_repaired.tmp")
    source = pq.ParquetFile(path)
    offset = 0
    with pq.ParquetWriter(temporary, source.schema_arrow, compression="zstd") as writer:
        for batch in source.iter_batches(batch_size=32768):
            table = pa.Table.from_batches([batch])
            rows = repaired.iloc[offset:offset + len(batch)]
            expected = pa.array(rows.news_id, type=table.schema.field("news_id").type)
            assert table.column("news_id").combine_chunks().equals(expected)
            for col in ["dup_of", "is_canonical"]:
                table = table.set_column(table.schema.get_field_index(col), col,
                                         pa.array(rows[col], type=table.schema.field(col).type))
            writer.write_table(table)
            offset += len(batch)
    source.close()  # Release the Windows file handle before atomically replacing the table.
    assert offset == len(repaired)
    for old_path in [path, daily_path]:
        backup = old_path.with_name(old_path.stem + "_pre_jury.parquet")
        if not backup.exists():
            shutil.copy2(old_path, backup)
    temporary.replace(path)
    daily.to_parquet(daily_path, index=False)
    quality = repaired.groupby("source").agg(rows=("news_id", "size"), canonical=("is_canonical", "mean"),
        exact_ts=("ts_precision", lambda s: s.eq("exact").mean()), body=("has_body", "mean"),
        hindsight=("hindsight_title", "mean"), edited_after_1h=("edited_after_1h", "mean"))
    shares = pd.crosstab(repaired.source, repaired.relevance, normalize="index")
    quality.join(shares).round(3).to_csv(TABLES / "news_quality.csv")
    repaired.assign(year=repaired.eligible_session.dt.year).loc[repaired.is_canonical].groupby(
        ["ticker", "source", "year"]).size().unstack("year", fill_value=0).to_csv(TABLES / "news_ticker_year.csv")
    destination = ROOT / "reports/reproducibility/news_metadata_repair.json"
    destination.write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
