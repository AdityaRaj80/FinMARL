"""Audit the 45 local 2015 candidates; never rerank or alter the frozen universe.

Only 2015 OHLCV is analysed. Daily values and comparison rows stay under ignored
data/. Public files contain aggregate diagnostics, source hashes and decisions.
"""

import csv
import hashlib
import io
import json
import pickle
import sys
import zipfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aegis.liquidity_audit import audit_bars, compare_snapshots, recovery_decision
from build_universe import SECOND_CLASS

PUBLIC = ROOT / "reports/local_liquidity"
PRIVATE = ROOT / "data/interim/local_liquidity"
ARCHIVE = ROOT / "FNSPID_data/Stock_price/full_history.zip"

# Only data-container reconstruction used by this existing project-generated cache.
ALLOWED = {'pandas': {'DataFrame', 'MultiIndex', 'Index', 'DatetimeIndex', 'StringDtype'},
    'pandas.core.internals.managers': {'BlockManager'}, 'pandas._libs.internals': {'_unpickle_block'},
    'numpy._core.numeric': {'_frombuffer'}, 'numpy': {'dtype', 'ndarray'}, 'builtins': {'slice'},
    'pandas.core.indexes.base': {'_new_Index', 'Index'}, 'pandas.core.indexes.multi': {'MultiIndex'},
    'pandas.core.indexes.datetimes': {'_new_DatetimeIndex', 'DatetimeIndex'},
    'pandas._libs.arrays': {'__pyx_unpickle_NDArrayBacked'}, 'pandas.core.arrays.datetimes': {'DatetimeArray'},
    'numpy.core.multiarray': {'_reconstruct'}, 'numpy._core.multiarray': {'_reconstruct', 'scalar'},
    'pandas.arrays': {'ArrowStringArray', 'DatetimeArray'},
    'pyarrow.lib': {'_restore_array', '_restore_chunked_array', 'type_for_alias', 'py_buffer', 'ChunkedArray', 'Array'},
    'pandas._libs.missing': {'NAType'}}


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name not in ALLOWED.get(module, set()):
            raise ValueError(f"Unsupported cached data container: {module}.{name}")
        return super().find_class(module, name)


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_reference():
    path = ROOT / "data/external/universe/yf_candidates_2015_2026.pkl"
    with path.open("rb") as handle:
        wide = DataOnlyUnpickler(handle).load()
    wide = wide.loc[(wide.index >= "2015-01-01") & (wide.index < "2016-01-01")]
    references = {}
    for ticker in wide.columns.get_level_values("Ticker").unique():
        frame = pd.DataFrame({name.lower(): wide[(name, ticker)] for name in ["Open", "High", "Low", "Close", "Volume"]})
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
        references[ticker] = frame.rename_axis("date").reset_index().dropna(subset=["close", "volume"])
    # Prefer the canonical frozen download when both snapshots contain the name.
    frozen_path = ROOT / "data/external/yfinance/raw_2026-10-28.parquet"
    frozen = pd.read_parquet(frozen_path, filters=[("date", ">=", pd.Timestamp("2015-01-01")),
                                                   ("date", "<", pd.Timestamp("2016-01-01"))])
    for ticker, frame in frozen.groupby("ticker"):
        references[ticker] = frame[["date", "open", "high", "low", "close", "volume"]].copy()
    calendar = pd.DatetimeIndex(references["SPY"].date)
    return references, calendar, [path, frozen_path]


def read_year(archive, member):
    with archive.open(member) as raw:
        rows = [r for r in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
                if r.get("date", "").startswith("2015-")]
    frame = pd.DataFrame(rows).rename(columns={"adj close": "adj_close"})
    if "date" not in frame:
        frame["date"] = pd.Series(dtype="str")
    for col in ["open", "high", "low", "close", "adj_close", "volume"]:
        if col not in frame:
            frame[col] = float("nan")
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["date"] = pd.to_datetime(frame.date, errors="coerce")
    return frame


def main():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    meta_path = ROOT / "data/external/universe/selection_meta.json"
    universe_path = ROOT / "data/external/universe/sp500_2015-12-31.csv"
    metadata = json.loads(meta_path.read_text())
    identity_path = ROOT / "configs/local_liquidity_identity.yaml"
    identity = yaml.safe_load(identity_path.read_text())
    names = pd.read_csv(universe_path).set_index("ticker").name.to_dict()
    references, calendar, reference_paths = load_reference()
    candidates, controls, moves, extraction, coverage = [], [], [], [], []
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = {Path(n).stem.upper(): n for n in archive.namelist()
                   if n.startswith("full_history/") and n.lower().endswith(".csv")}
        target = set(metadata["no_history"])
        local = {}
        for ticker in sorted(target):
            if ticker not in members:
                coverage.append(dict(ticker=ticker, archive_present=False, positive_close_volume_rows=0, candidate=False))
                continue
            frame = read_year(archive, members[ticker])
            positive = int(((frame.close > 0) & (frame.volume > 0)).sum())
            is_candidate = positive >= 200
            coverage.append(dict(ticker=ticker, archive_present=True, positive_close_volume_rows=positive, candidate=is_candidate))
            if is_candidate:
                local[ticker] = frame
        if set(local) != set(identity["audit_tickers"]):
            raise ValueError("Local audit cohort differs from the registered 45 names; inspect source changes")
        for ticker, frame in local.items():
            quality, jumps = audit_bars(frame, calendar)
            row = dict(ticker=ticker, candidate_name=names.get(ticker), **quality)
            row["reference_available"] = ticker in references and len(references[ticker]) >= 200
            row["corroborated"] = False
            if row["reference_available"]:
                comparison, daily = compare_snapshots(frame, references[ticker])
                row.update(comparison)
                daily.assign(ticker=ticker).to_parquet(PRIVATE / f"comparison_{ticker}.parquet", index=False)
            case = identity["cases"].get(ticker, {})
            row["historical_identity"] = case.get("historical_identity", "Not independently verified; see legacy candidate name")
            row["identity_issue"] = case.get("issue", "security_identity_and_terminal_history_not_independently_checked")
            row["identity_note"] = case.get("note", "Archive ticker and legacy constituent label alone do not verify permanent security identity or complete investment returns.")
            row["identity_source"] = case.get("source", "")
            row["recovery_status"] = recovery_decision(ticker, quality["mechanical_pass"], row["corroborated"], SECOND_CLASS)
            row["return_history_approved"] = False
            candidates.append(row)
            moves.append(jumps.assign(ticker=ticker))
            extraction.append(frame.assign(ticker=ticker))
        # Overlapping names quantify adjustment behaviour without treating it as
        # a universal correction factor for unreferenced or different securities.
        for ticker, reference in sorted(references.items()):
            if ticker in members and len(reference) >= 200:
                frame = local.get(ticker)
                if frame is None:
                    frame = read_year(archive, members[ticker])
                comparison, daily = compare_snapshots(frame, reference)
                controls.append(dict(ticker=ticker, candidate=ticker in local, **comparison))
        # A documented alias check, not an independent reference/vendor check.
        alias_checks = []
        if "CTRA" in local and "COG" in members:
            former = read_year(archive, members["COG"]).sort_values("date").reset_index(drop=True)
            current = local["CTRA"].sort_values("date").reset_index(drop=True)
            alias_checks.append(dict(archive_ticker="CTRA", historical_ticker="COG", rows=len(current),
                identical_2015_ohlcv=current[["date", "open", "high", "low", "close", "volume"]].equals(
                    former[["date", "open", "high", "low", "close", "volume"]])))
    audit = pd.DataFrame(candidates).sort_values("average_daily_dollar_volume_musd", ascending=False)
    audit.to_csv(PUBLIC / "candidates.csv", index=False)
    pd.DataFrame(controls).to_csv(PUBLIC / "snapshot_controls.csv", index=False)
    pd.DataFrame(alias_checks).to_csv(PUBLIC / "alias_checks.csv", index=False)
    pd.DataFrame(coverage).to_csv(PUBLIC / "coverage_111.csv", index=False)
    pd.concat(extraction, ignore_index=True).to_parquet(PRIVATE / "candidate_2015_bars.parquet", index=False)
    pd.concat(moves, ignore_index=True).to_parquet(PRIVATE / "large_move_rows.parquet", index=False)
    manifest = dict(year=2015, missing_or_insufficient_group=len(target), archive_present=sum(c["archive_present"] for c in coverage),
        audit_candidates=len(audit), mechanical_pass=int(audit.mechanical_pass.sum()),
        candidate_references_available=int(audit.reference_available.sum()), reference_type="same upstream vendor, different frozen vintage",
        provisional_liquidity_candidates=int(audit.recovery_status.eq("provisional_liquidity_only").sum()),
        duplicate_share_class_exclusions=audit.loc[audit.recovery_status.eq("exclude_duplicate_share_class"), "ticker"].tolist(),
        documented_identity_cases=int(audit.identity_source.ne("").sum()),
        large_one_day_concentration_tickers=audit.loc[audit.largest_day_share > .05, "ticker"].tolist(),
        direct_candidate_validation_status="No matching cached external daily reference; none approved as independently validated return history",
        frozen_universe_changed=False, model_training_run=False,
        source_sha256={str(p.relative_to(ROOT)): hash_file(p) for p in [ARCHIVE, meta_path, universe_path, identity_path,
            Path(__file__), ROOT / "src/aegis/liquidity_audit.py", *reference_paths]})
    (PUBLIC / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k != "source_sha256"}, indent=2), flush=True)
    print(audit[["ticker", "mechanical_pass", "large_move_days", "reference_available", "average_daily_dollar_volume_musd"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
