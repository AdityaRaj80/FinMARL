"""Mechanical 2015 liquidity checks, separate from security identity approval."""

import numpy as np
import pandas as pd


def recovery_decision(ticker, mechanical_pass, corroborated, excluded_classes):
    if not mechanical_pass:
        return "reject_mechanical_quality"
    if ticker in excluded_classes:
        return "exclude_duplicate_share_class"
    return "corroborated_liquidity_only" if corroborated else "provisional_liquidity_only"


def audit_bars(frame, calendar):
    data = frame.copy()
    data["date"] = pd.to_datetime(data.date, errors="coerce")
    fields = ["open", "high", "low", "close", "volume"]
    for name in fields + ["adj_close"]:
        data[name] = pd.to_numeric(data[name], errors="coerce")
    finite = np.isfinite(data[fields].to_numpy()).all(axis=1)
    positive = (data[fields] > 0).all(axis=1)
    tolerance = data[["open", "high", "low", "close"]].abs().max(axis=1).clip(lower=1) * 1e-7
    inconsistent = ((data.low > data[["open", "close"]].min(axis=1) + tolerance)
                    | (data.high < data[["open", "close"]].max(axis=1) - tolerance)
                    | (data.low > data.high + tolerance))
    good = finite & positive & ~inconsistent & data.date.notna()
    observed = pd.DatetimeIndex(data.date.dropna().unique())
    calendar = pd.DatetimeIndex(calendar)
    duplicate = int(data.date.dropna().duplicated().sum())
    valid = data.loc[good].sort_values("date")
    dollar_volume = valid.close * valid.volume
    result = dict(rows=len(data), usable_rows=int(good.sum()), unique_sessions=len(observed),
        missing_sessions=len(calendar.difference(observed)), unexpected_sessions=len(observed.difference(calendar)),
        invalid_dates=int(data.date.isna().sum()), duplicate_dates=duplicate,
        nonfinite_rows=int((~finite).sum()), nonpositive_rows=int((~positive).sum()), inconsistent_ohlc_rows=int(inconsistent.sum()),
        fractional_volume_rows=int((data.volume.dropna().sub(data.volume.dropna().round()).abs() > 1e-6).sum()),
        average_daily_dollar_volume_musd=float(dollar_volume.mean() / 1e6),
        median_daily_dollar_volume_musd=float(dollar_volume.median() / 1e6),
        largest_day_date=valid.iloc[int(dollar_volume.to_numpy().argmax())]["date"].date().isoformat() if len(valid) else None,
        largest_day_share=float(dollar_volume.max() / dollar_volume.sum()) if len(valid) else np.nan)
    result["mechanical_pass"] = bool(len(valid) >= 200 and len(calendar.difference(observed)) == 0
        and len(observed.difference(calendar)) == 0 and duplicate == 0 and good.all()
        and result["fractional_volume_rows"] == 0)
    previous = valid.close.shift()
    moves = valid.assign(previous_close=previous, close_ratio=valid.close / previous,
                         close_return=valid.close / previous - 1)
    moves = moves[moves.close_return.abs() > 0.25]
    result["large_move_days"] = len(moves)
    return result, moves


def compare_snapshots(local, reference):
    """Same-vendor, different-vintage corroboration; not an independent exchange source.

    Ratios permit reciprocal split-unit differences, but never silently rescale
    a candidate without a reference for that actual security.
    """
    merged = local.merge(reference, on="date", suffixes=("_local", "_ref"), validate="one_to_one")
    good = np.isfinite(merged[["close_local", "volume_local", "close_ref", "volume_ref"]]).all(axis=1)
    good &= (merged[["close_local", "volume_local", "close_ref", "volume_ref"]] > 0).all(axis=1)
    merged = merged[good].copy()
    if merged.empty:
        return dict(overlap_sessions=0, corroborated=False), merged
    merged["close_ratio"] = merged.close_local / merged.close_ref
    merged["volume_ratio"] = merged.volume_local / merged.volume_ref
    merged["dollar_volume_ratio"] = merged.close_ratio * merged.volume_ratio
    error = (merged.dollar_volume_ratio - 1).abs()
    local_dollars = merged.close_local * merged.volume_local
    ref_dollars = merged.close_ref * merged.volume_ref
    correlation = local_dollars.corr(ref_dollars) if local_dollars.std() > 0 and ref_dollars.std() > 0 else np.nan
    result = dict(overlap_sessions=len(merged), median_close_ratio=float(merged.close_ratio.median()),
        median_volume_ratio=float(merged.volume_ratio.median()), median_dollar_volume_ratio=float(merged.dollar_volume_ratio.median()),
        median_absolute_dollar_volume_error=float(error.median()), p99_absolute_dollar_volume_error=float(error.quantile(.99)),
        days_dollar_volume_error_gt_1pct=int((error > .01).sum()),
        dollar_volume_correlation=float(correlation))
    result["corroborated"] = bool(len(merged) >= 200 and error.quantile(.99) <= .01)
    return result, merged
