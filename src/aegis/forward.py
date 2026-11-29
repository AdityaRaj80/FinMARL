"""Forward paper trading, from the day after the frozen snapshot (protocol: reports/forward/PROTOCOL.md).

The pieces that decide what forward data may be used, and when. scripts/run_forward.py runs the daily pass.

  append_rows       append-only parquet store: a row already stored is never rewritten (first observation wins)
  complete          a session's bar counts only once its 17:00 New York decision time has passed
  split_continuity  a stock split in the forward period must not look like a price crash
  usable_from       a news item is usable from its publication time, or from when we fetched it if that was later
                    (after go-live); items backfilled before go-live keep their publication time and are marked
  same_history      a new ledger must repeat the previous one record for record: nothing decided can change
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from aegis.data import external_end

NY = "America/New_York"
ROOT = Path(__file__).resolve().parents[2]
FORWARD = ROOT / "data" / "forward"
START = external_end() + pd.Timedelta(days=1)  # 2026-10-29: the first day after the frozen snapshot
EVERY = 5


def now_ny():
    return pd.Timestamp.now(tz=NY)


def append_rows(path, new, keys):
    """Add rows whose keys aren't stored yet; never change a stored row. Returns how many were added."""
    path = Path(path)
    old = pd.read_parquet(path) if path.exists() else new.iloc[:0]
    seen = pd.MultiIndex.from_frame(old[keys]) if len(old) else pd.MultiIndex.from_tuples([], names=keys)
    fresh = new[~pd.MultiIndex.from_frame(new[keys]).isin(seen)].drop_duplicates(keys)
    if len(fresh):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.new")
        pd.concat([old, fresh], ignore_index=True).to_parquet(tmp, index=False)
        tmp.replace(path)
    return len(fresh)


def complete(dates, now=None):
    """Sessions whose 17:00 New York decision has passed (a bar for today only counts from 17:00)."""
    now = now if now is not None else now_ny()
    dates = pd.to_datetime(pd.Series(dates))
    today = now.tz_convert(NY).tz_localize(None).normalize()
    return (dates < today) | ((dates == today) & (now.tz_convert(NY).hour >= 17))


def split_continuity(px, splits):
    """Divide each ticker's adjusted prices before a forward split date by the split ratio.

    Stored forward bars are frozen at first observation, so a later split isn't back-adjusted by the vendor.
    splits: rows of (ticker, date, ratio), e.g. 2.0 for a 2-for-1 split.
    """
    px = px.copy()
    cols = [c for c in ("adj_open", "adj_high", "adj_low", "adj_close") if c in px]
    for s in splits.itertuples():
        if s.ratio and np.isfinite(s.ratio) and s.ratio != 1:
            rows = (px.ticker == s.ticker) & (px.date < s.date)
            px.loc[rows, cols] = px.loc[rows, cols] / s.ratio
    return px


def usable_from(published, fetched, go_live):
    """When a forward news item may enter a decision. Also returns whether it was backfilled before go-live."""
    published, fetched = pd.to_datetime(published, utc=True), pd.to_datetime(fetched, utc=True)
    backfilled = fetched < pd.Timestamp(go_live)
    return published.where(backfilled | (published >= fetched), fetched), backfilled


def asof_rates(series, sessions, limit=5):
    """Each session's latest published rate (FRED posts T-bill rates a day or more late), at most `limit` days old."""
    s = series.dropna().sort_index()
    sessions = pd.DatetimeIndex(sessions)
    i = s.index.searchsorted(sessions, side="right") - 1
    ok = i >= 0
    vals = np.where(ok, s.to_numpy()[np.maximum(i, 0)], np.nan)
    age = (sessions - s.index[np.maximum(i, 0)]).days
    return pd.Series(np.where(ok & (age <= limit), vals, np.nan), index=sessions)


def _strip(rec):
    return {k: v for k, v in rec.items() if k not in ("seq", "prev", "hash")}


def same_history(previous, new):
    """True if every non-header record of the previous ledger reappears, unchanged and in order, in the new one."""
    read = lambda p: [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines()]  # noqa: E731
    old = [_strip(r) for r in read(previous) if r["kind"] != "run"]
    fresh = [_strip(r) for r in read(new) if r["kind"] != "run"]
    return fresh[:len(old)] == old


def decision_sessions(sessions):
    """Every EVERY-th forward session, counting from the first one."""
    return pd.DatetimeIndex(sessions)[::EVERY]
