"""The record a source adapter hands to the raw store (spec §5)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

KINDS = ("news", "filing")
FLAGS = ("backfilled", "timing_unaudited")


@dataclass(frozen=True)
class Record:
    id: str
    version: int
    source: str
    provider: str
    tickers: tuple[str, ...]
    headline: str
    body: str
    url: str
    publisher: str
    published_utc: pd.Timestamp
    updated_utc: pd.Timestamp | None
    fetched_at_utc: pd.Timestamp
    kind: str = "news"
    form: str | None = None
    flags: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")


def _ts(t) -> str | None:
    return None if t is None or pd.isna(t) else pd.Timestamp(t).tz_convert("UTC").isoformat()


def to_json(r: Record) -> dict:
    d = dict(r.__dict__)
    d["tickers"], d["flags"] = list(r.tickers), list(r.flags)
    for k in ("published_utc", "updated_utc", "fetched_at_utc"):
        d[k] = _ts(d[k])
    return d


def from_json(d: dict) -> Record:
    d = {k: v for k, v in d.items() if k != "batch_id"}
    d["tickers"], d["flags"] = tuple(d["tickers"]), tuple(d.get("flags", ()))
    for k in ("published_utc", "updated_utc", "fetched_at_utc"):
        d[k] = None if d.get(k) is None else pd.Timestamp(d[k])
    return Record(**d)
