"""What every source shares: the fetch protocol, the error it reports and a request wrapper.

A failure becomes a SourceError naming the source, the HTTP status (None when there is none) and a short
message built only from our own text: never a header, a key or a query string. It is raised `from None`,
so the httpx exception (whose request holds the headers) is not chained onto it either.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import httpx
import pandas as pd

from pitrag.entities import Registry
from pitrag.records import Record

TIMEOUT = 30


class SourceError(RuntimeError):
    def __init__(self, source: str, status: int | None, message: str):
        super().__init__(source, status, message)
        self.source, self.status, self.message = source, status, message

    def __str__(self) -> str:
        what = "error" if self.status is None else f"HTTP {self.status}"
        return f"{self.source}: {what}: {self.message}"


@runtime_checkable
class Source(Protocol):
    name: str

    def fetch(self, client: httpx.Client, registry: Registry, since: pd.Timestamp,
              now: pd.Timestamp) -> list[Record]: ...


def get(source: str, client: httpx.Client, url: str, **kw) -> httpx.Response:
    """GET url; any transport failure or non-2xx status becomes a SourceError."""
    where = httpx.URL(url).copy_with(query=None)
    try:
        r = client.get(url, timeout=TIMEOUT, **kw)
    except httpx.HTTPError as e:
        raise SourceError(source, None, f"{type(e).__name__} requesting {where}") from None
    if not r.is_success:
        raise SourceError(source, r.status_code, f"request to {where} failed") from None
    return r


def utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def in_window(t: pd.Timestamp, since: pd.Timestamp, now: pd.Timestamp) -> bool:
    """since <= t <= now: the poll's window, both ends included (the store drops repeats)."""
    return utc(since) <= t <= utc(now)
