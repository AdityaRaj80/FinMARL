"""Alpaca news (REST v1beta1/news), paged with next_page_token, bodies included.

One Record per article carrying every registry ticker it names (former symbols map to the current one);
symbols outside the registry are dropped and an article left with none is skipped. The upstream provider
is the item's `source`, lower-cased. Only Benzinga's timestamps have been audited, so any other provider's
records carry the `timing_unaudited` flag. Sources emit version 0; RawStore.add assigns versions.
The body is the article content as sent (HTML); cleaning happens downstream.
"""
from __future__ import annotations

import httpx
import pandas as pd

from pitrag.config import SourceSettings, secret
from pitrag.entities import Registry
from pitrag.records import Record

from .base import SourceError, get, utc

ALPACA_NEWS = "https://data.alpaca.markets/v1beta1/news"
AUDITED = {"benzinga"}
MAX_PAGES = 1000


class AlpacaNews:
    name = "alpaca"

    def __init__(self, settings: SourceSettings):
        self.settings = settings
        self.url = settings.url or ALPACA_NEWS
        self.warnings: list[str] = []

    def fetch(self, client: httpx.Client, registry: Registry, since: pd.Timestamp,
              now: pd.Timestamp) -> list[Record]:
        headers = {"APCA-API-KEY-ID": secret("APCA_API_KEY_ID"),
                   "APCA-API-SECRET-KEY": secret("APCA_API_SECRET_KEY")}
        # ask for former symbols too: older articles are tagged with them
        symbols = sorted({s for t in registry.tickers for s in (t, *registry.get(t).former)})
        params = dict(symbols=",".join(symbols), start=utc(since).isoformat(), end=utc(now).isoformat(),
                      limit=50, sort="asc", include_content="true")
        self.warnings = []
        out, tokens = [], set()
        while True:
            r = get(self.name, client, self.url, params=params, headers=headers)
            try:
                page = r.json()
                for n in page.get("news") or []:
                    rec = self._record(n, registry, now)
                    if rec is not None:
                        out.append(rec)
                token = page.get("next_page_token")
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                bad = type(e).__name__
            else:
                bad = None
            if bad is not None:
                raise SourceError(self.name, None, f"unreadable news page ({bad})")
            if not token:
                return sorted(out, key=lambda x: (x.published_utc, x.id))
            if token in tokens or len(tokens) + 1 >= MAX_PAGES:
                raise SourceError(self.name, None, "paging did not end (repeated token or page limit)")
            tokens.add(token)
            params["page_token"] = token

    def _record(self, n: dict, registry: Registry, now: pd.Timestamp) -> Record | None:
        tickers = set()
        for s in n.get("symbols") or []:
            try:
                tickers.add(registry.get(s).ticker)
            except ValueError:
                pass  # not in the universe
        if not tickers:
            return None
        provider = str(n["source"]).lower()
        return Record(
            id=f"alp:{n['id']}", version=0, source=self.name, provider=provider, tickers=tuple(sorted(tickers)),
            headline=n.get("headline") or "", body=n.get("content") or n.get("summary") or "",
            url=n.get("url") or "", publisher=str(n["source"]),
            published_utc=utc(n["created_at"]),
            updated_utc=utc(n["updated_at"]) if n.get("updated_at") else None,
            fetched_at_utc=utc(now), kind="news",
            flags=() if provider in AUDITED else ("timing_unaudited",))
