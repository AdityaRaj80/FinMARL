"""One press-release wire over RSS 2.0 (default: GlobeNewswire organisation feeds; the feed URL is the
source's `url` setting). Parsed with xml.etree, no extra dependency.

Tickers come from the item's own ticker field (a <category> such as "Nasdaq:MSFT", as GlobeNewswire
writes them), else from a registry name match on the headline; an item naming no universe company is
skipped. Records use source "rss" and provider = the feed name.

Ids are rss:<guid or link>, without the feed name, so a release carried by two organisation feeds is one
record. Note Record.source is "rss" while Source.name is the feed name: the pipeline keys the raw store
and the (source, provider) allowlist on Record.source, and reports health under Source.name.
The body is the item description as sent; cleaning happens downstream.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import httpx
import pandas as pd

from pitrag.config import SourceSettings
from pitrag.entities import Registry
from pitrag.records import Record

from .base import SourceError, get, in_window, utc

TICKER_FIELD = re.compile(r"^\s*(?:NYSE|NASDAQ|NYSE American|NYSEAMERICAN|AMEX|CBOE|BATS)\s*:\s*([A-Z0-9.\-/]+)\s*$",
                          re.I)
DC = "{http://purl.org/dc/elements/1.1/}"


def _field_tickers(item, registry: Registry) -> set[str]:
    out = set()
    for c in item.findall("category"):
        m = TICKER_FIELD.match(c.text or "")
        if m:
            try:
                out.add(registry.get(m.group(1)).ticker)
            except ValueError:
                pass  # not in the universe
    return out


def _name_tickers(headline: str, registry: Registry) -> set[str]:
    return {t for t in registry.tickers if registry.pattern(t).search(headline)}


class RssWire:
    def __init__(self, settings: SourceSettings):
        self.settings = settings
        self.name = settings.name
        self.warnings: list[str] = []

    def fetch(self, client: httpx.Client, registry: Registry, since: pd.Timestamp,
              now: pd.Timestamp) -> list[Record]:
        if not self.settings.url:
            raise SourceError(self.name, None, "no feed url configured")
        self.warnings = []
        r = get(self.name, client, self.settings.url)
        try:
            items = ET.fromstring(r.content).findall("./channel/item")
        except ET.ParseError:
            items = None
        if items is None:
            raise SourceError(self.name, None, "feed is not well-formed XML")
        out = []
        for it in items:
            headline = (it.findtext("title") or "").strip()
            key = (it.findtext("guid") or it.findtext("link") or "").strip()
            try:
                published = utc(parsedate_to_datetime(it.findtext("pubDate") or ""))
            except (TypeError, ValueError):
                continue  # an item without a usable time cannot be placed in time
            if not key or not in_window(published, since, now):
                continue
            tickers = _field_tickers(it, registry) or _name_tickers(headline, registry)
            if not tickers:
                continue
            out.append(Record(
                id=f"rss:{key}", version=0, source="rss", provider=self.name,
                tickers=tuple(sorted(tickers)), headline=headline,
                body=(it.findtext("description") or "").strip(), url=(it.findtext("link") or "").strip(),
                publisher=(it.findtext(f"{DC}creator") or self.name).strip(),
                published_utc=published, updated_utc=None, fetched_at_utc=utc(now), kind="news"))
        return sorted(out, key=lambda x: (x.published_utc, x.id))
