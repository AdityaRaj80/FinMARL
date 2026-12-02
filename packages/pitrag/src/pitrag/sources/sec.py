"""SEC filings: 8-K, 10-Q and 10-K from the submissions API, with the Item 2.02 press-release exhibit.

Item 2.02 is read from the submissions `items` field ("2.02,9.01"); only those 8-Ks fetch their filing
index and exhibit (finance.filings.exhibit picks EX-99.1, else the first EX-99.x, else the 8-K itself), and
the record body is the exhibit's text. Other filings carry an empty body. Every request sends the
SEC_USER_AGENT header and is followed by a pause of at least 0.1 s (SEC allows 10 requests a second).
published_utc is the EDGAR acceptance time, read as UTC.

Failures are per item. A ticker whose submissions fail is skipped; a 2.02 filing whose index or exhibit
fails is skipped (no record, so the next poll retries it). Each skip goes to `self.warnings`. SourceError
is raised only when every request of the fetch failed.
"""
from __future__ import annotations

import time

import httpx
import pandas as pd

from pitrag.config import SourceSettings, secret
from pitrag.entities import SEC_SPACING, SUBMISSIONS_URL, Registry
from pitrag.finance.filings import exhibit, html_text
from pitrag.records import Record

from .base import SourceError, get, in_window, utc

FORMS = ("8-K", "10-Q", "10-K")
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}"


def earnings_item(items: str | None) -> bool:
    return "2.02" in {i.strip() for i in (items or "").split(",")}


def _why(e: SourceError) -> str:
    return str(e.status) if e.status is not None else "error"


class SecFilings:
    name = "sec"

    def __init__(self, settings: SourceSettings, sleep=time.sleep):
        self.settings, self.sleep = settings, sleep
        self.warnings: list[str] = []

    def _get(self, client, url, headers) -> httpx.Response:
        self._requests += 1
        try:
            return get(self.name, client, url, headers=headers)
        except SourceError as e:
            self._failed += 1
            self._last = e
            raise
        finally:
            self.sleep(SEC_SPACING)

    def fetch(self, client: httpx.Client, registry: Registry, since: pd.Timestamp,
              now: pd.Timestamp) -> list[Record]:
        headers = {"User-Agent": secret("SEC_USER_AGENT")}
        self.warnings, self._requests, self._failed, self._last = [], 0, 0, None
        out = []
        for t in registry.tickers:
            e = registry.get(t)
            if e.cik is None:
                continue
            try:
                r = self._get(client, SUBMISSIONS_URL.format(cik=int(e.cik)), headers)
            except SourceError as err:
                self.warnings.append(f"{t} submissions: {_why(err)}")
                continue
            rows = self._rows(r)
            if rows is None:
                self.warnings.append(f"{t} submissions: unreadable")
                continue
            for form, acc, accepted, doc, item in rows:
                if not in_window(accepted, since, now):
                    continue
                try:
                    out.append(self._record(client, headers, e, form, acc, accepted, doc, item, now))
                except SourceError as err:
                    self.warnings.append(f"sec:{acc} {err.message.split()[0]}: {_why(err)}")
        if self._requests and self._failed == self._requests:
            raise SourceError(self.name, self._last.status, f"all {self._requests} requests failed")
        return sorted(out, key=lambda x: (x.published_utc, x.id))

    @staticmethod
    def _rows(r: httpx.Response):
        try:
            recent = r.json()["filings"]["recent"]
            items = recent.get("items") or [""] * len(recent["form"])
            return [(f, a, utc(acc), d, i) for f, a, acc, d, i in
                    zip(recent["form"], recent["accessionNumber"], recent["acceptanceDateTime"],
                        recent["primaryDocument"], items) if f in FORMS]
        except (ValueError, KeyError, TypeError):
            return None

    def _record(self, client, headers, e, form, acc, accepted, doc, items, now) -> Record:
        base = ARCHIVE.format(cik=int(e.cik), acc=acc.replace("-", ""))
        url, body, day = f"{base}/{doc}", "", accepted.strftime("%Y-%m-%d")
        headline = f"{e.name} {form} {day}"
        if form == "8-K" and earnings_item(items):
            try:
                index = self._get(client, f"{base}/{acc}-index.htm", headers).content.decode("utf-8", "ignore")
            except SourceError as err:
                raise SourceError(self.name, err.status, "index failed") from None
            url = f"{base}/{exhibit(index, doc)}"
            try:
                raw = self._get(client, url, headers).content.decode("utf-8", "ignore")
            except SourceError as err:
                raise SourceError(self.name, err.status, "exhibit failed") from None
            body = html_text(raw)
            headline = f"{e.name} earnings release (8-K Item 2.02) {day}"
        elif form == "8-K" and items:
            headline = f"{e.name} 8-K (Items {items}) {day}"
        return Record(id=f"sec:{acc}", version=0, source=self.name, provider="sec", tickers=(e.ticker,),
                      headline=headline, body=body, url=url, publisher=e.name, published_utc=accepted,
                      updated_utc=None, fetched_at_utc=utc(now), kind="filing", form=form)
