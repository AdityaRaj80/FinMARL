"""SEC filings: 8-K, 10-Q and 10-K from the submissions API, with the Item 2.02 press-release exhibit.

Item 2.02 is read from the submissions `items` field ("2.02,9.01"); only those 8-Ks fetch their filing
index and exhibit (finance.filings.exhibit picks EX-99.1, else the first EX-99.x, else the 8-K itself), and
the record body is the exhibit's text. Other filings carry an empty body. Every request sends the
SEC_USER_AGENT header and is followed by a pause of at least 0.1 s (SEC allows 10 requests a second).
published_utc is the EDGAR acceptance time, read as UTC.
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


class SecFilings:
    name = "sec"

    def __init__(self, settings: SourceSettings, sleep=time.sleep):
        self.settings, self.sleep = settings, sleep

    def _get(self, client, url, headers) -> httpx.Response:
        try:
            return get(self.name, client, url, headers=headers)
        finally:
            self.sleep(SEC_SPACING)

    def fetch(self, client: httpx.Client, registry: Registry, since: pd.Timestamp,
              now: pd.Timestamp) -> list[Record]:
        headers = {"User-Agent": secret("SEC_USER_AGENT")}
        out = []
        for t in registry.tickers:
            e = registry.get(t)
            if e.cik is None:
                continue
            r = self._get(client, SUBMISSIONS_URL.format(cik=int(e.cik)), headers)
            try:
                recent = r.json()["filings"]["recent"]
                items = recent.get("items") or [""] * len(recent["form"])
                rows = [(f, a, utc(acc), d, i) for f, a, acc, d, i in
                        zip(recent["form"], recent["accessionNumber"], recent["acceptanceDateTime"],
                            recent["primaryDocument"], items) if f in FORMS]
            except (ValueError, KeyError, TypeError) as err:
                raise SourceError(self.name, None, f"unreadable submissions for {t} ({type(err).__name__})") from None
            for form, acc, accepted, doc, item in rows:
                if in_window(accepted, since, now):
                    out.append(self._record(client, headers, e, form, acc, accepted, doc, item, now))
        return sorted(out, key=lambda x: (x.published_utc, x.id))

    def _record(self, client, headers, e, form, acc, accepted, doc, items, now) -> Record:
        base = ARCHIVE.format(cik=int(e.cik), acc=acc.replace("-", ""))
        url, body, day = f"{base}/{doc}", "", accepted.strftime("%Y-%m-%d")
        headline = f"{e.name} {form} {day}"
        if form == "8-K" and earnings_item(items):
            index = self._get(client, f"{base}/{acc}-index.htm", headers).content.decode("utf-8", "ignore")
            url = f"{base}/{exhibit(index, doc)}"
            body = html_text(self._get(client, url, headers).content.decode("utf-8", "ignore"))
            headline = f"{e.name} earnings release (8-K Item 2.02) {day}"
        elif form == "8-K" and items:
            headline = f"{e.name} 8-K (Items {items}) {day}"
        return Record(id=f"sec:{acc}", version=0, source=self.name, provider="sec", tickers=(e.ticker,),
                      headline=headline, body=body, url=url, publisher=e.name, published_utc=accepted,
                      updated_utc=None, fetched_at_utc=utc(now), kind="filing", form=form)
