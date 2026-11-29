"""Live ingestion (docs/PROJECT_STATUS.md §3.11): Alpaca news and SEC filings, polled every 5-15 minutes.

Off unless its settings are in the environment: APCA_API_KEY_ID and APCA_API_SECRET_KEY for Alpaca, and
SEC_USER_AGENT for the SEC (which asks for a contact in the User-Agent). Settings are only read from the
environment, never written to disk or logs. Records go to data/live/<feed>.jsonl, append-only and
de-duplicated by id, each stamped with fetched_at_utc.

Tested offline only, against recorded-shape responses through httpx.MockTransport (tests/test_ingest.py).
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from aegis.data import universe

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "data" / "live"
CIKS = ROOT / "data" / "external" / "sec" / "company_tickers.json"
ALPACA_NEWS = "https://data.alpaca.markets/v1beta1/news"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
FORMS = {"8-K", "10-Q", "10-K"}


class Disabled(RuntimeError):
    pass


def setting(name):
    v = os.environ.get(name)
    if not v:
        raise Disabled(f"{name} is not set")
    return v


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tickers():
    return [t for names in universe()["universe"].values() for t in names]


class Store:
    """Append-only JSONL of records keyed by id; a record already stored is never rewritten."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.seen = set()
        if self.path.exists():
            self.seen = {json.loads(x)["id"] for x in self.path.read_text(encoding="utf-8").splitlines()}

    def add(self, records):
        count = 0
        with open(self.path, "a", encoding="utf-8") as f:
            for r in records:
                if r["id"] in self.seen:
                    continue
                f.write(json.dumps(r, sort_keys=True) + "\n")
                self.seen.add(r["id"])
                count += 1
        return count


def alpaca_news(client, symbols, start):
    """News since `start` (ISO time) for the symbols, following next_page_token, with summaries and bodies.

    Stored locally only (data/live/, gitignored), like the snapshot; see docs/DATA_RIGHTS.md."""
    headers = {"APCA-API-KEY-ID": setting("APCA_API_KEY_ID"), "APCA-API-SECRET-KEY": setting("APCA_API_SECRET_KEY")}
    params = dict(symbols=",".join(symbols), start=start, limit=50, sort="asc", include_content="true")
    out, fetched, wanted = [], now_utc(), set(symbols)
    while True:
        r = client.get(ALPACA_NEWS, params=params, headers=headers, timeout=30)
        r.raise_for_status()
        page = r.json()
        for n in page.get("news", []):
            for t in sorted(set(n.get("symbols", [])) & wanted):
                out.append(dict(id=f"alp:{n['id']}:{t}", source="alpaca", ticker=t, headline=n.get("headline"),
                                summary=n.get("summary"), content=n.get("content"), author=n.get("author"),
                                symbols=",".join(n.get("symbols", [])), url=n.get("url"),
                                publisher=n.get("source"), published_utc=n.get("created_at"),
                                updated_utc=n.get("updated_at"), fetched_at_utc=fetched))
        token = page.get("next_page_token")
        if not token:
            return out
        params["page_token"] = token


def sec_filings(client, ciks, sleep=time.sleep):
    """Recent 8-K, 10-Q and 10-K filings per ticker from the SEC submissions API."""
    headers = {"User-Agent": setting("SEC_USER_AGENT")}
    out, fetched = [], now_utc()
    for t, cik in ciks.items():
        r = client.get(SEC_SUBMISSIONS.format(cik=cik), headers=headers, timeout=30)
        r.raise_for_status()
        recent = r.json()["filings"]["recent"]
        items = recent.get("items") or [""] * len(recent["form"])
        for form, acc, filed, accepted, doc, item in zip(recent["form"], recent["accessionNumber"],
                                                         recent["filingDate"], recent["acceptanceDateTime"],
                                                         recent["primaryDocument"], items):
            if form in FORMS:
                out.append(dict(id=f"sec:{acc}", source="sec", ticker=t, form=form, items=item, cik=cik,
                                accession=acc, primary=doc, filing_date=filed,
                                accepted=accepted, url=SEC_ARCHIVE.format(cik=cik, acc=acc.replace("-", ""), doc=doc),
                                fetched_at_utc=fetched))
        sleep(0.15)  # SEC allows 10 requests a second
    return out


def cik_map(names):
    rows = json.loads(CIKS.read_text()).values()
    return {r["ticker"]: int(r["cik_str"]) for r in rows if r["ticker"] in set(names)}


def poll_once(root=LIVE, client=None, since=None, symbols=None, ciks=None, sleep=time.sleep):
    """One pass over both feeds. A feed that is off or fails is reported; the other still runs."""
    symbols = symbols or tickers()
    since = since or datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    client = client or httpx.Client()
    report = {}
    for feed, fetch in (("alpaca_news", lambda: alpaca_news(client, symbols, since)),
                        ("sec_filings", lambda: sec_filings(client, ciks if ciks is not None else cik_map(symbols),
                                                            sleep))):
        try:
            report[feed] = dict(new=Store(Path(root) / f"{feed}.jsonl").add(fetch()))
        except Disabled as e:
            report[feed] = dict(off=str(e))
        except (httpx.HTTPError, KeyError, ValueError) as e:
            report[feed] = dict(error=f"{type(e).__name__}: {str(e)[:200]}")
    return report
