import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from pitrag.config import SourceSettings
from pitrag.entities import Registry
from pitrag.sources import AlpacaNews, RssWire, SecFilings, Source, SourceError

FX = Path(__file__).parent / "fixtures"
TICKERS, SIC = FX / "company_tickers_300.json", json.loads((FX / "submissions_sic.json").read_text())
SINCE = pd.Timestamp("2026-11-20", tz="UTC")
NOW = pd.Timestamp("2026-12-01 03:00", tz="UTC")
KEY, SECRET_KEY, AGENT = "PKTESTKEY123456", "sEcReTvAlUe987654", "Test Agent test@example.com"


def registry():
    return Registry.from_sec(["AAPL", "META", "MSFT"], TICKERS, SIC,
                             {"META": {"former": ["FB"], "aliases": ["meta", "facebook"]}})


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def settings(name, url=None):
    return SourceSettings(name=name, enabled=True, licence="test", url=url)


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", KEY)
    monkeypatch.setenv("APCA_API_SECRET_KEY", SECRET_KEY)
    monkeypatch.setenv("SEC_USER_AGENT", AGENT)


def alpaca_handler(seen):
    def handler(req):
        seen.append(req)
        page = "alpaca_page2.json" if req.url.params.get("page_token") == "synthetic-token-2" else "alpaca_page1.json"
        return httpx.Response(200, content=(FX / page).read_bytes())
    return handler


def test_alpaca_paging_bodies_provider(keys):
    seen = []
    src = AlpacaNews(settings("alpaca"))
    assert isinstance(src, Source) and src.name == "alpaca"
    recs = src.fetch(client(alpaca_handler(seen)), registry(), SINCE, NOW)
    assert len(seen) == 2
    p = seen[0].url.params
    assert (p["include_content"], p["limit"], p["sort"]) == ("true", "50", "asc")
    assert pd.Timestamp(p["start"]) == SINCE
    assert "FB" in p["symbols"].split(",") and "AAPL" in p["symbols"].split(",")
    assert seen[1].url.params["page_token"] == "synthetic-token-2"
    assert all(r.headers["APCA-API-KEY-ID"] == KEY for r in seen)
    assert [r.id for r in recs] == ["alp:90000101", "alp:90000102", "alp:90000104"]  # 103 has no universe symbol
    by = {r.id: r for r in recs}
    assert by["alp:90000101"].tickers == ("AAPL",)  # QQQZ is not in the registry
    assert all(r.body.startswith("<p>Synthetic body") for r in recs)
    assert {r.provider for r in recs} == {"benzinga", "fiscal.ai"}
    assert [r.id for r in recs if "timing_unaudited" in r.flags] == ["alp:90000102"]
    for r in recs:
        assert (r.source, r.kind, r.version, r.fetched_at_utc) == ("alpaca", "news", 0, NOW)
    r = by["alp:90000101"]
    assert r.published_utc == pd.Timestamp("2026-11-30T14:00:00Z")
    assert r.updated_utc == pd.Timestamp("2026-11-30T14:05:00Z")
    assert r.headline == "Synthetic headline one about Apple" and r.url == "https://example.com/news/90000101"


def test_alpaca_renamed_symbol(keys):
    recs = AlpacaNews(settings("alpaca")).fetch(client(alpaca_handler([])), registry(), SINCE, NOW)
    r = {x.id: x for x in recs}["alp:90000104"]
    assert r.tickers == ("AAPL", "META")  # FB -> META, one record for all of its tickers


def sec_handler(log, fail=()):
    def handler(req):
        if req.url.path in fail:
            log.append(("get", req.url.path, req.headers.get("user-agent")))
            return httpx.Response(fail[req.url.path])
        log.append(("get", req.url.path, req.headers.get("user-agent")))
        path = req.url.path
        if path == "/submissions/CIK0000320193.json":
            return httpx.Response(200, content=(FX / "sec_submissions.json").read_bytes())
        if path.startswith("/submissions/"):
            return httpx.Response(200, json={"filings": {"recent": {
                "accessionNumber": [], "filingDate": [], "acceptanceDateTime": [], "form": [], "items": [],
                "primaryDocument": []}}})
        if path == "/Archives/edgar/data/320193/000032019326000104/0000320193-26-000104-index.htm":
            return httpx.Response(200, content=(FX / "sec_index.htm").read_bytes())
        if path == "/Archives/edgar/data/320193/000032019326000104/a8-kex991.htm":
            return httpx.Response(200, content=(FX / "sec_exhibit.htm").read_bytes())
        return httpx.Response(404)
    return handler


def test_sec_8k_exhibit_body(keys):
    log = []
    recs = SecFilings(settings("sec"), sleep=lambda s: None).fetch(client(sec_handler(log)), registry(), SINCE, NOW)
    # form 4 skipped; the January 8-K is before `since`
    assert [r.id for r in recs] == ["sec:0000320193-26-000102", "sec:0000320193-26-000103",
                                    "sec:0000320193-26-000104"]
    by = {r.id: r for r in recs}
    er = by["sec:0000320193-26-000104"]
    assert (er.kind, er.provider, er.source, er.form, er.tickers) == ("filing", "sec", "sec", "8-K", ("AAPL",))
    assert "Synthetic Company reports synthetic results" in er.body and "<p>" not in er.body and "margin" not in er.body
    assert er.url == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000104/a8-kex991.htm"
    assert er.published_utc == pd.Timestamp("2026-11-30T20:30:15Z") and er.published_utc.tz is not None
    assert (er.version, er.fetched_at_utc) == (0, NOW)
    assert "2.02" in er.headline
    assert by["sec:0000320193-26-000102"].body == ""  # 8-K without Item 2.02: no exhibit fetch
    assert by["sec:0000320193-26-000103"].form == "10-Q"
    exhibit_gets = [p for _, p, _ in log if p.startswith("/Archives")]
    assert len(exhibit_gets) == 2  # one index page + one exhibit, only for the 2.02 filing


def test_sec_rate_limit(keys):
    events = []

    def sleep(s):
        events.append(("sleep", s))

    SecFilings(settings("sec"), sleep=sleep).fetch(client(sec_handler(events)), registry(), SINCE, NOW)
    gets = [e for e in events if e[0] == "get"]
    assert len(gets) == 5  # three submissions files, one index, one exhibit
    assert all(ua == AGENT for _, _, ua in gets)
    for a, b in zip(events, events[1:]):
        assert not (a[0] == "get" and b[0] == "get"), "two requests without a sleep between them"
    assert all(e[1] >= 0.1 for e in events if e[0] == "sleep")


MSFT_SUBMISSIONS = {"filings": {"recent": {
    "accessionNumber": ["0000789019-26-000050"], "filingDate": ["2026-11-25"],
    "acceptanceDateTime": ["2026-11-25T21:00:00.000Z"], "form": ["10-Q"], "items": [""],
    "primaryDocument": ["msft-10q.htm"]}}}
EXHIBIT = "/Archives/edgar/data/320193/000032019326000104/a8-kex991.htm"


def test_sec_bad_exhibit_skipped_others_kept(keys):
    base = sec_handler([], fail={EXHIBIT: 404})

    def handler(req):
        if req.url.path == "/submissions/CIK0000789019.json":
            return httpx.Response(200, json=MSFT_SUBMISSIONS)
        return base(req)

    src = SecFilings(settings("sec"), sleep=lambda s: None)
    src.warnings = ["stale"]
    recs = src.fetch(client(handler), registry(), SINCE, NOW)
    ids = [r.id for r in recs]
    assert "sec:0000320193-26-000104" not in ids  # retried next poll
    assert "sec:0000789019-26-000050" in ids and "sec:0000320193-26-000103" in ids
    assert src.warnings == ["sec:0000320193-26-000104 exhibit: 404"]
    assert all(AGENT not in w for w in src.warnings)


def test_sec_bad_submissions_skips_ticker(keys):
    src = SecFilings(settings("sec"), sleep=lambda s: None)
    recs = src.fetch(client(sec_handler([], fail={"/submissions/CIK0001326801.json": 503})),
                     registry(), SINCE, NOW)
    assert len(recs) == 3 and src.warnings == ["META submissions: 503"]


def test_sec_all_failed_raises(keys):
    src = SecFilings(settings("sec"), sleep=lambda s: None)
    with pytest.raises(SourceError) as e:
        src.fetch(client(lambda r: httpx.Response(503)), registry(), SINCE, NOW)
    assert e.value.status == 503 and AGENT not in str(e.value)
    assert len(src.warnings) == 3


def test_sec_error_carries_status_not_agent(keys):
    src = SecFilings(settings("sec"), sleep=lambda s: None)
    with pytest.raises(SourceError) as e:
        src.fetch(client(lambda r: httpx.Response(403)), registry(), SINCE, NOW)
    assert e.value.status == 403 and e.value.source == "sec" and AGENT not in str(e.value)


def test_rss_tags_by_name():
    url = "https://example.com/rss/organization/synthetic"
    seen = []

    def handler(req):
        seen.append(str(req.url))
        return httpx.Response(200, content=(FX / "rss_feed.xml").read_bytes())

    src = RssWire(settings("globenewswire", url))
    assert src.name == "globenewswire"
    recs = src.fetch(client(handler), registry(), SINCE, NOW)
    assert seen == [url]
    # item 3 names no universe company; item 4 is before `since`
    assert [r.id for r in recs] == ["rss:synthetic-guid-1", "rss:synthetic-guid-2"]
    one, two = recs
    assert one.tickers == ("MSFT",)  # from the ticker field, though the headline names no company
    assert two.tickers == ("AAPL",)  # by registry name match on the headline
    for r in recs:
        assert (r.source, r.provider, r.kind, r.version, r.fetched_at_utc) == ("rss", "globenewswire", "news", 0, NOW)
    assert two.published_utc == pd.Timestamp("2026-11-30T14:00Z")
    assert two.url == "https://example.com/news-release/2" and "Synthetic body two" in two.body


def test_rss_bad_xml_is_source_error():
    src = RssWire(settings("globenewswire", "https://example.com/rss"))
    with pytest.raises(SourceError) as e:
        src.fetch(client(lambda r: httpx.Response(200, content=b"<html>not a feed")), registry(), SINCE, NOW)
    assert e.value.status is None and e.value.source == "globenewswire"


def test_source_failure_is_reported_not_raised(keys):
    src = AlpacaNews(settings("alpaca"))
    with pytest.raises(SourceError) as e:
        src.fetch(client(lambda r: httpx.Response(500, text="boom")), registry(), SINCE, NOW)
    err = e.value
    assert err.status == 500 and err.source == "alpaca"
    assert "500" in str(err)
    for s in (KEY, SECRET_KEY):
        assert s not in str(err) and s not in repr(err) and s not in str(err.args)
    assert not isinstance(err, httpx.HTTPError) and err.__cause__ is None and err.__context__ is None
    assert src.warnings == []


def test_connect_error_holds_no_request(keys):
    def handler(req):
        raise httpx.ConnectError("synthetic refusal", request=req)

    with pytest.raises(SourceError) as e:
        AlpacaNews(settings("alpaca")).fetch(client(handler), registry(), SINCE, NOW)
    err = e.value
    assert err.status is None and "ConnectError" in str(err)
    assert err.__cause__ is None and err.__context__ is None
    for s in (KEY, SECRET_KEY):
        assert s not in str(err) and s not in repr(err) and s not in str(err.args)


def test_alpaca_repeated_token_stops(keys):
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(200, json={"news": [], "next_page_token": "same"})

    with pytest.raises(SourceError) as e:
        AlpacaNews(settings("alpaca")).fetch(client(handler), registry(), SINCE, NOW)
    assert "paging" in str(e.value) and len(calls) == 2
