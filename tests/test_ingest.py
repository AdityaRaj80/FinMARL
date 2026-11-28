"""Step 8: live ingestion, offline. Responses follow the shapes of the Alpaca news and SEC submissions APIs."""

import json

import httpx
import pytest

from aegis import ingest

NEWS_PAGES = [
    {"news": [{"id": 101, "headline": "Apple beats", "created_at": "2026-11-29T14:00:00Z",
               "updated_at": "2026-11-29T14:00:00Z", "symbols": ["AAPL", "ZZZZ"], "url": "https://x/1", "source": "benzinga"},
              {"id": 102, "headline": "Peer note", "created_at": "2026-11-29T14:05:00Z", "updated_at": "2026-11-29T14:05:00Z",
               "symbols": ["ZZZZ"], "url": "https://x/2", "source": "benzinga"}],
     "next_page_token": "p2"},
    {"news": [{"id": 103, "headline": "Microsoft and Apple", "created_at": "2026-11-29T15:00:00Z",
               "updated_at": "2026-11-29T15:00:00Z", "symbols": ["AAPL", "MSFT"], "url": "https://x/3", "source": "benzinga"}],
     "next_page_token": None},
]
SUBMISSIONS = {"filings": {"recent": {
    "form": ["8-K", "4", "10-Q"], "accessionNumber": ["0000320193-26-000101", "0000320193-26-000102", "0000320193-26-000103"],
    "filingDate": ["2026-11-27", "2026-11-27", "2026-11-01"],
    "acceptanceDateTime": ["2026-11-27T16:30:00.000Z", "2026-11-27T18:00:00.000Z", "2026-11-01T16:05:00.000Z"],
    "primaryDocument": ["a8k.htm", "form4.xml", "a10q.htm"]}}}


def handler(seen, fail_sec=False):
    def handle(req):
        seen.append(req)
        if req.url.host == "data.alpaca.markets":
            page = 1 if req.url.params.get("page_token") == "p2" else 0
            return httpx.Response(200, json=NEWS_PAGES[page])
        if fail_sec:
            return httpx.Response(503)
        return httpx.Response(200, json=SUBMISSIONS)
    return handle


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    monkeypatch.setenv("SEC_USER_AGENT", "test-agent contact@example.test")


def poll(tmp_path, seen, **kw):
    client = httpx.Client(transport=httpx.MockTransport(handler(seen, **kw)))
    return ingest.poll_once(tmp_path, client, since="2026-11-29T00:00:00Z", symbols=["AAPL", "MSFT"],
                            ciks={"AAPL": 320193}, sleep=lambda s: None)


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_feeds_are_normalised_paginated_and_filtered(tmp_path, keys):
    seen = []
    report = poll(tmp_path, seen)
    assert report == {"alpaca_news": {"new": 3}, "sec_filings": {"new": 2}}
    news = lines(tmp_path / "alpaca_news.jsonl")
    assert [n["id"] for n in news] == ["alp:101:AAPL", "alp:103:AAPL", "alp:103:MSFT"]  # ZZZZ is not ours
    filings = lines(tmp_path / "sec_filings.jsonl")
    assert [f["form"] for f in filings] == ["8-K", "10-Q"]  # Form 4 dropped
    assert filings[0]["url"].endswith("/320193/000032019326000101/a8k.htm")
    alp = [r for r in seen if r.url.host == "data.alpaca.markets"]
    assert len(alp) == 2 and alp[0].headers["APCA-API-KEY-ID"] == "test-key"
    assert [r for r in seen if r.url.host == "data.sec.gov"][0].headers["User-Agent"] == "test-agent contact@example.test"


def test_a_second_poll_adds_nothing_and_never_rewrites(tmp_path, keys):
    poll(tmp_path, [])
    before = (tmp_path / "alpaca_news.jsonl").read_bytes()
    assert poll(tmp_path, []) == {"alpaca_news": {"new": 0}, "sec_filings": {"new": 0}}
    assert (tmp_path / "alpaca_news.jsonl").read_bytes() == before


def test_settings_never_reach_the_stored_records(tmp_path, keys):
    poll(tmp_path, [])
    text = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("*.jsonl"))
    for secret in ("test-key", "test-secret", "contact@example.test"):
        assert secret not in text


def test_feeds_are_off_without_settings(tmp_path, monkeypatch):
    for name in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "SEC_USER_AGENT"):
        monkeypatch.delenv(name, raising=False)
    seen = []
    report = poll(tmp_path, seen)
    assert report["alpaca_news"] == {"off": "APCA_API_KEY_ID is not set"}
    assert report["sec_filings"] == {"off": "SEC_USER_AGENT is not set"}
    assert not seen  # nothing was sent anywhere


def test_one_failing_feed_does_not_stop_the_other(tmp_path, keys):
    report = poll(tmp_path, [], fail_sec=True)
    assert report["alpaca_news"] == {"new": 3}
    assert report["sec_filings"]["error"].startswith("HTTPStatusError")


def test_duplicates_within_a_batch_and_across_restarts_are_stored_once(tmp_path):
    path = tmp_path / "feed.jsonl"
    first = {"id": "one", "headline": "first observed version"}
    duplicate = {"id": "one", "headline": "another copy of the same ID"}
    second = {"id": "two", "headline": "second story"}
    store = ingest.Store(path)
    assert store.add([first, duplicate, second, second]) == 2
    assert lines(path) == [first, second]
    before = path.read_bytes()
    assert ingest.Store(path).add([duplicate, second]) == 0
    assert path.read_bytes() == before
