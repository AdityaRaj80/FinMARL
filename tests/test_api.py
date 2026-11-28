"""Step 8: the read-only API serves replayed history only, labels it, and refuses bad input (needs data/)."""

import warnings
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "marl" / "runs" / "2022_fixed.jsonl").exists(),
                                reason="needs data/ (paper and MARL ledgers)")


@pytest.fixture(scope="module")
def client():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from fastapi.testclient import TestClient
    from aegis.api import app
    return TestClient(app)


@pytest.mark.parametrize("url", ["/health", "/symbols", "/news?ticker=AAPL&limit=3", "/forecast?ticker=MSFT",
                                 "/signals", "/agent-traces/D2022-01-06?policy=fixed", "/replay/fixed",
                                 "/replay/step5", "/model-versions", "/metrics"])
def test_every_endpoint_answers_and_says_it_is_a_replay(client, url):
    r = client.get(url)
    assert r.status_code == 200
    j = r.json()
    assert j["mode"] == "replay" and j["data_through"] == "2022-12-31"


def test_nothing_after_the_development_cutoff_is_served(client):
    end = pd.Timestamp("2022-12-31")
    assert pd.Timestamp(client.get("/forecast?ticker=AAPL&date=2026-01-01").json()["session"]) <= end
    items = client.get("/news?ticker=AAPL&until=2026-01-01&limit=50").json()["items"]
    assert items and all(pd.Timestamp(i["eligible_session"]) <= end for i in items)
    assert pd.Timestamp(client.get("/signals?date=2026-01-01").json()["session"]) <= end


@pytest.mark.parametrize("url,code", [("/forecast?ticker=ZZZZ", 404), ("/replay/Fixed", 400),
                                      ("/replay/fixed;drop", 400), ("/replay/nope", 404),
                                      ("/agent-traces/D1999-01-01?policy=fixed", 404), ("/news?ticker=AAPL&limit=0", 422)])
def test_bad_input_is_refused(client, url, code):
    assert client.get(url).status_code == code


def test_nav_matches_the_paper_engine_fills(client):
    j = client.get("/replay/fixed").json()
    assert j["verified"]
    nav = {x["session"]: x["nav"] for x in j["nav"]}
    shared = [f for f in j["fills"] if f["session"] in nav]
    assert len(shared) > 40
    for f in shared:  # a fill NAV is the exit NAV after that session's entry cost
        cost = next(r["cost"] for r in j["fills"] if r["session"] == f["session"])
        assert f["nav"] == pytest.approx(nav[f["session"]] * (1 - cost), rel=1e-6)


def test_health_reports_live_feeds_only_when_they_have_data(client, tmp_path, monkeypatch):
    import aegis.api as api
    monkeypatch.setattr(api, "LIVE", tmp_path)
    assert isinstance(client.get("/health").json()["live_feeds"], str)
    (tmp_path / "alpaca_news.jsonl").write_text('{"id": "x"}\n')
    assert "alpaca_news" in client.get("/health").json()["live_feeds"]
