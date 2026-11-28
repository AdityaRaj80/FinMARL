"""Synthetic API boundary checks that need no private replay artifacts."""

import pandas as pd
import pytest
from fastapi import HTTPException

from aegis import api


@pytest.mark.parametrize("date", ["garbage", "NaT", "", "2022-02-30"])
@pytest.mark.parametrize("endpoint", ["forecast", "news", "signals"])
def test_invalid_dates_fail_before_reading_private_data(monkeypatch, date, endpoint):
    monkeypatch.setattr(api, "ticker_or_404", lambda ticker: ticker)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid request reached a data loader")

    for name in ["forecasts", "news_table", "ledger"]:
        monkeypatch.setattr(api, name, forbidden)
    with pytest.raises(HTTPException) as error:
        if endpoint == "forecast":
            api.forecast("AAPL", date)
        elif endpoint == "news":
            api.news("AAPL", until=date, limit=3)
        else:
            api.signals(date)
    assert error.value.status_code == 422


def test_offset_timestamp_selects_the_new_york_session():
    dates = pd.to_datetime(["2022-06-29", "2022-06-30"])
    assert api.day_or_latest(dates, "2022-06-30T00:00:00Z") == dates[0]
    assert api.day_or_latest(dates, "2022-06-30T17:00:00-04:00") == dates[1]
    assert api.day_or_latest(dates, None) == dates[1]


def test_empty_forecast_sessions_return_not_found():
    with pytest.raises(HTTPException) as error:
        api.day_or_latest([], None)
    assert error.value.status_code == 404


def test_news_until_uses_the_same_session_normalization(monkeypatch):
    monkeypatch.setattr(api, "ticker_or_404", lambda ticker: ticker)
    frame = pd.DataFrame({
        "ticker": ["AAPL", "AAPL"], "news_id": ["old", "later"],
        "headline": ["old story", "later story"], "publisher": ["fixture"] * 2,
        "url": ["https://example.test/old", "https://example.test/later"],
        "published_utc": pd.to_datetime(["2022-06-29T15:00Z", "2022-06-30T15:00Z"]),
        "eligible_session": pd.to_datetime(["2022-06-29", "2022-06-30"]),
    })
    monkeypatch.setattr(api, "news_table", lambda: frame)
    result = api.news("AAPL", until="2022-06-30T00:00:00Z", limit=20)
    assert [item["id"] for item in result["items"]] == ["old"]


def test_superseded_marl_scores_are_not_presented_as_current_metrics(monkeypatch, tmp_path):
    import json

    folder = tmp_path / "marl"
    folder.mkdir()
    validation = {"status": "superseded_requires_recompute", "reason": "training boundary corrected"}
    (folder / "gate.json").write_text(json.dumps({"gate": "M0", "passed": None, "validation": validation}))
    (folder / "by_rung.csv").write_text("rung,sharpe\nmappo,9.99\n")
    monkeypatch.setattr(api, "REPORTS", tmp_path)
    result = api.metrics()
    assert result["gate_M0"]["passed"] is None
    assert "marl_2022" not in result
    assert "pending" in result["marl_status"]
    assert api.replay_validation("fixed") == validation
