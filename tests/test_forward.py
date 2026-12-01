"""Forward paper trading: what forward data may be used, and when (aegis.forward)."""

import json

import numpy as np
import pandas as pd

from aegis import forward as fw
from aegis.retrieval.evidence import Ledger

NY = "America/New_York"


def test_a_stored_row_is_never_rewritten(tmp_path):
    path = tmp_path / "p.parquet"
    first = pd.DataFrame({"date": pd.to_datetime(["2026-10-29", "2026-10-30"]), "ticker": ["A", "A"], "close": [1.0, 2.0]})
    assert fw.append_rows(path, first, ["date", "ticker"]) == 2
    revised = pd.DataFrame({"date": pd.to_datetime(["2026-10-30", "2026-11-02", "2026-11-02"]),
                            "ticker": ["A", "A", "A"], "close": [99.0, 3.0, 4.0]})
    assert fw.append_rows(path, revised, ["date", "ticker"]) == 1  # the revised bar is ignored, duplicates once
    out = pd.read_parquet(path).set_index("date").close
    assert out[pd.Timestamp("2026-10-30")] == 2.0 and out[pd.Timestamp("2026-11-02")] == 3.0


def test_todays_bar_counts_only_after_the_17h_decision():
    days = pd.to_datetime(["2026-11-26", "2026-11-27"])
    before = pd.Timestamp("2026-11-27 16:59", tz=NY)
    after = pd.Timestamp("2026-11-27 17:00", tz=NY)
    assert fw.complete(days, before).tolist() == [True, False]
    assert fw.complete(days, after).tolist() == [True, True]


def test_a_forward_split_does_not_look_like_a_crash():
    px = pd.DataFrame({"ticker": "A", "date": pd.bdate_range("2026-10-29", periods=4),
                       "adj_close": [100.0, 102.0, 51.5, 52.0], "adj_open": [99.0, 101.0, 51.0, 51.8]})
    out = fw.split_continuity(px, pd.DataFrame({"ticker": ["A"], "date": [px.date[2]], "ratio": [2.0]}))
    r = np.log(out.adj_close / out.adj_close.shift()).dropna()
    assert r.abs().max() < 0.02  # 102 -> 51.5 becomes 51 -> 51.5
    unchanged = fw.split_continuity(px, pd.DataFrame({"ticker": ["A"], "date": [px.date[2]], "ratio": [1.0]}))
    pd.testing.assert_frame_equal(unchanged, px)


def test_news_is_usable_from_when_we_fetched_it_after_go_live():
    published = pd.Series(["2026-11-02T14:00:00Z", "2026-11-20T14:00:00Z", "2026-11-25T14:00:00Z"])
    fetched = pd.Series(["2026-11-10T22:00:00Z", "2026-11-25T23:00:00Z", "2026-11-25T15:00:00Z"])
    stamp, backfilled = fw.usable_from(published, fetched, "2026-11-15T00:00:00Z")
    assert backfilled.tolist() == [True, False, False]
    assert stamp[0] == pd.Timestamp("2026-11-02T14:00:00Z")  # catch-up before go-live: publication time, marked
    assert stamp[1] == pd.Timestamp("2026-11-25T23:00:00Z")  # fetched late after go-live: only from fetch time
    assert stamp[2] == pd.Timestamp("2026-11-25T15:00:00Z")  # fetched promptly: publication time... or fetch, later
    assert (stamp >= pd.to_datetime(published, utc=True)).all()


def _ledger(path, records):
    led = Ledger(path)
    led.append({"kind": "run", "run_at": str(path)})
    for r in records:
        led.append(r)
    return path


def test_a_new_ledger_must_repeat_the_previous_one(tmp_path):
    a = [{"kind": "decision", "id": "D1", "target": {"A": 0.125}}, {"kind": "fill", "decision": "D1", "nav": 1.0}]
    prev = _ledger(tmp_path / "a.jsonl", a)
    grown = _ledger(tmp_path / "b.jsonl", a + [{"kind": "outcome", "decision": "D1", "return": 0.01}])
    changed = _ledger(tmp_path / "c.jsonl", [{**a[0], "target": {"A": 0.0}}, a[1]])
    assert fw.same_history(prev, grown)  # a different header and new records are fine
    assert not fw.same_history(prev, changed)  # an earlier decision changed
    assert not fw.same_history(grown, prev)  # records went missing


def test_decisions_every_fifth_forward_session():
    s = pd.bdate_range("2026-10-29", periods=12)
    assert fw.decision_sessions(s).tolist() == [s[0], s[5], s[10]]
    assert fw.START == pd.Timestamp("2026-10-29")
    assert json.dumps(str(fw.START))  # recorded in ledger headers as text


def test_combining_news_keeps_timestamps_as_dates():
    snap = pd.DataFrame({"updated_utc": pd.to_datetime(["2026-10-01T10:00:00Z"], utc=True).as_unit("us")})
    live = pd.DataFrame({"updated_utc": pd.Series([pd.NaT, pd.NaT], dtype=object)})
    both = pd.concat([snap, live], ignore_index=True)
    assert both.updated_utc.dtype == object  # the failure seen in the first real forward run
    both["updated_utc"] = pd.to_datetime(both.updated_utc, utc=True)
    assert str(both.updated_utc.dtype).startswith("datetime64") and both.updated_utc.isna().sum() == 2


def test_a_session_after_the_last_published_rate_uses_that_rate():
    published = pd.Series([4.0, 4.1], index=pd.to_datetime(["2026-11-24", "2026-11-25"]))
    sessions = pd.to_datetime(["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-12-10"])
    out = fw.asof_rates(published, sessions)
    assert out.tolist()[:4] == [4.0, 4.1, 4.1, 4.1]  # 27 Nov: FRED hadn't posted it yet (the first live run's halt)
    assert np.isnan(out.iloc[-1])  # too stale: the missing-rate fail-safe still applies
