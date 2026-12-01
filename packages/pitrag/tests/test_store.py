import numpy as np
import pandas as pd

from pitrag.records import Record
from pitrag.store import RawStore, VectorStore

T = pd.Timestamp("2026-12-01 14:00", tz="UTC")


def rec(rid="r1", updated=None, source="alpaca", fetched=T, **kw):
    base = dict(id=rid, version=0, source=source, provider="benzinga", tickers=("AAPL",), headline="h", body="b",
                url="https://x/1", publisher="Benzinga", published_utc=T - pd.Timedelta(hours=1), updated_utc=updated,
                fetched_at_utc=fetched)
    return Record(**{**base, **kw})


def test_dedup_across_restarts(tmp_path):
    s = RawStore(tmp_path)
    assert [r.version for r in s.add([rec(), rec()])] == [1]
    assert RawStore(tmp_path).add([rec()]) == []
    assert (tmp_path / "alpaca" / "2026-12-01.jsonl").exists()


def test_new_version_kept(tmp_path):
    s = RawStore(tmp_path)
    s.add([rec(updated=T)])
    new = RawStore(tmp_path).add([rec(updated=T), rec(updated=T + pd.Timedelta(hours=1))])
    assert [r.version for r in new] == [2]
    got = RawStore(tmp_path).records(["r1"])
    assert sorted(r.version for r in got) == [1, 2] and got[0].tickers == ("AAPL",)
    assert got[0].published_utc == T - pd.Timedelta(hours=1)


def test_pending_batch_visible_after_crash(tmp_path):
    s = RawStore(tmp_path)
    b = s.begin_batch("alpaca", T)
    added = s.add([rec("r1"), rec("r2")])
    assert len(added) == 2
    fresh = RawStore(tmp_path)
    assert [p["batch_id"] for p in fresh.pending_batches()] == [b] and list(fresh.batches()) == []
    fresh.commit_batch(b, T + pd.Timedelta(minutes=1))
    assert fresh.pending_batches() == []
    done = list(RawStore(tmp_path).batches())
    assert [d["batch_id"] for d in done] == [b] and sorted(done[0]["ids"]) == ["r1", "r2"]


def test_vectors_roundtrip_bytes_identical(tmp_path):
    v = VectorStore(tmp_path)
    a = np.random.default_rng(0).standard_normal(8).astype(np.float32)
    b = np.array([np.nan, -0.0, 1e-38, 3.5], dtype=np.float32)
    v.put({"h1": a, "h2": b})
    v.put({"h1": a * 2, "h3": a})
    got = VectorStore(tmp_path).get(["h1", "h2", "h3", "zz"])
    assert got["h1"].tobytes() == a.tobytes() and got["h2"].tobytes() == b.tobytes()
    assert set(got) == {"h1", "h2", "h3"} and got["h1"].dtype == np.float32
