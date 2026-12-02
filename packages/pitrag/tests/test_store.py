import numpy as np
import pandas as pd
import pytest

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
    b = s.begin_batch("alpaca", T)
    assert [r.version for r in s.add([rec(), rec()], b)] == [1]
    s2 = RawStore(tmp_path)
    assert s2.add([rec()], b) == []
    assert (tmp_path / "alpaca" / "2026-12-01.jsonl").exists()
    # the same id from another source is a different record
    assert [r.version for r in s2.add([rec(source="fnspid")], b)] == [1]


def test_new_version_kept(tmp_path):
    s = RawStore(tmp_path)
    b = s.begin_batch("alpaca", T)
    s.add([rec(updated=T)], b)
    s = RawStore(tmp_path)
    new = s.add([rec(updated=T), rec(updated=T + pd.Timedelta(hours=1))], b)
    assert [r.version for r in new] == [2]
    got = RawStore(tmp_path).records(["r1"])
    assert sorted(r.version for r in got) == [1, 2] and got[0].tickers == ("AAPL",)
    assert got[0].published_utc == T - pd.Timedelta(hours=1)


def test_pending_batch_visible_after_crash(tmp_path):
    s = RawStore(tmp_path)
    b = s.begin_batch("alpaca", T)
    assert len(s.add([rec("r1"), rec("r2")], b)) == 2
    fresh = RawStore(tmp_path)
    pend = fresh.pending_batches(with_ids=True)
    assert [p["batch_id"] for p in pend] == [b] and sorted(pend[0]["ids"]) == ["r1", "r2"]
    assert list(fresh.batches()) == []
    fresh.commit_batch(b, T + pd.Timedelta(minutes=1))
    assert fresh.pending_batches() == []
    done = list(RawStore(tmp_path).batches(with_ids=True))
    assert [d["batch_id"] for d in done] == [b] and sorted(done[0]["ids"]) == ["r1", "r2"]


def test_add_needs_an_open_batch_and_commit_once(tmp_path):
    s = RawStore(tmp_path)
    with pytest.raises(ValueError):
        s.add([rec()], "nope")
    b = s.begin_batch("alpaca", T)
    s.commit_batch(b, T)
    with pytest.raises(ValueError):
        s.add([rec()], b)
    with pytest.raises(ValueError):
        s.commit_batch(b, T)
    with pytest.raises(ValueError):
        s.commit_batch("nope", T)


def test_torn_line_is_dropped_and_store_stays_readable(tmp_path):
    s = RawStore(tmp_path)
    b = s.begin_batch("alpaca", T)
    s.add([rec("r1"), rec("r2")], b)
    s.commit_batch(b, T)
    s.begin_batch("alpaca", T)  # its begun line will be torn
    for path in (tmp_path / "batches.jsonl", tmp_path / "alpaca" / "2026-12-01.jsonl"):
        path.write_bytes(path.read_bytes()[:-10])  # tear the last line of each file
    s = RawStore(tmp_path)
    assert s.pending_batches() == []
    b3 = s.begin_batch("alpaca", T)
    assert [r.id for r in s.add([rec("r2"), rec("r3")], b3)] == ["r2", "r3"]  # r2 was torn away
    s.commit_batch(b3, T)
    s = RawStore(tmp_path)
    assert [r.id for r in s.records(["r1", "r2", "r3"])] == ["r1", "r2", "r3"]
    assert [d["batch_id"] for d in s.batches()] == [b, b3]


def test_pipe_in_allowed_pair_rejected(tmp_path):
    from pitrag.search import Retriever
    with pytest.raises(ValueError, match="not allowed"):
        Retriever(tmp_path / "x.duckdb", tmp_path / "c.sqlite", None, None, allowed=[("a|b", "*")])


def test_vectors_roundtrip_bytes_identical(tmp_path):
    v = VectorStore(tmp_path)
    a = np.random.default_rng(0).standard_normal(8).astype(np.float32)
    b = np.array([np.nan, -0.0, 1e-38, 3.5], dtype=np.float32)
    v.put({"h1": a, "h2": b})
    v.put({"h1": a * 2, "h3": a})
    got = VectorStore(tmp_path).get(["h1", "h2", "h3", "zz"])
    assert got["h1"].tobytes() == a.tobytes() and got["h2"].tobytes() == b.tobytes()
    assert set(got) == {"h1", "h2", "h3"} and got["h1"].dtype == np.float32


def test_batch_log_paths_never_read_record_files(tmp_path, monkeypatch):
    """I6: last_success, batches() and pending_batches() read batches.jsonl only (ids only when asked)."""
    from pathlib import Path

    import pitrag.store as st
    from pitrag import pipeline
    s = RawStore(tmp_path)
    b = s.begin_batch("alpaca", T)
    s.add([rec("r1"), rec("r2")], b)
    s.commit_batch(b, T)
    b2 = s.begin_batch("alpaca", T + pd.Timedelta(hours=1))
    s.add([rec("r3")], b2)
    real = st._read

    def only_the_log(path):
        if Path(path) != s.log:
            raise AssertionError(f"read a record file: {path}")
        return real(path)

    monkeypatch.setattr(st, "_read", only_the_log)
    assert pipeline.last_success(s) == {"alpaca": T}
    assert [x["batch_id"] for x in s.batches()] == [b] and "ids" not in next(iter(s.batches()))
    assert [x["batch_id"] for x in s.pending_batches()] == [b2]
    monkeypatch.setattr(st, "_read", real)
    assert sorted(s.pending_batches(with_ids=True)[0]["ids"]) == ["r3"]
    assert sorted(next(iter(s.batches(with_ids=True)))["ids"]) == ["r1", "r2"]
