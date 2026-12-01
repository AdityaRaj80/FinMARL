"""The ingest pipeline: poll, crash recovery, rebuild from the raw store, research backfill (Task 13)."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pitrag import index, pipeline
from pitrag.config import Disabled, Settings, SourceSettings
from pitrag.entities import Registry
from pitrag.records import Record
from pitrag.search import Retriever
from pitrag.sources.base import SourceError
from pitrag.store import RawStore, VectorStore
from pitrag_fixtures import StubEmbedder

REGISTRY = Registry.from_mapping({"Tech": ["AAPL", "MSFT"]}, {"AAPL": "apple", "MSFT": "microsoft"})
ALLOWED = [("alpaca", "*"), ("sec", "sec")]
T0 = pd.Timestamp("2026-11-02 15:00", tz="UTC")
WORDS = ("apple iphone sales rise fall outlook cut raise microsoft cloud revenue eps beats misses "
         "supplier china demand margin guidance record quarter analysts").split()


def settings(tmp_path, alpaca=True, sec=True):
    return Settings(data_dir=tmp_path, universe=({"ticker": "AAPL"}, {"ticker": "MSFT"}),
                    sources=(SourceSettings("alpaca", alpaca, "test", poll_minutes=10),
                             SourceSettings("sec", sec, "test", poll_minutes=10)),
                    allowed=tuple(ALLOWED))


def rec(rid, published, headline, ticker="AAPL", body="", source="alpaca", updated=None, flags=()):
    return Record(id=rid, version=0, source=source, provider="sec" if source == "sec" else "benzinga",
                  tickers=(ticker,), headline=headline, body=body, url=f"https://example.com/{rid}",
                  publisher="SEC" if source == "sec" else "Benzinga", published_utc=pd.Timestamp(published),
                  updated_utc=None if updated is None else pd.Timestamp(updated), fetched_at_utc=T0,
                  kind="filing" if source == "sec" else "news", flags=tuple(flags))


class FakeSource:
    """Returns the next scripted answer (a list of records, or an exception to raise) on each fetch."""

    def __init__(self, name, script):
        self.name, self.script, self.calls, self.warnings = name, list(script), [], []

    def fetch(self, client, registry, since, now):
        self.calls.append((since, now))
        out = self.script.pop(0)
        if isinstance(out, BaseException):
            raise out
        return [replace(r, fetched_at_utc=now) for r in out if since <= r.published_utc <= now]


class Env:
    def __init__(self, tmp_path, name="live"):
        self.root = tmp_path / name
        self.root.mkdir()
        self.db = self.root / "live.duckdb"
        pipeline.create_live(self.db)
        self.con = index.connect(self.db)
        self.store, self.vstore = RawStore(self.root / "raw"), VectorStore(self.root)
        self.embedder = StubEmbedder()

    def poll(self, s, sources, now):
        return pipeline.poll(s, sources, self.store, self.vstore, self.con, REGISTRY, self.embedder, None, now)

    def counts(self):
        return {t: self.con.execute(f"select count(*) from {t}").fetchone()[0]
                for t in ("docs", "doc_tickers", "chunks", "postings", "vectors")}


def retriever(tmp_path, con, cache):
    return Retriever(None, tmp_path / cache, None, REGISTRY, embedder=StubEmbedder(), allowed=ALLOWED, con=con)


def test_to_frames_live_availability_cleaning_and_relevance():
    records = [replace(rec("alp:1", T0 - pd.Timedelta(hours=3), "<b>Apple</b> raises outlook &amp; more",
                           body="<p>" + "x " * 400 + "Microsoft mentioned late</p>", flags=("timing_unaudited",)),
                       version=1, tickers=("AAPL", "MSFT")),
               replace(rec("alp:2", T0 + pd.Timedelta(hours=1), "Sector roundup",
                           body="Apple shares rose."), version=1)]
    docs, tickers = pipeline.to_frames(records, REGISTRY)
    d = docs.set_index("doc_id")
    assert d.loc["alp:1", "available_at"] == T0  # fetched after publication: available from the fetch
    assert d.loc["alp:2", "available_at"] == T0 + pd.Timedelta(hours=1)  # max(published, fetched)
    assert d.loc["alp:1", "headline"] == "Apple raises outlook & more"
    assert "<p>" not in d.loc["alp:1", "body"]
    assert bool(d.loc["alp:1", "timing_unaudited"]) and not bool(d.loc["alp:2", "timing_unaudited"])
    assert d.loc["alp:1", "provider"] == "benzinga" and d.loc["alp:1", "fetched_at"] == T0
    rel = {(r.doc_id, r.ticker): r.relevance for r in tickers.itertuples()}
    assert rel == {("alp:1", "AAPL"): "headline", ("alp:1", "MSFT"): "context", ("alp:2", "AAPL"): "lead"}


def test_poll_end_to_end_mock(tmp_path):
    env = Env(tmp_path)
    alp = FakeSource("alpaca", [[rec("alp:1", T0 - pd.Timedelta(minutes=5), "Apple iPhone sales rise",
                                     body="Apple said iPhone sales rose sharply in China this quarter.")]])
    sec = FakeSource("sec", [[]])
    out = env.poll(settings(tmp_path), [alp, sec], T0)
    assert out == {"alpaca": {"new": 1}, "sec": {"new": 0}}
    assert index.watermark(env.con) == T0
    r = retriever(tmp_path, env.con, "c.sqlite")
    after = r.retrieve("AAPL", T0 + pd.Timedelta(minutes=1), "company", "iPhone sales")
    assert [i["doc_id"] for i in after][:1] == ["alp:1"]
    assert r.retrieve("AAPL", T0 - pd.Timedelta(seconds=1), "company", "iPhone sales") == []
    # vectors were stored before the append, keyed by chunk text hash
    hashes = [h for (h,) in env.con.execute("select text_hash from chunks").fetchall()]
    assert set(env.vstore.get(hashes)) == set(hashes)
    assert [b["source"] for b in env.store.batches()] == ["alpaca", "sec"]  # an empty fetch still commits


def test_poll_windows_and_no_reembedding(tmp_path):
    env = Env(tmp_path)
    calls = []

    class Counting(StubEmbedder):
        def encode(self, text, **kw):
            if isinstance(text, list):  # the batch call the pipeline makes (single texts are its rows)
                calls.append(list(text))
            return super().encode(text, **kw)

    env.embedder = Counting()
    r1 = rec("alp:1", T0 - pd.Timedelta(minutes=5), "Apple iPhone sales rise")
    alp = FakeSource("alpaca", [[r1], [r1, replace(r1, id="alp:2")]])
    sec = FakeSource("sec", [[], []])
    s = settings(tmp_path)
    env.poll(s, [alp, sec], T0)
    t1 = T0 + pd.Timedelta(minutes=10)
    out = env.poll(s, [alp, sec], t1)
    assert alp.calls[0][0] == T0 - pd.Timedelta(minutes=20)       # no success yet: now - lookback
    assert alp.calls[1] == (T0 - pd.Timedelta(minutes=20), t1)     # last success - 2 x poll_minutes
    assert sec.calls[1][0] == T0 - pd.Timedelta(days=7)           # SEC looks back 7 days
    assert out["alpaca"] == {"new": 1}  # alp:1 again is a duplicate the store drops
    # alp:2 has the same headline chunk text as alp:1 except the doc id is not in it: not embedded again
    assert sum(len(c) for c in calls) == 1


def test_failed_source_does_not_advance_watermark(tmp_path):
    env = Env(tmp_path)
    s = settings(tmp_path)
    alp = FakeSource("alpaca", [[], [], [], []])
    sec = FakeSource("sec", [SourceError("sec", 503, "request to x failed"), [],
                             SourceError("sec", None, "boom"), Disabled("SEC_USER_AGENT")])
    out = env.poll(s, [alp, sec], T0)
    assert out["sec"] == {"error": "sec: HTTP 503: request to x failed"}
    assert index.watermark(env.con) is None  # sec has never succeeded
    t1, t2, t3 = (T0 + pd.Timedelta(minutes=m) for m in (10, 20, 30))
    env.poll(s, [alp, sec], t1)
    assert index.watermark(env.con) == t1
    out = env.poll(s, [alp, sec], t2)
    assert "error" in out["sec"] and out["alpaca"] == {"new": 0}
    assert index.watermark(env.con) == t1  # held back by the failed source
    out = env.poll(s, [alp, sec], t3)
    assert out["sec"] == {"off": "SEC_USER_AGENT not set"}
    assert index.watermark(env.con) == t1  # a missing secret holds it back too
    # a source switched off in settings is reported and left out of the min
    off = settings(tmp_path, sec=False)
    out = env.poll(off, [FakeSource("alpaca", [[]]), FakeSource("sec", [[]])], t3 + pd.Timedelta(minutes=10))
    assert out["sec"] == {"off": "disabled in settings"}
    assert index.watermark(env.con) == t3 + pd.Timedelta(minutes=10)


def _crash_script():
    return [[rec("alp:1", T0 - pd.Timedelta(minutes=5), "Apple iPhone sales rise",
                 body="Apple said iPhone sales rose sharply in China this quarter. " * 30),
             rec("alp:2", T0 - pd.Timedelta(minutes=3), "Microsoft cloud revenue beats", ticker="MSFT")]]


@pytest.mark.parametrize("crash_in", ["append", "commit"])
def test_batch_replayed_after_crash(tmp_path, monkeypatch, crash_in):
    clean = Env(tmp_path, "clean")
    s = settings(tmp_path)
    clean.poll(s, [FakeSource("alpaca", _crash_script()), FakeSource("sec", [[]])], T0)
    recovered_at = T0 + pd.Timedelta(minutes=1)

    env = Env(tmp_path, "crash")

    def boom(*a, **kw):
        raise RuntimeError("crash")

    if crash_in == "append":
        monkeypatch.setattr(index, "append", boom)       # after store.add, before anything is indexed
    else:
        monkeypatch.setattr(RawStore, "commit_batch", boom)  # after the append, before the commit line
    out = env.poll(s, [FakeSource("alpaca", _crash_script()), FakeSource("sec", [[]])], T0)
    assert out["alpaca"] == {"error": "RuntimeError: crash"}
    monkeypatch.undo()
    env.store = RawStore(env.root / "raw")  # a restart reads the store again
    assert len(env.store.pending_batches()) == (1 if crash_in == "append" else 2)
    pipeline.recover(env.store, env.vstore, env.con, REGISTRY, env.embedder, now=recovered_at)
    assert env.store.pending_batches() == []
    assert env.counts() == clean.counts()
    assert env.store.records(["alp:1", "alp:2"]) == clean.store.records(["alp:1", "alp:2"])
    indexed = {r[0] for r in env.con.execute("select distinct indexed_at from chunks").fetchall()}
    assert indexed == {recovered_at if crash_in == "append" else T0}
    # the commit records the time the batch was really indexed at, so a rebuild replays it exactly
    alpaca = [b for b in env.store.batches() if b["source"] == "alpaca"]
    assert [index.utc(b["indexed_at"]) for b in alpaca] == [recovered_at if crash_in == "append" else T0]
    pipeline.recover(env.store, env.vstore, env.con, REGISTRY, env.embedder, now=recovered_at)  # a no-op
    assert env.counts() == clean.counts()


def _random_polls(rng, n_polls=3):
    """Per poll: alpaca records (new ids, and edits of earlier ones) and sec records."""
    polls, ids = [], {}
    for p in range(n_polls):
        now = T0 + pd.Timedelta(minutes=10 * p)
        alp = []
        for i in range(int(rng.integers(4, 9))):
            words = " ".join(rng.choice(WORDS, size=int(rng.integers(3, 7)))).capitalize()
            ticker = str(rng.choice(["AAPL", "MSFT"]))
            body = " ".join(rng.choice(WORDS, size=int(rng.integers(0, 60)))) + "."
            alp.append(rec(f"alp:{p}-{i}", now - pd.Timedelta(minutes=int(rng.integers(0, 15))),
                           words, ticker=ticker, body=body))
        for rid, published in ids.items():
            if rng.random() < 0.3:  # an edit: a new version of an earlier article
                alp.append(rec(rid, published, "Revised " + " ".join(rng.choice(WORDS, 4)),
                               body="Revised body " + " ".join(rng.choice(WORDS, 30)),
                               updated=now - pd.Timedelta(minutes=1)))
        ids.update({r.id: r.published_utc for r in alp if r.id.startswith(f"alp:{p}-")})
        sec = [rec(f"sec:{p}", now - pd.Timedelta(days=1), f"Apple 8-K earnings {p}", source="sec",
                   body="Revenue was 90.1 billion and EPS 1.46 " * 5)]
        polls.append((now, alp, sec))
    return polls


def test_rebuild_equals_incremental(tmp_path):
    rng = np.random.default_rng(7)
    env = Env(tmp_path)
    s = settings(tmp_path)
    polls = _random_polls(rng)
    alp = FakeSource("alpaca", [a for _, a, _ in polls])
    sec = FakeSource("sec", [x for _, _, x in polls])
    for now, _, _ in polls:
        out = env.poll(s, [alp, sec], now)
        assert "error" not in out["alpaca"] and "error" not in out["sec"]
    assert env.con.execute("select count(*) from docs where version > 1").fetchone()[0] > 0
    db2 = tmp_path / "rebuilt.duckdb"
    pipeline.rebuild(s, env.store, env.vstore, db2, REGISTRY)
    con2 = index.connect(db2)
    assert index.watermark(con2) == index.watermark(env.con)
    a, b = retriever(tmp_path, env.con, "a.sqlite"), retriever(tmp_path, con2, "b.sqlite")
    views = ("company", "event", "market", "analog")
    queries = ("Apple iPhone sales outlook", "Microsoft cloud revenue", "EPS beats guidance", "Revised outlook")
    cutoffs = [T0 + pd.Timedelta(minutes=m) for m in (-30, 0, 5, 10, 15, 20, 25, 60)] + [T0 + pd.Timedelta(days=40)]
    calls = [(str(rng.choice(["AAPL", "MSFT"])), cutoffs[i % len(cutoffs)], views[i % 4], queries[i % 4])
             for i in range(30)]
    n_items = 0
    for t, c, v, q in calls:
        x, y = a.search(t, c, v, q, k=20), b.search(t, c, v, q, k=20)
        assert json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)
        n_items += len(x["items"])
    assert n_items > 0
    with pytest.raises(FileExistsError):
        pipeline.rebuild(s, env.store, env.vstore, db2, REGISTRY)  # never overwrites an index


def test_backfill_uses_provider_time_and_separate_index(tmp_path):
    env = Env(tmp_path)
    s = settings(tmp_path)
    env.poll(s, [FakeSource("alpaca", [[rec("alp:1", T0 - pd.Timedelta(minutes=5), "Apple iPhone sales rise")]]),
                 FakeSource("sec", [[]])], T0)
    before, mark, n_batches = env.counts(), index.watermark(env.con), len(list(env.store.batches()))
    pub = pd.Timestamp("2018-03-01 14:00", tz="UTC")
    history = [rec("alp:h1", pub, "Apple record quarter iPhone", body="Apple reported a record quarter."),
               rec("alp:h2", pub + pd.Timedelta(days=1), "Microsoft cloud outlook", ticker="MSFT",
                   updated=pub + pd.Timedelta(days=3))]
    src = FakeSource("alpaca", [history])
    research_root, rdb = tmp_path / "research", tmp_path / "research.duckdb"
    pipeline.backfill(s, src, pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2018-12-31", tz="UTC"),
                      research_root, rdb, REGISTRY, StubEmbedder())
    assert env.counts() == before and index.watermark(env.con) == mark
    assert len(list(env.store.batches())) == n_batches and env.store.records(["alp:h1"]) == []
    assert [r.id for r in RawStore(research_root).records(["alp:h1", "alp:h2"])] == ["alp:h1", "alp:h2"]
    rcon = index.connect(rdb)
    assert index.check_schema(rcon)["index_kind"] == "research"
    got = dict(rcon.execute("select doc_id, available_at from docs").fetchall())
    assert pd.Timestamp(got["alp:h1"]) == pub                               # provider time, not fetch time
    assert pd.Timestamp(got["alp:h2"]) == pub + pd.Timedelta(days=3)        # an edit: from its updated_utc
    assert rcon.execute("select bool_and(backfilled) from docs").fetchone()[0]
    missing = rcon.execute("select count(*) from chunks where text_hash not in (select text_hash from vectors)")
    assert missing.fetchone()[0] == 0
    hits = retriever(tmp_path, rcon, "r.sqlite").retrieve("AAPL", pub + pd.Timedelta(hours=1), "company", "iPhone")
    assert [i["doc_id"] for i in hits] == ["alp:h1"]
    docs, tickers = pipeline.to_frames(RawStore(research_root).records(["alp:h1"]), REGISTRY)
    with pytest.raises(ValueError, match="live index"):
        index.append(rcon, docs, tickers, {}, T0 + pd.Timedelta(days=1))
    rcon.close()
    env.con.close()
    with pytest.raises(ValueError, match="live"):
        pipeline.backfill(s, FakeSource("alpaca", [history]), pub, pub, research_root, env.db, REGISTRY,
                          StubEmbedder())  # refuses to build over a live index
