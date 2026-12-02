"""Live appends, the watermark and the cache rule (spec §5.3, Task 9)."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from pitrag import corpus, index
from pitrag.entities import Registry
from pitrag.search import Retriever
from pitrag_fixtures import StubEmbedder, article, at

REGISTRY = Registry.from_mapping({"Tech": ["AAPL", "MSFT"]}, {"AAPL": "apple", "MSFT": "microsoft"})
ALLOWED = [("alpaca", "*")]
STUB = StubEmbedder()
WORDS = ("apple iphone sales rise fall outlook cut raise microsoft cloud revenue eps beats misses "
         "supplier china demand margin guidance record quarter analysts").split()
VIEWS = ("company", "event", "market", "analog")
QUERIES = ("Apple iPhone sales outlook", "Microsoft cloud revenue", "EPS beats guidance", "China demand supplier")


def frames(rows):
    news = pd.DataFrame(rows)
    for c in ("published_utc", "updated_utc", "eligible_at_utc", "edit_available_at"):
        news[c] = pd.to_datetime(news[c], utc=True)
    return corpus.documents(news)


def vectors(chunks) -> dict:
    return {h: STUB.encode(t) for h, t in zip(chunks.text_hash, chunks.text)}


def live(tmp_path, rows, name="live.duckdb"):
    docs, tickers = frames(rows)
    ch = corpus.chunks(docs)
    db = tmp_path / name
    index.build(docs, tickers, ch, db, kind="live", vectors=vectors(ch))
    return db, index.connect(db)


def retriever(tmp_path, con, cache="cache.sqlite", **kw):
    return Retriever(None, tmp_path / cache, None, REGISTRY, embedder=StubEmbedder(), allowed=ALLOWED, con=con, **kw)


def random_rows(rng, n, prefix, days):
    rows = []
    for i in range(n):
        words = rng.choice(WORDS, size=int(rng.integers(3, 7)))
        ticker = str(rng.choice(["AAPL", "MSFT"]))
        rows.append(article(f"{prefix}{i}", str(days[int(rng.integers(len(days)))].date()),
                            " ".join(words).capitalize(), ticker=ticker,
                            relevance=str(rng.choice(["headline", "lead", "context"])),
                            body=" ".join(rng.choice(WORDS, size=int(rng.integers(0, 40)))) + "."))
    return rows


def snapshot(items):
    return items  # every field of every item must stay the same


# -- T2: appending never changes a result at a cutoff at or before the watermark --

@pytest.mark.parametrize("seed", range(20))
def test_append_does_not_change_past_results(tmp_path, seed):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2022-01-03", "2022-01-14", freq="D")
    rows = random_rows(rng, 12, "d", days)
    db, con = live(tmp_path, rows)
    mark = index.watermark(con)
    lo = at("2022-01-02").value
    cutoffs = [pd.Timestamp(int(x), tz="UTC") for x in rng.integers(lo, mark.value + 1, 4)] + [mark]
    calls = [(c, str(rng.choice(VIEWS)), str(rng.choice(QUERIES))) for c in cutoffs]
    before = [snapshot(retriever(tmp_path, con, "c1.sqlite").retrieve("AAPL", c, v, q, k=20)) for c, v, q in calls]

    new = random_rows(rng, int(rng.integers(1, 6)), "n", days)            # any publication time: backfill too
    edited = [r for r in rows if rng.random() < 0.4]
    edits = [article(r["article_id"], str(days[int(rng.integers(len(days)))].date()), r["headline"] + " revised",
                     ticker=r["ticker"], body="Revised: " + r["body"]) for r in edited]
    docs, tickers = frames(new + edits)
    docs["version"] = np.where(docs.doc_id.isin([r["article_id"] for r in edited]), 2, 1)
    indexed_at = mark + pd.Timedelta(minutes=int(rng.integers(1, 5000)))
    ch = corpus.chunks(docs)
    assert index.append(con, docs, tickers, vectors(ch), indexed_at=indexed_at) == len(ch)
    assert con.execute("select min(eff_at) from chunks where indexed_at is not null").fetchone()[0] > mark

    after = [snapshot(retriever(tmp_path, con, "c2.sqlite").retrieve("AAPL", c, v, q, k=20)) for c, v, q in calls]
    assert after == before
    if edits:  # once its eff_at has passed, the edit replaces the original
        late = indexed_at + pd.Timedelta(days=30)
        ids = {i["doc_id"]: i["version"] for i in
               retriever(tmp_path, con, "c3.sqlite").retrieve("AAPL", late, "company", "revised", k=50)}
        assert all(v == 2 for d, v in ids.items() if d in {e["article_id"] for e in edits})


# -- append refuses anything that could rewrite the past or expose an unembedded chunk --

def counts(con):
    return [con.execute(f"select count(*) from {t}").fetchone()[0] for t in ("docs", "chunks", "postings", "vectors")]


def test_append_refuses_missing_vectors_and_past_time(tmp_path):
    db, con = live(tmp_path, [article("a1", "2022-01-03", "Apple iPhone sales rise", body="Apple sold more. " * 5)])
    mark = index.watermark(con)
    assert mark == at("2022-01-03")
    docs, tickers = frames([article("a2", "2022-01-04", "Apple outlook raised", body="Apple raised it. " * 5)])
    ch = corpus.chunks(docs)
    vecs = vectors(ch)
    start = counts(con)

    partial = dict(list(vecs.items())[:-1])
    with pytest.raises(ValueError, match="vector"):
        index.append(con, docs, tickers, partial, indexed_at=at("2022-01-04"))
    assert counts(con) == start  # nothing written, not even the vectors that were given
    for late in (mark, mark - pd.Timedelta(hours=1)):
        with pytest.raises(ValueError, match="watermark"):
            index.append(con, docs, tickers, vecs, indexed_at=late)
    assert counts(con) == start

    assert index.append(con, docs, tickers, vecs, indexed_at=at("2022-01-04")) == len(ch)
    with pytest.raises(ValueError, match="already"):  # (doc_id, version) is never rewritten
        index.append(con, docs, tickers, vecs, indexed_at=at("2022-01-05"))
    # a text whose vector is already stored needs none passed in
    same = frames([article("a3", "2022-01-04", "Apple outlook raised", body="")])
    assert index.append(con, same[0], same[1], {}, indexed_at=at("2022-01-05")) == 1
    got = con.execute("select indexed_at, eff_at from chunks where doc_id = 'a2'").fetchall()
    assert got == [(at("2022-01-04"), at("2022-01-04"))] * 2

    edit = frames([article("a1", "2022-01-05", "Apple iPhone sales fall", body="Apple sold less. " * 5)])
    edit[0]["version"] = 2
    ech = corpus.chunks(edit[0])
    assert set(ech.chunk_id) == {"a1@v2#h", "a1@v2#b0"} and set(corpus.chunks(docs).chunk_id) == {"a2#h", "a2#b0"}
    index.append(con, edit[0], edit[1], vectors(ech), indexed_at=at("2022-01-06"))
    assert con.execute("select version, count(*) from chunks where doc_id = 'a1' group by 1 order by 1").fetchall() \
        == [(1, 2), (2, 2)]
    lone = frames([article("a1", "2022-01-07", "Microsoft cloud deal signed", body="Totally unrelated text. " * 5)])
    lone[0]["version"] = 3
    index.append(con, lone[0], lone[1], vectors(corpus.chunks(lone[0])), indexed_at=at("2022-01-07"))
    assert con.execute("select cluster_id from docs where doc_id = 'a1' and version = 3").fetchone()[0] == "a1@v3"
    con.close()

    research = tmp_path / "research.duckdb"
    rdocs, rtickers = frames([article("r1", "2022-01-03", "Apple iPhone sales rise")])
    index.build(rdocs, rtickers, corpus.chunks(rdocs), research)
    rcon = index.connect(research)
    with pytest.raises(ValueError, match="live"):
        index.append(rcon, docs, tickers, vecs, indexed_at=at("2022-01-04"))


def test_watermark_is_monotonic(tmp_path):
    db, con = live(tmp_path, [article("a1", "2022-01-03", "Apple iPhone sales rise")])
    index.set_watermark(con, at("2022-01-05"))
    assert index.watermark(con) == at("2022-01-05")
    index.set_watermark(con, at("2022-01-05"))  # idempotent
    with pytest.raises(ValueError, match="watermark"):
        index.set_watermark(con, at("2022-01-04"))
    assert index.watermark(con) == at("2022-01-05")
    docs, tickers = frames([article("a2", "2022-01-04", "Apple outlook raised")])
    with pytest.raises(ValueError, match="watermark"):  # nothing at or before the watermark ever enters
        index.append(con, docs, tickers, vectors(corpus.chunks(docs)), indexed_at=at("2022-01-05"))


def test_live_index_never_holds_an_unembedded_chunk(tmp_path):
    docs, tickers = frames([article("a1", "2022-01-03", "Apple iPhone sales rise", body="Apple sold more. " * 5)])
    ch = corpus.chunks(docs)
    partial = dict(list(vectors(ch).items())[:-1])
    db = tmp_path / "live.duckdb"
    with pytest.raises(ValueError, match="vector"):
        index.build(docs, tickers, ch, db, kind="live", vectors=partial)
    con = index.connect(db)
    with pytest.raises(index.SchemaError):  # nothing usable was written
        index.check_schema(con)
    assert con.execute("select count(*) from vectors").fetchone()[0] == 0
    con.close()
    index.build(docs, tickers, ch, db, kind="live", vectors=vectors(ch))
    more = frames([article("a2", "2022-01-04", "Apple outlook raised", body="")])
    with pytest.raises(ValueError, match="vector"):  # a rebuild missing a vector leaves the old index intact
        index.build(*more, corpus.chunks(more[0]), db, kind="live")
    con = index.connect(db)
    assert con.execute("select distinct doc_id from docs").fetchall() == [("a1",)]
    con.close()
    with pytest.raises(ValueError, match="live"):  # vectors added later would expose old chunks
        index.embed(db)
    research = tmp_path / "research.duckdb"
    index.build(docs, tickers, ch, research, vectors=partial)  # a research index may be embedded later
    assert index.connect(research, read_only=True).execute("select count(*) from vectors").fetchone()[0] == 1


# -- the cache holds only results that can never change --

def test_cutoff_after_watermark_not_cached(tmp_path):
    db, con = live(tmp_path, [article("a1", "2022-01-03", "Apple iPhone sales rise", body="Apple sold more. " * 5)])
    r = retriever(tmp_path, con, cache_salt="cfg")
    rows = lambda: sqlite3.connect(tmp_path / "cache.sqlite").execute("select count(*) from results").fetchone()[0]
    after = r.search("AAPL", at("2022-01-05"), "company", "Apple iPhone sales", k=5)
    assert after["complete"] is False and [i["doc_id"] for i in after["items"]] == ["a1"]
    assert rows() == 0
    done = r.search("AAPL", at("2022-01-03"), "company", "Apple iPhone sales", k=5)
    assert done["complete"] is True and rows() == 1
    assert r.retrieve("AAPL", at("2022-01-03"), "company", "Apple iPhone sales", k=5) == done["items"]

    index.set_watermark(con, at("2022-01-05"))  # read at call time: the same call is now complete and cached
    again = r.search("AAPL", at("2022-01-05"), "company", "Apple iPhone sales", k=5)
    assert again["complete"] is True and again["items"] == after["items"] and rows() == 2
    other = retriever(tmp_path, con, cache_salt="other config")  # the salt separates configurations
    other.search("AAPL", at("2022-01-03"), "company", "Apple iPhone sales", k=5)
    assert rows() == 3
    assert con.execute("select 1").fetchone() == (1,)  # the caller's connection is left open


def test_allowlist_is_part_of_the_cache_key(tmp_path):
    db, con = live(tmp_path, [article("ok", "2022-01-03", "Apple EPS beats"),
                              article("no", "2022-01-03", "Apple EPS beats copy", source="scraped")])
    q = ("AAPL", at("2022-01-03"), "company", "Apple EPS beats")
    narrow = Retriever(None, tmp_path / "c.sqlite", None, REGISTRY, embedder=StubEmbedder(), allowed=["alpaca"], con=con)
    wide = Retriever(None, tmp_path / "c.sqlite", None, REGISTRY, embedder=StubEmbedder(),
                     allowed=[("scraped", "*"), "alpaca"], con=con)
    assert [i["doc_id"] for i in narrow.retrieve(*q, k=5)] == ["ok"]
    assert sorted(i["doc_id"] for i in wide.retrieve(*q, k=5)) == ["no", "ok"]
    assert [i["doc_id"] for i in narrow.retrieve(*q, k=5)] == ["ok"]  # its own entry, not wide's


def test_research_cache_follows_vectors_and_rebuilds(tmp_path):
    docs, tickers = frames([article("a1", "2022-01-03", "Apple iPhone sales rise", body="Apple sold more. " * 5),
                            article("a2", "2022-01-03", "Apple supplier news", body="Suppliers shipped. " * 5)])
    ch = corpus.chunks(docs)
    db = tmp_path / "research.duckdb"
    index.build(docs, tickers, ch, db)  # no vectors yet: keyword-only
    q = ("AAPL", at("2022-01-03"), "company", "Apple iPhone sales")

    def ask():
        r = Retriever(db, tmp_path / "c.sqlite", None, REGISTRY, embedder=StubEmbedder(), allowed=ALLOWED)
        out = r.search(*q, k=5)
        r.con.close()
        assert out["complete"]
        return [(i["chunk_id"], i["score"]) for i in out["items"]]

    keyword = ask()
    con = index.connect(db)
    con.executemany("insert into vectors values (?, ?)", [(h, v.tolist()) for h, v in vectors(ch).items()])
    con.close()
    dense = ask()
    assert dense != keyword  # embedding in place is not served the keyword-only entry
    rows = lambda: sqlite3.connect(tmp_path / "c.sqlite").execute("select count(*) from results").fetchone()[0]
    assert rows() == 2
    index.build(docs.iloc[:1], tickers, ch[ch.doc_id == "a1"], db)  # a rebuild with less in it
    assert [c for c, _ in ask()] != [c for c, _ in dense] and rows() == 3


# -- incremental templates and clusters equal the bulk build --

def test_incremental_clusters_match_bulk(tmp_path):
    rng = np.random.default_rng(7)
    days = pd.date_range("2022-01-03", "2022-02-10", freq="D")
    stories = ["Apple unveils new headset at developer conference", "Microsoft cloud revenue beats estimates again",
               "Apple iPhone demand in China slows sharply this quarter"]
    rows = []
    for i in range(60):
        day = str(days[int(rng.integers(len(days)))].date())
        kind = rng.random()
        if kind < 0.45:  # near-copies of a few stories, spread over weeks: clusters break after 7 days
            s = stories[int(rng.integers(len(stories)))]
            rows.append(article(f"s{i:02d}", day, s, body=f"{s}. Analysts were impressed. Copy {i % 3}."))
        elif kind < 0.7:  # templated headlines differ only in figures
            rows.append(article(f"t{i:02d}", day, f"Apple shares up {int(rng.integers(1, 9))}.{i}% premarket"))
        else:
            rows.append(article(f"o{i:02d}", day, " ".join(rng.choice(WORDS, size=6)).capitalize(),
                                body=" ".join(rng.choice(WORDS, size=30)) + "."))
    bulk, tickers = frames(rows)
    assert bulk.template.any() and (bulk.cluster_id != bulk.doc_id).any()
    cuts = sorted({0, *rng.integers(1, len(bulk), 5).tolist(), len(bulk)})
    first = bulk.iloc[:cuts[1]]
    db = tmp_path / "inc.duckdb"
    fch = corpus.chunks(first)
    index.build(first, tickers[tickers.doc_id.isin(first.doc_id)], fch, db, kind="live", vectors=vectors(fch))
    con = index.connect(db)
    for i, (a, b) in enumerate(zip(cuts[1:-1], cuts[2:])):
        batch = bulk.iloc[a:b].drop(columns=["template", "cluster_id"])
        got = corpus.incremental(con, batch)
        assert got.template.tolist() == bulk.iloc[a:b].template.tolist()
        assert got.cluster_id.tolist() == bulk.iloc[a:b].cluster_id.tolist()
        ch = corpus.chunks(got)
        index.append(con, batch, tickers[tickers.doc_id.isin(batch.doc_id)], vectors(ch),
                     indexed_at=at("2022-03-01") + pd.Timedelta(hours=i))
    stored = con.execute("select doc_id, template, cluster_id from docs order by available_at, doc_id").df()
    assert stored.doc_id.tolist() == bulk.doc_id.tolist()
    assert stored.template.tolist() == bulk.template.tolist()
    assert stored.cluster_id.tolist() == bulk.cluster_id.tolist()
