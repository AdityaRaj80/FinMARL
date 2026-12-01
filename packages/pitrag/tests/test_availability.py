"""Retrieval filters on effective availability (eff_at) and collapses document versions (spec §5.3, Task 8)."""
import json

import pandas as pd
import pytest

from pitrag import corpus, index
from pitrag.entities import Registry
from pitrag.finance import filings
from pitrag.search import Retriever
from pitrag_fixtures import StubEmbedder, article, at, build

REGISTRY = Registry.from_mapping({"Tech": ["AAPL", "MSFT"]}, {"AAPL": "apple", "MSFT": "microsoft"})
ALLOWED = [("alpaca", "*")]
SEC = pd.Timedelta(seconds=1)


def retriever(tmp_path, db, name="cache.sqlite"):
    return Retriever(db, tmp_path / name, None, REGISTRY, embedder=StubEmbedder(), allowed=ALLOWED)


def frames(rows):
    news = pd.DataFrame(rows)
    for c in ("published_utc", "updated_utc", "eligible_at_utc", "edit_available_at"):
        news[c] = pd.to_datetime(news[c], utc=True)
    docs, tickers = corpus.documents(news)
    return docs, tickers, corpus.chunks(docs)


def finish(tmp_path, docs, tickers, chunks, name="rag.duckdb", kind="research", unembedded=()):
    """Build the index and add stub vectors for every chunk except those in `unembedded` (chunk ids)."""
    db = tmp_path / name
    index.build(docs, tickers, chunks, db, kind=kind)
    con = index.connect(db)
    stub = StubEmbedder()
    con.executemany("insert or ignore into vectors values (?, ?)",
                    [(h, stub.encode(t).tolist())
                     for h, t, c in zip(chunks.text_hash, chunks.text, chunks.chunk_id) if c not in unembedded])
    con.close()
    return db


def ids(items):
    return [i["doc_id"] for i in items]


# -- T3: a chunk is searchable only once its row and its vector are committed together --

UNEMBEDDED = [article("v1", "2022-01-03", "Apple iPhone sales rise", body=""),
              article("n1", "2022-01-03", "Apple iPhone sales rise in China", body="")]


def test_unembedded_chunk_not_retrieved_from_live_index(tmp_path):
    docs, tickers, chunks = frames(UNEMBEDDED)
    db = finish(tmp_path, docs, tickers, chunks, kind="live", unembedded={"n1#h"})
    got = retriever(tmp_path, db).retrieve("AAPL", at("2022-01-05"), "company", "Apple iPhone sales China", k=20)
    assert ids(got) == ["v1"]
    research = finish(tmp_path, docs, tickers, chunks, name="research.duckdb", unembedded={"n1#h"})
    got = retriever(tmp_path, research, "c2.sqlite").retrieve("AAPL", at("2022-01-05"), "company",
                                                              "Apple iPhone sales China", k=20)
    assert set(ids(got)) == {"v1", "n1"}  # a research index keeps keyword-only chunks, as in Phase 1


@pytest.mark.xfail(strict=True, reason="append arrives in Task 9")
def test_unembedded_chunk_never_returned(tmp_path):
    docs, tickers, chunks = frames(UNEMBEDDED)
    chunks["indexed_at"] = pd.Series(pd.NaT, index=chunks.index, dtype="datetime64[ns, UTC]")
    db = finish(tmp_path, docs, tickers, chunks, kind="live", unembedded={"n1#h"})
    for cutoff in (at("2022-01-03"), at("2022-01-05"), at("2023-01-01")):
        got = retriever(tmp_path, db).retrieve("AAPL", cutoff, "company", "Apple iPhone sales China", k=20)
        assert "n1" not in ids(got)
    late = frames([article("n2", "2022-01-06", "Apple iPhone sales slow", body="")])
    con = index.connect(db)
    with pytest.raises(ValueError, match="vector"):
        index.append(con, late[0], late[1], {}, indexed_at=at("2022-01-06"))


# -- H3 live: an edit is a new version with its own availability --

def test_old_version_before_edit_new_after(tmp_path):
    t1, t2 = at("2022-01-04"), at("2022-01-06")
    v1 = frames([article("e1", "2022-01-04", "Apple outlook", body="Apple iPhone demand lifts its outlook. " * 3)])
    v2 = frames([article("e1", "2022-01-06", "Apple outlook cut", body="Apple cuts its outlook on weak demand. " * 3)])
    other = frames([article("o1", "2022-01-03", "Apple supplier update", body="")])
    docs = pd.concat([v1[0].assign(version=1), v2[0].assign(version=2), other[0]], ignore_index=True)
    docs["version"] = docs.version.fillna(1).astype(int)
    chunks = pd.concat([v1[2].assign(version=1), v2[2].assign(version=2), other[2].assign(version=1)],
                       ignore_index=True)
    tickers = pd.concat([v1[1], other[1]], ignore_index=True)
    db = finish(tmp_path, docs, tickers, chunks)
    r = retriever(tmp_path, db)
    q = "Apple iPhone demand outlook"  # matches v1 better, so a version leak would win the ranking
    for cutoff in (t1, t1 + pd.Timedelta(hours=5), t2 - SEC):
        got = [i for i in r.retrieve("AAPL", cutoff, "company", q, k=20) if i["doc_id"] == "e1"]
        assert [(i["version"], i["available_at"]) for i in got] == [(1, t1.isoformat())]
        assert "iPhone" in got[0]["text"]
    for cutoff in (t2, t2 + pd.Timedelta(days=3)):
        got = [i for i in r.retrieve("AAPL", cutoff, "company", q, k=20) if i["doc_id"] == "e1"]
        assert [(i["version"], i["available_at"]) for i in got] == [(2, t2.isoformat())]
        assert "iPhone" not in got[0]["text"]
    # both versions stay in the index; retrieval picks one per cutoff
    con = index.connect(db, read_only=True)
    assert con.execute("select count(distinct version) from chunks where doc_id = 'e1'").fetchone()[0] == 2


def test_analog_collapses_to_the_latest_version_at_the_cutoff(tmp_path):
    """v2 is too recent for the analog window, but it is the version live at the cutoff: v1 must not appear."""
    v1 = frames([article("e1", "2022-01-04", "Apple outlook", body="Apple iPhone demand lifts its outlook. " * 3)])
    v2 = frames([article("e1", "2022-03-01", "Apple outlook cut", body="Apple cuts its outlook on weak demand. " * 3)])
    docs = pd.concat([v1[0].assign(version=1), v2[0].assign(version=2)], ignore_index=True)
    chunks = pd.concat([v1[2].assign(version=1), v2[2].assign(version=2)], ignore_index=True)
    db = finish(tmp_path, docs, v1[1], chunks)
    r = retriever(tmp_path, db)
    assert ids(r.retrieve("AAPL", at("2022-02-20"), "analog", "Apple iPhone outlook", k=20)) == ["e1"]
    assert ids(r.retrieve("AAPL", at("2022-03-05"), "analog", "Apple iPhone outlook", k=20)) == []


# -- eff_at: indexed_at later than available_at delays a chunk; earlier changes nothing --

def late_indexed(tmp_path, name="late.duckdb"):
    rows = [article("a1", "2022-01-03", "Apple reports record iPhone sales", body="Apple said iPhone sales rose. " * 5),
            article("a2", "2022-01-04", "Apple EPS $1.20 beats", body="Apple posted EPS of $1.20 for the quarter."),
            article("z1", "2022-01-04", "Apple iPhone sales slump", body="")]
    docs, tickers, chunks = frames(rows)
    chunks["indexed_at"] = pd.Series(pd.NaT, index=chunks.index, dtype="datetime64[ns, UTC]")
    chunks.loc[chunks.doc_id == "z1", "indexed_at"] = at("2022-01-07")          # later: eff_at = indexed_at
    chunks.loc[chunks.doc_id == "a2", "indexed_at"] = at("2022-01-04", 9)       # earlier: eff_at = available_at
    return finish(tmp_path, docs, tickers, chunks, name=name), rows


def test_late_indexed_chunk_waits_for_indexed_at(tmp_path):
    db, _ = late_indexed(tmp_path)
    r = retriever(tmp_path, db)
    q = "Apple iPhone sales slump EPS"
    for cutoff in (at("2022-01-04"), at("2022-01-05"), at("2022-01-07") - SEC):
        got = r.retrieve("AAPL", cutoff, "company", q, k=20)
        assert "z1" not in ids(got) and "a2" in ids(got)
        assert all(pd.Timestamp(i["eff_at"]) <= cutoff for i in got)
    got = r.retrieve("AAPL", at("2022-01-07"), "company", q, k=20)
    z1 = [i for i in got if i["doc_id"] == "z1"]
    assert z1 and z1[0]["eff_at"] == at("2022-01-07").isoformat()
    assert z1[0]["available_at"] == at("2022-01-04").isoformat()
    assert {i["provider"] for i in got} == {"benzinga"} and {i["version"] for i in got} == {1}


def test_late_indexed_chunk_does_not_change_earlier_scores(tmp_path):
    db, rows = late_indexed(tmp_path)
    docs, tickers, chunks = frames([r for r in rows if r["article_id"] != "z1"])
    without = finish(tmp_path, docs, tickers, chunks, name="without.duckdb")
    q = ("AAPL", at("2022-01-05"), "company", "Apple iPhone sales slump EPS")
    a = retriever(tmp_path, without, "c1.sqlite").retrieve(*q, k=20)
    b = retriever(tmp_path, db, "c2.sqlite").retrieve(*q, k=20)
    assert [(i["chunk_id"], i["score"]) for i in a] == [(i["chunk_id"], i["score"]) for i in b]


def test_final_guard_checks_eff_at(tmp_path, monkeypatch):
    db, _ = late_indexed(tmp_path)
    r = retriever(tmp_path, db)
    everything = r.con.execute("select cid from chunks").to_arrow_table()
    monkeypatch.setattr(r, "_candidates", lambda *a, **k: everything)  # simulate a candidate filter bug
    with pytest.raises(RuntimeError, match="point-in-time violation"):
        r.retrieve("AAPL", at("2022-01-05"), "company", "Apple iPhone sales slump", k=20)


def test_filing_lookup_uses_eff_at(tmp_path):
    f = pd.DataFrame({"ticker": ["AAPL"], "issuer": ["Apple"], "accession": ["0000320193-22-000006"],
                      "accepted": [at("2022-01-04", 16)], "available_at": [at("2022-01-04")],
                      "url": ["https://www.sec.gov/x"], "text": ["Apple EPS of $1.20 for the quarter."]})
    docs, tickers, chunks = filings.filing_docs(f)
    chunks["indexed_at"] = at("2022-01-06")
    index.build(docs, tickers, chunks, tmp_path / "f.duckdb", keep_body=True)
    item = {"numbers": [{"metric": "eps", "value": 1.20, "unit": ""}], "conflicts": []}
    assert filings.verify([item], "AAPL", at("2022-01-05"), tmp_path / "f.duckdb") == {}
    assert item["verification"] == {"status": "no_filing"}
    used = filings.verify([item], "AAPL", at("2022-01-06"), tmp_path / "f.duckdb")
    assert used["doc_id"] == "sec:0000320193-22-000006" and item["verification"]["status"] == "verified"


# -- the eff_at filter gives exactly the Phase 1 (cid <= cut) results on the R0 fixture --

R0 = [
    article("a1", "2022-01-03", "Apple reports record iPhone sales", body="Apple said iPhone sales rose. " * 5),
    article("a2", "2022-01-04", "Apple EPS $1.20 beats", body="Apple posted EPS of $1.20 for the quarter."),
    article("a3", "2022-01-05", "Microsoft cloud revenue grows", ticker="MSFT"),
    article("a4", "2022-01-05", "Apple supplier news roundup", relevance="context"),
    article("f1", "2022-01-10", "Apple EPS $9.99 shock future", body="Apple EPS of $9.99."),
]
CUTOFFS = [at("2022-01-02"), at("2022-01-03") - SEC, at("2022-01-03"), at("2022-01-04"), at("2022-01-05") - SEC,
           at("2022-01-05"), at("2022-01-07"), at("2022-01-10") - SEC, at("2022-01-10"), at("2022-01-12")]
R0_QUERY = "Apple EPS iPhone sales cloud supplier future shock"
# captured from the cid <= cut implementation (commit ca6d186) before the switch to eff_at
PHASE1 = json.loads("""{
"2022-01-02T22:00:00+00:00|company": [], "2022-01-02T22:00:00+00:00|event": [],
"2022-01-02T22:00:00+00:00|market": [], "2022-01-02T22:00:00+00:00|analog": [],
"2022-01-03T21:59:59+00:00|company": [], "2022-01-03T21:59:59+00:00|event": [],
"2022-01-03T21:59:59+00:00|market": [], "2022-01-03T21:59:59+00:00|analog": [],
"2022-01-03T22:00:00+00:00|company": [["a1#b0", 0.032786885]],
"2022-01-03T22:00:00+00:00|event": [["a1#b0", 0.032786885]],
"2022-01-03T22:00:00+00:00|market": [], "2022-01-03T22:00:00+00:00|analog": [],
"2022-01-04T22:00:00+00:00|company": [["a1#b0", 0.032786885], ["a2#h", 0.032002048]],
"2022-01-04T22:00:00+00:00|event": [["a1#b0", 0.032786885], ["a2#h", 0.032002048]],
"2022-01-04T22:00:00+00:00|market": [], "2022-01-04T22:00:00+00:00|analog": [],
"2022-01-05T21:59:59+00:00|company": [["a1#b0", 0.032786885], ["a2#h", 0.032002048]],
"2022-01-05T21:59:59+00:00|event": [["a1#b0", 0.032786885], ["a2#h", 0.032002048]],
"2022-01-05T21:59:59+00:00|market": [], "2022-01-05T21:59:59+00:00|analog": [],
"2022-01-05T22:00:00+00:00|company": [["a1#b0", 0.032786885], ["a2#h", 0.031746032]],
"2022-01-05T22:00:00+00:00|event": [["a1#b0", 0.032786885], ["a2#h", 0.031746032]],
"2022-01-05T22:00:00+00:00|market": [["a4#h", 0.032786885], ["a3#h", 0.032258065]],
"2022-01-05T22:00:00+00:00|analog": [],
"2022-01-07T22:00:00+00:00|company": [["a1#b0", 0.032786885], ["a2#h", 0.031746032]],
"2022-01-07T22:00:00+00:00|event": [],
"2022-01-07T22:00:00+00:00|market": [["a4#h", 0.032786885], ["a3#h", 0.032258065]],
"2022-01-07T22:00:00+00:00|analog": [],
"2022-01-10T21:59:59+00:00|company": [["a1#b0", 0.032786885], ["a2#h", 0.031746032]],
"2022-01-10T21:59:59+00:00|event": [],
"2022-01-10T21:59:59+00:00|market": [["a4#h", 0.032786885], ["a3#h", 0.032258065]],
"2022-01-10T21:59:59+00:00|analog": [],
"2022-01-10T22:00:00+00:00|company": [["f1#h", 0.032522475], ["a1#b0", 0.032522475], ["a2#h", 0.03125]],
"2022-01-10T22:00:00+00:00|event": [["f1#h", 0.032786885]],
"2022-01-10T22:00:00+00:00|market": [["a4#h", 0.032786885], ["a3#h", 0.032258065]],
"2022-01-10T22:00:00+00:00|analog": [],
"2022-01-12T22:00:00+00:00|company": [["f1#h", 0.032522475], ["a1#b0", 0.032522475], ["a2#h", 0.03125]],
"2022-01-12T22:00:00+00:00|event": [["f1#h", 0.032786885]],
"2022-01-12T22:00:00+00:00|market": [], "2022-01-12T22:00:00+00:00|analog": []
}""")


def test_same_results_as_cid_shortcut_on_fixture(tmp_path):
    r = retriever(tmp_path, build(tmp_path, R0))
    got = {}
    for c in CUTOFFS:
        for v in ("company", "event", "market", "analog"):
            items = r.retrieve("AAPL", c, v, R0_QUERY, k=20)
            assert all(i["eff_at"] == i["available_at"] and i["version"] == 1 for i in items)
            got[f"{c.isoformat()}|{v}"] = [[i["chunk_id"], i["score"]] for i in items]
    assert got == PHASE1
