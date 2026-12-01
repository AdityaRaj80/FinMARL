"""Index schema (spec §5.3): effective availability, document versions, provider and watermark."""
import duckdb
import pandas as pd
import pytest

from pitrag import index
from pitrag.finance import filings
from pitrag_fixtures import StubEmbedder, article, at, build

ROWS = [
    article("a1", "2022-01-03", "Apple reports record iPhone sales", body="Apple said iPhone sales rose. " * 5),
    article("a2", "2022-01-04", "Apple EPS $1.20 beats", body="Apple posted EPS of $1.20 for the quarter."),
    article("f1", "2022-01-05", "Microsoft cloud revenue grows", ticker="MSFT", source="fnspid", publisher="Reuters"),
]


def test_bulk_build_eff_equals_available(tmp_path):
    con = index.connect(build(tmp_path, ROWS), read_only=True)
    rows = con.execute("select available_at, indexed_at, eff_at, version from chunks").fetchall()
    assert rows and all(eff == avail and idx is None and v == 1 for avail, idx, eff, v in rows)
    assert con.execute("""select count(*) from postings p join chunks c using (cid)
                          where p.eff_at is distinct from c.eff_at""").fetchone()[0] == 0
    docs = dict(con.execute("select doc_id, provider from docs").fetchall())
    assert docs == {"a1": "benzinga", "a2": "benzinga", "f1": "*"}
    assert con.execute("select bool_and(version = 1 and not backfilled and fetched_at is null) from docs").fetchone()[0]
    types = dict(con.execute("select column_name, data_type from information_schema.columns "
                             "where table_name in ('chunks', 'docs') and column_name in "
                             "('eff_at', 'indexed_at', 'fetched_at')").fetchall())
    assert set(types.values()) == {"TIMESTAMP WITH TIME ZONE"}


def test_bulk_watermark_is_max_available(tmp_path):
    con = index.connect(build(tmp_path, ROWS), read_only=True)
    meta = dict(con.execute("select key, value from meta").fetchall())
    assert meta["index_kind"] == "research"
    assert pd.Timestamp(meta["watermark"]) == at("2022-01-05")
    assert meta["watermark"] == at("2022-01-05").isoformat()


def test_version_primary_key_rejects_duplicates(tmp_path):
    con = index.connect(build(tmp_path, ROWS))
    with pytest.raises(duckdb.ConstraintException):
        con.execute("insert into docs select * from docs where doc_id = 'a1'")
    con.execute("insert into docs by name select * replace (2 as version) from docs where doc_id = 'a1'")
    assert con.execute("select list(version order by version) from docs where doc_id = 'a1'").fetchone()[0] == [1, 2]


def test_frame_supplied_columns_are_kept(tmp_path):
    f = pd.DataFrame({"ticker": ["AAPL"], "issuer": ["Apple"], "accession": ["0000320193-22-000006"],
                      "accepted": [at("2022-01-04", 16)], "available_at": [at("2022-01-04")],
                      "url": ["https://www.sec.gov/x"], "text": ["EPS of $1.20."]})
    docs, tickers, chunks = filings.filing_docs(f)
    index.build(docs, tickers, chunks, tmp_path / "f.duckdb", keep_body=True)
    con = index.connect(tmp_path / "f.duckdb", read_only=True)
    assert con.execute("select provider, version from docs").fetchall() == [("sec", 1)]
    docs = docs.assign(provider="custom", version=3, backfilled=True)
    index.build(docs, tickers, chunks, tmp_path / "g.duckdb", kind="live",
                vectors={h: StubEmbedder().encode(t) for h, t in zip(chunks.text_hash, chunks.text)})
    con = index.connect(tmp_path / "g.duckdb", read_only=True)
    assert con.execute("select provider, version, backfilled from docs").fetchall() == [("custom", 3, True)]
    assert con.execute("select distinct version from chunks").fetchall() == [(3,)]
    assert con.execute("select value from meta where key = 'index_kind'").fetchone()[0] == "live"


def test_build_rejects_unknown_kind(tmp_path):
    with pytest.raises(ValueError, match="kind"):
        index.build(None, None, None, tmp_path / "x.duckdb", kind="other")
    assert not (tmp_path / "x.duckdb").exists()


def test_old_schema_index_is_refused(tmp_path):
    db = tmp_path / "old.duckdb"
    con = index.connect(db)
    con.execute("create table meta as select * from (values ('built_at', 'x'), ('embed_model', ?)) m(key, value)",
                [index.MODEL])
    con.close()
    con = index.connect(db, read_only=True)
    with pytest.raises(index.SchemaError, match="rebuild"):
        index.check_schema(con)


def test_retriever_refuses_old_schema_index(tmp_path):
    from pitrag.entities import Registry
    from pitrag.search import Retriever
    db = build(tmp_path, ROWS)
    con = index.connect(db)
    con.execute("delete from meta where key in ('index_kind', 'schema')")
    con.close()
    with pytest.raises(index.SchemaError, match="rebuild"):
        Retriever(db, tmp_path / "c.sqlite", None, Registry.from_mapping({"Tech": ["AAPL"]}, {"AAPL": "apple"}),
                  allowed=["alpaca"])


def test_indexed_at_sets_eff_at_and_postings_follow(tmp_path):
    from pitrag import corpus
    news = pd.DataFrame(ROWS)
    for c in ("published_utc", "updated_utc", "eligible_at_utc", "edit_available_at"):
        news[c] = pd.to_datetime(news[c], utc=True)
    docs, tickers = corpus.documents(news)
    chunks = corpus.chunks(docs)
    chunks["indexed_at"] = pd.Series(pd.NaT, index=chunks.index, dtype="datetime64[ns, UTC]")
    chunks.loc[chunks.doc_id == "a1", "indexed_at"] = at("2022-01-08")      # later than available_at
    chunks.loc[chunks.doc_id == "a2", "indexed_at"] = at("2022-01-04", 9)   # earlier than available_at
    index.build(docs, tickers, chunks, tmp_path / "i.duckdb")
    con = index.connect(tmp_path / "i.duckdb", read_only=True)
    eff = dict(con.execute("select doc_id, any_value(eff_at) from chunks group by doc_id").fetchall())
    assert eff == {"a1": at("2022-01-08"), "a2": at("2022-01-04"), "f1": at("2022-01-05")}
    assert con.execute("select count(*) from chunks where doc_id = 'a2' and indexed_at < available_at").fetchone()[0] > 0
    assert con.execute("""select count(*) from postings p join chunks c using (cid)
                          where p.eff_at is distinct from c.eff_at""").fetchone()[0] == 0
    assert con.execute("select count(distinct eff_at) from postings where cid in "
                       "(select cid from chunks where doc_id = 'a1')").fetchone()[0] == 1
