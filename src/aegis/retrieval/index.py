"""DuckDB index for point-in-time retrieval (docs/RAG.md §4).

Postings carry no corpus statistics: document frequency and average length are
computed at query time from chunks available at the cutoff (H2). Vectors are
keyed by chunk text hash, so rebuilding chunks keeps every unchanged embedding.
"""
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from aegis.data import ROOT

RAG = ROOT / "data" / "rag"
DB = RAG / "aegis_rag.duckdb"
MODEL = "BAAI/bge-base-en-v1.5"   # bake-off winner on 2016-22 earnings events (docs/RAG.md)
DIM = 768
TOKEN_RE = r"[a-z0-9]+(?:\.[0-9]+)?"  # tickers, years and figures like 4.2 stay searchable
STOPWORDS = sorted(set("""a an and are as at be been but by for from has have he her his i if in into is it its
of on or our she so than that the their them then there these they this to was we were what when which who
will with would you your not no do does did can could should may might also about after before over under
up down out more most other some such only own same very just new said says""".split()))


def utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def connect(db: Path = DB, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db), read_only=read_only)
    con.execute("set TimeZone = 'UTC'")
    return con


def build(docs, tickers, chunks, db: Path = DB, keep_body: bool = False) -> None:
    """(Re)build every table except `vectors`, which is kept and only ever added to.

    News bodies are dropped (the chunks hold them); filings keep theirs for verify().
    """
    con = connect(db)
    con.register("d", docs if keep_body else docs.drop(columns=["body"], errors="ignore"))
    con.register("t", tickers)
    con.register("c", chunks)
    con.execute("create or replace table docs as select * from d")
    con.execute("create or replace table doc_tickers as select * from t")
    # cid follows availability order, so "available at the cutoff" == "cid <= cutoff_cid"
    con.execute("""create or replace table chunks as
        select row_number() over (order by available_at, chunk_id)::integer as cid, *
        from c order by available_at, chunk_id""")
    con.execute("create or replace table stopwords as select unnest(?) as term", [STOPWORDS])
    con.execute(f"""create or replace table postings as
        with toks as (select cid, unnest(regexp_extract_all(lower(text), '{TOKEN_RE}')) as term from chunks)
        select term, cid, count(*)::smallint as tf from toks
        where length(term) >= 2 and term not in (select term from stopwords)
        group by term, cid order by term, cid""")
    # n_terms counts exactly the tokens the postings keep, so BM25 lengths are consistent
    con.execute("""create or replace table chunks as
        select c.*, coalesce(l.n, 0)::integer as n_terms
        from chunks c left join (select cid, sum(tf) as n from postings group by cid) l using (cid) order by cid""")
    con.execute(f"create table if not exists vectors (text_hash varchar primary key, vec float[{DIM}])")
    con.execute("create or replace table meta as select * from (values ('built_at', ?), ('embed_model', ?)) m(key, value)",
                [time.strftime("%Y-%m-%dT%H:%M:%S"), MODEL])
    con.close()


def import_vectors(old_db: Path, db: Path = DB) -> int:
    """Copy vectors from an older index built with the same model, matched on identical chunk text."""
    con = connect(db)
    con.execute(f"attach '{old_db}' as old (read_only)")
    model = con.execute("select value from old.meta where key = 'embed_model'").fetchone()
    if not model or model[0] != MODEL:
        raise SystemExit(f"{old_db} holds {model} vectors, not {MODEL}")
    before = con.execute("select count(*) from vectors").fetchone()[0]
    con.execute("""insert or ignore into vectors
        select distinct on (h) h, vec from (
            select sha1(o.text) as h, e.vec from old.chunks o join old.embeddings e using (cid)) x
        where h in (select text_hash from chunks)""")
    n = con.execute("select count(*) from vectors").fetchone()[0] - before
    con.close()
    return n


def embed(db: Path = DB, batch: int = 128) -> None:
    """Embed every chunk text that has no vector yet. Safe to stop and rerun."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=device)
    if device == "cuda":
        model.half()
    con = connect(db)
    todo = con.execute("""select text_hash, any_value(text) from chunks
        where text_hash not in (select text_hash from vectors) group by 1
        order by length(any_value(text)), 1""").fetchall()  # similar lengths per batch = less padding
    print(f"{len(todo):,} texts to embed with {MODEL} on {device}", flush=True)
    t, step = time.time(), batch * 40
    for s in range(0, len(todo), step):
        part = todo[s:s + step]
        vecs = model.encode([x[1] for x in part], batch_size=batch, normalize_embeddings=True,
                            convert_to_numpy=True).astype(np.float32)
        con.register("b", pa.table({"h": [h for h, _ in part],
                                    "vec": pa.FixedSizeListArray.from_arrays(pa.array(vecs.ravel()), DIM)}))
        con.execute(f"insert or ignore into vectors select h, vec::float[{DIM}] from b")
        con.unregister("b")
        done = s + len(part)
        print(f"  {done:,}/{len(todo):,}  {done / (time.time() - t):.0f}/s", flush=True)
    con.close()
