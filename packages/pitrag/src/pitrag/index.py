"""DuckDB index for point-in-time retrieval (docs/RAG.md §4, spec §5.3).

Postings carry no corpus statistics: document frequency and average length are
computed at query time from chunks available at the cutoff (H2). Vectors are
keyed by chunk text hash, so rebuilding chunks keeps every unchanged embedding.

Schema 2: documents are versioned (primary key doc_id, version) and carry their
provider; a chunk's effective availability is
eff_at = greatest(available_at, coalesce(indexed_at, available_at)), copied onto
postings so BM25 statistics filter without a join. cid is insertion order, kept
for tie-breaks. meta holds the watermark (latest availability covered) and the
index kind. An index without meta.index_kind predates schema 2: check_schema()
refuses it and asks for a rebuild rather than misreading it.
"""
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from .corpus import versioned

MODEL = "BAAI/bge-base-en-v1.5"   # bake-off winner on 2016-22 earnings events (docs/RAG.md)
DIM = 768
TOKEN_RE = r"[a-z0-9]+(?:\.[0-9]+)?"  # tickers, years and figures like 4.2 stay searchable
STOPWORDS = sorted(set("""a an and are as at be been but by for from has have he her his i if in into is it its
of on or our she so than that the their them then there these they this to was we were what when which who
will with would you your not no do does did can could should may might also about after before over under
up down out more most other some such only own same very just new said says""".split()))

SCHEMA = "2"
KINDS = ("research", "live")


class SchemaError(RuntimeError):
    """The index was built with another schema and must be rebuilt."""


def utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def connect(db: Path, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db), read_only=read_only)
    con.execute("set TimeZone = 'UTC'")
    return con


def check_schema(con: duckdb.DuckDBPyConnection) -> dict:
    """Return the index's meta, or raise SchemaError for an index built with an older schema."""
    try:
        meta = dict(con.execute("select key, value from meta").fetchall())
    except duckdb.CatalogException:
        meta = {}
    if "index_kind" not in meta or meta.get("schema") != SCHEMA:
        raise SchemaError(f"index schema {meta.get('schema', '1 (no meta.index_kind)')} is not {SCHEMA}: "
                          "rebuild it with pitrag.index.build (scripts/build_rag.py for AEGIS)")
    return meta


def build(docs, tickers, chunks, db: Path, keep_body: bool = False, kind: str = "research") -> None:
    """(Re)build every table except `vectors`, which is kept and only ever added to.

    News bodies are dropped (the chunks hold them); filings keep theirs for verify().
    Columns the frames lack get bulk defaults: version 1, provider from corpus.versioned(),
    not backfilled, no fetched_at, no indexed_at (so eff_at == available_at).
    """
    if kind not in KINDS:
        raise ValueError(f"index kind must be one of {KINDS}, not {kind!r}")
    docs = versioned(docs)
    chunks = chunks.copy()
    if "version" not in chunks:
        if docs.doc_id.duplicated().any():
            raise ValueError("docs hold several versions of a doc_id: chunks must say which version they belong to")
        chunks["version"] = chunks.doc_id.map(docs.set_index("doc_id").version)
    if "indexed_at" not in chunks:
        chunks["indexed_at"] = pd.Series(pd.NaT, index=chunks.index, dtype="datetime64[ns, UTC]")
    con = connect(db)
    con.register("d", docs if keep_body else docs.drop(columns=["body"], errors="ignore"))
    con.register("t", tickers)
    con.register("c", chunks)
    typed = """* replace (version::integer as version, provider::varchar as provider,
                          backfilled::boolean as backfilled, fetched_at::timestamptz as fetched_at)"""
    con.execute(f"create or replace table docs as select {typed} from d limit 0")
    con.execute("alter table docs add primary key (doc_id, version)")
    con.execute(f"insert into docs select {typed} from d")
    con.execute("create or replace table doc_tickers as select * from t")
    # cid is insertion order (availability order for a bulk build), used only for tie-breaks
    con.execute("""create or replace table chunks as
        select row_number() over (order by available_at, chunk_id)::integer as cid,
               * replace (version::integer as version, indexed_at::timestamptz as indexed_at),
               greatest(available_at, coalesce(indexed_at::timestamptz, available_at)) as eff_at
        from c order by available_at, chunk_id""")
    con.execute("create or replace table stopwords as select unnest(?) as term", [STOPWORDS])
    con.execute(f"""create or replace table postings as
        with toks as (select cid, unnest(regexp_extract_all(lower(text), '{TOKEN_RE}')) as term from chunks),
        tf as (select term, cid, count(*)::smallint as tf from toks
               where length(term) >= 2 and term not in (select term from stopwords) group by term, cid)
        select tf.term, tf.cid, tf.tf, c.eff_at from tf join chunks c using (cid) order by term, cid""")
    # n_terms counts exactly the tokens the postings keep, so BM25 lengths are consistent
    con.execute("""create or replace table chunks as
        select c.*, coalesce(l.n, 0)::integer as n_terms
        from chunks c left join (select cid, sum(tf) as n from postings group by cid) l using (cid) order by cid""")
    con.execute(f"create table if not exists vectors (text_hash varchar primary key, vec float[{DIM}])")
    mark = con.execute("select max(available_at) from chunks").fetchone()[0]
    con.execute("""create or replace table meta as select * from (values ('built_at', ?), ('embed_model', ?),
                   ('schema', ?), ('index_kind', ?), ('watermark', ?)) m(key, value)""",
                [time.strftime("%Y-%m-%dT%H:%M:%S"), MODEL, SCHEMA, kind,
                 utc(mark).isoformat() if mark is not None else None])
    con.close()


def import_vectors(old_db: Path, db: Path) -> int:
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


def embed(db: Path, batch: int = 128) -> None:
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
