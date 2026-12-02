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

A live index grows only through append(), always past the watermark, so results at
cutoffs at or before the watermark never change (G3); set_watermark() advances it.
"""
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from .corpus import chunks as doc_chunks
from .corpus import incremental, versioned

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


def _postings(where: str) -> str:
    """Postings for the chunks matching `where`: the same tokens for a bulk build and an append."""
    return f"""with toks as (select cid, unnest(regexp_extract_all(lower(text), '{TOKEN_RE}')) as term
                             from chunks where {where}),
        tf as (select term, cid, count(*)::smallint as tf from toks
               where length(term) >= 2 and term not in (select term from stopwords) group by term, cid)
        select tf.term, tf.cid, tf.tf, c.eff_at from tf join chunks c using (cid)"""


def _given(vectors: dict | None, hashes) -> dict[str, np.ndarray]:
    given = {h: np.asarray(vectors[h], dtype=np.float32).ravel() for h in hashes if h in (vectors or {})}
    if any(v.shape != (DIM,) for v in given.values()):
        raise ValueError(f"every vector must have {DIM} dimensions")
    return given


def _missing(con, hashes, given: dict) -> list[str]:
    """Text hashes with neither a vector in `given` nor one stored in the vectors table."""
    need = [h for h in hashes if h not in given]
    if not need:
        return []
    stored = {r[0] for r in con.execute("select text_hash from vectors where list_contains(?, text_hash)",
                                        [need]).fetchall()}
    return [h for h in need if h not in stored]


def _vector_frame(given: dict) -> pa.Table:
    flat = np.concatenate(list(given.values())) if given else np.zeros(0, np.float32)
    return pa.table({"h": list(given), "vec": pa.FixedSizeListArray.from_arrays(pa.array(flat), DIM)})


def build(docs, tickers, chunks, db: Path, keep_body: bool = False, kind: str = "research",
          vectors: dict[str, np.ndarray] | None = None) -> None:
    """(Re)build every table except `vectors`, which is kept and only ever added to (`vectors` given here
    are added first).

    A live index never holds a chunk without its vector (spec §5.3): for kind "live" every chunk's
    text_hash must have a vector, given or already stored, or nothing is rebuilt and ValueError is raised.

    News bodies are dropped (the chunks hold them) except in a live index, where append() needs the
    recent ones for clusters; filings keep theirs for verify().
    Columns the frames lack get bulk defaults: version 1, provider from corpus.versioned(),
    not backfilled, no fetched_at, no indexed_at (so eff_at == available_at).
    """
    if kind not in KINDS:
        raise ValueError(f"index kind must be one of {KINDS}, not {kind!r}")
    keep_body = keep_body or kind == "live"
    docs = versioned(docs)
    chunks = chunks.copy()
    if "version" not in chunks:
        if docs.doc_id.duplicated().any():
            raise ValueError("docs hold several versions of a doc_id: chunks must say which version they belong to")
        chunks["version"] = chunks.doc_id.map(docs.set_index("doc_id").version)
    if "indexed_at" not in chunks:
        chunks["indexed_at"] = pd.Series(pd.NaT, index=chunks.index, dtype="datetime64[ns, UTC]")
    con = connect(db)
    con.execute(f"create table if not exists vectors (text_hash varchar primary key, vec float[{DIM}])")
    hashes = sorted(set(chunks.text_hash))
    given = _given(vectors, hashes)
    missing = _missing(con, hashes, given) if kind == "live" else []
    if missing:
        con.close()
        raise ValueError(f"{len(missing)} chunk text(s) have no vector (e.g. {missing[0]}): "
                         "a live index never holds a chunk without its vector")
    con.register("new_vecs", _vector_frame(given))
    con.execute(f"insert or ignore into vectors select h, vec::float[{DIM}] from new_vecs")
    con.unregister("new_vecs")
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
    con.execute(f"create or replace table postings as {_postings('true')} order by term, cid")
    # n_terms counts exactly the tokens the postings keep, so BM25 lengths are consistent
    con.execute("""create or replace table chunks as
        select c.*, coalesce(l.n, 0)::integer as n_terms
        from chunks c left join (select cid, sum(tf) as n from postings group by cid) l using (cid) order by cid""")
    mark = con.execute("select max(available_at) from chunks").fetchone()[0]
    con.execute("""create or replace table meta as select * from (values ('built_at', ?), ('embed_model', ?),
                   ('schema', ?), ('index_kind', ?), ('watermark', ?)) m(key, value)""",
                [pd.Timestamp.now(tz="UTC").isoformat(), MODEL, SCHEMA, kind,
                 utc(mark).isoformat() if mark is not None else None])
    con.close()


def watermark(con: duckdb.DuckDBPyConnection) -> pd.Timestamp | None:
    """The latest moment the index covers completely: nothing with eff_at at or before it can still arrive."""
    row = con.execute("select value from meta where key = 'watermark'").fetchone()
    return utc(row[0]) if row and row[0] is not None else None


def set_watermark(con: duckdb.DuckDBPyConnection, ts) -> None:
    """Advance the watermark once an ingest has completed up to `ts`. It never moves back."""
    ts, mark = utc(ts), watermark(con)
    if mark is not None and ts < mark:
        raise ValueError(f"watermark only moves forward: {ts.isoformat()} is before {mark.isoformat()}")
    con.execute("update meta set value = ? where key = 'watermark'", [ts.isoformat()])


def append(con: duckdb.DuckDBPyConnection, docs: pd.DataFrame, tickers: pd.DataFrame,
           vectors: dict[str, np.ndarray], indexed_at: pd.Timestamp) -> int:
    """Add documents to a live index in one transaction; return the number of chunks added (spec §5.3).

    Templates and clusters come from corpus.incremental, chunks from corpus.chunks. Every chunk gets
    indexed_at, so eff_at = max(available_at, indexed_at) > watermark: no cutoff at or before the
    watermark can see the new rows (G3). A chunk is written only with its vector: each text_hash needs one
    in `vectors` or already stored, else nothing at all is written. A new version of a document carries
    its version number in `docs`; a (doc_id, version) already present is refused. doc_tickers is not
    versioned, so ticker rows for a doc_id already in the index are ignored: changing them would change
    results for cutoffs before the edit.
    """
    kind = check_schema(con)["index_kind"]
    if kind != "live":
        raise ValueError(f"append needs a live index, not a {kind!r} one: rebuild research indexes with build()")
    indexed_at, mark = utc(indexed_at), watermark(con)
    if mark is not None and indexed_at <= mark:
        raise ValueError(f"indexed_at {indexed_at.isoformat()} is not after the watermark {mark.isoformat()}: "
                         "the live index never changes its past")
    docs = versioned(docs)
    keys = docs[["doc_id", "version"]].astype({"version": int})
    if keys.duplicated().any():
        raise ValueError(f"docs repeat a (doc_id, version): {keys[keys.duplicated()].values.tolist()[:5]}")
    con.register("new_keys", keys)
    try:
        clash = con.execute("select doc_id, version from docs semi join new_keys using (doc_id, version)").fetchall()
    finally:
        con.unregister("new_keys")
    if clash:
        raise ValueError(f"(doc_id, version) already in the index, never rewritten: {clash[:5]}")
    docs = incremental(con, docs)
    ch = doc_chunks(docs)
    if ch.empty:
        return 0
    ch["indexed_at"] = indexed_at
    hashes = sorted(set(ch.text_hash))
    given = _given(vectors, hashes)
    missing = _missing(con, hashes, given)
    if missing:
        raise ValueError(f"{len(missing)} chunk text(s) have no vector, given or stored (e.g. {missing[0]}): "
                         "a chunk is appended only together with its vector")

    tables = {t: [r[0] for r in con.execute(f"describe {t}").fetchall()] for t in ("docs", "doc_tickers")}
    d = docs[[c for c in docs.columns if c in tables["docs"]]]
    t = tickers[tickers.doc_id.isin(docs.doc_id)][[c for c in tickers.columns if c in tables["doc_tickers"]]]
    frames = {"new_docs": d, "new_tickers": t, "new_chunks": ch, "new_vecs": _vector_frame(given)}
    for name, frame in frames.items():
        con.register(name, frame)
    con.execute("begin transaction")
    try:
        start = con.execute("select coalesce(max(cid), 0) from chunks").fetchone()[0]
        con.execute(f"insert or ignore into vectors select h, vec::float[{DIM}] from new_vecs")
        # ticker rows only for doc_ids new to the index (see the docstring), so before docs gains them
        con.execute("""insert into doc_tickers by name select * from new_tickers
                       where doc_id not in (select doc_id from docs)""")
        con.execute("insert into docs by name select * from new_docs")
        con.execute("""insert into chunks by name
            select (? + row_number() over (order by available_at, chunk_id))::integer as cid,
                   * replace (version::integer as version, indexed_at::timestamptz as indexed_at),
                   greatest(available_at, indexed_at::timestamptz) as eff_at, 0 as n_terms
            from new_chunks""", [start])
        con.execute(f"insert into postings {_postings('cid > ?')}", [start])
        con.execute("""update chunks set n_terms = l.n
                       from (select cid, sum(tf)::integer as n from postings where cid > ? group by cid) l
                       where chunks.cid = l.cid""", [start])
        con.execute("commit")
    except BaseException:
        con.execute("rollback")
        raise
    finally:
        for name in frames:
            con.unregister(name)
    return len(ch)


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
    """Embed every chunk text of a research index that has no vector yet. Safe to stop and rerun.

    A live index is refused: its chunks arrive with their vectors (build/append), and a vector added
    later would expose an old chunk at cutoffs already answered (spec §5.3).
    """
    con = connect(db, read_only=True)
    try:
        kind = check_schema(con)["index_kind"]
    finally:
        con.close()
    if kind == "live":
        raise ValueError("embed() refuses a live index: pass vectors to build() or append() instead")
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
