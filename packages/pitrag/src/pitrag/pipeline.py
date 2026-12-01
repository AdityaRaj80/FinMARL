"""Ingest pipeline (spec §5.3-5.4): poll sources into the raw store and the live index, recover batches a
crash left pending, rebuild the live index from the raw store, and backfill a separate research index.

The raw store is the source of truth. A poll fetches a source, then stores what is new under a batch,
embeds the new chunk texts on CPU (vectors go to the VectorStore first), appends them to the live index
with indexed_at = now, and only then commits the batch. A crash anywhere after the store write leaves the
batch pending, and recover() applies it once. Every source's last successful fetch is read back from the
committed batches, so polling windows and the watermark survive a restart.

Live availability is fetch time: available_at = max(published_utc, fetched_at_utc). Backfilled history in
the research index uses provider time: published_utc, or updated_utc for an article edited after
publication (its edited text is all the provider still serves).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import corpus, index
from .config import Disabled, Settings
from .entities import Registry
from .records import Record
from .sources.base import SourceError
from .store import RawStore, VectorStore

SEC_LOOKBACK = pd.Timedelta(days=7)  # filings skipped by a failed item fetch are retried for a week
EDITED_AFTER = pd.Timedelta(hours=1)  # as AEGIS's edited_after_1h flag
LEAD_CHARS = 600

# Every column a document frame carries, with its dtype, so an empty frame builds the same table.
COLUMNS = {
    "doc_id": "string", "version": "int64", "source": "string", "provider": "string", "publisher": "string",
    "url": "string", "headline": "string", "summary": "string", "body": "string",
    "published_utc": "datetime64[ns, UTC]", "updated_utc": "datetime64[ns, UTC]", "ts_precision": "string",
    "eligible_at": "datetime64[ns, UTC]", "available_at": "datetime64[ns, UTC]", "hindsight": "bool",
    "edited": "bool", "n_symbols": "int64", "tickers": "string", "backfilled": "bool",
    "fetched_at": "datetime64[ns, UTC]", "form": "string", "timing_unaudited": "bool",
}
TICKER_COLUMNS = {"doc_id": "string", "ticker": "string", "relevance": "string"}


def _utc(t) -> pd.Timestamp | None:
    return None if t is None or pd.isna(t) else index.utc(t)


def relevance(pattern, headline: str, body: str) -> str:
    """"headline" if the issuer is named in the headline, "lead" if in the body's first 600 chars, else
    "context"."""
    if pattern.search(headline):
        return "headline"
    return "lead" if pattern.search(body[:LEAD_CHARS]) else "context"


def to_frames(records: list[Record], registry: Registry, research: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Records -> the docs and doc_tickers frames index.append() (live) or index.build() (research) take.

    Live: available_at = max(published_utc, fetched_at_utc). Research (`research=True`): provider time,
    published_utc, or updated_utc when the article was edited after publication; every row is backfilled.
    Headlines and bodies are cleaned (HTML stripped). Provider, source, version, fetch time and the
    `timing_unaudited` flag are copied from the record. Templates and clusters are not set here.
    """
    rows, trows = [], []
    for r in records:
        published, updated, fetched = _utc(r.published_utc), _utc(r.updated_utc), _utc(r.fetched_at_utc)
        if research:
            available = updated if updated is not None and updated > published else published
        else:
            available = max(published, fetched)
        headline, body = corpus.clean(r.headline), corpus.clean(r.body)
        tickers = []
        for t in r.tickers:
            try:
                tickers.append(registry.get(t).ticker)
            except ValueError:
                continue  # not in the universe
        tickers = sorted(set(tickers))
        rows.append({
            "doc_id": r.id, "version": int(r.version), "source": r.source, "provider": r.provider,
            "publisher": r.publisher, "url": r.url, "headline": headline, "summary": "", "body": body,
            "published_utc": published, "updated_utc": updated, "ts_precision": "exact",
            "eligible_at": available, "available_at": available, "hindsight": False,
            "edited": updated is not None and updated - published > EDITED_AFTER,
            "n_symbols": len(tickers), "tickers": ",".join(tickers),
            "backfilled": research or "backfilled" in r.flags, "fetched_at": fetched, "form": r.form,
            "timing_unaudited": "timing_unaudited" in r.flags})
        trows += [{"doc_id": r.id, "ticker": t, "relevance": relevance(registry.pattern(t), headline, body)}
                  for t in tickers]
    docs = pd.DataFrame(rows, columns=list(COLUMNS))
    for col, dtype in COLUMNS.items():
        docs[col] = (pd.to_datetime(docs[col], utc=True) if dtype.startswith("datetime") else docs[col].astype(dtype))
    tickers = pd.DataFrame(trows, columns=list(TICKER_COLUMNS)).astype(TICKER_COLUMNS).drop_duplicates()
    return docs, tickers.reset_index(drop=True)


def _bulk_flags(docs: pd.DataFrame) -> pd.DataFrame:
    """Templates, injection flags and clusters for a bulk build, in the bulk order."""
    docs = docs.sort_values(["available_at", "doc_id", "version"]).reset_index(drop=True)
    docs["template"] = corpus.templates(docs.headline).astype(bool)
    docs["suspicious_instruction"] = corpus.suspicious(docs).astype(bool)
    docs["cluster_id"] = pd.Series(corpus.clusters(docs) if len(docs) else [], index=docs.index, dtype="string")
    return docs


def _chunks(docs: pd.DataFrame) -> pd.DataFrame:
    ch = corpus.chunks(docs)
    if ch.empty:  # typed, so an empty build makes the same columns a full one does
        ch = ch.astype({c: "string" for c in ("chunk_id", "doc_id", "kind", "text", "cluster_id", "text_hash")})
        ch["available_at"] = pd.to_datetime(ch.available_at, utc=True)
        ch["version"] = ch["version"].astype("int64")
    return ch


def create_live(db: Path) -> None:
    """An empty live index (schema 2) for poll() to append to."""
    docs, tickers = to_frames([], Registry([]))
    docs = _bulk_flags(docs)
    index.build(docs, tickers, _chunks(docs), Path(db), kind="live", vectors={})


def _vectors(docs: pd.DataFrame, vstore: VectorStore, embedder) -> dict[str, np.ndarray]:
    """Vectors for every chunk text of `docs`: stored ones reused, the rest embedded and stored first."""
    ch = corpus.chunks(docs.assign(cluster_id=""))  # chunk text does not depend on the cluster
    texts = dict(zip(ch.text_hash, ch.text))
    have = vstore.get(texts)
    need = [h for h in texts if h not in have]
    if need:
        if embedder is None:
            raise ValueError(f"{len(need)} chunk text(s) have no stored vector (e.g. {need[0]}) and no embedder")
        vecs = np.asarray(embedder.encode([texts[h] for h in need], normalize_embeddings=True), dtype=np.float32)
        new = {h: v.reshape(-1) for h, v in zip(need, vecs.reshape(len(need), -1))}
        vstore.put(new)
        have.update(new)
    return have


def embed_ahead(records: list[Record], registry: Registry, vstore: VectorStore, embedder) -> None:
    """Embed and store every chunk text of `records` that has no stored vector yet. Vectors are keyed by text
    hash, so this can run before poll(), outside any lock around the index connection: poll() then finds
    them stored and only appends (service.Poller does this)."""
    if records:
        _vectors(to_frames(records, registry)[0], vstore, embedder)


def _apply(con, vstore: VectorStore, records: list[Record], registry: Registry, embedder,
           indexed_at: pd.Timestamp) -> pd.Timestamp:
    """Append a batch's records to the live index; return the indexed_at its commit records.

    A batch already appended (a crash between the append and the commit) is not appended again: the time
    it was indexed at is returned instead. append() is one transaction, so a batch is in fully or not at all.
    """
    docs, tickers = to_frames(records, registry)
    if docs.empty:
        return indexed_at
    keys = docs[["doc_id", "version"]].astype({"doc_id": object})
    con.register("batch_keys", keys)
    try:
        present, at = con.execute("""select count(distinct (doc_id, version)), max(indexed_at) from chunks
                                     semi join batch_keys using (doc_id, version)""").fetchone()
    finally:
        con.unregister("batch_keys")
    if present == len(keys):
        return index.utc(at)
    if present:
        raise RuntimeError(f"batch is partly in the index ({present} of {len(keys)} documents)")
    index.append(con, docs, tickers, _vectors(docs, vstore, embedder), indexed_at)
    return indexed_at


def last_success(store: RawStore) -> dict[str, pd.Timestamp]:
    """Per source name: the fetch time of its latest committed batch whose add() completed. A batch that a
    crash cut off before its records were all stored is applied by recover() but is no successful fetch."""
    out: dict[str, pd.Timestamp] = {}
    for b in store.batches():
        if not b["added"]:
            continue
        t = index.utc(b["fetched_at"])
        if b["source"] not in out or t > out[b["source"]]:
            out[b["source"]] = t
    return out


def watermark_target(settings: Settings, store: RawStore) -> pd.Timestamp | None:
    """Min over sources enabled in settings of their last successful fetch; None while any has none."""
    last = last_success(store)
    enabled = [s.name for s in settings.sources if s.enabled]
    if not enabled or any(n not in last for n in enabled):
        return None
    return min(last[n] for n in enabled)


def _advance(settings: Settings, store: RawStore, con) -> None:
    target, mark = watermark_target(settings, store), index.watermark(con)
    if target is not None and (mark is None or target > mark):
        index.set_watermark(con, target)


def _apply_pending(store: RawStore, vstore: VectorStore, con, registry: Registry, embedder,
                   at: pd.Timestamp) -> dict[str, str]:
    """Apply and commit every pending batch, in the order begun, with indexed_at `at` (a batch already
    appended keeps its own). Returns {source: error} for batches that failed again (left pending)."""
    failed: dict[str, str] = {}
    groups = None
    for b in store.pending_batches():
        if b["source"] in failed:
            continue  # keep a source's batches in order: never apply a later one over a failed one
        try:
            if groups is None:
                groups = store.records_by_batch()
            store.commit_batch(b["batch_id"], _apply(con, vstore, groups.get(b["batch_id"], []), registry,
                                                     embedder, at))
        except Exception as e:
            failed[b["source"]] = f"{type(e).__name__}: {e}"
    return failed


def lookback(settings: Settings, name: str) -> pd.Timedelta:
    if name == "sec":
        return SEC_LOOKBACK
    cfg = {s.name: s for s in settings.sources}[name]
    return pd.Timedelta(minutes=2 * cfg.poll_minutes)


def poll(settings: Settings, sources, store: RawStore, vstore: VectorStore, con, registry: Registry,
         embedder, client, now) -> dict:
    """One poll of every source; returns {source: {"new": n} | {"error": str} | {"off": str}}.

    First, batches left pending by an earlier failure in this process (or a crash) are applied with
    indexed_at = now, so records the store already holds are never stranded: a refetch would drop them as
    duplicates. A source whose pending batch fails again is reported as an error and not fetched.
    Per enabled source: fetch [last success - lookback, now], store what is new under a batch, embed and
    append it with indexed_at = now, then commit the batch (an empty fetch commits an empty batch, so the
    source's last success advances). The fetch runs before the batch is begun, so a failed fetch leaves no
    pending batch for recover() to mistake for a success. Afterwards the watermark advances to
    watermark_target(): a failed source, or one whose secret is missing, holds it back.
    """
    now = index.utc(now)
    cfg = {s.name: s for s in settings.sources}
    stuck = _apply_pending(store, vstore, con, registry, embedder, now)
    last = last_success(store)
    out: dict[str, dict] = {}
    for src in sources:
        name = src.name
        if name not in cfg or not cfg[name].enabled:
            out[name] = {"off": "disabled in settings" if name in cfg else "not in settings"}
            continue
        if name in stuck:
            out[name] = {"error": f"pending batch: {stuck[name]}"}
            continue
        since = last.get(name, now) - lookback(settings, name)
        try:
            records = src.fetch(client, registry, since, now)
        except Disabled as e:
            out[name] = {"off": f"{e} not set"}
            continue
        except SourceError as e:
            out[name] = {"error": str(e)}
            continue
        except Exception as e:  # never the message: an unexpected library error may carry a request
            out[name] = {"error": f"{name}: {type(e).__name__} during fetch"}
            continue
        try:
            bid = store.begin_batch(name, now)
            new = store.add(records, bid)
            at = _apply(con, vstore, new, registry, embedder, now)
            store.commit_batch(bid, at)
            out[name] = {"new": len(new)}
        except Exception as e:  # our own store or index: the batch stays pending for recover()
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    _advance(settings, store, con)
    return out


def recover(store: RawStore, vstore: VectorStore, con, registry: Registry, embedder, now=None,
            settings: Settings | None = None) -> int:
    """Apply every pending batch once, in the order begun, with indexed_at = the recovery time (`now`, else
    the clock); a batch already appended keeps the time it was indexed at. Run before the first poll (poll()
    also does it). With `settings`, the watermark then advances by the poll rule, so a rebuild right after
    agrees with the live index. Returns the number of pending batches; raises if any failed again."""
    at = index.utc(now) if now is not None else pd.Timestamp.now(tz="UTC")
    n = len(store.pending_batches())
    failed = _apply_pending(store, vstore, con, registry, embedder, at)
    if settings is not None:
        _advance(settings, store, con)
    if failed:
        raise RuntimeError(f"pending batches failed again: {failed}")
    return n


def rebuild(settings: Settings, store: RawStore, vstore: VectorStore, db: Path, registry: Registry) -> None:
    """A fresh live index at `db` from the raw store: every committed batch appended with its recorded
    indexed_at, in the order they were appended live (indexed_at, then the order begun), with stored
    vectors only, then the watermark the live index would hold. `db` must not exist yet (test T4), nor its
    write-ahead log `<db>.wal`: DuckDB would replay a stale one into the fresh index."""
    db = Path(db)
    if db.exists():
        raise FileExistsError(f"{db} exists: rebuild writes a fresh index only")
    wal = db.with_name(db.name + ".wal")
    if wal.exists():
        raise FileExistsError(f"{wal} exists: a stale wal would replay into the fresh index; remove it first")
    create_live(db)
    con = index.connect(db)
    try:
        batches = sorted(store.batches(), key=lambda b: (index.utc(b["indexed_at"]), b["seq"]))
        groups = store.records_by_batch()
        for b in batches:
            _apply(con, vstore, groups.get(b["batch_id"], []), registry, None, index.utc(b["indexed_at"]))
        target = watermark_target(settings, store)
        if target is not None:
            index.set_watermark(con, target)
    finally:
        con.close()


def month_windows(since, until) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """[since, until] cut at UTC calendar-month starts: [(since, m1), (m1, m2), ..., (mk, until)]."""
    since, until = index.utc(since), index.utc(until)
    if until < since:
        raise ValueError(f"backfill window ends ({until}) before it starts ({since})")
    out, a = [], since
    while True:
        b = (a.tz_localize(None).to_period("M") + 1).to_timestamp().tz_localize("UTC")
        if b >= until:
            out.append((a, until))
            return out
        out.append((a, b))
        a = b


def backfill(settings: Settings, source, since, until, research_root: Path, db: Path, registry: Registry,
             embedder=None, client=None, vstore: VectorStore | None = None) -> dict:
    """Fetch history into a separate RawStore(research_root) and bulk-build the research index `db`.

    The window is walked in UTC calendar months (month_windows): each month is fetched and committed as its
    own batch in the research raw store, so a long range never hits a source's page limit in one request
    run, nor holds every month's records at once. When a month fails, the months before it stay committed
    and a RuntimeError names the month to resume from (`--from`); the index is built only by a run that
    completes, over everything the research raw store holds. SEC is the exception: its fetch reads each
    company's whole submissions file whatever the window, so it runs as one window, and it covers only
    `filings.recent` (about the last 1000 filings per company): older filings are not backfilled.

    Provider time (to_frames(research=True)), every row backfilled. Stored vectors (`vstore`, default the
    one in settings.data_dir) are reused; the rest are embedded with `embedder` when given, else with
    index.embed (GPU if present), and stored back. The live index and live raw store are never touched; a
    `db` that exists and is not a research index (a live index, an older schema, any other file) is refused
    before anything is fetched or written.
    """
    db = Path(db)
    if db.exists():
        kind = None
        try:
            con = index.connect(db, read_only=True)
            try:
                kind = index.check_schema(con)["index_kind"]
            finally:
                con.close()
        except (index.SchemaError, duckdb.Error):
            pass
        if kind != "research":
            raise ValueError(f"{db} exists and is not a research index ({kind or 'unknown'}): "
                             "backfill never overwrites it (a live index is never rebuilt from provider time)")
    store = RawStore(research_root)
    windows = ([(index.utc(since), index.utc(until))] if source.name == "sec" else month_windows(since, until))
    own = client is None
    if own:
        import httpx
        client = httpx.Client()
    new = 0
    try:
        for a, b in windows:
            try:
                records = source.fetch(client, registry, a, b)
            except Exception as e:  # never the message of an unexpected error: it may carry a request
                why = str(e) if isinstance(e, SourceError) else f"{type(e).__name__} during fetch"
                done = f"{windows[0][0]:%Y-%m-%d} to {a:%Y-%m-%d} stored in {research_root}" if a > windows[0][0] \
                    else "nothing stored"
                raise RuntimeError(f"backfill of {source.name} stopped at the month from {a:%Y-%m-%d}: {why}; "
                                   f"{done}; resume with --from {a:%Y-%m-%d} (the index is built when a run "
                                   "completes)") from None
            now = pd.Timestamp.now(tz="UTC")
            bid = store.begin_batch(source.name, now)
            new += len(store.add([_refetched(r, now) for r in records], bid))
            store.commit_batch(bid, now)
            del records
    finally:
        if own:
            client.close()
    everything = [r for rs in store.records_by_batch().values() for r in rs]
    docs, tickers = to_frames(everything, registry, research=True)
    docs = _bulk_flags(docs)
    ch = _chunks(docs)
    vstore = vstore or VectorStore(settings.data_dir)
    hashes = sorted(set(ch.text_hash))
    stored = vstore.get(hashes)
    index.build(docs, tickers, ch, db, kind="research", vectors=stored)
    con = index.connect(db)
    try:
        if embedder is not None:
            todo = con.execute("""select text_hash, any_value(text) from chunks
                                  where text_hash not in (select text_hash from vectors) group by 1 order by 1""").fetchall()
            if todo:
                vecs = np.asarray(embedder.encode([t for _, t in todo], normalize_embeddings=True), dtype=np.float32)
                con.executemany("insert or ignore into vectors values (?, ?)",
                                [(h, v.reshape(-1).tolist()) for (h, _), v in zip(todo, vecs.reshape(len(todo), -1))])
    finally:
        con.close()
    if embedder is None:
        index.embed(db)
    con = index.connect(db, read_only=True)
    try:
        rows = con.execute("select text_hash, vec from vectors where list_contains(?, text_hash)",
                           [[h for h in hashes if h not in stored]]).fetchall()
    finally:
        con.close()
    vstore.put({h: np.asarray(v, dtype=np.float32) for h, v in rows})
    return {"new": new, "docs": len(docs), "chunks": len(ch), "windows": len(windows)}


def _refetched(r: Record, now: pd.Timestamp) -> Record:
    """The record with the real fetch time (a source stamps the end of the window it was asked for)."""
    return replace(r, fetched_at_utc=now)
