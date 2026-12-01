"""Point-in-time hybrid retrieval (docs/RAG.md §5).

    r = Retriever(db, cache, ledger, Registry.from_mapping({"Tech": ["AAPL", "MSFT"]}, {"AAPL": "apple"}))
    r.retrieve("AAPL", "2022-01-27 22:00Z", "event", "Apple quarterly results EPS revenue")

A chunk is available at the cutoff when its effective availability eff_at (the later
of available_at and indexed_at, spec §5.3) is at or before it. Candidates are filtered
on eff_at before any scoring (H1), keyword statistics come only from chunks and postings
available at the cutoff (H2), and each document is collapsed to its latest version
available at the cutoff (H3 live). A live index also needs a chunk's vector before the
chunk is searchable. cid is insertion order, used only for tie-breaks. All SQL values
are bound (H9).
"""
import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .entities import Registry
from .evidence import Ledger, best_span, confidence, flag_conflicts
from .finance import filings as _filings
from .finance.numbers import numbers
from .index import STOPWORDS, TOKEN_RE, check_schema, connect, utc, watermark

K1, B, RRF_K, POOL = 1.2, 0.75, 60, 100
BGE_QUERY = "Represent this sentence for searching relevant passages: "
VIEWS = {  # lookback, own-ticker relevance
    "company": (pd.Timedelta(days=90), ("headline", "lead")),
    "event": (pd.Timedelta(hours=72), ("headline", "lead")),  # multi-stock lists belong to "market"
    "market": (pd.Timedelta(days=7), ("context",)),
    "analog": (None, ("headline", "lead")),
}
ANALOG_GAP = pd.Timedelta(days=30)
_STOP, _TOKEN = set(STOPWORDS), re.compile(TOKEN_RE)


def terms(text: str) -> list[str]:
    return sorted({t for t in _TOKEN.findall(text.lower()) if len(t) >= 2 and t not in _STOP})


def allowlist(allowed) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """(pairs as given, sources allowed for every provider, exact "source|provider" keys) for an allowlist of
    (source, provider) pairs (a bare string means (source, "*")). None is refused (H10: fail closed)."""
    if allowed is None:  # fail closed: no allowlist means nothing has rights cleared
        raise ValueError("allowed sources must be given (H10)")
    allowed = [(a, "*") if isinstance(a, str) else tuple(a) for a in allowed]
    if any('|' in part for a in allowed for part in a):
        raise ValueError("'|' is not allowed in a source or provider name")
    any_provider = sorted({s for s, p in allowed if p == "*"})  # sources allowed for every provider
    pairs = sorted({f"{s}|{p}" for s, p in allowed if p != "*"})  # exact (source, provider) pairs
    return allowed, any_provider, pairs


class Retriever:
    """Many Retrievers, in one process or several, may share the index, the cache and the ledger.

    The cache is SQLite (WAL) because DuckDB lets only one process open a file for writing. It holds
    query vectors (H5) and whole results, so a replay costs a lookup. Results are cached only for a
    cutoff at or before the index watermark (read at call time), since only those can never change; the
    key is (cache_salt, model, registry digest, allowlist, ticker, cutoff, view, query, k, filings build).
    A live index only ever appends past its watermark, so that is enough; a research index can be rebuilt
    or embedded in place, so its key also holds the build time and the vector count at call time. The
    ticker in the key is the registry's (a former symbol or another spelling shares the entry).
    `cache_salt` names the configuration (the service passes Settings.version()). search() says whether a
    result is complete.

    `con`, when given, is used instead of opening `db` read-only (the service passes its one connection)
    and is never closed here.

    `registry` supplies tickers, sector peers and issuer names. `allowed` lists the sources cleared for
    this use (H10) and must be given: None is refused, never read as "everything". Entries are
    (source, provider) pairs (a bare string means (source, "*")); a document passes when some pair has its source
    and either "*" or its provider. `cutoff_policy(cutoff_utc, holdout)` runs before
    every query and raises to refuse a cutoff; None puts no date wall in place.
    """

    def __init__(self, db: Path, cache: Path, ledger: Path | None, registry: Registry, embedder=None,
                 dense: bool = True, filings: Path | None = None,
                 allowed: Iterable[str | tuple[str, str]] | None = None,
                 cutoff_policy: Callable[[pd.Timestamp, bool], None] | None = None,
                 cache_salt: str = "", con: duckdb.DuckDBPyConnection | None = None):
        allowed, self.any_provider, self.pairs = allowlist(allowed)
        self.sources = list(dict.fromkeys(a[0] for a in allowed))  # every source named by some pair
        self.allowed_key = sorted(set(allowed))  # H10: different allowlists never share cached results
        self.con = con if con is not None else connect(db, read_only=True)
        self.cache_salt = cache_salt
        self.cache = sqlite3.connect(str(cache), timeout=60, isolation_level=None, check_same_thread=False)
        for attempt in range(200):  # switching to WAL can fail at once, without waiting, while another process sets up
            try:
                self.cache.execute("pragma journal_mode=wal")
                self.cache.execute("create table if not exists qvec (qh text, model text, vec blob, primary key (qh, model))")
                self.cache.execute("create table if not exists results (key text primary key, items text)")
                break
            except sqlite3.OperationalError:
                if attempt == 199:
                    raise
                time.sleep(0.05)
        meta = check_schema(self.con)  # SchemaError for an index built before schema 2: rebuild it
        self.model = meta["embed_model"]
        self.live = meta["index_kind"] == "live"  # live: a chunk is searchable only with its vector (spec §5.3)
        self.dense = dense
        self.n_vectors = self.con.execute("select count(*) from vectors").fetchone()[0] if dense else 0
        # every filing check runs against `filings` (None or a missing file: items say "not_checked")
        self.filings = Path(filings) if filings and Path(filings).exists() else None
        filed = "none"
        if self.filings:
            fc = connect(self.filings, read_only=True)
            try:
                filed = check_schema(fc)["built_at"]
            finally:
                fc.close()
        # vectors are added after a build, so their count is part of the version; so is the filings build
        # describes the corpus in the ledger; no longer part of the cache key
        self.version = (f"{Path(db).name if db else 'connection'}|{meta['built_at']}|{self.model}|{self.n_vectors}"
                        f"|filings {filed}")
        self.built_at, self.filed = meta["built_at"], filed
        self.ledger = Ledger(ledger) if ledger else None
        self._embedder = embedder  # tests pass a stub; otherwise loaded on first dense query
        self.registry = registry
        self.registry_digest = registry.digest()
        self.cutoff_policy = cutoff_policy

    # -- query vectors are cached, so replays are exact (H5) --
    def _qvec(self, query: str) -> np.ndarray:
        qh = hashlib.sha1(query.encode()).hexdigest()
        get = "select vec from qvec where qh = ? and model = ?"
        row = self.cache.execute(get, [qh, self.model]).fetchone()
        if row is None:
            if self._embedder is None:
                import torch
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(self.model, device="cuda" if torch.cuda.is_available() else "cpu")
            v = np.asarray(self._embedder.encode(BGE_QUERY + query, normalize_embeddings=True), dtype=np.float32)
            # first writer wins, so every process uses the same vector for this query
            self.cache.execute("insert or ignore into qvec values (?, ?, ?)", [qh, self.model, v.tobytes()])
            row = self.cache.execute(get, [qh, self.model]).fetchone()
        return np.frombuffer(row[0], dtype=np.float32)

    def _candidates(self, ticker: str, cutoff: pd.Timestamp, view: str):
        lookback, rel = VIEWS[view]
        if view == "analog":  # older events of any stock; nothing from the last ANALOG_GAP
            where = "c.available_at <= ? and list_contains(?, t.relevance)"
            params = [cutoff - ANALOG_GAP, list(rel)]
        else:
            peers = self.registry.peers(ticker) if view == "market" else []
            where = """c.available_at > ?
                       and ((t.ticker = ? and list_contains(?, t.relevance)) or list_contains(?, t.ticker))"""
            params = [cutoff - lookback, ticker, list(rel), peers]
        embedded = "and {}text_hash in (select text_hash from vectors)" if self.live else ""
        # H1 and H10 before any scoring. Then each document keeps only its latest version available at the
        # cutoff, taken over all its chunks: a newer version outside the view's window still hides the old one,
        # but in a live index only once it is searchable (embedded), so a version without vectors hides nothing.
        sql = f"""with base as (
                      select distinct c.cid, c.doc_id, c.version from chunks c join doc_tickers t using (doc_id)
                      join docs d on d.doc_id = c.doc_id and d.version = c.version
                      where c.eff_at <= ? and (list_contains(?, d.source) or list_contains(?, d.source || '|' || d.provider)) {embedded.format('c.')} and {where}),
                  latest as (
                      select doc_id, max(version) as version from chunks
                      where eff_at <= ? {embedded.format('')} and doc_id in (select doc_id from base) group by doc_id)
                  select b.cid from base b semi join latest l on b.doc_id = l.doc_id and b.version = l.version"""
        params = [cutoff, self.any_provider, self.pairs, *params, cutoff]
        return self.con.execute(sql, params).to_arrow_table()  # a table: .arrow() is a one-shot stream

    def _bm25(self, qterms: list[str], cutoff: pd.Timestamp) -> pd.DataFrame:
        if not qterms:
            return pd.DataFrame(columns=["cid", "s"])
        # N, avgdl and df count every chunk (all versions) available at the cutoff; df reads postings.eff_at,
        # so the statistics need no join to chunks
        return self.con.execute(f"""
            with stats as (select count(*) as n, avg(n_terms) as avgdl from chunks where eff_at <= $cut),
            df as (select term, count(*) as df from postings where list_contains($q, term) and eff_at <= $cut group by term)
            select p.cid, sum(ln(1 + (s.n - df.df + 0.5) / (df.df + 0.5))
                   * p.tf * {K1 + 1} / (p.tf + {K1} * (1 - {B} + {B} * c.n_terms / s.avgdl))) as s
            from postings p join cand using (cid) join chunks c using (cid) join df using (term), stats s
            where list_contains($q, p.term) and p.eff_at <= $cut
            group by p.cid order by s desc, p.cid limit {POOL}""", {"q": qterms, "cut": cutoff}).df()

    def _dense(self, query: str) -> pd.DataFrame:
        # a live index gains vectors with every append, so its count at open time does not decide
        if not self.dense or not (self._n_vectors or self.live):
            return pd.DataFrame(columns=["cid", "s"])
        v = self._qvec(query)
        return self.con.execute(f"""
            select c.cid, array_cosine_similarity(v.vec, ?::float[{len(v)}]) as s
            from cand join chunks c using (cid) join vectors v using (text_hash)
            order by s desc, c.cid limit {POOL}""", [v.tolist()]).df()

    def retrieve(self, ticker: str, cutoff, view: str, query: str, k: int = 8,
                 agent: str | None = None, reason: str | None = None, holdout: bool = False) -> list[dict]:
        """The ranked items alone (AEGIS's interface); search() also says whether they are complete."""
        return self.search(ticker, cutoff, view, query, k, agent=agent, reason=reason, holdout=holdout)["items"]

    def search(self, ticker: str, cutoff, view: str, query: str, k: int = 8,
               agent: str | None = None, reason: str | None = None, holdout: bool = False) -> dict:
        """{"items": [...], "complete": cutoff <= watermark}. Only complete results can never change, so only
        they are cached; a later cutoff is answered from what the index holds now."""
        t0 = time.time()
        # ValueError for a ticker the registry does not know; a former symbol ("FB"), any case or a dotted
        # share class ("brk.b") becomes the registry's ticker before the SQL, the peers, the cache key and the ledger
        ticker = self.registry.get(ticker).ticker
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}")
        cutoff = utc(cutoff)
        if self.cutoff_policy:  # H8: the caller's date wall, e.g. frozen periods that need an explicit request
            self.cutoff_policy(cutoff, holdout)
        mark = watermark(self.con)
        complete = mark is not None and cutoff <= mark
        # vectors are counted per call: a research index gains them while it is embedded
        self._n_vectors = self.con.execute("select count(*) from vectors").fetchone()[0] if self.dense else 0
        # dense or keyword-only search give different results, so the model slot says which ran
        parts = [self.cache_salt, self.model if self.dense else "keyword-only", self.registry_digest,
                 self.allowed_key, ticker, cutoff.isoformat(), view, query, k, self.filed]
        if not self.live:  # a research index can be rebuilt or embedded in place: its identity is in the key
            parts += [self.built_at, self._n_vectors]
        key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
        row = self.cache.execute("select items from results where key = ?", [key]).fetchone() if complete else None
        if row:
            items, n_cand = json.loads(row[0]), None
        else:
            self.con.register("cand", self._candidates(ticker, cutoff, view))
            qterms = terms(query)
            rrf = {}
            for frame in (self._bm25(qterms, cutoff), self._dense(query)):
                for rank, cid in enumerate(frame["cid"].tolist(), 1):
                    rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            n_cand = self.con.execute("select count(*) from cand").fetchone()[0]
            items = self._evidence(ticker, cutoff, view, qterms, rrf, k) if rrf else []
            self.con.unregister("cand")
            if self.filings:  # the filing must also be available at the cutoff (H1)
                _filings.verify(items, ticker, cutoff, db=self.filings)
            for it in items:
                it.setdefault("verification", {"status": "not_checked"})
                it["confidence"] = confidence(it)
            if complete:
                self.cache.execute("insert or ignore into results values (?, ?)", [key, json.dumps(items)])
            items = json.loads(json.dumps(items))  # a hit and a miss return exactly the same objects
        if self.ledger:
            self.ledger.append({"agent": agent, "reason": reason, "ticker": ticker, "cutoff": cutoff.isoformat(),
                                "view": view, "query": query, "k": k, "holdout": holdout, "corpus": self.version,
                                "candidates": n_cand, "cached": n_cand is None, "complete": complete,
                                "latency_ms": round(1000 * (time.time() - t0)),
                                "results": [[i["chunk_id"], i["score"], i["verification"]["status"], i["confidence"]]
                                            for i in items]})
        return {"items": items, "complete": complete}

    def _evidence(self, ticker, cutoff, view, qterms, rrf, k) -> list[dict]:
        info = self.con.execute("""
            select c.cid, c.chunk_id, c.doc_id, c.version, c.kind, c.text, c.available_at, c.eff_at,
                   c.cluster_id, d.source, d.provider, d.publisher, d.url, d.published_utc, d.headline,
                   d.hindsight, d.edited, d.template, d.suspicious_instruction,
                   (select count(distinct c2.doc_id) from cand join chunks c2 using (cid)
                    where c2.cluster_id = c.cluster_id) as cluster_size
            from chunks c join docs d on d.doc_id = c.doc_id and d.version = c.version
            where list_contains(?, c.cid)""", [list(rrf)]).df()
        late = info[info.eff_at > cutoff]
        if len(late):  # last line of defence for H1 (eff_at >= available_at, so this covers both)
            raise RuntimeError(f"point-in-time violation: {late.chunk_id.tolist()[:5]} after {cutoff}")
        info["score"] = info.cid.map(lambda c: round(rrf[c], 9))
        info["ts"] = info.available_at.astype("int64")
        info = info.sort_values(["score", "ts", "chunk_id"], ascending=[False, False, True])  # H5 tie-break
        name = self.registry.pattern(ticker)
        items, docs, clusters = [], set(), set()
        for r in info.itertuples(index=False):
            if r.doc_id in docs or r.cluster_id in clusters:
                continue
            docs.add(r.doc_id)
            clusters.add(r.cluster_id)
            items.append({
                "chunk_id": r.chunk_id, "doc_id": r.doc_id, "ticker": ticker, "view": view,
                "rank": len(items) + 1, "score": float(r.score), "source": r.source,
                "source_class": "filing" if r.source == "sec" else "wire", "publisher": r.publisher,
                "url": r.url, "published_utc": r.published_utc.isoformat(), "available_at": r.available_at.isoformat(),
                "eff_at": r.eff_at.isoformat(), "version": int(r.version), "provider": r.provider,
                "kind": r.kind, "headline": r.headline, "text": r.text, "span": best_span(r.text, set(qterms)),
                "numbers": numbers(r.text, name), "cluster_id": r.cluster_id, "cluster_size": int(r.cluster_size),
                "flags": {"hindsight": bool(r.hindsight), "edited": bool(r.edited), "template": bool(r.template),
                          "suspicious_instruction": bool(r.suspicious_instruction)},
                "conflicts": []})
            if len(items) == k:
                break
        flag_conflicts(items)
        return items
