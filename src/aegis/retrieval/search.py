"""Point-in-time hybrid retrieval (docs/RAG.md §5).

    r = Retriever()
    r.retrieve("AAPL", "2022-01-27 22:00Z", "event", "Apple quarterly results EPS revenue")

Chunk ids are numbered in availability order, so "available at the cutoff" is
exactly cid <= cutoff_cid. Candidates are filtered before any scoring (H1) and
keyword statistics come only from that prefix (H2). All SQL values are bound (H9).
"""
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from aegis.data import check_dev_cutoff, universe
from . import sec
from .evidence import Ledger, best_span, confidence, flag_conflicts, numbers
from .index import DB, MODEL, RAG, STOPWORDS, TOKEN_RE, connect, utc

K1, B, RRF_K, POOL = 1.2, 0.75, 60, 100
NY = "America/New_York"
BGE_QUERY = "Represent this sentence for searching relevant passages: "
VIEWS = {  # lookback, own-ticker relevance
    "company": (pd.Timedelta(days=90), ("headline", "lead")),
    "event": (pd.Timedelta(hours=72), ("headline", "lead")),  # multi-stock lists belong to "market"
    "market": (pd.Timedelta(days=7), ("context",)),
    "analog": (None, ("headline", "lead")),
}
ANALOG_GAP = pd.Timedelta(days=30)
# H10: sources cleared for this use in docs/DATA_RIGHTS.md (local, non-commercial research).
# A new source is retrievable only once it has a row there and is added here.
ALLOWED_SOURCES = ("alpaca", "fnspid")
# Names that mark a sentence as being about the issuer (for number extraction). Tickers match case-sensitively.
ALIASES = {
    "META": "meta|facebook", "NFLX": "netflix", "GOOGL": "alphabet|google", "AMZN": "amazon",
    "BKNG": "booking holdings|priceline", "PG": "procter", "WMT": "walmart|wal-mart", "XOM": "exxon",
    "CVX": "chevron", "BAC": "bank of america|bofa", "JPM": "jpmorgan|jp morgan", "C": "citigroup|citi",
    "GILD": "gilead", "PFE": "pfizer", "GE": "general electric", "BA": "boeing", "AAPL": "apple",
    "MSFT": "microsoft", "INTC": "intel", "DD": "dupont", "FCX": "freeport", "SPG": "simon property",
    "AMT": "american tower", "DUK": "duke energy", "EXC": "exelon",
}
_STOP, _TOKEN = set(STOPWORDS), re.compile(TOKEN_RE)


def terms(text: str) -> list[str]:
    return sorted({t for t in _TOKEN.findall(text.lower()) if len(t) >= 2 and t not in _STOP})


def name_pattern(ticker: str) -> re.Pattern:
    """Issuer aliases (any case) or the ticker (exact case). A one-letter ticker ("C") counts only as
    "NYSE: C" or "$C", since a bare letter is too common ("Series C")."""
    t = re.escape(ticker)
    sym = rf"(?:(?:NYSE|NASDAQ|Nasdaq):\s*|\$){t}\b" if len(ticker) == 1 else rf"\b{t}\b"
    return re.compile(rf"(?i:\b(?:{ALIASES.get(ticker, re.escape(ticker.lower()))})\b)|{sym}")


class Retriever:
    """Many Retrievers, in one process or several, may share the index, the cache and the ledger.

    The cache is SQLite (WAL) because DuckDB lets only one process open a file for writing. It holds
    query vectors (H5) and whole results keyed by the corpus version, so a replay costs a lookup.
    """

    def __init__(self, db: Path = DB, cache: Path = RAG / "rag_cache.sqlite",
                 ledger: Path | None = RAG / "ledger.jsonl", embedder=None, dense: bool = True,
                 filings: Path | None = sec.FDB):
        self.con = connect(db, read_only=True)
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
        meta = dict(self.con.execute("select key, value from meta").fetchall())
        self.model = meta["embed_model"]
        self.n_vectors = self.con.execute("select count(*) from vectors").fetchone()[0] if dense else 0
        # every filing check runs against `filings` (None or a missing file: items say "not_checked")
        self.filings = Path(filings) if filings and Path(filings).exists() else None
        filed = "none"
        if self.filings:
            fc = connect(self.filings, read_only=True)
            filed = fc.execute("select value from meta where key = 'built_at'").fetchone()[0]
            fc.close()
        # vectors are added after a build, so their count is part of the version; so is the filings build
        self.version = f"{Path(db).name}|{meta['built_at']}|{self.model}|{self.n_vectors}|filings {filed}"
        self.ledger = Ledger(ledger) if ledger else None
        self._embedder = embedder  # tests pass a stub; otherwise loaded on first dense query
        u = universe()
        self.sector = {t: s for s, ts in u["universe"].items() for t in ts}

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

    def _candidates(self, ticker: str, cutoff: pd.Timestamp, view: str, cut: int):
        lookback, rel = VIEWS[view]
        base = """select distinct c.cid from chunks c join doc_tickers t using (doc_id) join docs d using (doc_id)
                  where c.cid <= ? and list_contains(?, d.source)"""  # H10 before any scoring, like H1
        if view == "analog":  # older events of any stock; nothing from the last ANALOG_GAP
            sql = base + " and c.available_at <= ? and list_contains(?, t.relevance)"
            params = [cut, list(ALLOWED_SOURCES), cutoff - ANALOG_GAP, list(rel)]
        else:
            peers = [p for p, s in self.sector.items() if s == self.sector[ticker] and p != ticker] if view == "market" else []
            sql = base + """ and c.available_at > ?
                       and ((t.ticker = ? and list_contains(?, t.relevance)) or list_contains(?, t.ticker))"""
            params = [cut, list(ALLOWED_SOURCES), cutoff - lookback, ticker, list(rel), peers]
        return self.con.execute(sql, params).to_arrow_table()  # a table: .arrow() is a one-shot stream

    def _bm25(self, qterms: list[str], cut: int) -> pd.DataFrame:
        if not qterms:
            return pd.DataFrame(columns=["cid", "s"])
        return self.con.execute(f"""
            with stats as (select count(*) as n, avg(n_terms) as avgdl from chunks where cid <= $cut),
            df as (select term, count(*) as df from postings where list_contains($q, term) and cid <= $cut group by term)
            select p.cid, sum(ln(1 + (s.n - df.df + 0.5) / (df.df + 0.5))
                   * p.tf * {K1 + 1} / (p.tf + {K1} * (1 - {B} + {B} * c.n_terms / s.avgdl))) as s
            from postings p join cand using (cid) join chunks c using (cid) join df using (term), stats s
            where list_contains($q, p.term) and p.cid <= $cut
            group by p.cid order by s desc, p.cid limit {POOL}""", {"q": qterms, "cut": cut}).df()

    def _dense(self, query: str) -> pd.DataFrame:
        if not self.n_vectors:
            return pd.DataFrame(columns=["cid", "s"])
        v = self._qvec(query)
        return self.con.execute(f"""
            select c.cid, array_cosine_similarity(v.vec, ?::float[{len(v)}]) as s
            from cand join chunks c using (cid) join vectors v using (text_hash)
            order by s desc, c.cid limit {POOL}""", [v.tolist()]).df()

    def retrieve(self, ticker: str, cutoff, view: str, query: str, k: int = 8,
                 agent: str | None = None, reason: str | None = None, holdout: bool = False) -> list[dict]:
        t0 = time.time()
        if ticker not in self.sector:
            raise ValueError(f"unknown ticker {ticker!r}")
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}")
        cutoff = utc(cutoff)
        if not holdout:  # H8: the frozen test and external periods need an explicit request
            check_dev_cutoff(cutoff.tz_convert(NY).tz_localize(None).normalize())
        key = hashlib.sha256(json.dumps([self.version, ticker, cutoff.isoformat(), view, query, k]).encode()).hexdigest()
        row = self.cache.execute("select items from results where key = ?", [key]).fetchone()
        if row:
            items, n_cand = json.loads(row[0]), None
        else:
            cut = self.con.execute("select coalesce(max(cid), 0) from chunks where available_at <= ?", [cutoff]).fetchone()[0]
            self.con.register("cand", self._candidates(ticker, cutoff, view, cut))
            qterms = terms(query)
            rrf = {}
            for frame in (self._bm25(qterms, cut), self._dense(query)):
                for rank, cid in enumerate(frame["cid"].tolist(), 1):
                    rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            n_cand = self.con.execute("select count(*) from cand").fetchone()[0]
            items = self._evidence(ticker, cutoff, view, qterms, rrf, k) if rrf else []
            self.con.unregister("cand")
            if self.filings:  # the filing must also be available at the cutoff (H1)
                sec.verify(items, ticker, cutoff, db=self.filings)
            for it in items:
                it.setdefault("verification", {"status": "not_checked"})
                it["confidence"] = confidence(it)
            self.cache.execute("insert or ignore into results values (?, ?)", [key, json.dumps(items)])
            items = json.loads(json.dumps(items))  # a hit and a miss return exactly the same objects
        if self.ledger:
            self.ledger.append({"agent": agent, "reason": reason, "ticker": ticker, "cutoff": cutoff.isoformat(),
                                "view": view, "query": query, "k": k, "holdout": holdout, "corpus": self.version,
                                "candidates": n_cand, "cached": n_cand is None,
                                "latency_ms": round(1000 * (time.time() - t0)),
                                "results": [[i["chunk_id"], i["score"], i["verification"]["status"], i["confidence"]]
                                            for i in items]})
        return items

    def _evidence(self, ticker, cutoff, view, qterms, rrf, k) -> list[dict]:
        info = self.con.execute("""
            select c.cid, c.chunk_id, c.doc_id, c.kind, c.text, c.available_at, c.cluster_id,
                   d.source, d.publisher, d.url, d.published_utc, d.headline, d.hindsight, d.edited,
                   d.template, d.suspicious_instruction,
                   (select count(distinct c2.doc_id) from cand join chunks c2 using (cid)
                    where c2.cluster_id = c.cluster_id) as cluster_size
            from chunks c join docs d using (doc_id) where list_contains(?, c.cid)""", [list(rrf)]).df()
        late = info[info.available_at > cutoff]
        if len(late):  # last line of defence for H1
            raise RuntimeError(f"point-in-time violation: {late.chunk_id.tolist()[:5]} after {cutoff}")
        info["score"] = info.cid.map(lambda c: round(rrf[c], 9))
        info["ts"] = info.available_at.astype("int64")
        info = info.sort_values(["score", "ts", "chunk_id"], ascending=[False, False, True])  # H5 tie-break
        name = name_pattern(ticker)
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
                "kind": r.kind, "headline": r.headline, "text": r.text, "span": best_span(r.text, set(qterms)),
                "numbers": numbers(r.text, name), "cluster_id": r.cluster_id, "cluster_size": int(r.cluster_size),
                "flags": {"hindsight": bool(r.hindsight), "edited": bool(r.edited), "template": bool(r.template),
                          "suspicious_instruction": bool(r.suspicious_instruction)},
                "conflicts": []})
            if len(items) == k:
                break
        flag_conflicts(items)
        return items
