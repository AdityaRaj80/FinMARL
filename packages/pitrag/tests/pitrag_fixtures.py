"""Helpers shared by the pitrag tests: a tiny news index with deterministic vectors.

A uniquely named module (not conftest) so `import` cannot pick up another directory's conftest."""
import re

import numpy as np
import pandas as pd

from pitrag import corpus, index

NY = "America/New_York"


def at(day, hour=17):
    return pd.Timestamp(f"{day} {hour:02d}:00", tz=NY).tz_convert("UTC")


class StubEmbedder:
    """Deterministic hashing-trick vectors, so dense search runs without a model download."""

    def encode(self, text, normalize_embeddings=True, **_):
        if isinstance(text, (list, tuple)):  # a batch, as SentenceTransformer takes one: one row per text
            return np.stack([self.encode(t) for t in text]) if text else np.zeros((0, index.DIM), np.float32)
        v = np.zeros(index.DIM, dtype=np.float32)
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[int.from_bytes(w.encode()[:8].ljust(8, b"\0"), "little") % index.DIM] += 1
        return v / (np.linalg.norm(v) or 1)


def article(aid, day, headline, ticker="AAPL", body="", relevance="headline", updated=None, **kw):
    eligible = at(day)
    return {"article_id": aid, "source": "alpaca", "ticker": ticker, "relevance": relevance, "is_canonical": True,
            "publisher": "Benzinga", "url": f"https://example.com/{aid}", "headline": headline, "summary": "",
            "body": body, "published_utc": eligible - pd.Timedelta(hours=2), "updated_utc": updated,
            "ts_precision": "sub_hour", "eligible_at_utc": eligible, "hindsight_title": False,
            "edited_after_1h": updated is not None, "n_symbols": 1,
            "edit_available_at": at(pd.Timestamp(updated).tz_convert(NY).date() + pd.Timedelta(days=1)) if updated else pd.NaT,
            **kw}


def build(tmp_path, rows, name="rag.duckdb"):
    news = pd.DataFrame(rows)
    for c in ("published_utc", "updated_utc", "eligible_at_utc", "edit_available_at"):
        news[c] = pd.to_datetime(news[c], utc=True)
    docs, tickers = corpus.documents(news)
    ch = corpus.chunks(docs)
    db = tmp_path / name
    index.build(docs, tickers, ch, db=db)
    con = index.connect(db)
    stub = StubEmbedder()
    con.executemany("insert or ignore into vectors values (?, ?)",
                    [(h, stub.encode(t).tolist()) for h, t in zip(ch.text_hash, ch.text)])
    con.close()
    return db


def filings_index(tmp_path, rows, name="filings.duckdb"):
    """A research filings index; rows are (ticker, accession, day, text)."""
    from pitrag.finance import filings
    f = pd.DataFrame({"ticker": [r[0] for r in rows], "issuer": ["Apple"] * len(rows),
                      "accession": [r[1] for r in rows], "accepted": [at(r[2], 16) for r in rows],
                      "available_at": [at(r[2]) for r in rows], "url": ["https://www.sec.gov/x"] * len(rows),
                      "text": [r[3] for r in rows]})
    docs, tickers, chunks = filings.filing_docs(f)
    db = tmp_path / name
    index.build(docs, tickers, chunks, db, keep_body=True)
    return db
