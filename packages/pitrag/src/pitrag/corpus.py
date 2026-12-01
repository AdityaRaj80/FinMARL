"""Canonical news rows -> point-in-time RAG documents and chunks (docs/RAG.md §3).

Pure functions on DataFrames. Every rule that touches time looks only backwards:
the edit rule (H3), template flags and story clusters (H4).
"""
import hashlib
import html
import re

import numpy as np
import pandas as pd

CHUNK_CHARS, OVERLAP = 1200, 150
MAX_BODY_CHUNKS = 12   # ponytail: bodies past ~13k chars are cut; raise if recall on long articles matters
TEMPLATE_PRIOR = 3     # a headline shape seen this many times before is a template
CLUSTER_DAYS, CLUSTER_SIM, NUM_PERM = 7, 0.7, 64

# Phrases aimed at a model. Ordinary trading vocabulary must not trip it.
INJECTION = re.compile(
    r"ignore (?:all |any )?(?:the )?(?:previous|prior|above) instructions|disregard .{0,20}instructions"
    r"|system prompt|new instructions:", re.I)


def clean(text) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text if isinstance(text, str) else ""))
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def versioned(docs: pd.DataFrame) -> pd.DataFrame:
    """Fill the version columns a bulk build needs, keeping any the frame already has (spec §5.3).

    provider: Alpaca rows carry their publisher lower-cased (e.g. "benzinga"), SEC filings "sec",
    every other source "*" (FNSPID has no per-provider rights). version 1, not backfilled, no fetch time.
    """
    docs = docs.copy()
    if "provider" not in docs:
        pub = (docs["publisher"].astype("string").str.lower() if "publisher" in docs
               else pd.Series(pd.NA, index=docs.index, dtype="string"))
        docs["provider"] = np.where(docs.source.eq("sec"), "sec",
                                    np.where(docs.source.eq("alpaca") & pub.notna(), pub.fillna("*"), "*"))
    defaults = {"version": 1, "backfilled": False,
                "fetched_at": pd.Series(pd.NaT, index=docs.index, dtype="datetime64[ns, UTC]")}
    for col, value in defaults.items():
        if col not in docs:
            docs[col] = value
    return docs


def documents(news: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One document per canonical article, plus its (doc_id, ticker, relevance) rows.

    news needs the news.parquet columns plus `edit_available_at`: the first decision
    after `updated_utc` (NaT when that falls after the snapshot).
    """
    rows = news[news.is_canonical].sort_values(["article_id", "eligible_at_utc", "ticker"])
    tickers = (rows[["article_id", "ticker", "relevance"]].drop_duplicates()
               .rename(columns={"article_id": "doc_id"}).reset_index(drop=True))
    first = rows.groupby("article_id", sort=True)
    docs = first[["source", "publisher", "url", "headline", "summary", "body", "published_utc",
                  "updated_utc", "ts_precision", "edit_available_at"]].first()
    docs["eligible_at"] = first.eligible_at_utc.max()  # an article tagged to several tickers: the latest wins
    docs["hindsight"] = first.hindsight_title.max()
    docs["edited"] = first.edited_after_1h.max()
    docs["n_symbols"] = first.n_symbols.max()
    docs["tickers"] = first.ticker.agg(lambda s: ",".join(sorted(set(s))))
    docs = docs.reset_index().rename(columns={"article_id": "doc_id"})
    for col in ("headline", "summary", "body"):
        docs[col] = docs[col].map(clean)
    # H3: a snapshot edited after its decision is only usable once the edit itself is (headline and body)
    late_edit = docs.updated_utc.notna() & (docs.updated_utc > docs.eligible_at)
    docs["available_at"] = docs.eligible_at.where(~late_edit, docs.edit_available_at)
    docs = docs[docs.available_at.notna()].drop(columns="edit_available_at")
    docs = docs.sort_values(["available_at", "doc_id"]).reset_index(drop=True)
    shape = docs.headline.str.lower().str.replace(r"\d+(\.\d+)?", "#", regex=True).str.replace(r"[^a-z# ]", "", regex=True).str.strip()
    docs["template"] = shape.groupby(shape).cumcount() >= TEMPLATE_PRIOR
    docs["suspicious_instruction"] = (docs.headline + " " + docs.body).str.contains(INJECTION)
    docs["cluster_id"] = clusters(docs)
    return docs, tickers[tickers.doc_id.isin(docs.doc_id)].reset_index(drop=True)


def _shingles(text: str) -> list[bytes]:
    w = re.findall(r"[a-z0-9]+", text.lower())[:120]
    return [" ".join(w[i:i + 3]).encode() for i in range(max(len(w) - 2, 1))]


def clusters(docs: pd.DataFrame) -> list[str]:
    """H4: in availability order, join the cluster of the earliest similar article from the last CLUSTER_DAYS."""
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=CLUSTER_SIM, num_perm=NUM_PERM)
    seen, out = {}, []
    window = pd.Timedelta(days=CLUSTER_DAYS)
    sigs = MinHash.generator((_shingles(h + " " + b[:600]) for h, b in zip(docs.headline, docs.body)),
                             num_perm=NUM_PERM, seed=1)
    for doc_id, t, m in zip(docs.doc_id, docs.available_at, sigs):
        near = sorted((seen[d][0], d) for d in lsh.query(m) if t - seen[d][0] <= window)
        cid = seen[near[0][1]][1] if near else doc_id
        seen[doc_id] = (t, cid)
        out.append(cid)
        lsh.insert(doc_id, m)
    return out


def split_body(body: str) -> list[str]:
    chunks, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", body):
        if cur and len(cur) + len(s) > CHUNK_CHARS:
            chunks.append(cur)
            cur = cur[-OVERLAP:] + " " + s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks[:MAX_BODY_CHUNKS]


def chunks(docs: pd.DataFrame) -> pd.DataFrame:
    """A headline chunk per document, then body chunks prefixed with the headline. Same availability."""
    out = []
    for r in docs.itertuples(index=False):
        head = f"{r.tickers} | {r.published_utc:%Y-%m-%d} | {r.publisher} | {r.headline}"
        if r.summary and r.summary != r.headline:
            head += f" | {r.summary}"
        out.append((f"{r.doc_id}#h", r.doc_id, "headline", head, r.available_at, r.cluster_id))
        for i, c in enumerate(split_body(r.body) if len(r.body) > 50 else []):
            out.append((f"{r.doc_id}#b{i}", r.doc_id, "body", f"{r.headline} — {c}", r.available_at, r.cluster_id))
    df = pd.DataFrame(out, columns=["chunk_id", "doc_id", "kind", "text", "available_at", "cluster_id"])
    df["text_hash"] = df.text.map(text_hash)
    return df
