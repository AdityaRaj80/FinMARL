"""Canonical news rows -> point-in-time RAG documents and chunks (docs/RAG.md §3).

Pure functions on DataFrames, except incremental(), which also reads the index. Every rule
that touches time looks only backwards: the edit rule (H3), template flags and story clusters (H4).
Bulk and incremental share one order, (available_at, doc_id, version), so appending documents in
availability order gives the same flags and clusters as a bulk build over all of them.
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
    docs["template"] = templates(docs.headline)
    docs["suspicious_instruction"] = suspicious(docs)
    docs["cluster_id"] = clusters(docs)
    return docs, tickers[tickers.doc_id.isin(docs.doc_id)].reset_index(drop=True)


def templates(headlines: pd.Series) -> pd.Series:
    """In row order: True where the headline's shape (figures masked) was seen TEMPLATE_PRIOR times before."""
    shape = (headlines.str.lower().str.replace(r"\d+(\.\d+)?", "#", regex=True)
             .str.replace(r"[^a-z# ]", "", regex=True).str.strip())
    return shape.groupby(shape).cumcount() >= TEMPLATE_PRIOR


def suspicious(docs: pd.DataFrame) -> pd.Series:
    body = docs["body"].fillna("") if "body" in docs else ""
    return (docs.headline + " " + body).str.contains(INJECTION)


def incremental(con, docs: pd.DataFrame) -> pd.DataFrame:
    """Set `template`, `cluster_id` and `suspicious_instruction` on documents about to be appended.

    Reads only rows already in the index plus earlier rows of `docs`, in the bulk order
    (available_at, doc_id, version), so the result equals a bulk build over everything. Indexed rows
    keep their stored cluster ids. Clusters need the bodies of the last CLUSTER_DAYS, which live
    indexes keep (index.build keeps bodies for kind "live").
    """
    order = ["available_at", "doc_id", "version"]
    docs = versioned(docs).drop(columns=["template", "cluster_id"], errors="ignore")
    docs = docs.sort_values(order).reset_index(drop=True)
    docs["body"] = docs["body"].fillna("") if "body" in docs else ""
    if docs.empty:
        return docs.assign(template=False, cluster_id="", suspicious_instruction=False)
    since = docs.available_at.min() - pd.Timedelta(days=CLUSTER_DAYS)
    if "body" not in {r[0] for r in con.execute("describe docs").fetchall()}:
        if con.execute("select count(*) from docs where available_at >= ?", [since]).fetchone()[0]:
            raise ValueError("incremental clusters need document bodies, which only live indexes keep")
        body = "''"
    else:
        body = "coalesce(body, '')"
    prior = con.execute(f"""select doc_id, version, available_at, headline, cluster_id,
                                   case when available_at >= $since then {body} else '' end as body
                            from docs where available_at <= $last""",
                        {"since": since, "last": docs.available_at.max()}).df()
    prior["available_at"] = prior.available_at.astype(docs.available_at.dtype)
    rows = pd.concat([prior.assign(new=False),
                      docs[order + ["headline", "body"]].assign(cluster_id=None, new=True)], ignore_index=True)
    rows = rows.sort_values(order, kind="stable").reset_index(drop=True)
    rows["template"] = templates(rows.headline)
    recent = rows[rows.available_at >= since]
    rows.loc[recent.index, "cluster_id"] = _cluster_ids(
        list(zip(recent.doc_id, recent.version)), _names(recent.doc_id, recent.version), recent.available_at,
        recent.headline, recent.body, [None if n else c for n, c in zip(recent.new, recent.cluster_id)])
    new = rows[rows.new].reset_index(drop=True)  # same order as docs
    docs["template"] = new.template.astype(bool).to_numpy()
    docs["cluster_id"] = new.cluster_id.astype(str).to_numpy()
    docs["suspicious_instruction"] = suspicious(docs)
    return docs


def _shingles(text: str) -> list[bytes]:
    w = re.findall(r"[a-z0-9]+", text.lower())[:120]
    return [" ".join(w[i:i + 3]).encode() for i in range(max(len(w) - 2, 1))]


def clusters(docs: pd.DataFrame) -> list[str]:
    """H4: in availability order, join the cluster of the earliest similar article from the last CLUSTER_DAYS."""
    names = _names(docs.doc_id, docs.version) if "version" in docs else list(docs.doc_id)
    return _cluster_ids(list(docs.doc_id), names, docs.available_at, docs.headline, docs.body, [None] * len(docs))


def _names(doc_ids, versions) -> list[str]:
    """The name of a cluster a document starts: its doc_id, or `doc@vN` for version N >= 2, so an edit that
    starts its own cluster never shares a name with the original's."""
    return [d if int(v) == 1 else f"{d}@v{int(v)}" for d, v in zip(doc_ids, versions)]


def _cluster_ids(keys, names, times, headlines, bodies, fixed) -> list[str]:
    """Rows in availability order. A row with a `fixed` cluster id (already indexed) keeps it and is only a
    match for later rows; any other row joins the cluster of the earliest similar row within CLUSTER_DAYS
    (ties broken on the key), or starts one under its own name, so ids never depend on batch boundaries."""
    from datasketch import MinHash, MinHashLSH

    lsh = MinHashLSH(threshold=CLUSTER_SIM, num_perm=NUM_PERM)
    seen, out = {}, []
    window = pd.Timedelta(days=CLUSTER_DAYS)
    sigs = MinHash.generator((_shingles(h + " " + b[:600]) for h, b in zip(headlines, bodies)),
                             num_perm=NUM_PERM, seed=1)
    for key, name, t, m, cid in zip(keys, names, times, sigs, fixed):
        if cid is None:
            near = sorted((seen[d][0], d) for d in lsh.query(m) if t - seen[d][0] <= window)
            cid = seen[near[0][1]][1] if near else name
        seen[key] = (t, cid)
        out.append(cid)
        lsh.insert(key, m)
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
    """A headline chunk per document, then body chunks prefixed with the headline. Same availability.

    Version 1 (or no version column) keeps the ids `doc#h`, `doc#b0`; version v >= 2 gives `doc@v2#h`,
    `doc@v2#b0`, so bulk builds and appends give every version's chunks the same, distinct ids. The
    `version` column is returned only when docs has one; otherwise index.build maps it from the docs.
    """
    out = []
    versions = docs["version"].astype(int) if "version" in docs else pd.Series(1, index=docs.index)
    for r, v in zip(docs.itertuples(index=False), versions):
        base = r.doc_id if v == 1 else f"{r.doc_id}@v{v}"
        head = f"{r.tickers} | {r.published_utc:%Y-%m-%d} | {r.publisher} | {r.headline}"
        if r.summary and r.summary != r.headline:
            head += f" | {r.summary}"
        out.append((f"{base}#h", r.doc_id, v, "headline", head, r.available_at, r.cluster_id))
        for i, c in enumerate(split_body(r.body) if len(r.body) > 50 else []):
            out.append((f"{base}#b{i}", r.doc_id, v, "body", f"{r.headline} — {c}", r.available_at, r.cluster_id))
    df = pd.DataFrame(out, columns=["chunk_id", "doc_id", "version", "kind", "text", "available_at", "cluster_id"])
    df["text_hash"] = df.text.map(text_hash)
    return df if "version" in docs else df.drop(columns="version")
