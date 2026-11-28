"""Build and evaluate the point-in-time RAG index (docs/RAG.md, runbook in docs/RUNBOOK.md).

    python scripts/build_rag.py tables            # news.parquet -> data/rag/aegis_rag.duckdb (CPU)
    python scripts/build_rag.py import-vectors    # reuse vectors from data/rag/rag.duckdb by chunk text
    python scripts/build_rag.py embed             # embed the rest (GPU, resumable)
    python scripts/build_rag.py sec-fetch         # 8-K Item 2.02 releases (network; needs SEC_USER_AGENT)
    python scripts/build_rag.py sec-index         # data/rag/aegis_filings.duckdb
    python scripts/build_rag.py eval [--limit N]  # earnings events 2016-2022 only (H8)

The full corpus is indexed; the frozen 2023 test and the external period are blocked at query time.
"""
import argparse
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audit_fnspid import eligible_session  # noqa: E402
from aegis.data import PROCESSED, universe  # noqa: E402
from aegis.retrieval import corpus, index, sec  # noqa: E402
from aegis.retrieval.search import Retriever  # noqa: E402

NY = "America/New_York"
SEC_DIR = ROOT / "data" / "external" / "sec"
RAW = SEC_DIR / "filings"
LEGACY_CIK = {"XOM": 34088}  # Exxon Mobil Corp; the 2026 holding company files under a new CIK
SEC_START = "2015-01-01"
TUNE = ("2016-01-01", "2022-12-31")
EARNINGS = re.compile(r"\b(eps|earnings|results|revenue|sales|quarter|q[1-4]|beats?|miss(es)?|guidance)\b", re.I)


def sessions() -> pd.DatetimeIndex:
    px = pd.read_parquet(PROCESSED / "prices.parquet", columns=["date", "ticker"])
    return pd.DatetimeIndex(sorted(px.loc[px.ticker == "SPY", "date"].unique()))


def decision_after(ts_utc: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """First 17:00 New York decision that may use something stamped ts_utc (NaT past the snapshot)."""
    s = eligible_session(pd.DataFrame({"published_utc": ts_utc, "precision": "sub_hour"}), days)
    return (s + pd.Timedelta(hours=17)).dt.tz_localize(NY).dt.tz_convert("UTC")


def tables():
    t = time.time()
    news = pd.read_parquet(PROCESSED / "news.parquet")
    upd = news.updated_utc.notna()
    news["edit_available_at"] = decision_after(news.loc[upd, "updated_utc"], sessions()).reindex(news.index)
    docs, tickers = corpus.documents(news)
    ch = corpus.chunks(docs)
    index.RAG.mkdir(parents=True, exist_ok=True)
    index.build(docs, tickers, ch)
    print(f"docs {len(docs):,} | chunks {len(ch):,} | clusters {docs.cluster_id.nunique():,} | "
          f"template {int(docs.template.sum()):,} | delayed by a late edit {int((docs.available_at > docs.eligible_at).sum()):,} | "
          f"suspicious {int(docs.suspicious_instruction.sum()):,} | {time.time() - t:.0f}s")


# -- SEC --
def _get(url: str, tries: int = 4) -> bytes:
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit("set SEC_USER_AGENT to 'name contact-email' (SEC fair-access policy)")
    for i in range(tries):
        time.sleep(0.15)  # stays under SEC's 10 requests per second
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": ua}), timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or i == tries - 1:
                raise
            time.sleep(2 ** i * 5)


def submissions() -> pd.DataFrame:
    """Every 8-K with Item 2.02 accepted since SEC_START for the universe, from the saved EDGAR submissions."""
    issuers = universe()["issuers"]
    rows = []
    for folder in (SEC_DIR, SEC_DIR / "legacy"):
        ciks = {}
        for f in sorted(glob.glob(str(folder / "*.json")), key=len):  # T.json (holds the cik) before its pages T_n.json
            t = re.sub(r"(_\d+)?\.json$", "", os.path.basename(f))
            if t not in issuers:
                continue
            d = json.loads(Path(f).read_text(encoding="utf-8"))
            ciks.setdefault(t, int(d["cik"]) if "cik" in d else None)
            r = d.get("filings", {}).get("recent", d)
            for form, items, acc, accn, doc in zip(r["form"], r["items"], r["acceptanceDateTime"],
                                                   r["accessionNumber"], r["primaryDocument"]):
                if form == "8-K" and "2.02" in (items or "") and acc[:10] >= SEC_START:
                    rows.append((t, issuers[t], ciks[t], accn, pd.Timestamp(acc), doc))
    s = pd.DataFrame(rows, columns=["ticker", "issuer", "cik", "accession", "accepted", "primary"])
    s["accepted"] = pd.to_datetime(s.accepted, utc=True)
    return s.drop_duplicates("accession").sort_values(["accepted", "ticker"]).reset_index(drop=True)


def sec_fetch():
    legacy = SEC_DIR / "legacy"
    legacy.mkdir(exist_ok=True)
    for t, cik in LEGACY_CIK.items():
        if not (legacy / f"{t}.json").exists():
            main = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
            (legacy / f"{t}.json").write_text(json.dumps(main), encoding="utf-8")
            for i, f in enumerate(main["filings"].get("files", [])):
                (legacy / f"{t}_{i}.json").write_bytes(_get(f"https://data.sec.gov/submissions/{f['name']}"))
    subs = submissions()
    RAW.mkdir(parents=True, exist_ok=True)
    log = RAW / "manifest.jsonl"
    done = {json.loads(x)["accession"] for x in log.read_text(encoding="utf-8").splitlines()} if log.exists() else set()
    todo = subs[~subs.accession.isin(done)]
    print(f"{len(subs):,} earnings 8-Ks, {len(todo):,} to fetch", flush=True)
    for n, s in enumerate(todo.itertuples(), 1):
        base = f"https://www.sec.gov/Archives/edgar/data/{s.cik}/{s.accession.replace('-', '')}"
        try:
            name = sec.exhibit(_get(f"{base}/{s.accession}-index.htm").decode("utf-8", "ignore"), s.primary)
            raw = _get(f"{base}/{name}")
        except urllib.error.HTTPError as e:
            print(f"  {s.ticker} {s.accession}: HTTP {e.code}, skipped")
            continue
        path = RAW / s.ticker / f"{s.accession}.htm"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ticker": s.ticker, "issuer": s.issuer, "accession": s.accession,
                                "accepted": s.accepted.isoformat(), "url": f"{base}/{name}",
                                "path": path.relative_to(ROOT).as_posix()}) + "\n")
        if n % 100 == 0:
            print(f"  {n:,}/{len(todo):,}", flush=True)


def sec_index():
    m = pd.read_json(RAW / "manifest.jsonl", lines=True, dtype={"accession": str})
    m["accepted"] = pd.to_datetime(m.accepted, utc=True, format="ISO8601")  # older rows use a space, newer a "T"
    m["text"] = [sec.html_text((ROOT / p).read_bytes().decode("utf-8", "ignore")) for p in m.path]
    m["available_at"] = decision_after(m.accepted, sessions())
    m = m[m.available_at.notna()]
    if sec.FDB.exists():
        sec.FDB.unlink()  # small and fully derived: rebuild rather than migrate
    index.build(*sec.filing_docs(m), db=sec.FDB, keep_body=True)
    print(f"filings {len(m):,} | tickers {m.ticker.nunique()} | {m.accepted.min()} .. {m.accepted.max()}")


# -- evaluation (2016-2022 earnings events only) --
def evaluate(limit: int, k: int):
    s = submissions()
    a = s[s.accepted.dt.strftime("%Y-%m-%d").between(*TUNE)].drop_duplicates(["ticker", "accepted"]).copy()
    a["cutoff"] = decision_after(a.accepted, sessions())
    a = a.sample(min(limit, len(a)), random_state=0).sort_values("accepted") if limit else a
    con = index.connect(read_only=True)
    a["relevant"] = [{d for d, h in con.execute(
        """select d.doc_id, d.headline from docs d join doc_tickers t using (doc_id)
           where t.ticker = ? and t.relevance in ('headline', 'lead') and d.available_at <= ? and d.published_utc >= ?""",
        [t.ticker, t.cutoff, t.accepted - pd.Timedelta(hours=12)]).fetchall() if EARNINGS.search(h)} for t in a.itertuples()]
    con.close()
    a = a[a.relevant.map(len) > 0]
    for dense in (False, True):
        r = Retriever(ledger=None, dense=dense)
        res = []
        for t in a.itertuples():
            got = [i["doc_id"] for i in r.retrieve(t.ticker, t.cutoff, "event", f"{t.issuer} quarterly earnings results EPS revenue", k=k)]
            hits = [d in t.relevant for d in got]
            ideal = sum(1 / np.log2(i + 2) for i in range(min(len(t.relevant), k)))
            res.append((any(hits), next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0),
                        sum(h / np.log2(i + 2) for i, h in enumerate(hits)) / ideal))
        hit, mrr, ndcg = np.mean(res, axis=0)
        print(f"{'hybrid ' + r.model if dense else 'keyword'} | {len(res)} events | hit@{k} {hit:.3f} | "
              f"MRR {mrr:.3f} | nDCG@{k} {ndcg:.3f} | vectors {r.n_vectors:,}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tables", "import-vectors", "embed", "sec-fetch", "sec-index", "eval"])
    ap.add_argument("--old", default=str(index.RAG / "rag.duckdb"))
    ap.add_argument("--batch", type=int, default=32)  # 128 fills a 4 GB GPU and runs slower
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "tables":
        tables()
    elif a.cmd == "import-vectors":
        print(f"imported {index.import_vectors(Path(a.old)):,} vectors")
    elif a.cmd == "embed":
        index.embed(batch=a.batch)
    elif a.cmd == "sec-fetch":
        sec_fetch()
    elif a.cmd == "sec-index":
        sec_index()
    else:
        evaluate(a.limit, a.k)


if __name__ == "__main__":
    main()
