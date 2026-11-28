"""SEC 8-K Item 2.02 earnings releases as an independent check on news numbers (docs/RAG.md §6).

A filing is available at the first 17:00 New York decision after its EDGAR acceptance,
the same rule as news. verify() only reads filings available at the cutoff, so a later
release can never confirm or refute a claim.
"""
import re

import pandas as pd

from .corpus import INJECTION, chunks, clean
from .evidence import close, numbers
from .index import RAG, connect
from .search import utc

FDB = RAG / "aegis_filings.duckdb"
MAX_AGE = pd.Timedelta(days=100)  # older than a quarter is not this event's release


def html_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|ix:header)[^>]*>.*?</\1>", " ", raw)  # the inline-XBRL header holds hidden facts
    return clean(re.sub(r"(?i)</(p|div|tr|br|h\d|li)>|<br\s*/?>", ". ", raw))


def exhibit(index_html: str, primary: str) -> str:
    """The press release: the EX-99.1 document, else the first EX-99.x, else the 8-K itself."""
    found = re.findall(r"(?is)>([^<>]+\.(?:htm|html|txt))</a>.*?</td>\s*<td[^>]*>([^<]*)</td>", index_html)
    ex = [(t.strip().upper(), n) for n, t in found if t.strip().upper().startswith("EX-99")]
    first = [n for t, n in ex if re.fullmatch(r"EX-99(\.0?1)?", t)]
    return (first or [n for _, n in ex] or [primary])[0]


def filing_docs(f: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """f: ticker, issuer, accession, accepted (UTC), available_at, url, text -> docs, tickers, chunks."""
    docs = pd.DataFrame({
        "doc_id": "sec:" + f.accession, "source": "sec", "publisher": f.issuer, "url": f.url,
        "headline": f.issuer + " earnings release (8-K Item 2.02) " + f.accepted.dt.strftime("%Y-%m-%d"),
        "summary": "", "body": f.text, "published_utc": f.accepted, "updated_utc": f.accepted,
        "ts_precision": "exact", "eligible_at": f.available_at, "available_at": f.available_at,
        "hindsight": False, "edited": False, "n_symbols": 1, "tickers": f.ticker, "template": False,
        "suspicious_instruction": f.text.str.contains(INJECTION), "cluster_id": "sec:" + f.accession})
    docs = docs.sort_values(["available_at", "doc_id"]).reset_index(drop=True)
    tickers = pd.DataFrame({"doc_id": docs.doc_id, "ticker": docs.tickers, "relevance": "headline"})
    return docs, tickers, chunks(docs)


def _comparable(n: dict) -> float | None:
    """Revenue in millions when the unit says so; EPS as stated. None = not comparable."""
    if n["metric"].startswith("eps"):
        return n["value"] if n["unit"] == "" else None
    return n["value"] * {"billion": 1000, "million": 1}[n["unit"]] if n["unit"] in ("billion", "million") else None


def verify(items: list[dict], ticker: str, cutoff, db=FDB) -> dict:
    """Check each item's reported EPS/revenue against the latest release available at the cutoff.

    A value is verified if it matches any figure of that metric in the release (GAAP, adjusted,
    segment...), contradicted if it matches none. Estimates are not checked. Adds `verification`
    and filing conflicts to each item and returns the filing used.
    """
    cutoff = utc(cutoff)
    con = connect(db, read_only=True)
    row = con.execute("""select d.doc_id, d.url, d.available_at, d.body
                         from docs d join doc_tickers t using (doc_id)
                         where t.ticker = ? and d.available_at <= ? and d.available_at > ?
                         order by d.available_at desc, d.doc_id limit 1""",
                      [ticker, cutoff, cutoff - MAX_AGE]).fetchone()
    con.close()
    if row is None:
        for it in items:
            it["verification"] = {"status": "no_filing"}
        return {}
    doc_id, url, available, body = row
    if utc(available) > cutoff:  # last line of defence, as in retrieve()
        raise RuntimeError(f"point-in-time violation: {doc_id} available {available} after {cutoff}")
    filed = {}
    for n in numbers(body):
        v = _comparable(n)
        if v is not None:
            filed.setdefault(n["metric"].removesuffix("_estimate"), set()).add(v)
    for it in items:
        checks = []
        for n in it["numbers"]:
            v = _comparable(n)
            if n["metric"].endswith("_estimate") or v is None or n["metric"] not in filed:
                continue
            ok = any(close(v, x) for x in filed[n["metric"]])
            checks.append({"metric": n["metric"], "value": n["value"], "unit": n["unit"], "ok": ok})
            if not ok:
                it["conflicts"].append({"other_chunk_id": doc_id, "source_class": "filing", "metric": n["metric"],
                                        "a": n["value"], "b": sorted(filed[n["metric"]])})
        status = "unverifiable" if not checks else "verified" if all(c["ok"] for c in checks) else "contradicted"
        it["verification"] = {"status": status, "filing": doc_id, "checks": checks}
    return {"doc_id": doc_id, "url": url, "available_at": utc(available).isoformat()}
