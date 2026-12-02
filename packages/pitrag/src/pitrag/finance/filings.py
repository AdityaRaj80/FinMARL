"""SEC 8-K Item 2.02 earnings releases as an independent check on news numbers (docs/RAG.md §6).

A filing is available at the first 17:00 New York decision after its EDGAR acceptance,
the same rule as news. verify() only reads filings whose effective availability (eff_at)
is at or before the cutoff, so a later release can never confirm or refute a claim.
"""
import re

import pandas as pd

from pitrag.corpus import INJECTION, chunks, clean
from pitrag.evidence import close
from pitrag.finance.numbers import METRICS
from pitrag.index import connect, utc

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


FIGURE = re.compile(r"(\$\s?)?(\()?(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\)?\s?(billion|million)?(?![\w%])", re.I)
# EPS to the cent, ignoring sign: releases write a loss as "loss of $0.15 per share". Revenue within 1%.
SAME = {"eps": lambda a, b: abs(abs(a) - abs(b)) < 0.006, "revenue": lambda a, b: close(a, b, 0.01)}


def figures(body: str) -> dict[str, list[float]]:
    """Every figure a release states that could be an EPS (dollars and cents) or a revenue (in millions).

    A release holds no analyst estimates, so no tagging is needed: what matters is whether the news
    figure appears in it at all. Releases put the quarter's numbers in prose ("EPS increased 29% to
    $2.11") and in tables stated in millions ("Total revenues $ 6,577").
    """
    out = {"eps": [], "revenue": []}
    for dollar, neg, num, unit in FIGURE.findall(body):
        v = float(num.replace(",", "")) * (-1 if neg else 1)
        if unit:
            out["revenue"].append(v * (1000 if unit.lower() == "billion" else 1))
        elif "," in num:
            out["revenue"].append(v)
        elif dollar and "." in num and abs(v) < 1000:
            out["eps"].append(v)
    return out


def verify(items: list[dict], ticker: str, cutoff, db) -> dict:
    """Check each item's reported EPS/revenue against the latest release available at the cutoff.

    A reported value is verified if the release states that figure anywhere (EPS to the cent, revenue
    within 1%: GAAP, adjusted, tables...), contradicted if it doesn't. Estimates, prior periods and
    annual figures are not checked. Adds `verification` and filing conflicts to each item and
    returns the filing used.
    """
    cutoff = utc(cutoff)
    con = connect(db, read_only=True)
    # a filing is available once all its chunks are (eff_at, spec §5.3); each filing counts in its latest
    # version available at the cutoff
    row = con.execute("""with e as (select doc_id, version, max(eff_at) as eff_at from chunks group by doc_id, version
                                    having max(eff_at) <= ?),
                              latest as (select doc_id, max(version) as version from e group by doc_id)
                         select d.doc_id, d.url, e.eff_at, d.body
                         from docs d join latest using (doc_id, version) join e using (doc_id, version)
                         where d.doc_id in (select doc_id from doc_tickers where ticker = ?) and e.eff_at > ?
                         order by e.eff_at desc, d.doc_id limit 1""",
                      [cutoff, ticker, cutoff - MAX_AGE]).fetchone()
    con.close()
    if row is None:
        for it in items:
            it["verification"] = {"status": "no_filing"}
        return {}
    doc_id, url, available, body = row
    if utc(available) > cutoff:  # last line of defence, as in retrieve()
        raise RuntimeError(f"point-in-time violation: {doc_id} available {available} after {cutoff}")
    filed = figures(body)
    for it in items:
        checks = []
        for n in it["numbers"]:
            v = _comparable(n)
            if n["metric"] not in METRICS or v is None or not filed[n["metric"]]:  # only reported values
                continue
            ok = any(SAME[n["metric"]](v, x) for x in filed[n["metric"]])
            checks.append({"metric": n["metric"], "value": n["value"], "unit": n["unit"], "ok": ok})
            if not ok:
                it["conflicts"].append({"other_chunk_id": doc_id, "source_class": "filing",
                                        "metric": n["metric"], "a": n["value"]})
        status = "unverifiable" if not checks else "verified" if all(c["ok"] for c in checks) else "contradicted"
        it["verification"] = {"status": status, "filing": doc_id, "checks": checks}
    return {"doc_id": doc_id, "url": url, "available_at": utc(available).isoformat()}
