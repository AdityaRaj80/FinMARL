"""Daily forward paper-trading pass, from 2026-10-29 (protocol: reports/forward/PROTOCOL.md). Run after 17:00 New York.

  python scripts/run_forward.py              # fetch, index, decide, paper-trade, check history, write status
  python scripts/run_forward.py --no-fetch   # use only what is already stored (no network)

Needs APCA_API_KEY_ID, APCA_API_SECRET_KEY and SEC_USER_AGENT in the environment for the news and filing feeds;
prices (Yahoo) and the risk-free rate (FRED) need no keys. Without news, the stale-news fail-safe halts buying,
which is the intended behaviour. Everything it writes is under data/ (gitignored):
  data/live/        news and filings, append-only (aegis.ingest)
  data/forward/     prices, risk-free rate, 8-K exhibits, dated ledgers, state.json, status.json
  data/rag/forward_*  the forward search and filing indexes (the historical ones are never touched)
"""

import argparse
import json
import subprocess
import sys
import urllib.request
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from aegis import forward as fw  # noqa: E402
from aegis.data import external_end, load_news, load_prices, load_riskfree, riskfree_from_tbill, universe  # noqa: E402
from aegis.ingest import LIVE, poll_once  # noqa: E402
from aegis.models import equal_weight_targets  # noqa: E402
from aegis.paper import Decision, run  # noqa: E402
from aegis.retrieval import corpus, index, sec  # noqa: E402
from aegis.retrieval.evidence import verify_ledger  # noqa: E402

PRICES, RF = fw.FORWARD / "prices.parquet", fw.FORWARD / "riskfree.parquet"
EXHIBITS, LEDGERS = fw.FORWARD / "filings", fw.FORWARD / "ledgers"
STATE, STATUS = fw.FORWARD / "state.json", fw.FORWARD / "status.json"
RAG = ROOT / "data" / "rag"
FWD_DB, FWD_FDB = RAG / "forward_rag.duckdb", RAG / "forward_filings.duckdb"
FWD_CACHE, FWD_RAG_LEDGER = RAG / "forward_cache.sqlite", fw.FORWARD / "retrieval.jsonl"
PROTOCOL = ROOT / "reports" / "forward" / "PROTOCOL.md"
YF_CACHE = Path("D:/Projects/finmarl-cache/yfinance")
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd={start}"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def tickers_and_sector():
    cfg = universe()
    return [t for n in cfg["universe"].values() for t in n], {t: s for s, n in cfg["universe"].items() for t in n}


# -- fetching: every store is append-only -------------------------------------------------------------------------
def all_names():
    return tickers_and_sector()[0] + universe()["benchmarks"]


def fetch_prices():
    import yfinance as yf
    yf.set_tz_cache_location(str(YF_CACHE))  # keep yfinance's cache on D:, not in the user profile on C:
    names = all_names()
    end = (fw.now_ny().normalize() + pd.Timedelta(days=1)).date().isoformat()
    frames = []
    for attempt in range(2):  # one thread: parallel downloads collide on yfinance's cache ("database is locked")
        todo = [n for n in names if not any(n in f.columns.get_level_values("Ticker") for f in frames)]
        if not todo:
            break
        frames.append(yf.download(todo, start=fw.START.date().isoformat(), end=end, auto_adjust=False, actions=True,
                                  progress=False, group_by="column", threads=False).dropna(axis=1, how="all"))
    raw = pd.concat([f.stack(level="Ticker", future_stack=True).reset_index() for f in frames], ignore_index=True)
    raw.columns = [c.lower().replace(" ", "_") for c in raw.columns]
    raw = raw.rename(columns={"stock_splits": "split"})
    raw["date"] = pd.to_datetime(raw.date).dt.tz_localize(None).dt.normalize()
    raw = raw.dropna(subset=["close"])
    raw = raw[fw.complete(raw.date).to_numpy() & (raw.date >= fw.START)]
    raw["downloaded_at_utc"] = pd.Timestamp.now(tz="UTC")
    return fw.append_rows(PRICES, raw, ["date", "ticker"])


def fetch_riskfree():
    with urllib.request.urlopen(FRED.format(start=fw.START.date()), timeout=60) as r:
        df = pd.read_csv(StringIO(r.read().decode()))
    df.columns = ["date", "dtb3"]
    df["date"] = pd.to_datetime(df.date)
    df["dtb3"] = pd.to_numeric(df.dtb3, errors="coerce")
    df = df.dropna()
    df["downloaded_at_utc"] = pd.Timestamp.now(tz="UTC")
    return fw.append_rows(RF, df, ["date"])


def fetch_exhibits():
    """8-K Item 2.02 exhibits accepted since the snapshot, fetched once each (the figures the evidence check uses)."""
    from build_rag import _get
    path = LIVE / "sec_filings.jsonl"
    if not path.exists():
        return 0
    f = pd.read_json(path, lines=True, dtype={"accession": str})
    if "items" not in f:
        return 0
    f = f[(f.form == "8-K") & f["items"].fillna("").str.contains("2.02")]
    f = f[pd.to_datetime(f.accepted, utc=True) >= pd.Timestamp(fw.START, tz=fw.NY)]
    log = EXHIBITS / "manifest.jsonl"
    done = {json.loads(x)["accession"] for x in log.read_text(encoding="utf-8").splitlines()} if log.exists() else set()
    issuers, n = universe()["issuers"], 0
    for s in f[~f.accession.isin(done)].itertuples():
        base = f"https://www.sec.gov/Archives/edgar/data/{int(s.cik)}/{s.accession.replace('-', '')}"
        name = sec.exhibit(_get(f"{base}/{s.accession}-index.htm").decode("utf-8", "ignore"), s.primary)
        out = EXHIBITS / s.ticker / f"{s.accession}.htm"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_get(f"{base}/{name}"))
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ticker": s.ticker, "issuer": issuers.get(s.ticker), "accession": s.accession,
                                 "accepted": pd.Timestamp(s.accepted).isoformat(), "url": f"{base}/{name}",
                                 "path": out.relative_to(ROOT).as_posix()}) + "\n")
        n += 1
    return n


def news_since():
    """Poll from three days before the newest stored item (the store keeps the first copy), or from the start."""
    start = fw.START.tz_localize(fw.NY).tz_convert("UTC")
    path = LIVE / "alpaca_news.jsonl"
    if path.exists() and path.stat().st_size:
        newest = pd.to_datetime(pd.read_json(path, lines=True, convert_dates=False).published_utc, utc=True).max()
        start = max(start, newest - pd.Timedelta(days=3))
    return start.isoformat()


# -- assembling point-in-time inputs ------------------------------------------------------------------------------
def prices():
    snap = load_prices(until=external_end(), external=True)
    if not PRICES.exists():
        return snap, pd.DatetimeIndex([])
    f = pd.read_parquet(PRICES)
    f = f[fw.complete(f.date).to_numpy()]
    have = f.groupby("date").ticker.nunique()
    sessions = pd.DatetimeIndex(sorted(have.index[have >= len(all_names())]))  # every stock and benchmark present
    f = f[f.date.isin(sessions)].copy()
    f["adj_factor"] = f.adj_close / f.close
    for c in ("open", "high", "low"):
        f[f"adj_{c}"] = f[c] * f.adj_factor
    last = snap.sort_values("date").groupby("ticker")[["role", "sector"]].last()
    f["role"], f["sector"] = f.ticker.map(last.role), f.ticker.map(last.sector)
    f["available_at_utc"] = (f.date + pd.Timedelta(hours=16)).dt.tz_localize(fw.NY).dt.tz_convert("UTC")
    f["vendor"], f["quality_flags"] = "yahoo", ""
    px = pd.concat([snap, f[[c for c in snap.columns if c in f.columns]]], ignore_index=True)
    splits = f.loc[f.split.fillna(0).between(0, np.inf, inclusive="neither"), ["ticker", "date", "split"]]
    px = fw.split_continuity(px, splits.rename(columns={"split": "ratio"})).sort_values(["ticker", "date"])
    g = px.groupby("ticker")
    px["ret_cc"] = np.log(px.adj_close / g.adj_close.shift())
    px["ret_oo"] = np.log(px.adj_open / g.adj_open.shift())
    px["dollar_volume"] = px.close * px.volume
    return px.reset_index(drop=True), sessions


def riskfree(all_sessions):
    snap = load_riskfree(until=external_end(), external=True)
    if not RF.exists():
        return snap
    t = pd.read_parquet(RF).set_index("date").dtb3
    fwd_sessions = all_sessions[all_sessions >= fw.START]
    fwd = riskfree_from_tbill(fw.asof_rates(t, fwd_sessions), fwd_sessions)
    both = pd.concat([snap[snap.index < fw.START], fwd])
    days = pd.Series(both.index, index=both.index).diff().shift(-1).dt.days.fillna(1)
    both["rf_period"] = both.rf_annual * days / 365  # the last snapshot day now has a known next session
    return both


def news(sessions, go_live):
    from build_news import annotate, plain
    snap = load_news(until=external_end(), external=True)
    path = LIVE / "alpaca_news.jsonl"
    if not path.exists():
        return snap, dict(items=0, backfilled=0, providers={})
    live = pd.read_json(path, lines=True, dtype={"id": str}, convert_dates=False)
    stamp, backfilled = fw.usable_from(live.published_utc, live.fetched_at_utc, go_live or "2100-01-01")
    col = lambda c: live[c].fillna("") if c in live else pd.Series("", index=live.index)  # noqa: E731
    article = live.id.str.rsplit(":", n=1).str[0]
    syms = col("symbols")
    out = pd.DataFrame({
        "article_id": article, "source": "alpaca", "ticker": live.ticker, "raw_symbol": live.ticker,
        "published_utc": stamp, "updated_utc": pd.NaT, "precision": "sub_hour",
        "headline": col("headline"), "summary": col("summary").map(plain),
        "body": col("content").map(plain), "url": col("url"),
        "publisher": live.publisher.fillna("unknown"), "author": col("author"),
        "symbols": syms, "n_symbols": syms.str.split(",").str.len()})
    out["updated_utc"] = pd.to_datetime(out.updated_utc, utc=True)
    out = annotate(out, sessions)
    out = out[out.eligible_session.notna() & (out.eligible_session >= fw.START)]
    out["news_id"], out["dup_of"], out["is_canonical"] = out.article_id + ":" + out.ticker, None, True
    info = dict(items=int(len(out)), backfilled=int(backfilled.loc[out.index].sum()),
                providers=out.publisher.value_counts().to_dict())
    both = pd.concat([snap, out[[c for c in snap.columns if c in out.columns]]], ignore_index=True)
    for c in ("published_utc", "updated_utc"):  # an all-NaT live column turns the combined one into objects
        both[c] = pd.to_datetime(both[c], utc=True)
    return both, info


def build_index(news_all, sessions):
    """The forward search index: snapshot plus forward news. Vectors are copied from the historical index once."""
    from build_rag import decision_after
    upd = news_all.updated_utc.notna()
    news_all["edit_available_at"] = decision_after(news_all.loc[upd, "updated_utc"], sessions).reindex(news_all.index)
    docs, tickers = corpus.documents(news_all)
    chunks = corpus.chunks(docs)
    index.build(docs, tickers, chunks, db=FWD_DB)
    con = index.connect(FWD_DB)
    con.execute(f"attach '{index.DB}' as hist (read_only)")
    con.execute("insert or ignore into vectors select v.* from hist.vectors v "
                "where v.text_hash in (select text_hash from chunks)")
    con.close()
    index.embed(db=FWD_DB)
    return len(docs)


def build_filings(sessions):
    from build_rag import RAW, decision_after
    parts = [pd.read_json(p, lines=True, dtype={"accession": str}) for p in (RAW / "manifest.jsonl",
                                                                             EXHIBITS / "manifest.jsonl") if p.exists()]
    m = pd.concat(parts, ignore_index=True).drop_duplicates("accession")
    m["accepted"] = pd.to_datetime(m.accepted, utc=True, format="ISO8601")
    m["text"] = [sec.html_text((ROOT / p).read_bytes().decode("utf-8", "ignore")) for p in m.path]
    m["available_at"] = decision_after(m.accepted, sessions)
    m = m[m.available_at.notna()]
    tmp = FWD_FDB.with_suffix(".duckdb.new")
    tmp.unlink(missing_ok=True)
    index.build(*sec.filing_docs(m), db=tmp, keep_body=True)
    tmp.replace(FWD_FDB)
    return len(m)


# -- the daily pass -----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    if not PROTOCOL.exists() or git("status", "--porcelain", "--", "src", "scripts", "configs", "reports/forward"):
        sys.exit("Commit the code and reports/forward/PROTOCOL.md first: every forward run must match committed files.")
    fw.FORWARD.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    report = {}
    if not args.no_fetch:
        report["feeds"] = poll_once(since=news_since())
        if "go_live_utc" not in state and "new" in report["feeds"].get("alpaca_news", {}):
            # the first run that reaches the news feed: items fetched later are usable only from when fetched
            state["go_live_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
            STATE.write_text(json.dumps(state, indent=1))
        for name, step in (("prices_added", fetch_prices), ("riskfree_added", fetch_riskfree),
                           ("exhibits_added", fetch_exhibits)):
            try:
                report[name] = step()
            except Exception as e:  # noqa: BLE001 - one failed source is reported; fail-safes handle the gap
                report[name] = f"error: {type(e).__name__}: {str(e)[:200]}"

    from run_baselines import build_panel
    from run_replay import COST_BPS, decide, forecasts, sha, stats
    from aegis.retrieval.search import Retriever
    px, fwd_sessions = prices()
    all_sessions = pd.DatetimeIndex(sorted(px.loc[px.ticker == "SPY", "date"].unique()))
    if not len(fwd_sessions):
        sys.exit(f"No complete forward sessions yet: {json.dumps(report, default=str)}")
    rf = riskfree(all_sessions)
    news_all, news_info = news(all_sessions, state.get("go_live_utc"))
    report["news"], report["index_docs"] = news_info, build_index(news_all, all_sessions)
    report["filings_indexed"] = build_filings(all_sessions)

    tickers, sector = tickers_and_sector()
    panel, features, *_ = build_panel(px=px)
    years = range(fwd_sessions[0].year, fwd_sessions[-1].year + 1)
    folds = [{"train": ["2016-01-01", f"{y - 1}-12-31"], "val": [f"{y}-01-01", f"{y}-12-31"]} for y in years]
    fc, versions = forecasts(panel, features, folds=folds)
    fc = fc[(fc.date >= fw.START) & fc.date.isin(fwd_sessions)]
    sessions = pd.DatetimeIndex(sorted(fc.date.unique()))
    if not len(sessions):
        sys.exit(f"No forward session has complete features yet: {json.dumps(report, default=str)}")
    rag = Retriever(db=FWD_DB, cache=FWD_CACHE, ledger=FWD_RAG_LEDGER, filings=FWD_FDB)
    decisions = decide(fc, sessions, tickers, rf, rag, universe()["issuers"], versions, holdout=True)
    opens = px[px.ticker.isin(tickers)].pivot(index="date", columns="ticker", values="adj_open").loc[sessions, tickers]

    LEDGERS.mkdir(parents=True, exist_ok=True)
    previous = sorted(LEDGERS.glob("forward_*.jsonl"))
    ledger = LEDGERS / f"forward_{sessions[-1].date()}_{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%S}.jsonl"
    header = dict(script="scripts/run_forward.py", commit=git("rev-parse", "HEAD"), protocol=sha(PROTOCOL),
                  go_live_utc=state.get("go_live_utc"), period=[str(sessions[0].date()), str(sessions[-1].date())],
                  folds=folds, models=versions, rag=rag.version)
    res = run(decisions, opens, rf.rf_period, sector, COST_BPS, ledger=ledger, header=header)
    history_ok = same_history = True
    if previous:
        same_history = fw.same_history(previous[-1], ledger)
        history_ok = same_history and verify_ledger(previous[-1])
    ew = run([Decision(d, t) for d, t in equal_weight_targets(sessions, tickers, 21).dropna().iterrows()],
             opens, rf.rf_period, sector, COST_BPS)
    years_run = max((len(sessions) - 1) / 252, 1 / 252)
    blocks = {}
    for d in decisions:
        for rs in d.no_buy.values():
            for r in rs:
                key = r.split(":")[0]
                blocks[key] = blocks.get(key, 0) + 1
    status = dict(as_of=str(sessions[-1].date()), run_at_utc=pd.Timestamp.now(tz="UTC").isoformat(),
                  mode="forward paper trading (not live trading)", go_live_utc=state.get("go_live_utc"),
                  sessions=len(sessions), decisions=len(decisions), halted=sum(bool(d.halt) for d in decisions),
                  halts=sorted({h.split(":")[0] for d in decisions for h in d.halt}), blocked_buys=blocks,
                  holdings={k: round(v, 4) for k, v in res.weights.iloc[-1].items() if v > 1e-9},
                  nav=dict(fixed_rule=float(res.nav.iloc[-1]), equal_weight=float(ew.nav.iloc[-1])),
                  fixed_rule=stats(res, rf.rf_period, years_run), equal_weight=stats(ew, rf.rf_period, years_run),
                  history_unchanged=history_ok, ledger=dict(path=(ledger.relative_to(ROOT).as_posix() if ledger.is_relative_to(ROOT) else str(ledger)),
                                                            valid=verify_ledger(ledger), sha256=sha(ledger)),
                  inputs=report)
    STATUS.write_text(json.dumps(status, indent=1, default=str) + "\n")
    print(json.dumps(status, indent=1, default=str))
    if not history_ok:
        sys.exit("STOP: the new ledger does not repeat the previous one; a past decision changed. Investigate first.")


if __name__ == "__main__":
    main()
