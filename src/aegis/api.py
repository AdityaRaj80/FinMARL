"""AEGIS read-only API over the replayed history (docs/PROJECT_STATUS.md §3.11).

  uvicorn aegis.api:app --app-dir src        # then open http://127.0.0.1:8000/

Every response says mode "replay": the data ends at the development cutoff (2022-12-31), read only through
aegis.data, so the frozen 2023 test and later periods are never served. Live feeds (aegis.ingest) write to
data/live/; /health reports them, and nothing replayed is ever presented as current.
"""

import json
import math
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from aegis.data import PROCESSED, dev_end, load_news, load_riskfree, universe
from aegis.retrieval.evidence import verify_ledger

ROOT = Path(__file__).resolve().parents[2]
DATA, REPORTS = ROOT / "data", ROOT / "reports"
STEP5 = DATA / "paper" / "replay.jsonl"
MARL_RUNS = DATA / "marl" / "runs"
CONTINUAL = DATA / "continual" / "run"
LIVE = DATA / "live"
UI = ROOT / "ui" / "index.html"
NAME = re.compile(r"^[a-z0-9_]{1,40}$")
Z90, COST_RT = 1.645, 2 * 5e-4
RETURN_MODEL, VOL_MODEL = "lgbm_pooled", "har_pooled"

app = FastAPI(title="AEGIS (replay)", version="0.1")


def stamp(payload):
    return {"mode": "replay", "data_through": str(dev_end().date()), **payload}


def finite(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


@lru_cache(maxsize=None)
def ledger(path):
    path = Path(path)
    if not path.exists():
        raise HTTPException(404, f"no ledger at {path.relative_to(ROOT)}")
    return verify_ledger(path), [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def policy_path(policy):
    """'step5' is the Step 5 replay; anything else names a Step 6 policy evaluated on 2022."""
    if not NAME.match(policy):
        raise HTTPException(400, "policy names are lowercase letters, digits and underscores")
    return STEP5 if policy == "step5" else MARL_RUNS / f"2022_{policy}.jsonl"


def replay_validation(policy):
    path = REPORTS / ("replay/summary.json" if policy == "step5" else "marl/gate.json")
    return json.loads(path.read_text()).get("validation", {"status": "not_recorded"}) if path.exists() else {
        "status": "not_available"}


@lru_cache(maxsize=1)
def forecasts():
    fc = pd.read_parquet(PROCESSED / "baseline_oos.parquet", columns=["date", "ticker", "fold", RETURN_MODEL, VOL_MODEL])
    return fc[fc.date <= dev_end()]


@lru_cache(maxsize=1)
def news_table():
    df = load_news(columns=["news_id", "ticker", "headline", "publisher", "url", "published_utc", "eligible_session",
                            "is_canonical"])
    return df[df.is_canonical]


@lru_cache(maxsize=1)
def symbols():
    cfg = universe()
    return {t: dict(sector=s, issuer=cfg["issuers"].get(t)) for s, names in cfg["universe"].items() for t in names}


def ticker_or_404(ticker):
    t = ticker.upper()
    if t not in symbols():
        raise HTTPException(404, f"{ticker} is not in the universe")
    return t


def session_date(value):
    """Validate a session date; timestamps with an offset use their New York date."""
    if value is None:
        return None
    try:
        date = pd.Timestamp(value)
        if pd.isna(date):
            raise ValueError("missing date")
        if date.tzinfo is not None:
            date = date.tz_convert("America/New_York").tz_localize(None)
        return date.normalize()
    except (ValueError, TypeError, OverflowError) as error:
        raise HTTPException(422, "date must be a valid date or ISO timestamp") from error


def day_or_latest(dates, date):
    date = session_date(date)
    dates = pd.DatetimeIndex(sorted(set(dates)))
    if dates.empty:
        raise HTTPException(404, "no replay sessions available")
    if date is None:
        return dates[-1]
    pos = dates.searchsorted(date, side="right") - 1
    if pos < 0:
        raise HTTPException(404, f"nothing on or before {date}")
    return dates[pos]


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(UI)


@app.get("/health")
def health():
    live = sorted(LIVE.glob("*.jsonl")) if LIVE.exists() else []
    last = {p.stem: pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").isoformat() for p in live}
    return stamp(dict(status="ok", live_feeds=last or "off: no live data has been ingested",
                      ledgers={"step5": STEP5.exists(), "marl": MARL_RUNS.exists(), "continual": CONTINUAL.exists()}))


@app.get("/symbols")
def get_symbols():
    return stamp(dict(symbols=symbols()))


@app.get("/news")
def news(ticker: str, until: str | None = None, limit: int = Query(20, ge=1, le=200)):
    """Headlines usable by the decision on `until` (eligible session on or before it). No article bodies."""
    t = ticker_or_404(ticker)
    until = session_date(until)
    df = news_table()
    df = df[df.ticker == t]
    if until is not None:
        df = df[df.eligible_session <= until]
    df = df.sort_values("published_utc").tail(limit)[::-1]
    items = [dict(id=r.news_id, headline=r.headline, publisher=r.publisher, url=r.url,
                  published_utc=str(r.published_utc), eligible_session=str(pd.Timestamp(r.eligible_session).date()))
             for r in df.itertuples()]
    return stamp(dict(ticker=t, items=items))


@app.get("/forecast")
def forecast(ticker: str, date: str | None = None):
    """Out-of-sample 5-day forecast made at 17:00 on the session: return (LightGBM) and variance (pooled HAR)."""
    t = ticker_or_404(ticker)
    date = session_date(date)
    fc = forecasts()
    fc = fc[fc.ticker == t]
    d = day_or_latest(fc.date, date)
    row = fc[fc.date == d].iloc[0]
    mu, var = float(row[RETURN_MODEL]), float(row[VOL_MODEL])
    sd = math.sqrt(var)
    rf = load_riskfree()
    rf5 = math.log1p(float(rf.rf_annual.asof(d)) * 7 / 365)
    return stamp(dict(ticker=t, session=str(d.date()), horizon_sessions=5, trained_through=int(row.fold) - 1,
                      return_model=RETURN_MODEL, variance_model=VOL_MODEL, mean=mu, sd=sd,
                      interval90=[mu - Z90 * sd, mu + Z90 * sd],
                      expected_sharpe=(mu - rf5 - COST_RT) / sd * math.sqrt(252 / 5),
                      note="model estimate for ranking, not a realised Sharpe"))


@app.get("/signals")
def signals(date: str | None = None):
    """The Step 5 replay decision on or before `date`: signal per name (mean, sd, lower bound) and blocks."""
    date = session_date(date)
    ok, recs = ledger(STEP5)
    decs = {pd.Timestamp(r["session"]): r for r in recs if r["kind"] == "decision"}
    r = decs[day_or_latest(decs, date)]
    return stamp(dict(decision=r["id"], session=r["session"], verified=ok, eligible=r["eligible"],
                      signal={k: dict(mean=v[0], sd=v[1], lower_bound=v[2]) for k, v in r["signal"].items()},
                      no_buy=r["no_buy"], halt=r["halt"], model=r["model"], validation=replay_validation("step5")))


@app.get("/agent-traces/{decision_id}")
def agent_trace(decision_id: str, policy: str = "fixed"):
    """One decision with its evidence, blocks, fill and outcome, from a hash-verified ledger."""
    ok, recs = ledger(policy_path(policy))
    found = [r for r in recs if r.get("id") == decision_id or r.get("decision") == decision_id]
    if not found:
        raise HTTPException(404, f"{decision_id} is not in the {policy} ledger")
    return stamp(dict(policy=policy, decision=decision_id, verified=ok, records=found, validation=replay_validation(policy)))


@app.get("/replay/{policy}")
def replay(policy: str):
    """Paper NAV after each fill, plus the ledger header. 'step5' covers 2019-2022; Step 6 policies cover 2022."""
    ok, recs = ledger(policy_path(policy))
    # NAV at each decision's exit, compounded from the outcome records: every policy shares the decision
    # schedule, so two policies line up date for date (fills happen only on trading days)
    # (an outcome's return starts after its entry-day trading cost, which the fill record carries)
    entry_cost = {r["session"]: r["cost"] for r in recs if r["kind"] == "fill"}
    before = {r["session"]: r["nav"] / (1 - r["cost"]) for r in recs if r["kind"] == "fill"}
    nav, level = [], None
    for r in recs:
        if r["kind"] == "outcome":
            if level is None:  # start from the engine's NAV at the first entry (cash earns a day before it)
                level = before.get(r["entry_session"], 1.0)
            level *= (1 - entry_cost.get(r["entry_session"], 0.0)) * (1 + r["return"])
            nav.append(dict(session=r["exit_session"], nav=level, excess_return=r["excess_return"]))
    fills = [dict(session=r["session"], nav=r["nav"], turnover=r["turnover"], cost=r["cost"]) for r in recs
             if r["kind"] == "fill"]
    header = next(r for r in recs if r["kind"] == "run")
    decisions = [r["id"] for r in recs if r["kind"] == "decision"]
    return stamp(dict(policy=policy, verified=ok, header=header, decisions=decisions, nav=nav, fills=fills,
                      validation=replay_validation(policy)))


@app.get("/model-versions")
def model_versions():
    """Every model version: Step 5 forecast folds, Step 6 policies, Step 7 registry history (yearly is the default)."""
    out = {}
    if STEP5.exists():
        out["forecast_folds"] = next(r for r in ledger(STEP5)[1] if r["kind"] == "run")["models"]
    fixtures = ROOT / "tests" / "fixtures" / "marl_replay.json"
    if fixtures.exists():
        out["policies"] = {k: v["version"] for k, v in json.loads(fixtures.read_text()).items()}
    reg = CONTINUAL / "yearly.jsonl"
    if reg.exists():
        ok, recs = ledger(reg)
        out["volatility_registry"] = dict(verified=ok, events=[{k: r[k] for k in ("kind", "model", "seq") if k in r} |
                                                               {k: r[k] for k in ("at", "trained_at", "reason") if k in r}
                                                               for r in recs])
    return stamp(out)


@app.get("/metrics")
def metrics():
    """Gate outcomes and headline results, read from the committed reports."""
    out = {}
    for name, path in (("replay_step5", REPORTS / "replay" / "summary.json"), ("gate_M0", REPORTS / "marl" / "gate.json"),
                       ("gate_A0", REPORTS / "continual" / "gate.json")):
        if path.exists():
            out[name] = json.loads(path.read_text())
    by_rung = REPORTS / "marl" / "by_rung.csv"
    marl_status = out.get("gate_M0", {}).get("validation", {}).get("status")
    if marl_status == "superseded_requires_recompute":
        out["marl_status"] = "Archived MARL scores; corrected training and evaluation pending"
    elif by_rung.exists():
        out["marl_2022"] = {k: {c: finite(v) for c, v in row.items()} for k, row in
                            pd.read_csv(by_rung, index_col=0).to_dict("index").items()}
    out["defaults"] = dict(return_model=RETURN_MODEL, variance_model=VOL_MODEL, policy="fixed (Step 5 rule)",
                           retraining="yearly")
    return stamp(out)
