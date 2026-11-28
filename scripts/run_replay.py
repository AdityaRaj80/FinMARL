"""Step 5: full historical paper replay, news -> forecast -> evidence -> signal -> limits -> paper trade -> ledger.

  python scripts/run_replay.py                         # 2019-2022 development folds; nothing from 2023 is read
  python scripts/run_replay.py --ledger other.jsonl    # a second run, to compare byte for byte

Forecast: per fold, five LightGBM return models (the B0 settings, seeds 0-4) fitted on past data only.
Signal:   lower bound = bag mean - 1.645 x bag spread - risk-free - round-trip cost, over the 5-session label.
          Hold up to the TOP_K best positive lower bounds equally, decided every 5 sessions. The threshold
          (zero) and Z are fixed in advance, not tuned. The news model failed its gate in Step 3, so news
          enters only as evidence: each name to be bought gets a point-in-time RAG check first.
Fail-safes: a missing feature row or forecast, invalid evidence, stale news or a missing risk-free rate
          stop buying (selling still happens) and are logged. Limits and the turnover cap live in aegis.paper.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from aegis.backtest import annual_sharpe, max_drawdown  # noqa: E402
from aegis.data import load_riskfree, splits, universe  # noqa: E402
from aegis.models import equal_weight_targets  # noqa: E402
from aegis.paper import LIMITS, Decision, run  # noqa: E402
from aegis.retrieval.evidence import verify_ledger  # noqa: E402
from aegis.retrieval.search import Retriever  # noqa: E402
from aegis.splits import fold_frames  # noqa: E402
from run_baselines import LGBM, build_panel  # noqa: E402

OUT = ROOT / "reports" / "replay"
PAPER = ROOT / "data" / "paper"
SEEDS = range(5)
Z = 1.645
TOP_K = 8                # 12.5% a name, inside the 15% cap; at most 3 names share a sector (37.5%)
EVERY = 5                # decisions every 5 sessions, matching the label
COST_BPS = LIMITS.min_cost_bps
NEWS_STALE = pd.Timedelta(days=7)
ROUND_TRIP = -2 * np.log1p(-COST_BPS / 1e4)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def forecasts(panel, features, folds=None):
    """Out-of-sample bag forecasts for every fold's validation year, plus a version hash per fold model."""
    frames, versions = [], {}
    for fold in folds or splits()["folds"]:
        train, _ = fold_frames(panel, fold, "label_end_5")
        span = pd.to_datetime(fold["val"])
        test = panel[panel.date.between(span[0], span[1])][["date", "ticker"]].copy()
        models = [lgb.LGBMRegressor(**{**LGBM, "random_state": s}).fit(train[features], train.y_ret_5) for s in SEEDS]
        preds = np.column_stack([m.predict(panel.loc[test.index, features]) for m in models])
        test["mu"], test["sd"] = preds.mean(1), preds.std(1, ddof=1)
        test["fold"] = span[0].year
        versions[span[0].year] = dict(name="lgbm_bag5_ret5", train=[str(x) for x in fold["train"]],
                                      train_rows=len(train), last_label=str(train.label_end_5.max().date()),
                                      version=hashlib.sha256("".join(m.booster_.model_to_string() for m in models)
                                                             .encode()).hexdigest()[:16])
        frames.append(test)
    return pd.concat(frames, ignore_index=True), versions


def evidence_check(rag, ticker, session, issuer, holdout=False):
    """Point-in-time company evidence at the decision. Invalid: retrieval failed, injected text, or contradicted."""
    cutoff = pd.Timestamp(f"{session.date()} 17:00", tz="America/New_York")
    try:
        items = rag.retrieve(ticker, cutoff, "company", f"{issuer} outlook guidance risks", agent="replay",
                             reason="pre-trade evidence check", holdout=holdout)
    except Exception as e:  # noqa: BLE001 - any failure is a fail-safe, logged with its type
        return [], [f"evidence retrieval failed: {type(e).__name__}"]
    if not items:
        return [], ["evidence missing: retrieval returned no items"]
    bad = []
    if any(i["flags"]["suspicious_instruction"] for i in items):
        bad.append("evidence contains instruction-like text")
    if any(i["verification"]["status"] == "contradicted" for i in items):
        bad.append("evidence contradicted by the SEC filing")
    return [[i["chunk_id"], i["verification"]["status"], i["confidence"]] for i in items], bad


def decide(fc, sessions, tickers, rf, rag, issuers, versions, holdout=False):
    decisions = []
    for s in sessions[::EVERY]:
        day = fc[fc.date == s].set_index("ticker").reindex(tickers)
        rf_log = np.log1p(rf.rf_annual.get(s, np.nan) * 7 / 365)  # 5 sessions is about 7 calendar days, known at t
        day["lcb"] = day.mu - Z * day.sd - rf_log - ROUND_TRIP
        halt, no_buy = [], {}
        missing = day.index[day.mu.isna()].tolist()
        for t in missing:
            no_buy[t] = ["no feature row or forecast at the decision"]
        if day.mu.isna().all():
            halt.append("model missing for this session")
        cutoff = pd.Timestamp(f"{s.date()} 17:00", tz="America/New_York")
        newest = rag.con.execute("select max(available_at) from docs where available_at <= ?", [cutoff]).fetchone()[0]
        if newest is None or cutoff - pd.Timestamp(newest) > NEWS_STALE:
            halt.append(f"news snapshot stale: newest article {newest}")
        best = day.lcb[day.lcb > 0].dropna().nlargest(TOP_K)
        target = pd.Series(0.0, index=tickers)
        target[best.index] = 1 / TOP_K
        evidence = {}
        # Requested targets do not establish holdings: earlier evidence may have
        # blocked a buy, and market drift or turnover limits may leave a shortfall.
        # Revalidate every positive target before allowing this decision to buy.
        for t in [t for t in tickers if target[t] > 0]:
            evidence[t], bad = evidence_check(rag, t, s, issuers[t], holdout)
            if bad:
                no_buy.setdefault(t, []).extend(bad)
        fold = int(day.fold.dropna().iloc[0]) if day.fold.notna().any() else None
        decisions.append(Decision(s, target, halt, no_buy, record=dict(
            model=versions.get(fold), signal={t: [round(float(r.mu), 8), round(float(r.sd), 8), round(float(r.lcb), 8)]
                                              for t, r in day.iterrows() if np.isfinite(r.mu)},
            eligible=int((day.lcb > 0).sum()), evidence=evidence)))
    return decisions


def stats(res, rf, years):
    r = res.returns
    return dict(ann_return=float(res.nav.iloc[-1] ** (1 / years) - 1), ann_vol=float(r.std() * np.sqrt(252)),
                sharpe=float(annual_sharpe(r, rf)), max_drawdown=float(max_drawdown(res.nav)),
                turnover_per_year=float(res.turnover.sum() / years), cost_per_year=float(res.costs.sum() / years),
                avg_invested=float(res.weights.sum(axis=1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", type=Path, default=PAPER / "replay.jsonl")
    ap.add_argument("--rag-ledger", type=Path, default=PAPER / "replay_retrieval.jsonl")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    panel, features, tickers, px, sector = build_panel()
    assert panel.date.max() <= pd.Timestamp(splits()["periods"]["val"][1]), "frozen data reached the replay"
    fc, versions = forecasts(panel, features)
    sessions = pd.DatetimeIndex(sorted(fc.date.unique()))
    opens = px[px.ticker.isin(tickers)].pivot(index="date", columns="ticker", values="adj_open").loc[sessions, tickers]
    rf = load_riskfree()
    rag = Retriever(ledger=args.rag_ledger)
    issuers = universe()["issuers"]
    decisions = decide(fc, sessions, tickers, rf, rag, issuers, versions)

    header = dict(script="scripts/run_replay.py", commit=git("rev-parse", "HEAD"),
                  # inputs only: the replay's own outputs in reports/ must not change the next run's header
                  code_changes=bool(git("status", "--porcelain", "--", "src", "scripts", "configs", "requirements*.txt")),
                  period=[str(sessions[0].date()), str(sessions[-1].date())],
                  params=dict(seeds=list(SEEDS), z=Z, top_k=TOP_K, every=EVERY, news_stale_days=NEWS_STALE.days, lgbm=LGBM),
                  data={p: sha(ROOT / p) for p in ["data/processed/prices.parquet", "data/processed/riskfree.parquet",
                                                 "configs/splits.yaml", "configs/universe.yaml"]},
                  rag=rag.version, models=versions)
    res = run(decisions, opens, rf.rf_period, sector, COST_BPS, ledger=args.ledger, header=header)

    years = (len(sessions) - 1) / 252
    ew = run([Decision(s, t) for s, t in equal_weight_targets(sessions, tickers, 21).dropna().iterrows()],
             opens, rf.rf_period, sector, COST_BPS)
    lines = args.ledger.read_text(encoding="utf-8").splitlines()
    halts, blocks = {}, {}
    for d in decisions:
        for h in d.halt:
            halts[h.split(":")[0]] = halts.get(h.split(":")[0], 0) + 1
        for rs in d.no_buy.values():
            for r in rs:
                blocks[r] = blocks.get(r, 0) + 1
    summary = dict(period=header["period"], decisions=len(decisions),
                   evidence_checks=sum(len(d.record["evidence"]) for d in decisions),
                   avg_eligible=float(np.mean([d.record["eligible"] for d in decisions])),
                   halts=halts, blocked_buys=blocks, ledger=dict(records=len(lines), valid=verify_ledger(args.ledger),
                   last_hash=json.loads(lines[-1])["hash"], sha256=sha(args.ledger)),
                   replay=stats(res, rf.rf_period, years), equal_weight_same_limits=stats(ew, rf.rf_period, years),
                   cash_ann_return=float(np.prod(1 + rf.rf_period.reindex(sessions[:-1]).to_numpy()) ** (1 / years) - 1))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    yearly = pd.DataFrame({k: v.returns.groupby(v.returns.index.year).apply(lambda r: (1 + r).prod() - 1)
                           for k, v in (("replay", res), ("equal_weight", ew))}).round(4)
    yearly.to_csv(OUT / "by_year.csv")
    print(json.dumps(summary, indent=1))
    print(yearly.to_string())


if __name__ == "__main__":
    main()
