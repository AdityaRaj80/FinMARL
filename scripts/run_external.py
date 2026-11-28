"""The external period, 2024-01-01 to 2026-10-28: one run, for the four defaults. Protocol: reports/external/PROTOCOL.md.

  python scripts/run_external.py

Like scripts/run_test2023.py (left as run, for provenance), but over three years with the default yearly
retraining: a fresh fit at the start of 2024, 2025 and 2026 on labels matured by then. The script refuses to
start if the code has uncommitted changes or the period has already been run. Nothing after 2026-10-28 (the
forward shadow period) is read.
"""

import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from aegis.backtest import annual_sharpe, excess_returns  # noqa: E402
from aegis.data import external_end, load_riskfree, universe  # noqa: E402
from aegis.metrics import block_bootstrap_ci, daily_ic, ic_tstat, oos_r2, qlike  # noqa: E402
from aegis.models import HAR, VARIANCE_FLOOR, equal_weight_targets  # noqa: E402
from aegis.paper import Decision, run  # noqa: E402
from aegis.retrieval.evidence import verify_ledger  # noqa: E402
from aegis.retrieval.search import Retriever  # noqa: E402
from aegis.splits import fold_frames  # noqa: E402
from run_baselines import LGBM, build_panel  # noqa: E402
from run_replay import COST_BPS, EVERY, NEWS_STALE, SEEDS, TOP_K, Z, decide, forecasts, sha, stats  # noqa: E402

START, END = pd.Timestamp("2024-01-01"), external_end()
FOLDS = [{"train": ["2016-01-01", f"{y - 1}-12-31"], "val": [f"{y}-01-01", f"{y}-12-31" if y < END.year else str(END.date())]}
         for y in range(START.year, END.year + 1)]
OUT = ROOT / "reports" / "external"
LEDGER = ROOT / "data" / "paper" / "external.jsonl"
RAG_LEDGER = ROOT / "data" / "paper" / "external_retrieval.jsonl"
H, Z90, BLOCK, BOOT = 5, 1.645, 21, 2000
EXTERNAL = dict(external=True)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def guard():
    if LEDGER.exists() or (OUT / "summary.json").exists():
        sys.exit("The external period has already been run; it is never re-run.")
    if git("status", "--porcelain", "--", "src", "scripts", "configs", "requirements*.txt", "reports/external"):
        sys.exit("Commit the code and the protocol first: the run must match committed files.")
    if not (OUT / "PROTOCOL.md").exists():
        sys.exit("reports/external/PROTOCOL.md is missing")


def forecast_scores(panel, features):
    frames, models = [], {}
    for fold in FOLDS:
        train, _ = fold_frames(panel, fold, "label_end_5")
        lo, hi = map(pd.Timestamp, fold["val"])
        test = panel[panel.date.between(lo, hi)].copy()
        test["train_mean"] = train.y_ret_5.mean()
        test["lgbm_pooled"] = lgb.LGBMRegressor(**LGBM).fit(train[features], train.y_ret_5).predict(test[features])
        test["har_pooled"] = HAR().fit(train, "y_rv_5").predict(test)
        models[lo.year] = dict(train_rows=len(train), last_label=str(train.label_end_5.max().date()))
        frames.append(test)
    t = pd.concat(frames)
    t["ewma"], t["roll_21"] = t.ewma_var * H, t.vol_21 ** 2 * H
    s = t[t.label_end_5.notna() & (t.label_end_5 <= END)]
    rv = s.y_rv_5.clip(lower=VARIANCE_FLOOR)

    def block(g):
        ic = daily_ic(g, "lgbm_pooled", "y_ret_5").dropna()
        g_rv = g.y_rv_5.clip(lower=VARIANCE_FLOOR)
        return dict(rows=len(g), r2_vs_zero=oos_r2(g.y_ret_5, g.lgbm_pooled),
                    r2_vs_train_mean=oos_r2(g.y_ret_5, g.lgbm_pooled, g.train_mean), ic=float(ic.mean()),
                    ic_t=ic_tstat(ic, block=H),
                    **{f"qlike_{m}": qlike(g_rv, g[m]) for m in ("har_pooled", "ewma", "roll_21")},
                    **{f"coverage90_{m}": float((g.y_ret_5.abs() <= Z90 * np.sqrt(g[m])).mean())
                       for m in ("har_pooled", "ewma", "roll_21")})

    by_year = {str(y): block(g) for y, g in s.groupby(s.date.dt.year)}
    gaps = {}
    for ref in ("ewma", "roll_21"):
        d = (pd.Series(rv / s[ref] - np.log(rv / s[ref]) - 1, index=s.index)
             - pd.Series(rv / s.har_pooled - np.log(rv / s.har_pooled) - 1, index=s.index)).groupby(s.date).mean()
        lo, hi = block_bootstrap_ci(d, lambda x: x.mean(), block=BLOCK, n=BOOT)
        gaps[f"har_vs_{ref}"] = dict(qlike_reduction=float(d.mean()), lo=lo, hi=hi, days=len(d))
    return dict(all=block(s), by_year=by_year, variance_gaps=gaps, models=models)


def year_stats(res, rf):
    out = {}
    for y, r in res.returns.groupby(res.returns.index.year):
        out[str(y)] = dict(ret=float((1 + r).prod() - 1), sharpe=float(annual_sharpe(r, rf)),
                           avg_invested=float(res.weights.loc[r.index].sum(axis=1).mean()))
    return out


def main():
    guard()
    commit = git("rev-parse", "HEAD")
    panel, features, tickers, px, sector = build_panel(until=END, **EXTERNAL)
    assert panel.date.max() <= END, "data past the external period reached the run"
    scores = forecast_scores(panel, features)

    fc, versions = forecasts(panel, features, folds=FOLDS)
    sessions = pd.DatetimeIndex(sorted(fc.date.unique()))
    opens = px[px.ticker.isin(tickers)].pivot(index="date", columns="ticker", values="adj_open").loc[sessions, tickers]
    rf = load_riskfree(until=END, **EXTERNAL)
    rag = Retriever(ledger=RAG_LEDGER)
    decisions = decide(fc, sessions, tickers, rf, rag, universe()["issuers"], versions, holdout=True)
    header = dict(script="scripts/run_external.py", commit=commit, protocol=sha(OUT / "PROTOCOL.md"),
                  period=[str(sessions[0].date()), str(sessions[-1].date())], folds=FOLDS,
                  params=dict(seeds=list(SEEDS), z=Z, top_k=TOP_K, every=EVERY, news_stale_days=NEWS_STALE.days,
                              lgbm=LGBM),
                  rag=rag.version, models=versions)
    res = run(decisions, opens, rf.rf_period, sector, COST_BPS, ledger=LEDGER, header=header)
    years = (len(sessions) - 1) / 252
    ew = run([Decision(d, t) for d, t in equal_weight_targets(sessions, tickers, 21).dropna().iterrows()],
             opens, rf.rf_period, sector, COST_BPS)
    a, b = excess_returns(res.returns, rf.rf_period), excess_returns(ew.returns, rf.rf_period)
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    stat = lambda x: (x.a.mean() / x.a.std() - x.b.mean() / x.b.std()) * np.sqrt(252)  # noqa: E731
    lo, hi = block_bootstrap_ci(d, stat, block=BLOCK, n=BOOT)
    blocks = {}
    for dec in decisions:
        for rs in dec.no_buy.values():
            for r in rs:
                blocks[r] = blocks.get(r, 0) + 1
    strategy = dict(decisions=len(decisions), evidence_checks=sum(len(x.record["evidence"]) for x in decisions),
                    halted_decisions=sum(bool(x.halt) for x in decisions), blocked_buys=blocks,
                    fixed_rule=stats(res, rf.rf_period, years), equal_weight_same_limits=stats(ew, rf.rf_period, years),
                    sharpe_gap=dict(fixed_minus_equal_weight=float(stat(d)), lo=lo, hi=hi, days=len(d)),
                    fixed_rule_by_year=year_stats(res, rf.rf_period), equal_weight_by_year=year_stats(ew, rf.rf_period),
                    ledger=dict(valid=verify_ledger(LEDGER), sha256=sha(LEDGER)))

    OUT.mkdir(parents=True, exist_ok=True)
    summary = dict(test="external period, run once", commit=commit, period=[str(START.date()), str(END.date())],
                   forward_shadow_read=False, forecasts=scores, strategy=strategy,
                   retraining="yearly: refitted at the start of 2024, 2025 and 2026")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
