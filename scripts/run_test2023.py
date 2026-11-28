"""The frozen 2023 test: one run, for the four finished defaults. Protocol: reports/test2023/PROTOCOL.md.

  python scripts/run_test2023.py

The protocol, this script and the code it uses were committed before the run. The script refuses to start if
the code has uncommitted changes, or if the test has already been run. Data is read through 2023-12-31 only
(holdout=True), so the 2024-2026 external period stays shut.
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
from aegis.data import load_riskfree, test_end, universe  # noqa: E402
from aegis.metrics import block_bootstrap_ci, daily_ic, ic_tstat, oos_r2, qlike  # noqa: E402
from aegis.models import HAR, VARIANCE_FLOOR, equal_weight_targets  # noqa: E402
from aegis.paper import Decision, run  # noqa: E402
from aegis.retrieval.evidence import verify_ledger  # noqa: E402
from aegis.retrieval.search import Retriever  # noqa: E402
from aegis.splits import fold_frames  # noqa: E402
from run_baselines import LGBM, build_panel  # noqa: E402
from run_replay import COST_BPS, EVERY, NEWS_STALE, SEEDS, TOP_K, Z, decide, forecasts, sha, stats  # noqa: E402

START, END = pd.Timestamp("2023-01-01"), test_end()
FOLD = {"train": ["2016-01-01", "2022-12-31"], "val": [str(START.date()), str(END.date())]}
OUT = ROOT / "reports" / "test2023"
LEDGER = ROOT / "data" / "paper" / "test2023.jsonl"
RAG_LEDGER = ROOT / "data" / "paper" / "test2023_retrieval.jsonl"
H, Z90, BLOCK = 5, 1.645, 21


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def guard():
    if LEDGER.exists() or (OUT / "summary.json").exists():
        sys.exit("The 2023 test has already been run; the frozen test is never re-run.")
    if git("status", "--porcelain", "--", "src", "scripts", "configs", "requirements*.txt", "reports/test2023"):
        sys.exit("Commit the code and the protocol first: the run must match committed files.")
    if not (OUT / "PROTOCOL.md").exists():
        sys.exit("reports/test2023/PROTOCOL.md is missing")


def main():
    guard()
    commit = git("rev-parse", "HEAD")
    panel, features, tickers, px, sector = build_panel(until=END, holdout=True)
    assert panel.date.max() <= END, "data past the test year reached the run"
    train, _ = fold_frames(panel, FOLD, "label_end_5")
    test = panel[panel.date.between(START, END)].copy()
    test["scored"] = test.label_end_5.notna() & (test.label_end_5 <= END)

    # 1-2. forecasts from the 2023 yearly retrain (the default schedule): fitted once on labels matured by 2023-01-01
    y = "y_ret_5"
    test["zero"], test["train_mean"] = 0.0, train[y].mean()
    test["lgbm_pooled"] = lgb.LGBMRegressor(**LGBM).fit(train[features], train[y]).predict(test[features])
    test["har_pooled"] = HAR().fit(train, "y_rv_5").predict(test)
    test["ewma"] = test.ewma_var * H
    test["roll_21"] = test.vol_21 ** 2 * H
    s = test[test.scored]
    rv = s.y_rv_5.clip(lower=VARIANCE_FLOOR)
    ic = daily_ic(s, "lgbm_pooled", y).dropna()
    returns = dict(model="lgbm_pooled", train_rows=len(train), last_label=str(train.label_end_5.max().date()),
                   scored_rows=len(s), r2_vs_zero=oos_r2(s[y], s.lgbm_pooled),
                   r2_vs_train_mean=oos_r2(s[y], s.lgbm_pooled, s.train_mean), ic=float(ic.mean()),
                   ic_t=ic_tstat(ic, block=H))
    variance = {m: dict(qlike=qlike(rv, s[m]), coverage90=float((s[y].abs() <= Z90 * np.sqrt(s[m])).mean()))
                for m in ("har_pooled", "ewma", "roll_21")}
    gaps = {}
    for ref in ("ewma", "roll_21"):
        d = (pd.Series(rv / s[ref] - np.log(rv / s[ref]) - 1, index=s.index)
             - pd.Series(rv / s.har_pooled - np.log(rv / s.har_pooled) - 1, index=s.index)).groupby(s.date).mean()
        lo, hi = block_bootstrap_ci(d, lambda x: x.mean(), block=BLOCK, n=2000)
        gaps[f"har_vs_{ref}"] = dict(qlike_reduction=float(d.mean()), lo=lo, hi=hi, days=len(d))

    # 3. the fixed rule (Step 5) with point-in-time evidence checks, through the paper engine
    fc, versions = forecasts(panel, features, folds=[FOLD])
    sessions = pd.DatetimeIndex(sorted(fc.date.unique()))
    opens = px[px.ticker.isin(tickers)].pivot(index="date", columns="ticker", values="adj_open").loc[sessions, tickers]
    rf = load_riskfree(until=END, holdout=True)
    rag = Retriever(ledger=RAG_LEDGER)
    decisions = decide(fc, sessions, tickers, rf, rag, universe()["issuers"], versions, holdout=True)
    header = dict(script="scripts/run_test2023.py", commit=commit, protocol=sha(OUT / "PROTOCOL.md"),
                  period=[str(sessions[0].date()), str(sessions[-1].date())], fold=FOLD,
                  params=dict(seeds=list(SEEDS), z=Z, top_k=TOP_K, every=EVERY, news_stale_days=NEWS_STALE.days,
                              lgbm=LGBM),
                  rag=rag.version, models=versions)
    res = run(decisions, opens, rf.rf_period, sector, COST_BPS, ledger=LEDGER, header=header)
    years = (len(sessions) - 1) / 252
    ew = run([Decision(d, t) for d, t in equal_weight_targets(sessions, tickers, 21).dropna().iterrows()],
             opens, rf.rf_period, sector, COST_BPS)
    blocks = {}
    for d in decisions:
        for rs in d.no_buy.values():
            for r in rs:
                blocks[r] = blocks.get(r, 0) + 1
    halts = sum(bool(d.halt) for d in decisions)
    strategy = dict(decisions=len(decisions), evidence_checks=sum(len(d.record["evidence"]) for d in decisions),
                    halted_decisions=halts, blocked_buys=blocks, fixed_rule=stats(res, rf.rf_period, years),
                    equal_weight_same_limits=stats(ew, rf.rf_period, years),
                    ledger=dict(valid=verify_ledger(LEDGER), sha256=sha(LEDGER)))

    OUT.mkdir(parents=True, exist_ok=True)
    summary = dict(test="frozen 2023, run once", commit=commit, period=[str(START.date()), str(END.date())],
                   external_period_read=False, returns=returns, variance=variance, variance_gaps=gaps,
                   strategy=strategy, retraining="yearly: the models above are the 2023 retrain")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
