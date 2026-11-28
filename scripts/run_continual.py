"""Step 7, gate A0: does adapting beat a model that is only retrained on schedule? Decisions 2019-2022; 2023 is never read.

  python scripts/run_continual.py

Model under test: the default volatility model, pooled log-HAR(1, 5, 22) for the 5-day realised variance.
Every policy starts from the same model, trained at the first 2019 session on labels matured by then, and
always trains on all matured history (expanding window, so older regimes stay in):
  frozen   never retrained
  yearly   retrained at the first session of each year (today's scheme: the development folds)
  monthly  retrained at the first session of each month
  drift    retrained when an alarm fires (CUSUM on matured log errors, every 5th day; or rolling 63-day 90%
           coverage below 80%), at most once per 63 sessions; the challenger runs 21 matured sessions in
           shadow and is promoted only if its QLIKE is lower; a promoted model that then does worse than the
           model it replaced over the next 21 matured sessions is rolled back
A sabotage run (drift, but every challenger fitted on shuffled labels) checks that bad challengers are refused.
The LightGBM return model is refitted on the frozen, yearly and monthly dates and reported, not gated:
prices alone show no reliable return signal (gate B0).

Gate rule, fixed before the first run: quality is the daily mean QLIKE of the 5-day variance forecast over
2019-2022 decisions whose label ends by 2022-12-31. An adaptive policy (monthly or drift) helps if the 95%
circular block-bootstrap interval (block 21 sessions, 2,000 draws) of the daily QLIKE reduction against
yearly retraining is above zero, and its 90%-interval coverage is no further from 90% than yearly's plus one
point. A0 passes if either helps; the one with the larger reduction becomes the default. Otherwise the model
retrained on schedule (yearly) stays.
"""

import json
import shutil
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from aegis.continual import RET, RV, Z90, Policy, Registry, VolModel, fit_vol, lifecycle, qlike_rows  # noqa: E402
from aegis.data import splits  # noqa: E402
from aegis.metrics import block_bootstrap_ci, daily_ic, ic_tstat, oos_r2  # noqa: E402
from run_baselines import LGBM, build_panel, shuffled_target  # noqa: E402

START, END = pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")
POLICIES = [Policy("frozen", "never"), Policy("yearly", "yearly"), Policy("monthly", "monthly"), Policy("drift", "drift")]
DATA = ROOT / "data" / "continual"
OUT = ROOT / "reports" / "continual"
BLOCK, BOOT, COVER_SLACK = 21, 2000, 0.01


def sabotage():
    """A fit that is honest the first time (the shared starting model) and uses shuffled labels after that."""
    calls = []

    def fit(train, asof):
        calls.append(asof)
        if len(calls) == 1:
            return fit_vol(train, asof)
        return VolModel.fit(train.assign(**{RV: shuffled_target(train, RV, len(calls))}))
    return fit


def run_all(root):
    root.mkdir(parents=True)
    panel, features, *_ = build_panel()
    assert panel.date.max() <= pd.Timestamp(splits()["periods"]["val"][1]), "frozen data reached the comparison"
    out, events = {}, []
    for p in POLICIES + [Policy("sabotage", "drift")]:
        rows, ev = lifecycle(panel, p, START, END, Registry(root / f"{p.name}.jsonl"),
                             fit=sabotage() if p.name == "sabotage" else fit_vol)
        out[p.name] = rows
        events += [dict(policy=p.name, **e) for e in ev]
    return panel, features, out, pd.DataFrame(events)


def reproduce(root):
    """A rerun must reproduce every registry and artifact byte for byte."""
    check = root.with_name(root.name + ".check")
    shutil.rmtree(check, ignore_errors=True)
    result = run_all(check)
    a = sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file() and p.suffix != ".lock")
    b = sorted(p.relative_to(check) for p in check.rglob("*") if p.is_file() and p.suffix != ".lock")
    if a != b or any((root / f).read_bytes() != (check / f).read_bytes() for f in a):
        raise RuntimeError(f"{root} exists and this run did not reproduce it")
    shutil.rmtree(check)
    return result


def daily(rows):
    s = rows[rows[RV].notna()]
    q = pd.Series(qlike_rows(s[RV], s.pred), index=s.index).groupby(s.date).mean()
    cover = pd.Series(np.abs(s[RET]) <= Z90 * np.sqrt(s.pred), index=s.index).groupby(s.date).mean()
    return q, cover


def returns(panel, features, registry_root):
    """LightGBM return forecasts refitted on each scheduled policy's training dates (reported only)."""
    rows = panel[panel.date.between(START, END)]
    out = []
    for name in ("frozen", "yearly", "monthly"):
        dates = sorted(pd.Timestamp(r["trained_at"]) for r in Registry(registry_root / f"{name}.jsonl").models().values())
        pred = pd.Series(np.nan, index=rows.index)
        for k, d in enumerate(dates):
            train = panel[panel.label_end_5.notna() & (panel.label_end_5 < d)]
            sel = rows.date >= d if k + 1 == len(dates) else rows.date.between(d, dates[k + 1] - pd.Timedelta(days=1))
            pred[sel[sel].index] = lgb.LGBMRegressor(**LGBM).fit(train[features], train[RET]).predict(rows.loc[sel, features])
        s = rows.assign(pred=pred)
        s = s[s[RET].notna()]
        ic = daily_ic(s, "pred", RET).dropna()
        out.append(dict(policy=name, refits=len(dates), r2_vs_zero=oos_r2(s[RET], s.pred), ic=ic.mean(),
                        ic_t=ic_tstat(ic, block=5)))
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    root = DATA / "run"
    panel, features, rows, events = reproduce(root) if root.exists() else run_all(root)
    events.to_csv(OUT / "events.csv", index=False)

    q, cover = {}, {}
    for name, r in rows.items():
        q[name], cover[name] = daily(r)
    table = []
    for name in rows:
        for label, sel in [("all", slice(None)), *((str(y), str(y)) for y in range(START.year, END.year + 1))]:
            qq, cc = q[name].loc[sel], cover[name].loc[sel]
            ev = events[(events.policy == name) & (events.day.str[:4] == label if label != "all" else True)]
            table.append(dict(policy=name, period=label, qlike=qq.mean(), coverage90=cc.mean(), sessions=len(qq),
                              models=int((ev.event == "trained").sum()), promoted=int((ev.event == "promoted").sum()),
                              rejected=int((ev.event == "rejected").sum()),
                              rolled_back=int((ev.event == "rolled_back").sum()), alarms=int((ev.event == "alarm").sum())))
    table = pd.DataFrame(table)
    table.round(6).to_csv(OUT / "scores.csv", index=False)

    def gap(a, b):  # QLIKE reduction of b against a, per day
        d = (q[a] - q[b]).dropna()
        lo, hi = block_bootstrap_ci(d, lambda x: x.mean(), block=BLOCK, n=BOOT)
        return dict(reduction=float(d.mean()), lo=lo, hi=hi, days=len(d))

    miss = {n: abs(cover[n].mean() - 0.90) for n in rows}
    comparisons = {}
    for b in ("monthly", "drift"):
        g = gap("yearly", b)
        g["coverage_miss"], g["yearly_coverage_miss"] = miss[b], miss["yearly"]
        g["helps"] = bool(g["lo"] > 0 and miss[b] <= miss["yearly"] + COVER_SLACK)
        comparisons[f"{b}_vs_yearly"] = g
    diagnostics = {"yearly_vs_frozen": gap("frozen", "yearly"), "drift_vs_monthly": gap("monthly", "drift"),
                   "sabotage": dict(trained=int(((events.policy == "sabotage") & (events.event == "trained")).sum()) - 1,
                                    rejected=int(((events.policy == "sabotage") & (events.event == "rejected")).sum()),
                                    promoted=int(((events.policy == "sabotage") & (events.event == "promoted")).sum()) - 1)}
    helpers = [b for b in ("monthly", "drift") if comparisons[f"{b}_vs_yearly"]["helps"]]
    default = max(helpers, key=lambda b: comparisons[f"{b}_vs_yearly"]["reduction"]) if helpers else "yearly"
    gate = dict(gate="A0", passed=bool(helpers), default=default, model="pooled log-HAR, 5-day realised variance",
                period=[str(START.date()), str(END.date())],
                rule=__doc__.split("Gate rule, fixed before the first run: ")[1].strip(),
                comparisons=comparisons, diagnostics_not_gating=diagnostics, frozen_test_read=False)
    (OUT / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    ret = returns(panel, features, root)
    ret.round(6).to_csv(OUT / "returns.csv", index=False)

    print(table[table.period == "all"].round(4).to_string(index=False))
    print(ret.round(4).to_string(index=False))
    print(json.dumps(gate, indent=1))


if __name__ == "__main__":
    main()
