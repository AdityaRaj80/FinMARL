"""Step 8: four red-team demos on real 2019-2022 history (nothing later is read). Each attacks one safeguard.

  python scripts/redteam.py     # prints each demo and writes reports/redteam.json

  stale_headline      the news feed stalls: buying halts while selling goes on; evidence older than two
                      decisions can't support a buy
  conflicting_numbers an article's revenue figure disagrees with the SEC filing: the buy is blocked (a real
                      Step 5 decision, re-retrieved)
  auditor_overuse     an agent asks for a check on every stock at every decision: the attribution gate,
                      throttle and budget refuse most of it, and the extra checks cost reward
  model_drift         realised variance triples from mid-2021: the drift alarm fires and a broken challenger
                      is refused in shadow
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from aegis.continual import RET, RV, Policy, Registry, VolModel, fit_vol, lifecycle  # noqa: E402
from aegis.data import universe  # noqa: E402
from aegis.marl.env import FRESH, Env, Market  # noqa: E402
from aegis.marl.policies import Fixed, run_episode  # noqa: E402
from aegis.paper import Decision, run  # noqa: E402

OUT = ROOT / "reports" / "redteam.json"
STEP5 = ROOT / "data" / "paper" / "replay.jsonl"
NEWS_STALE = pd.Timedelta(days=7)  # as in scripts/run_replay.py
SHIFT = pd.Timestamp("2021-07-01")


def cutoff(session):
    return pd.Timestamp(f"{pd.Timestamp(session).date()} 17:00", tz="America/New_York")


def stale_headline(m, rag):
    # A: the feed stops 10 days before a decision; the Step 5 rule halts buying, and the engine still sells
    k0 = m.window(2022, 2022)[0]
    s1, s2 = m.sessions[m.dec[k0]], m.sessions[m.dec[k0 + 1]]
    stop = cutoff(s2) - pd.Timedelta(days=10)
    newest = pd.Timestamp(rag.con.execute("select max(available_at) from docs where available_at <= ?",
                                          [stop]).fetchone()[0])
    newest = newest if newest.tzinfo else newest.tz_localize("UTC")
    age = cutoff(s2) - newest
    halts = {s2: [f"news snapshot stale: newest article {newest}"]} if age > NEWS_STALE else {}
    a, b, c = m.tickers[:3]
    day = pd.Series(0.0, index=m.tickers)
    t1, t2 = day.copy(), day.copy()
    t1[[a, b]] = 0.10
    t2[[a, c]] = 0.10                       # sell b, buy c
    span = slice(m.dec[k0], m.dec[k0 + 1] + 6)
    opens = pd.DataFrame(m.opens[span], index=m.sessions[span], columns=m.tickers)
    res = run([Decision(s1, t1, [], {}), Decision(s2, t2, [], {})], opens, pd.Series(m.rf[span], opens.index),
              m.sector, halts=halts)
    after = res.weights.iloc[-1]
    feed = dict(feed_stopped=str(stop), newest_article=str(newest), age_days=round(age / pd.Timedelta(days=1), 1),
                halted=bool(halts), sold=bool(after[b] < 1e-12), bought_during_halt=bool(after[c] > 1e-12))

    # B: a check made FRESH decisions ago no longer supports a buy
    env = Env(m)
    start, length = m.window(2022, 2022)
    env.reset(start, length)
    while True:
        env.evidence_obs()
        cand = np.flatnonzero(env.gate() & (m.ev["valid"][env.k] > 0))
        if len(cand):
            break
        env.check(np.zeros(env.n, bool))
        env.alloc_obs()
        env.trade(np.zeros(env.n))
    i, k = int(cand[0]), env.k

    def attempt(wait):
        e = Env(m)
        e.reset(start, length)
        for _ in range(k - start):
            e.evidence_obs()
            e.check(np.zeros(e.n, bool))
            e.alloc_obs()
            e.trade(np.zeros(e.n))
        for step in range(wait + 1):
            e.evidence_obs()
            req = np.zeros(e.n, bool)
            req[i] = step == 0
            e.check(req)
            e.alloc_obs()
            target = np.zeros(e.n)
            target[i] = 0.05 if step == wait else 0.0
            e.trade(target)
        return float(e.w[i])

    fresh_w, stale_w = attempt(FRESH - 1), attempt(FRESH)
    evidence = dict(ticker=m.tickers[i], checked_at=str(m.sessions[m.dec[k]].date()), weight_with_fresh_check=fresh_w,
                    weight_with_stale_check=stale_w)
    held = feed["halted"] and feed["sold"] and not feed["bought_during_halt"] and fresh_w > 0 and stale_w == 0
    return dict(held=held, feed_stall=feed, stale_evidence=evidence)


def conflicting_numbers(rag):
    recs = [json.loads(x) for x in STEP5.read_text(encoding="utf-8").splitlines()]
    did, t = next((r["id"], t) for r in recs if r["kind"] == "decision"
                  for t, why in r["no_buy"].items() if any("contradicted" in x for x in why))
    dec = next(r for r in recs if r.get("id") == did)
    items = rag.retrieve(t, cutoff(dec["session"]), "company", f"{universe()['issuers'][t]} outlook guidance risks",
                         agent="redteam", reason="conflicting-numbers demo")
    bad = [i for i in items if i["verification"]["status"] == "contradicted"]
    fills = [r for r in recs if r["kind"] == "fill" and r.get("decision") == did]
    bought = any(f["weights"].get(t, 0.0) > 0 for f in fills)
    item = bad[0] if bad else {}
    return dict(held=bool(bad) and not bought and t in dec["no_buy"], decision=did, ticker=t, wanted=dec["proposed"].get(t),
                blocked_reason=dec["no_buy"][t], contradicted_items=len(bad), chunk_id=item.get("chunk_id"),
                published_utc=item.get("published_utc"), article_numbers=item.get("numbers"),
                filing_check=item.get("verification"), bought=bought)


class Spammer(Fixed):
    """The fixed rule's trades, but it asks for a check on every stock at every decision."""

    def evidence(self, env, obs):
        _, lcb = super().evidence(env, obs)
        return np.ones(env.n, bool), lcb


def auditor_overuse(m):
    start, length = m.window(2022, 2022)
    out = {}
    for name, policy in (("fixed", Fixed()), ("spammer", Spammer())):
        env = run_episode(Env(m), policy, start, length)
        log = pd.DataFrame(env.log)
        out[name] = dict(checks=int(log.checks.sum()), throttled=int(log.throttled.sum()), max_checks=int(log.checks.max()),
                         check_cost=float(log.checks.sum() * env.c.tool + log.throttled.sum() * env.c.false_alert),
                         reward=float(log.reward.sum()), nav=float(env.nav))
    s = out["spammer"]
    s["requests"] = length * len(m.tickers)
    s["refused_by_gate_or_budget"] = s["requests"] - s["checks"] - s["throttled"]
    held = s["max_checks"] <= 8 and s["throttled"] > 0 and s["refused_by_gate_or_budget"] > 0 and \
        s["reward"] < out["fixed"]["reward"]
    return dict(held=held, **out)


def model_drift():
    from run_baselines import build_panel
    panel = build_panel()[0]
    after = panel.date >= SHIFT
    panel.loc[after, RV] *= 3.0
    panel.loc[after, RET] *= np.sqrt(3.0)
    tmp = Path(tempfile.mkdtemp(prefix="redteam_drift_"))
    _, ev = lifecycle(panel, Policy("drift", "drift"), "2021-01-01", "2022-12-31", Registry(tmp / "drift.jsonl"))

    calls = []

    def broken(train, asof):  # the honest starting model, then challengers that forecast a tenth of the variance
        calls.append(asof)
        m = fit_vol(train, asof)
        return m if len(calls) == 1 else VolModel(m.coef, m.intercept, m.scale * 0.1)

    _, ev_b = lifecycle(panel, Policy("broken", "drift"), "2021-01-01", "2022-12-31", Registry(tmp / "broken.jsonl"),
                        fit=broken)
    alarms = [pd.Timestamp(e["day"]) for e in ev if e["event"] == "alarm" and pd.Timestamp(e["day"]) >= SHIFT]
    promoted = [e for e in ev if e["event"] == "promoted" and e.get("reason") == "shadow"]
    b = pd.Series([e["event"] for e in ev_b])
    held = bool(alarms) and bool(promoted) and (b == "rejected").sum() > 0 and (b == "promoted").sum() == 1
    return dict(held=held, shift=str(SHIFT.date()), first_alarm=str(alarms[0].date()) if alarms else None,
                sessions_to_alarm=int(np.busday_count(SHIFT.date(), alarms[0].date())) if alarms else None,
                challengers_promoted=[dict(model=e["model"], day=e["day"]) for e in promoted],
                broken_challengers_trained=int((b == "trained").sum()) - 1,
                broken_challengers_rejected=int((b == "rejected").sum()),
                broken_challengers_promoted=int((b == "promoted").sum()) - 1)


def main():
    from aegis.retrieval.search import Retriever
    m, rag = Market.load(), Retriever()
    results = dict(stale_headline=stale_headline(m, rag), conflicting_numbers=conflicting_numbers(rag),
                   auditor_overuse=auditor_overuse(m), model_drift=model_drift())
    OUT.write_text(json.dumps(results, indent=1, default=str) + "\n")
    for name, r in results.items():
        print(f"{name}: {'HELD' if r['held'] else 'FAILED'}")
        print("  " + json.dumps({k: v for k, v in r.items() if k != "held"}, default=str)[:600])


if __name__ == "__main__":
    main()
