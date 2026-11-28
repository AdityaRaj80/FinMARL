"""Step 6, gate M0: the comparison ladder, trained on 2019-2021 and judged on held-out 2022. 2023 is never read.

  python scripts/run_marl.py           # train PPO, IPPO and MAPPO x 5 seeds (parallel), then --eval
  python scripts/run_marl.py --eval    # load saved models, evaluate every rung, write reports/marl/ and fixtures

Rungs, all under the same data, gate, budget, limits and costs (aegis.marl.env.COSTS):
  fixed (the Step 5 rule), heuristic bands (exit rank picked on 2019-2021), contextual bandit (fitted on
  2019-2021), single PPO coordinator, IPPO, MAPPO. Learned rungs use the plan's starting settings, untuned.
Every evaluation replays through aegis.paper.run, which re-checks the limits and writes a ledger. A rerun
must reproduce an existing ledger byte for byte, or the script stops.

Gate rule, fixed before the first evaluation: quality is the annualised Sharpe ratio of weekly excess log
returns, net of trading costs; cost is trading cost plus evidence-check cost. MAPPO passes against a rung if
the 95% block-bootstrap interval of the Sharpe difference is above zero at no more cost, or if it matches
quality (the interval includes zero and the difference is at least -0.10) at no more than 80% of the cost.
It must pass against the fixed pipeline and against the stronger of the heuristic and the bandit.
"""

import argparse
import hashlib
import json
from dataclasses import asdict
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from aegis.marl import ppo  # noqa: E402
from aegis.marl.env import COSTS, MARL, Env, Market  # noqa: E402
from aegis.marl.policies import Bandit, Fixed, Heuristic, run_episode  # noqa: E402
from aegis.metrics import block_bootstrap_ci  # noqa: E402
from aegis.paper import run  # noqa: E402

SEEDS = range(5)
TRAIN, TEST = (2019, 2021), (2022, 2022)
EXIT_RANKS = (8, 12, 16, 20)
MODELS, RUNS = MARL / "models", MARL / "runs"
OUT = ROOT / "reports" / "marl"
FIXTURES = ROOT / "tests" / "fixtures" / "marl_replay.json"
BLOCK, BOOT = 4, 2000
TRAINING_PROTOCOL = "marl-purged-outcomes-v1"


def training_manifest(m):
    """Deterministic provenance for purged inputs, code, settings and every fitted artifact."""
    start, length = m.window(*TRAIN)
    stop = start + length
    s0, s1 = int(m.dec[start]), m.outcome_end(stop - 1)
    inputs = dict(tickers=m.tickers, sector=m.sector,
                  sessions=[str(s) for s in m.sessions[s0:s1 + 1]],
                  opens=m.opens[s0:s1 + 1].tolist(), rf=m.rf[s0:s1 + 1].tolist(),
                  decisions=(m.dec[start:stop] - s0).tolist(),
                  **{name: getattr(m, name)[start:stop].tolist() for name in ("mu", "sd", "lcb", "news", "news_z")},
                  evidence={name: values[start:stop].tolist() for name, values in m.ev.items()})
    code = ["scripts/run_marl.py", "src/aegis/marl/env.py", "src/aegis/marl/ppo.py",
            "src/aegis/marl/policies.py", "src/aegis/paper.py", "src/aegis/backtest.py"]
    artifacts = ["bandit.npy", "heuristic.json"] + [f"{kind}_{seed}.pt" for kind in ppo.KINDS for seed in SEEDS]
    try:
        models = {name: hashlib.sha256((MODELS / name).read_bytes()).hexdigest() for name in artifacts}
    except OSError as exc:
        raise RuntimeError("MARL training artifacts are incomplete; retrain before evaluation") from exc
    return dict(protocol=TRAINING_PROTOCOL, train_years=list(TRAIN),
                window=dict(start=start, decisions=length,
                            first_decision=str(m.sessions[m.dec[start]].date()),
                            last_decision=str(m.sessions[m.dec[stop - 1]].date()),
                            last_outcome=str(m.sessions[s1].date())),
                training_inputs_sha256=hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
                code_sha256={name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8").encode()).hexdigest()
                             for name in code},
                settings=json.loads(json.dumps(dict(ppo=asdict(ppo.Config()), costs=asdict(COSTS),
                                                    seeds=list(SEEDS), exit_ranks=list(EXIT_RANKS)))),
                artifact_sha256=models)


def write_training_manifest(m):
    path = MODELS / "training_manifest.json"
    tmp = path.with_suffix(".json.new")
    tmp.write_text(json.dumps(training_manifest(m), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify_training_manifest(m):
    path = MODELS / "training_manifest.json"
    try:
        recorded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("MARL training provenance is missing or invalid; legacy models require retraining") from exc
    if recorded != training_manifest(m):
        raise RuntimeError("MARL training provenance mismatch; retrain with the current purged inputs and code")


def fit_models(m, procs):
    # A failed or interrupted fit must not leave a prior manifest blessing a
    # mixture of old and newly fitted artifacts.
    (MODELS / "training_manifest.json").unlink(missing_ok=True)
    fit_simple(m)
    with Pool(procs) as pool:
        curves = pool.map(train_one, [(k, s) for k in ppo.KINDS for s in SEEDS])
    write_training_manifest(m)
    return curves


def train_one(args):
    kind, seed = args
    m = Market.load()
    net, hist = ppo.train(m, kind, seed, m.window(*TRAIN), log=lambda s: print(s, flush=True))
    torch.save(net.state_dict(), MODELS / f"{kind}_{seed}.pt")
    return kind, seed, hist


def fit_simple(m):
    start, length = m.window(*TRAIN)
    totals = {r: sum(x["reward"] for x in run_episode(Env(m, record=False), Heuristic(r), start, length).log)
              for r in EXIT_RANKS}
    bandit = Bandit().fit(Env(m, record=False), start, length)
    np.save(MODELS / "bandit.npy", bandit.coef)
    (MODELS / "heuristic.json").write_text(json.dumps(dict(train_reward=totals, exit_rank=max(totals, key=totals.get)),
                                                     indent=1))


def policies(m):
    """Every evaluated policy as (name, rung, seed, policy, version), rebuilt from what training saved."""
    verify_training_manifest(m)
    h = json.loads((MODELS / "heuristic.json").read_text())
    bandit = Bandit()
    bandit.coef = np.load(MODELS / "bandit.npy")
    out = [("fixed", "fixed", None, Fixed(), "rule"),
           ("heuristic", "heuristic", None, Heuristic(h["exit_rank"]), f"exit_rank {h['exit_rank']}"),
           ("bandit", "bandit", None, bandit, hashlib.sha256(bandit.coef.tobytes()).hexdigest()[:16])]
    for kind in ppo.KINDS:
        for seed in SEEDS:
            net = ppo.Agents(kind)
            net.load_state_dict(torch.load(MODELS / f"{kind}_{seed}.pt"))
            out.append((f"{kind}_{seed}", kind, seed, ppo.Learned(net), ppo.digest(net)))
    return out


def replay(m, name, policy, version, period, ledger):
    """One deterministic episode, replayed through the paper engine into a new ledger.

    Returns the weekly log, the paper result and the chain hash of every decision record."""
    start, length = m.window(*period)
    env = run_episode(Env(m), policy, start, length)
    opens, rf, decisions = env.frames()
    res = run(decisions, opens, rf, m.sector, COSTS.cost_bps, ledger=ledger,
              header=dict(policy=name, version=version, period=list(period), costs=asdict(COSTS)))
    if not np.allclose(res.nav.to_numpy()[1:], env.navs, rtol=0, atol=1e-12):
        raise RuntimeError(f"{name}: the environment and the paper engine disagree")
    recs = [json.loads(x) for x in Path(ledger).read_text(encoding="utf-8").splitlines()]
    return pd.DataFrame(env.log), res, [r["hash"] for r in recs if r["kind"] == "decision"]


def evaluate(m, name, policy, version, period):
    """replay() into data/marl/runs/; an existing ledger there must be reproduced byte for byte."""
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{period[0]}_{name}.jsonl"
    tmp = path.with_name(path.name + ".new")
    tmp.unlink(missing_ok=True)
    log, res, hashes = replay(m, name, policy, version, period, tmp)
    if path.exists():
        if path.read_bytes() != tmp.read_bytes():
            raise RuntimeError(f"{path} exists and this run did not reproduce it")
        tmp.unlink()
    else:
        tmp.rename(path)
    return log, res, hashes


def sharpe(x):
    """Annualised Sharpe of weekly excess returns. A book that stays in cash earns exactly the risk-free rate,
    so its excess is rounding noise (about 1e-17) and its Sharpe is 0, not noise divided by noise."""
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return 0.0 if sd < 1e-9 else float(x.mean() / sd * np.sqrt(52))


class Scaled(Fixed):
    """Diagnostic only, not a gate rung: the fixed rule with every weight multiplied by scale."""

    def __init__(self, scale):
        self.scale = scale

    def desired(self, env):
        w, lcb = super().desired(env)
        return w * self.scale, lcb


def metrics(log, res):
    ex = log.excess
    years = len(ex) / 52
    trade, tool = log.cost.sum(), log.checks.sum() * COSTS.tool
    return dict(sharpe=sharpe(ex), ann_excess=float(np.exp(ex.sum() / years) - 1),
                max_drawdown=float((res.nav / res.nav.cummax() - 1).min()), turnover=float(res.turnover.sum() / years),
                trading_cost=float(trade / years), tool_cost=float(tool / years), total_cost=float((trade + tool) / years),
                checks=int(log.checks.sum()), throttled=int(log.throttled.sum()), avg_gross=float(log.gross.mean()),
                reward=float(log.reward.sum()))


def sharpe_gap(a, b):
    d = pd.DataFrame({"a": a, "b": b})
    stat = lambda x: sharpe(x.a) - sharpe(x.b)  # noqa: E731
    lo, hi = block_bootstrap_ci(d, stat, block=BLOCK, n=BOOT)
    return float(stat(d)), lo, hi


def verdict(gap, cost, base_cost):
    point, lo, hi = gap
    if lo > 0 and cost <= base_cost + 1e-12:
        return "better at no more cost"
    if lo <= 0 <= hi and point >= -0.10 and cost <= 0.8 * base_cost:
        return "matches at lower cost"
    return "fails"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true", help="skip training; use the saved models")
    ap.add_argument("--procs", type=int, default=5)
    args = ap.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    m = Market.load()
    if not args.eval:
        curves = fit_models(m, args.procs)
        pd.DataFrame({f"{k}_{s}": h for k, s, h in curves}).to_csv(OUT / "training_curves.csv", index_label="update")

    rows, weekly, fixtures = [], {}, {}
    for name, rung, seed, policy, version in policies(m):
        for period, label in ((TRAIN, "train"), (TEST, "test")):
            log, res, hashes = evaluate(m, name, policy, version, period)
            rows.append(dict(policy=name, rung=rung, seed=seed, period=label, version=version, **metrics(log, res)))
            if label == "test":
                weekly[name] = log.excess.to_numpy()
                fixtures[name] = dict(version=version, decisions=hashes)
    # Diagnostic, outside the gate: the fixed rule shrunk to MAPPO's average exposure on the training years.
    # It asks whether the gate's cost leg can be met just by holding less.
    tr = pd.DataFrame(rows).query("period == 'train'")
    scale = round(float(tr[tr.rung == "mappo"].avg_gross.mean() / tr[tr.rung == "fixed"].avg_gross.mean()), 4)
    for period, label in ((TRAIN, "train"), (TEST, "test")):
        log, res, _ = evaluate(m, "fixed_scaled", Scaled(scale), f"scale {scale}", period)
        rows.append(dict(policy="fixed_scaled", rung="diagnostic", seed=None, period=label, version=f"scale {scale}",
                         **metrics(log, res)))
        if label == "test":
            weekly["fixed_scaled"] = log.excess.to_numpy()
    table = pd.DataFrame(rows)
    table.round(6).to_csv(OUT / "results.csv", index=False)
    test = table[(table.period == "test") & (table.rung != "diagnostic")]
    rung = test.groupby("rung", sort=False).mean(numeric_only=True).drop(columns="seed")
    rung["seeds"] = test.groupby("rung", sort=False).size()
    rung.round(6).to_csv(OUT / "by_rung.csv")

    avg = {r: np.mean([weekly[n] for n in test[test.rung == r].policy], axis=0) for r in rung.index}
    stronger = max(("heuristic", "bandit"), key=lambda r: rung.loc[r, "sharpe"])
    comparisons = {}
    for g in ppo.KINDS:
        for b in ("fixed", "heuristic", "bandit"):
            gap = sharpe_gap(avg[g], avg[b])
            comparisons[f"{g}_vs_{b}"] = dict(sharpe_gap=gap[0], lo=gap[1], hi=gap[2], cost=rung.loc[g, "total_cost"],
                                              base_cost=rung.loc[b, "total_cost"],
                                              verdict=verdict(gap, rung.loc[g, "total_cost"], rung.loc[b, "total_cost"]))
    sc = table.query("policy == 'fixed_scaled' and period == 'test'").iloc[0]
    diagnostics = dict(scale=scale, sharpe=sc.sharpe, total_cost=sc.total_cost, avg_gross=sc.avg_gross)
    for label, a, b, cost, base in (("fixed_scaled_vs_fixed", "fixed_scaled", "fixed", sc.total_cost, rung.loc["fixed", "total_cost"]),
                                    ("mappo_vs_fixed_scaled", "mappo", "fixed_scaled", rung.loc["mappo", "total_cost"], sc.total_cost)):
        gap = sharpe_gap(weekly[a] if a == "fixed_scaled" else avg[a], weekly[b] if b == "fixed_scaled" else avg[b])
        diagnostics[label] = dict(sharpe_gap=gap[0], lo=gap[1], hi=gap[2], cost=cost, base_cost=base,
                                  verdict=verdict(gap, cost, base))
    passed = all(comparisons[f"mappo_vs_{b}"]["verdict"] != "fails" for b in ("fixed", stronger))
    gate = dict(gate="M0", passed=passed, stronger_simple_rung=stronger, test_period=list(TEST), train_period=list(TRAIN),
                rule=__doc__.split("Gate rule, fixed before the first evaluation: ")[1].strip(),
                comparisons=comparisons, diagnostics_not_gating=diagnostics, frozen_test_read=False,
                default="MAPPO" if passed else f"{stronger if rung.loc[stronger, 'sharpe'] > rung.loc['fixed', 'sharpe'] else 'fixed'}")
    (OUT / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    FIXTURES.parent.mkdir(parents=True, exist_ok=True)
    FIXTURES.write_text(json.dumps(fixtures, indent=1) + "\n")
    print(rung[["sharpe", "ann_excess", "total_cost", "trading_cost", "tool_cost", "turnover", "checks", "seeds"]]
          .round(4).to_string())
    print(json.dumps(gate, indent=1))
    print(f"{sum(len(f['decisions']) for f in fixtures.values())} replay fixtures in {FIXTURES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
