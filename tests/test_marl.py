"""Step 6: the replay environment on a toy market (hand-checked rewards), the gate, and reward-gaming checks."""

import json

import numpy as np
import pandas as pd
import pytest

from aegis.marl import ppo
from aegis.marl.env import COSTS, Env, Market
from aegis.marl.policies import DOWN, FLAT, HOLD, UP, Bandit, Fixed, Heuristic, alloc_mask, run_episode, to_target
from aegis.paper import run
from aegis.retrieval.evidence import verify_ledger

SECTOR = {"A": "s1", "B": "s1", "C": "s2", "D": "s3"}


def toy(K=6, opens=None, lcb=None, valid=1.0, contradicted=0.0, news_z=0.0, seed=0, rf=0.0):
    n = len(SECTOR)
    S = 5 * K + 1
    sessions = pd.bdate_range("2021-01-04", periods=S)
    if opens is None:
        rng = np.random.default_rng(seed)
        opens = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (S, n)), axis=0))
    mu = np.full((K, n), 0.01) if lcb is None else np.asarray(lcb, float) + 0.0
    lcb = np.full((K, n), 0.005) if lcb is None else np.asarray(lcb, float)
    full = lambda x: np.full((K, n), float(x)) if np.isscalar(x) else np.asarray(x, float)  # noqa: E731
    ev = dict(valid=full(valid), conf=full(0.8), recent=full(1), conflicts=full(0), contradicted=full(contradicted))
    return Market(sessions, list(SECTOR), SECTOR, np.asarray(opens, float), np.full(S, rf), np.arange(K) * 5,
                  mu, np.full((K, n), 0.001), lcb, np.ones((K, n)), full(news_z), ev,
                  np.full((K, n), json.dumps(["chunk"]), dtype=object))


def step(env, request, target, priority=None):
    env.evidence_obs()
    env.check(np.asarray(request, bool), priority)
    env.alloc_obs()
    return env.trade(np.asarray(target, float))


def test_reward_matches_a_hand_calculation():
    S = 11
    opens = np.full((S, 4), 100.0)
    opens[2:, 0] = 110.0  # A gains 10% from the open of session 1 to the open of session 2
    env = Env(toy(K=2, opens=opens))
    env.reset()
    r = step(env, [1, 0, 0, 0], [0.15, 0, 0, 0])
    cost = 0.15 * 5e-4
    nav = (1 - cost) * (0.15 * 1.1 + 0.85)
    assert env.nav == pytest.approx(nav, rel=1e-12)
    # drawdown is back to zero by the end of the period, so only trading cost (again) and the check are charged
    assert r == pytest.approx(np.log(nav) - COSTS.turnover * cost - COSTS.tool, rel=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_episode_replays_exactly_through_the_paper_engine(seed, tmp_path):
    rng = np.random.default_rng(seed)
    m = toy(K=10, seed=seed, lcb=rng.normal(0.002, 0.004, (10, 4)), valid=(rng.random((10, 4)) > 0.2) * 1.0)
    env = Env(m)
    env.reset()
    while not env.done:
        env.evidence_obs()
        env.check(rng.random(4) < 0.6, rng.random(4))
        env.alloc_obs()
        a = np.where(alloc_mask(env), rng.random((4, 4)), -1).argmax(1)
        target = to_target(env, a, rng.random(4)) if rng.random() < 0.8 else rng.normal(0.2, 0.3, 4)  # some garbage
        env.trade(target)
    opens, rf, decisions = env.frames()
    res = run(decisions, opens, rf, SECTOR, ledger=tmp_path / "l.jsonl")
    np.testing.assert_allclose(res.nav.to_numpy()[1:], env.navs, rtol=0, atol=1e-13)
    assert verify_ledger(tmp_path / "l.jsonl")


def test_nothing_is_bought_without_a_fresh_valid_check():
    env = Env(toy())
    env.reset()
    step(env, [0, 0, 0, 0], [0.15, 0.15, 0, 0])
    assert (env.w == 0).all()
    env2 = Env(toy(contradicted=1.0, valid=0.0))
    env2.reset()
    step(env2, [1, 1, 0, 0], [0.15, 0.15, 0, 0])
    assert (env2.w == 0).all()  # checked, but the evidence was contradicted


def test_gate_refuses_checks_without_a_material_reason():
    env = Env(toy(lcb=np.full((6, 4), -0.01)))
    env.reset()
    env.evidence_obs()
    granted, _ = env.check(np.ones(4, bool))
    assert not granted.any()
    env3 = Env(toy(lcb=np.full((6, 4), -0.01), news_z=3.0))  # an unusual news burst is a reason
    env3.reset()
    env3.evidence_obs()
    assert env3.check(np.ones(4, bool))[0].all()


def test_repeat_requests_are_throttled_and_penalised():
    m = toy()
    a, b = Env(m), Env(m)
    for e in (a, b):
        e.reset()
        step(e, [1, 0, 0, 0], [0, 0, 0, 0])
    ra = step(a, [1, 0, 0, 0], [0, 0, 0, 0])  # A's check from the last decision still counts
    rb = step(b, [0, 0, 0, 0], [0, 0, 0, 0])
    assert a.log[-1]["throttled"] == 1 and a.log[-1]["checks"] == 0
    assert ra == pytest.approx(rb - COSTS.false_alert)


def test_budget_keeps_the_highest_priority_requests():
    env = Env(toy(), costs=type(COSTS)(budget=2))
    env.reset()
    env.evidence_obs()
    granted, _ = env.check(np.ones(4, bool), priority=np.array([0.1, 0.9, 0.5, 0.2]))
    assert granted.tolist() == [False, True, True, False]


def test_a_breaching_proposal_buys_nothing():
    env = Env(toy())
    env.reset()
    step(env, [1, 1, 1, 1], [0.9, 0.1, 0.1, 0.1])
    assert (env.w == 0).all() and env.log[-1]["breach"]


def test_churning_loses_to_holding_in_a_flat_market():
    flat = np.full((31, 4), 100.0)
    churn, hold = Env(toy(opens=flat)), Env(toy(opens=flat))
    for e in (churn, hold):
        e.reset()
    rewards = {"churn": 0.0, "hold": 0.0}
    for k in range(6):
        for name, e in (("churn", churn), ("hold", hold)):
            e.evidence_obs()
            e.check(np.array([not e.fresh()[0], 0, 0, 0], bool))
            e.alloc_obs()
            a = np.full(4, HOLD)
            a[0] = (UP if k % 2 == 0 else DOWN) if name == "churn" else (UP if k == 0 else HOLD)
            rewards[name] += e.trade(to_target(e, a, np.ones(4)))
    assert rewards["churn"] < rewards["hold"] < 0  # costs only, and churn pays far more


def test_checking_for_nothing_costs_reward():
    flat = np.full((31, 4), 100.0)
    a, b = Env(toy(opens=flat)), Env(toy(opens=flat))
    a.reset(), b.reset()
    assert step(a, [1, 1, 1, 1], [0, 0, 0, 0]) == pytest.approx(step(b, [0, 0, 0, 0], [0, 0, 0, 0]) - 4 * COSTS.tool)


def test_to_target_never_asks_for_a_breach_even_after_drift():
    opens = np.full((31, 4), 100.0)
    opens[4:, 0] = 160.0  # after the ramp-in finishes, A drifts far above its cap
    env = Env(toy(opens=opens))
    env.reset()
    step(env, [1, 1, 1, 1], [0.15, 0.10, 0.15, 0.15])
    assert env.w[0] > 0.15
    env.evidence_obs()
    env.check(np.zeros(4, bool))
    env.alloc_obs()
    target = to_target(env, np.array([HOLD, UP, UP, FLAT]), np.ones(4))
    assert target[0] <= 0.15 + 1e-12 and target[3] == 0
    env.trade(target)
    assert not env.log[-1]["breach"]


def test_scripted_policies_run_and_respect_the_rules():
    m = toy(K=10, lcb=np.random.default_rng(1).normal(0.002, 0.004, (10, 4)))
    for policy in (Fixed(), Heuristic(), Bandit().fit(Env(m), 0, 10)):
        env = run_episode(Env(m), policy)
        assert len(env.log) == 10 and not any(x["breach"] for x in env.log)
        assert all(x["checks"] <= COSTS.budget for x in env.log)


@pytest.mark.parametrize("kind", ppo.KINDS)
def test_training_is_deterministic_for_a_seed(kind):
    m = toy(K=12, lcb=np.random.default_rng(2).normal(0.002, 0.004, (12, 4)))
    cfg = ppo.Config(envs=2, steps=8, episode=6, updates=3, minibatch=8)
    nets = [ppo.train(m, kind, 7, (0, 12), cfg)[0] for _ in range(2)]
    assert ppo.digest(nets[0]) == ppo.digest(nets[1])
    env = run_episode(Env(m), ppo.Learned(nets[0]))
    assert len(env.log) == 12


def test_mappo_learns_to_buy_a_stock_that_always_rises():
    S = 5 * 12 + 1
    opens = np.full((S, 4), 100.0)
    opens[:, 0] = 100 * 1.004 ** np.arange(S)  # A rises 0.4% a session; the rest are flat
    lcb = np.full((12, 4), -0.01)
    lcb[:, 0] = 0.01
    m = toy(K=12, opens=opens, lcb=lcb)
    net, hist = ppo.train(m, "mappo", 0, (0, 12), ppo.Config(envs=4, steps=16, episode=6, updates=40, minibatch=32))
    env = run_episode(Env(m), ppo.Learned(net))
    assert env.w[0] > 0.10 and np.mean(hist[-5:]) > np.mean(hist[:5])


def test_numpy_limits_match_the_paper_engine():
    from aegis.backtest import apply_limits
    env = Env(toy())
    rng = np.random.default_rng(0)
    for _ in range(200):
        t = rng.random(4) * rng.choice([0.1, 0.3, 1.0])
        ref = apply_limits(pd.Series(t, index=list(SECTOR)), SECTOR).to_numpy()
        np.testing.assert_allclose(env.limit(t), ref, rtol=0, atol=1e-15)


def boundary_market(after_cutoff_multiplier=1.0):
    """Two December decisions, but the second realizes its outcome in January."""
    m = toy(K=3, opens=np.full((16, 4), 100.0))
    m.sessions = pd.bdate_range("2021-12-22", periods=16)
    m.opens[m.sessions >= "2022-01-01", 0] *= after_cutoff_multiplier
    return m


def test_market_window_purges_outcomes_crossing_the_year_boundary():
    m = boundary_market()
    assert m.window(2021, 2021) == (0, 1)
    assert m.sessions[m.dec[1]].year == 2021
    assert m.sessions[m.outcome_end(1)].year == 2022
    assert m.window(2022, 2022) == (2, 1)
    # The last decision's shorter outcome ends at the last available open.
    assert m.outcome_end(2) == len(m.sessions) - 1


def test_cutoff_rewards_and_replay_are_invariant_to_later_prices(tmp_path):
    envs = []
    for i, jump in enumerate((1.0, 1.5)):
        m = boundary_market(jump)
        env = run_episode(Env(m), Fixed(), *m.window(2021, 2021))
        opens, rf, decisions = env.frames()
        assert opens.index.max() == pd.Timestamp("2021-12-29")
        assert len(env.log) == 1
        replay = run(decisions, opens, rf, SECTOR, ledger=tmp_path / f"cutoff_{i}.jsonl")
        np.testing.assert_allclose(replay.nav.to_numpy()[1:], env.navs, rtol=0, atol=1e-13)
        envs.append(env)
    assert envs[0].log == envs[1].log
    np.testing.assert_array_equal(envs[0].navs, envs[1].navs)


def test_valid_in_bound_outcomes_still_affect_rewards():
    unchanged, changed = boundary_market(), boundary_market()
    changed.opens[3:, 0] *= 1.1  # occurs before the retained outcome's December 29 end
    envs = [run_episode(Env(m), Fixed(), *m.window(2021, 2021)) for m in (unchanged, changed)]
    assert envs[0].log[0]["reward"] != envs[1].log[0]["reward"]


def test_empty_or_unrealizable_windows_fail_clearly():
    m = boundary_market()
    with pytest.raises(ValueError, match="no complete decision outcomes"):
        m.window(2020, 2020)
    with pytest.raises(ValueError, match="start year"):
        m.window(2022, 2021)
    # An archive ending exactly on its sole decision has no open-to-open outcome.
    m = toy(K=1)
    m.dec = np.array([len(m.sessions) - 1])
    with pytest.raises(ValueError, match="no complete decision outcomes"):
        m.window(2021, 2021)


def test_ppo_sampling_uses_only_the_purged_training_window():
    cfg = ppo.Config(envs=1, steps=2, episode=1, updates=1, minibatch=2, hidden=(8,))
    nets = []
    for jump in (1.0, 1.5):
        m = boundary_market(jump)
        window = m.window(2021, 2021)
        assert window == (0, 1)
        nets.append(ppo.train(m, "mappo", 7, window, cfg)[0])
    # Every sampled episode is the one retained decision; future prices cannot
    # affect the training rewards, gradients or final network.
    assert ppo.digest(nets[0]) == ppo.digest(nets[1])


def synthetic_training_artifacts(tmp_path, monkeypatch):
    """Opaque artifact bytes exercise provenance without loading/fitting models."""
    import run_marl
    monkeypatch.setattr(run_marl, "MODELS", tmp_path)
    names = ["bandit.npy", "heuristic.json"] + [f"{kind}_{seed}.pt" for kind in ppo.KINDS for seed in run_marl.SEEDS]
    for name in names:
        (tmp_path / name).write_bytes(f"synthetic {name}".encode())
    return run_marl


def test_legacy_marl_models_are_rejected_before_deserialization(tmp_path, monkeypatch):
    script = synthetic_training_artifacts(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="provenance is missing"):
        script.policies(boundary_market())


def test_eval_refuses_legacy_models_without_overwriting_reports(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    script = synthetic_training_artifacts(tmp_path, monkeypatch)
    out = tmp_path / "reports"
    out.mkdir()
    sentinel = out / "gate.json"
    sentinel.write_text('"historical and invalidated"')
    monkeypatch.setattr(script, "OUT", out)
    monkeypatch.setattr(script, "Market", SimpleNamespace(load=boundary_market))
    monkeypatch.setattr(sys, "argv", ["run_marl.py", "--eval"])
    with pytest.raises(RuntimeError, match="provenance is missing"):
        script.main()
    assert sentinel.read_text() == '"historical and invalidated"'


def test_training_manifest_is_deterministic_and_records_purged_endpoints(tmp_path, monkeypatch):
    script = synthetic_training_artifacts(tmp_path, monkeypatch)
    m = boundary_market()
    script.write_training_manifest(m)
    first = (tmp_path / "training_manifest.json").read_bytes()
    script.verify_training_manifest(m)
    script.write_training_manifest(m)
    assert (tmp_path / "training_manifest.json").read_bytes() == first
    saved = json.loads(first)
    assert saved["protocol"] == "marl-purged-outcomes-v1"
    assert saved["window"]["decisions"] == 1
    assert saved["window"]["last_outcome"] == "2021-12-29"
    assert len(saved["artifact_sha256"]) == 17
    # Evaluation-period changes do not change the training inputs fingerprint.
    script.verify_training_manifest(boundary_market(1.5))


@pytest.mark.parametrize("change", ["model", "training_input", "window", "code", "protocol"])
def test_training_manifest_rejects_changed_provenance(tmp_path, monkeypatch, change):
    script = synthetic_training_artifacts(tmp_path, monkeypatch)
    m = boundary_market()
    script.write_training_manifest(m)
    if change == "model":
        (tmp_path / "mappo_0.pt").write_bytes(b"other model")
    elif change == "training_input":
        m.opens[2, 0] += 1
    elif change == "window":
        monkeypatch.setattr(script, "TRAIN", (2021, 2022))
    elif change == "code":
        saved = json.loads((tmp_path / "training_manifest.json").read_text())
        saved["code_sha256"]["src/aegis/marl/env.py"] = "old code"
        (tmp_path / "training_manifest.json").write_text(json.dumps(saved))
    else:
        monkeypatch.setattr(script, "TRAINING_PROTOCOL", "other-protocol")
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        script.verify_training_manifest(m)


@pytest.mark.parametrize("failure_stage", ["simple", "ppo"])
def test_incomplete_training_cannot_keep_or_publish_a_manifest(tmp_path, monkeypatch, failure_stage):
    script = synthetic_training_artifacts(tmp_path, monkeypatch)
    m = boundary_market()
    script.write_training_manifest(m)
    def failed_fit(_):
        raise RuntimeError("synthetic fitting failure")
    if failure_stage == "simple":
        monkeypatch.setattr(script, "fit_simple", failed_fit)
    else:
        monkeypatch.setattr(script, "fit_simple", lambda _: None)
        class FailedPool:
            def __enter__(self):
                return self
            def __exit__(self, *_):
                return False
            def map(self, *_):
                assert not (tmp_path / "training_manifest.json").exists()
                raise RuntimeError("synthetic fitting failure")
        monkeypatch.setattr(script, "Pool", lambda _: FailedPool())
    with pytest.raises(RuntimeError, match="synthetic fitting failure"):
        script.fit_models(m, 1)
    assert not (tmp_path / "training_manifest.json").exists()
    (tmp_path / "mappo_0.pt").unlink()
    with pytest.raises(RuntimeError, match="artifacts are incomplete"):
        script.write_training_manifest(m)
    assert not (tmp_path / "training_manifest.json").exists()


def test_completed_fitting_publishes_provenance_after_every_model(tmp_path, monkeypatch):
    script = synthetic_training_artifacts(tmp_path, monkeypatch)
    m = boundary_market()
    script.write_training_manifest(m)
    def simple_fit(_):
        assert not (tmp_path / "training_manifest.json").exists()
        (tmp_path / "bandit.npy").write_bytes(b"new bandit")
    monkeypatch.setattr(script, "fit_simple", simple_fit)
    class CompletedPool:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False
        def map(self, _, jobs):
            assert not (tmp_path / "training_manifest.json").exists()
            results = []
            for kind, seed in jobs:
                (tmp_path / f"{kind}_{seed}.pt").write_bytes(f"new {kind} {seed}".encode())
                results.append((kind, seed, [0.1]))
            return results
    monkeypatch.setattr(script, "Pool", lambda _: CompletedPool())
    assert len(script.fit_models(m, 1)) == 15
    script.verify_training_manifest(m)


def test_saved_replay_fixtures_reproduce_exactly(tmp_path):
    """Gate M0 asks for at least 100 replay fixtures that reproduce exactly (needs data/marl and the models)."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    fixtures = root / "tests" / "fixtures" / "marl_replay.json"
    if not fixtures.exists() or not (root / "data" / "marl" / "models" / "mappo_0.pt").exists():
        pytest.skip("needs data/marl and the trained models (python scripts/run_marl.py)")
    sys.path.insert(0, str(root / "scripts"))
    import run_marl
    want = json.loads(fixtures.read_text())
    m = Market.load()
    checked = 0
    for name, _, _, policy, version in run_marl.policies(m):
        assert want[name]["version"] == version
        _, _, got = run_marl.replay(m, name, policy, version, run_marl.TEST, tmp_path / f"{name}.jsonl")
        assert got == want[name]["decisions"], name
        checked += len(got)
    assert checked >= 100
