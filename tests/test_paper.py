"""Step 5: hard limits can't be bypassed, fail-safes block buying, the same inputs give the same ledger."""

import dataclasses
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from aegis.backtest import simulate
from aegis.paper import LIMITS, Decision, LimitBreach, check, enforce, run
from aegis.retrieval.evidence import verify_ledger

SECTOR = {"A": "tech", "B": "tech", "C": "tech", "D": "energy", "E": "energy", "F": "banks", "G": "banks", "H": "health"}


def market(n=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, len(SECTOR))), axis=0))
    return pd.DataFrame(px, idx, list(SECTOR)), pd.Series(0.0001, idx)


def legal(rng, k=8):
    w = pd.Series(0.0, index=list(SECTOR))
    w[rng.choice(list(SECTOR), k, replace=False)] = 1 / k
    return enforce(w, SECTOR)[0]


def weekly(opens, rng):
    return [Decision(s, legal(rng)) for s in opens.index[::5][:-1]]


def test_enforce_repairs_every_kind_of_breach():
    w, breaches = enforce(pd.Series({"A": 0.5, "B": -0.2, "D": np.nan, "Z": 0.3, "F": 0.9}), SECTOR)
    assert (w >= 0).all() and w.sum() <= 1 + 1e-12 and w.max() <= LIMITS.max_name + 1e-12
    assert "Z" not in w.index or w.get("Z", 0) == 0
    assert len(breaches) == 5  # unknown, non-finite, short, gross, cap
    ok, none = enforce(pd.Series({"A": 0.1, "D": 0.15}), SECTOR)
    assert none == [] and ok.to_dict() == {"A": 0.1, "D": 0.15}


def test_sector_cap_is_enforced():
    w, breaches = enforce(pd.Series({"A": 0.15, "B": 0.15, "C": 0.15}), SECTOR)
    assert w.sum() == pytest.approx(LIMITS.max_sector) and breaches


@pytest.mark.parametrize("seed", range(25))
def test_random_garbage_targets_never_break_a_limit(seed):
    rng = np.random.default_rng(seed)
    opens, rf = market(seed=seed)
    decisions = []
    for s in opens.index[: -1 : int(rng.integers(1, 6))]:
        t = pd.Series(rng.normal(0.1, 0.4, len(SECTOR)), index=list(SECTOR))
        t[rng.random(len(SECTOR)) < 0.1] = np.nan
        decisions.append(Decision(s, t, no_buy={"A": ["test"]} if rng.random() < 0.3 else {}))
    res = run(decisions, opens, rf, SECTOR)  # run() itself raises LimitBreach on any violation
    w = res.weights
    assert (w >= -1e-12).all().all() and (w.sum(axis=1) <= 1 + 1e-9).all()
    assert (res.turnover <= LIMITS.max_turnover + 1e-9).all()


def test_limits_are_frozen_and_not_a_parameter():
    with pytest.raises(dataclasses.FrozenInstanceError):
        LIMITS.max_name = 1.0
    assert not {"max_name", "max_sector", "max_turnover", "fund_first_trade"} & set(inspect.signature(run).parameters)
    opens, rf = market()
    with pytest.raises(ValueError):
        run([], opens, rf, SECTOR, cost_bps=0)


def test_check_catches_a_result_that_broke_a_limit():
    opens, rf = market(10)
    w = pd.DataFrame(0.0, opens.index, opens.columns)
    w.iloc[1:, 0] = 1.0  # all in, no turnover cap: what simulate allows and run never must
    res = simulate(w, opens, rf, 5)
    with pytest.raises(LimitBreach):
        check(res, opens, rf, pd.DataFrame(False, opens.index, opens.columns), SECTOR)


def test_halt_stops_all_buying_and_the_pending_target():
    opens, rf = market()
    rng = np.random.default_rng(1)
    first = Decision(opens.index[0], legal(rng))
    halted = Decision(opens.index[10], legal(rng), halt=["model missing"])
    res = run([first, halted], opens, rf, SECTOR)
    # From the halted decision on, no name's share count grows; the first decision did buy.
    shares = res.weights.to_numpy() * res.nav.to_numpy()[:, None] / opens.to_numpy()
    assert shares[10].sum() > 0
    assert (np.diff(shares[10:], axis=0) <= 1e-12).all()


def test_blocked_name_is_never_bought_but_others_are():
    opens, rf = market()
    t = pd.Series({"A": 0.15, "D": 0.15, "F": 0.15})
    res = run([Decision(opens.index[0], t, no_buy={"A": ["evidence invalid"]})], opens, rf, SECTOR)
    assert (res.weights["A"] == 0).all()
    assert res.weights["D"].iloc[-1] > 0.1 and res.weights["F"].iloc[-1] > 0.1


def test_a_breaching_target_halts_buying():
    opens, rf = market()
    res = run([Decision(opens.index[0], pd.Series({"A": 0.9}))], opens, rf, SECTOR)
    assert (res.weights == 0).all().all()  # repaired to 15%, but a breach means buy nothing


def test_missing_risk_free_halts_buying_and_earns_zero():
    opens, rf = market(20)
    rf.iloc[3] = np.nan
    res = run([Decision(opens.index[3], pd.Series({"A": 0.15}))], opens, rf, SECTOR)
    assert (res.weights["A"] == 0).all()


@pytest.mark.parametrize("price", [0., -1., np.nan, np.inf, -np.inf])
def test_invalid_open_prices_are_rejected_before_simulation(price):
    opens, rf = market(10)
    opens.iloc[0, 0] = price
    with pytest.raises(ValueError, match="opens must be finite and positive"):
        run([Decision(opens.index[0], pd.Series({"A": .1}))], opens, rf, SECTOR)


@pytest.mark.parametrize("cost", [np.nan, np.inf, -np.inf, 4.9, 10000.])
def test_invalid_costs_cannot_evade_the_cost_floor_or_destroy_nav(cost):
    opens, rf = market(10)
    with pytest.raises(ValueError, match="cost must be finite"):
        run([Decision(opens.index[0], pd.Series({"A": .1}))], opens, rf, SECTOR, cost_bps=cost)


@pytest.mark.parametrize("rate", [np.inf, -np.inf, -1., -1.1])
def test_invalid_risk_free_growth_is_rejected(rate):
    opens, rf = market(10)
    rf.iloc[0] = rate
    with pytest.raises(ValueError, match="risk-free period returns"):
        run([], opens, rf, SECTOR)


@pytest.mark.parametrize("field", ["nav", "weights", "turnover", "costs", "returns"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_engine_outputs_fail_before_a_ledger_is_written(monkeypatch, tmp_path, field, value):
    import aegis.paper as paper

    opens, rf = market(10)
    bad = simulate(pd.DataFrame(0., index=opens.index, columns=opens.columns), opens, rf)
    array = getattr(bad, field)
    if field == "weights":
        array.iloc[1, 0] = value
    elif field == "returns":
        array.iloc[0] = value
        monkeypatch.setattr(type(bad), "returns", property(lambda self: array))
    else:
        array.iloc[1] = value
    monkeypatch.setattr(paper, "simulate", lambda *args, **kwargs: bad)
    ledger = tmp_path / "must_not_exist.jsonl"
    with pytest.raises(LimitBreach, match="non-finite simulation result"):
        run([], opens, rf, SECTOR, ledger=ledger)
    assert not ledger.exists()


def test_no_signal_earns_exactly_cash():
    opens, rf = market()
    res = run([Decision(s, pd.Series(0.0, index=list(SECTOR))) for s in opens.index[::5]], opens, rf, SECTOR)
    assert res.nav.iloc[-1] == pytest.approx(1.0001 ** (len(opens) - 1), rel=1e-12)
    assert res.turnover.sum() == 0


def test_without_fail_safes_run_matches_the_plain_simulation():
    opens, rf = market()
    decisions = weekly(opens, np.random.default_rng(2))
    res = run(decisions, opens, rf, SECTOR, cost_bps=10)
    t = pd.DataFrame([d.target.reindex(opens.columns, fill_value=0) for d in decisions], index=[d.session for d in decisions])
    ref = simulate(t, opens, rf, 10, max_turnover=LIMITS.max_turnover)
    pd.testing.assert_series_equal(res.nav, ref.nav, rtol=0, atol=0)


def test_same_inputs_give_a_byte_identical_ledger(tmp_path):
    opens, rf = market()
    paths = []
    for i in range(2):
        decisions = weekly(opens, np.random.default_rng(3))
        decisions[2].no_buy = {"B": ["evidence invalid"]}
        decisions[2].record = {"evidence": {"A": ["c1", "c2"]}, "model": {"name": "m", "version": "abc"}}
        p = tmp_path / f"run{i}.jsonl"
        run(decisions, opens, rf, SECTOR, halts={opens.index[7]: ["stale prices"]}, ledger=p, header={"commit": "x"})
        paths.append(p)
    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert verify_ledger(paths[0])


def test_ledger_is_written_once_in_event_order_and_detects_edits(tmp_path):
    opens, rf = market()
    p = tmp_path / "run.jsonl"
    run(weekly(opens, np.random.default_rng(4)), opens, rf, SECTOR, ledger=p)
    recs = [json.loads(x) for x in p.read_text().splitlines()]
    assert recs[0]["kind"] == "run" and recs[0]["limits"]["max_name"] == LIMITS.max_name
    seen = {}
    for r in recs[1:]:
        if r["kind"] == "decision":
            seen[r["id"]] = r
            assert r["entry_session"] > r["session"]
        else:  # a fill or an outcome only ever follows its decision
            assert r["decision"] in seen
            if r["kind"] == "outcome":
                assert r["entry_session"] == seen[r["decision"]]["entry_session"] < r["exit_session"]
    assert {r["kind"] for r in recs} == {"run", "decision", "fill", "outcome"}
    with pytest.raises(FileExistsError):
        run(weekly(opens, np.random.default_rng(4)), opens, rf, SECTOR, ledger=p)
    lines = p.read_text().splitlines()
    lines[3] = lines[3].replace('"turnover": 0.', '"turnover": 1.', 1) if '"turnover"' in lines[3] else lines[3].replace("D20", "D19", 1)
    p.write_text("\n".join(lines) + "\n")
    assert not verify_ledger(p)


def test_outcome_returns_chain_to_the_nav(tmp_path):
    opens, rf = market()
    p = tmp_path / "run.jsonl"
    res = run(weekly(opens, np.random.default_rng(5)), opens, rf, SECTOR, cost_bps=20, ledger=p)
    out = [r for r in map(json.loads, p.read_text().splitlines()) if r["kind"] == "outcome"]
    growth = np.prod([1 + r["return"] for r in out])
    first, last = (opens.index.get_loc(pd.Timestamp(out[i][k])) for i, k in ((0, "entry_session"), (-1, "exit_session")))
    exits = [opens.index.get_loc(pd.Timestamp(r["exit_session"])) for r in out[:-1]]
    paid = np.prod([1 - res.costs.iloc[i] for i in exits])
    assert growth * paid == pytest.approx(res.nav.iloc[last] / (1 - res.costs.iloc[last]) / res.nav.iloc[first], rel=1e-8)
