"""Replay buy permissions use fresh evidence even when requested targets do not change."""

import numpy as np
import pandas as pd

from aegis.paper import run
from run_replay import decide


class FreshCorpus:
    """Keep the global corpus freshness check from obscuring per-name evidence tests."""

    def execute(self, sql, args):
        self.cutoff = args[0]
        return self

    def fetchone(self):
        return (self.cutoff,)


class StubRag:
    def __init__(self, responses):
        self.con = FreshCorpus()
        self.responses = iter(responses)
        self.calls = []

    def retrieve(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return next(self.responses)


def evidence(status):
    return [{"chunk_id": "article#h", "verification": {"status": status},
             "confidence": .2 if status == "contradicted" else .8,
             "flags": {"suspicious_instruction": False}}]


def replay(responses, prices=None, holdout=False):
    sessions = pd.bdate_range("2022-01-03", periods=12)
    forecasts = pd.DataFrame({"date": sessions, "ticker": "AAPL", "mu": .02, "sd": .001, "fold": 2022})
    rates = pd.DataFrame({"rf_annual": 0.}, index=sessions)
    rag = StubRag(responses)
    decisions = decide(forecasts, sessions, ["AAPL"], rates, rag, {"AAPL": "Apple"}, {2022: {}}, holdout=holdout)
    opens = pd.DataFrame({"AAPL": prices if prices is not None else 100.}, index=sessions)
    result = run(decisions, opens, pd.Series(0., index=sessions), {"AAPL": "tech"})
    return decisions, result, rag, opens


def test_contradicted_evidence_cannot_be_bypassed_by_an_unchanged_target():
    decisions, result, rag, _ = replay([evidence("contradicted")] * 3)
    assert len(rag.calls) == 3
    assert all(d.target.AAPL == .125 and "AAPL" in d.no_buy for d in decisions)
    assert all(d.record["evidence"]["AAPL"][0][1] == "contradicted" for d in decisions)
    assert result.weights.eq(0).all().all()


def test_empty_retrieval_blocks_buys_on_every_positive_target():
    decisions, result, rag, _ = replay([[], [], []])
    assert len(rag.calls) == 3
    assert all("evidence missing" in d.no_buy["AAPL"][0] for d in decisions)
    assert all(d.record["evidence"] == {"AAPL": []} for d in decisions)
    assert result.weights.eq(0).all().all()


def test_new_contradiction_blocks_rebalance_buy_after_price_drift():
    prices = np.r_[np.full(6, 100.), np.full(6, 90.)]
    decisions, result, rag, opens = replay([evidence("verified"), evidence("contradicted"), evidence("contradicted")], prices)
    assert len(rag.calls) == 3 and not decisions[0].no_buy and "AAPL" in decisions[1].no_buy
    assert result.weights.AAPL.iloc[1] > 0
    shares = result.weights.AAPL * result.nav / opens.AAPL
    assert np.allclose(shares.iloc[1:], shares.iloc[1], rtol=0, atol=1e-12)


def test_revalidated_positive_targets_still_buy_and_forward_the_holdout_flag():
    decisions, result, rag, _ = replay([evidence("verified")] * 3, holdout=True)
    assert len(rag.calls) == 3 and all(not d.no_buy for d in decisions)
    assert all(kwargs["holdout"] for _, kwargs in rag.calls)
    assert result.weights.AAPL.iloc[-1] > 0
