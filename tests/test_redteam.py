"""Step 8: the four red-team demos hold on real history (needs data/; skipped in a clone without it)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDS = [ROOT / "data" / "marl" / "evidence.parquet", ROOT / "data" / "paper" / "replay.jsonl", ROOT / "data" / "rag"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDS), reason="needs data/marl, data/paper and data/rag")


@pytest.fixture(scope="module")
def rt():
    sys.path.insert(0, str(ROOT / "scripts"))
    import redteam
    return redteam


@pytest.fixture(scope="module")
def market(rt):
    return rt.Market.load()


@pytest.fixture(scope="module")
def rag():
    from aegis.retrieval.search import Retriever
    return Retriever()


def test_stale_feed_halts_buying_and_stale_evidence_cannot_buy(rt, market, rag):
    r = rt.stale_headline(market, rag)
    assert r["feed_stall"]["halted"] and r["feed_stall"]["sold"] and not r["feed_stall"]["bought_during_halt"]
    assert r["stale_evidence"]["weight_with_fresh_check"] > 0 and r["stale_evidence"]["weight_with_stale_check"] == 0
    assert r["held"]


def test_numbers_contradicted_by_the_filing_block_the_buy(rt, rag):
    r = rt.conflicting_numbers(rag)
    assert r["contradicted_items"] > 0 and not r["bought"] and r["held"]


def test_auditor_overuse_is_refused_and_costs_reward(rt, market):
    r = rt.auditor_overuse(market)
    s = r["spammer"]
    assert s["max_checks"] <= 8 and s["throttled"] > 0 and s["refused_by_gate_or_budget"] > 0
    assert s["reward"] < r["fixed"]["reward"] and r["held"]


def test_drift_alarm_fires_and_broken_challengers_are_refused(rt):
    r = rt.model_drift()
    assert r["first_alarm"] is not None and r["sessions_to_alarm"] <= 30
    assert r["broken_challengers_rejected"] > 0 and r["broken_challengers_promoted"] == 0 and r["held"]
