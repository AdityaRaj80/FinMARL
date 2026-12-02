"""T8 comparison logic of scripts/pitrag_equivalence.py, on a synthetic ledger and a fixture index."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pitrag_equivalence as eq  # noqa: E402
from test_retrieval import BASE, StubEmbedder, build, retriever  # noqa: E402

Q = ("AAPL", "2022-01-05 22:00Z", "event", "Apple EPS beats iPhone sales")


def record(r, cached=False, **kw):
    ticker, cutoff, view, query = Q
    items = r.retrieve(ticker, cutoff, view, query, k=4)
    rec = {"ticker": ticker, "cutoff": pd.Timestamp(cutoff).isoformat(),
           "view": view, "query": query, "k": 4, "holdout": False, "cached": cached,
           "results": [[i["chunk_id"], i["score"], i["verification"]["status"], i["confidence"]] for i in items]}
    rec.update(kw)
    return rec


def write(path, recs):
    path.write_text("".join(json.dumps(x) + "\n" for x in recs), encoding="utf-8")


@pytest.fixture
def r(tmp_path):
    return retriever(tmp_path, build(tmp_path, BASE), ledger=False)


def test_sample_skips_cached_and_is_fixed(tmp_path):
    recs = [{"cached": i % 2 == 0, "n": i} for i in range(40)]
    write(tmp_path / "l.jsonl", recs)
    got = eq.sample(eq.read_ledger(tmp_path / "l.jsonl"), 5)
    assert len(got) == 5 and not any(x["cached"] for x in got)
    assert got == eq.sample(eq.read_ledger(tmp_path / "l.jsonl"), 5)
    assert len(eq.sample(recs, 500)) == 20  # fewer eligible than asked: all of them


def test_identical_results_have_no_differences(r):
    out = eq.compare([record(r)], r)
    assert out["identical"] == 1 and out["diffs"] == [] and out["meta_diffs"] == []


def test_a_changed_score_or_chunk_is_listed(r):
    rec = record(r)
    bad = json.loads(json.dumps(rec))
    bad["results"][0][1] += 1e-6
    short = json.loads(json.dumps(rec))
    short["results"] = short["results"][:-1]
    out = eq.compare([bad, short], r)
    assert out["identical"] == 0 and len(out["diffs"]) == 2
    assert "score" in out["diffs"][0]["why"] and "length" in out["diffs"][1]["why"]


def test_status_and_confidence_differences_are_reported_apart(r):
    rec = record(r)
    rec["results"][0][2] = "verified"
    rec["results"][0][3] = 0.123
    out = eq.compare([rec], r)
    assert out["identical"] == 1 and out["diffs"] == [] and len(out["meta_diffs"]) == 1


def test_holdout_flag_is_passed_through(r):
    late = {"cutoff": "2024-06-03T21:00:00+00:00"}
    walled = record(r, **late)
    out = eq.compare([walled], r)  # holdout False: the date wall refuses, so the call is a difference
    assert out["identical"] == 0 and "error" in out["diffs"][0]["why"]
    ok = dict(walled, holdout=True)
    assert eq.compare([ok], r)["diffs"][0]["why"].startswith("length")  # ran: only the old empty record mismatches
    ok["results"] = [[c, s, st, cf] for c, s, st, cf in
                     ([i["chunk_id"], i["score"], i["verification"]["status"], i["confidence"]]
                      for i in r.retrieve("AAPL", late["cutoff"], "event", Q[3], k=4, holdout=True))]
    assert eq.compare([ok], r)["identical"] == 1


def test_missing_index_or_ledger_fails_fast(tmp_path, capsys):
    assert eq.main(["--db", str(tmp_path / "no.duckdb"), "--ledger", str(tmp_path / "no.jsonl")]) != 0
    assert "not found" in capsys.readouterr().err
