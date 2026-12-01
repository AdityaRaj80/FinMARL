import pytest

from conftest import StubEmbedder, article, at, build
from pitrag.entities import Registry
from pitrag.search import Retriever

REGISTRY = Registry.from_mapping({"Tech": ["AAPL", "MSFT"], "Energy": ["XOM"]}, {"AAPL": "apple", "MSFT": "microsoft"})


def retriever(tmp_path, db, **kw):
    return Retriever(db, tmp_path / "cache.sqlite", tmp_path / "ledger.jsonl", REGISTRY, embedder=StubEmbedder(), **kw)


def ids(items):
    return [i["doc_id"] for i in items]


def test_no_policy_means_no_date_wall(tmp_path):
    db = build(tmp_path, [article("n1", "2026-03-02", "Apple ships a new phone", body="Apple shipped a phone.")])
    got = retriever(tmp_path, db).retrieve("AAPL", at("2026-03-04"), "company", "Apple phone")
    assert ids(got) == ["n1"]
    seen = []
    policed = Retriever(db, tmp_path / "c2.sqlite", None, REGISTRY, embedder=StubEmbedder(),
                        cutoff_policy=lambda c, holdout: seen.append((c, holdout)))
    policed.retrieve("AAPL", "2026-03-04 22:00Z", "company", "Apple phone", holdout=True)
    assert seen == [(at("2026-03-04"), True)] and str(seen[0][0].tz) == "UTC"


def test_registry_drives_peers_and_unknown_ticker(tmp_path):
    db = build(tmp_path, [article("m1", "2022-01-04", "Microsoft cloud deal", ticker="MSFT"),
                          article("x1", "2022-01-04", "Exxon cloud deal", ticker="XOM")])
    r = retriever(tmp_path, db)
    assert ids(r.retrieve("AAPL", at("2022-01-05"), "market", "cloud deal", k=20)) == ["m1"]  # XOM: other sector
    with pytest.raises(ValueError, match="unknown ticker"):
        r.retrieve("ZZZZ", at("2022-01-05"), "company", "cloud")


def test_registry_pattern_keeps_the_one_letter_rule():
    reg = Registry.from_mapping({"Financials": ["C", "BAC"]}, {"C": "citigroup|citi", "BAC": "bank of america|bofa"})
    assert reg.pattern("C").search("Citi beat") and reg.pattern("C").search("NYSE: C rose")
    assert not reg.pattern("C").search("Series C round")
    assert reg.pattern("BAC").search("BAC rose") and not reg.pattern("BAC").search("bac rose")
    assert reg.peers("C") == ["BAC"] and reg.tickers == ["C", "BAC"]
    assert reg.digest() == Registry.from_mapping({"Financials": ["BAC", "C"]}, {"BAC": "bank of america|bofa",
                                                                                "C": "citigroup|citi"}).digest()
    assert reg.digest() != Registry.from_mapping({"Financials": ["C"]}, {"C": "citigroup|citi"}).digest()
    with pytest.raises(ValueError, match="unknown ticker"):
        reg.get("ZZZZ")
