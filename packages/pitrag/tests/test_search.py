import pytest

from pitrag_fixtures import StubEmbedder, article, at, build
from pitrag.entities import Registry
from pitrag.search import Retriever

REGISTRY = Registry.from_mapping({"Tech": ["AAPL", "MSFT"], "Energy": ["XOM"]}, {"AAPL": "apple", "MSFT": "microsoft"})


ALLOWED = [("alpaca", "*")]


def retriever(tmp_path, db, **kw):
    kw.setdefault("allowed", ALLOWED)
    return Retriever(db, tmp_path / "cache.sqlite", tmp_path / "ledger.jsonl", REGISTRY, embedder=StubEmbedder(), **kw)


def ids(items):
    return [i["doc_id"] for i in items]


def test_no_policy_means_no_date_wall(tmp_path):
    db = build(tmp_path, [article("n1", "2026-03-02", "Apple ships a new phone", body="Apple shipped a phone.")])
    got = retriever(tmp_path, db).retrieve("AAPL", at("2026-03-04"), "company", "Apple phone")
    assert ids(got) == ["n1"]
    seen = []
    policed = Retriever(db, tmp_path / "c2.sqlite", None, REGISTRY, embedder=StubEmbedder(), allowed=ALLOWED,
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


def test_disallowed_source_never_retrieved(tmp_path):
    db = build(tmp_path, [article("ok", "2022-01-04", "Apple EPS $1.20 beats"),
                          article("no", "2022-01-04", "Apple EPS $1.20 beats unlicensed copy", source="scraped")])
    for allowed in (ALLOWED, ["alpaca"]):
        got = retriever(tmp_path, db, allowed=allowed).retrieve("AAPL", at("2022-01-05"), "company", "Apple EPS beats", k=20)
        assert ids(got) == ["ok"]


def test_allowed_none_raises(tmp_path):
    db = build(tmp_path, [article("ok", "2022-01-04", "Apple EPS $1.20 beats")])
    with pytest.raises(ValueError, match="allowed sources must be given"):
        retriever(tmp_path, db, allowed=None)


def test_provider_pair_allowlist(tmp_path):
    db = build(tmp_path, [article("a", "2022-01-04", "Apple EPS $1.20 beats", publisher="Fiscal.ai"),
                          article("b", "2022-01-04", "Apple EPS $1.20 beats again", publisher="Unknown"),
                          article("c", "2022-01-04", "Apple EPS $1.20 beats thrice", publisher="Benzinga")])
    q = lambda allowed: ids(retriever(tmp_path, db, allowed=allowed).retrieve(
        "AAPL", at("2022-01-05"), "company", "Apple EPS beats", k=20))
    assert q([("alpaca", "fiscal.ai")]) == ["a"]
    assert sorted(q([("alpaca", "fiscal.ai"), ("alpaca", "benzinga")])) == ["a", "c"]
    assert sorted(q([("alpaca", "*")])) == ["a", "b", "c"] == sorted(q(["alpaca"]))
    assert q([("fnspid", "*")]) == []


def test_ticker_is_canonicalised(tmp_path):
    """I2: a former symbol, any case or a dotted share class all retrieve as the registry's ticker."""
    from pitrag.entities import Entity
    reg = Registry([Entity("META", "Meta Platforms", "Tech", ("meta",), None, ("FB",)),
                    Entity("BRK-B", "Berkshire Hathaway", "Finance", ("berkshire",))])
    db = build(tmp_path, [article("m1", "2026-03-02", "Meta ships new glasses", ticker="META",
                                  body="Meta shipped glasses."),
                          article("b1", "2026-03-02", "Berkshire buys more stock", ticker="BRK-B",
                                  body="Berkshire bought stock.")])
    r = Retriever(db, tmp_path / "cache.sqlite", tmp_path / "ledger.jsonl", reg, embedder=StubEmbedder(),
                  allowed=ALLOWED)
    meta = r.retrieve("META", at("2026-03-04"), "company", "Meta glasses")
    assert ids(meta) == ["m1"]
    assert r.retrieve("FB", at("2026-03-04"), "company", "Meta glasses") == meta
    assert r.retrieve("meta", at("2026-03-04"), "company", "Meta glasses") == meta
    brk = r.retrieve("brk.b", at("2026-03-04"), "company", "Berkshire stock")
    assert ids(brk) == ["b1"] and brk[0]["ticker"] == "BRK-B"
    import json
    logged = [json.loads(x)["ticker"] for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert logged == ["META", "META", "META", "BRK-B"]
