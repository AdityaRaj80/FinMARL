import json
from pathlib import Path

import httpx
import pytest

from pitrag.config import Disabled
from pitrag.entities import (Registry, derive_aliases, fetch_company_tickers, fetch_sic, normalise)

FIX = Path(__file__).parent / "fixtures"
TICKERS = FIX / "company_tickers_300.json"
SIC = json.loads((FIX / "submissions_sic.json").read_text())


def all_tickers():
    return [r["ticker"] for r in json.loads(TICKERS.read_text()).values()]


def test_resolves_300_from_recorded_file():
    reg = Registry.from_sec(all_tickers(), TICKERS, SIC)
    assert len(reg.tickers) == 300
    for t in reg.tickers:
        e = reg.get(t)
        assert e.cik and e.name and e.sector.startswith("SIC")
    assert reg.get("AAPL").sector == "SIC35"


def test_aliases_derived():
    assert derive_aliases("APPLE INC.") == ("apple",)
    assert derive_aliases("Alphabet Inc.") == ("alphabet",)
    assert derive_aliases("THE Boeing Co") == ("boeing",)
    assert derive_aliases("Foo Holdings Group plc") == ("foo",)
    assert derive_aliases("Bar Corp /DE/") == ("bar",)
    assert derive_aliases("Baz Class A") == ("baz",)
    assert derive_aliases("Inc") == ()
    assert derive_aliases("AB Inc") == ()


def test_former_symbol_resolves():
    reg = Registry.from_sec(["META"], TICKERS, SIC, {"META": {"former": ["FB"], "aliases": ["meta", "facebook"]}})
    assert reg.get("FB").ticker == "META"
    assert reg.tickers == ["META"]
    assert reg.get("META").former == ("FB",)
    assert reg.get("META").aliases == ("meta", "facebook")


def test_symbol_normalisation():
    reg = Registry.from_sec(["BRK-B"], TICKERS, SIC)
    a, b, c = reg.get("BRK.B"), reg.get("brk.b"), reg.get("BRK-B")
    assert a is b is c
    assert normalise("brk/b") == "BRK-B"
    with pytest.raises(ValueError):
        reg.get("XXXX")


def test_universe_dicts_and_unknown():
    reg = Registry.from_sec([{"ticker": "AAPL"}], TICKERS, SIC)
    assert reg.tickers == ["AAPL"]
    with pytest.raises(ValueError):
        Registry.from_sec(["ZZZZZZ"], TICKERS, SIC)


def test_aegis_overrides_keep_sectors():
    snap = json.loads((FIX / "aegis_universe_snapshot.json").read_text())
    sectors, aliases = snap["universe"], snap["aliases"]
    tickers = [t for v in sectors.values() for t in v]
    overrides = {t: {"sector": s, "aliases": aliases[t].split("|")} for s, ts in sectors.items() for t in ts}
    reg = Registry.from_sec(tickers, TICKERS, SIC, overrides)
    got = {}
    for t in reg.tickers:
        got.setdefault(reg.get(t).sector, []).append(t)
    assert {k: sorted(v) for k, v in got.items()} == {k: sorted(v) for k, v in sectors.items()}
    ref = Registry.from_mapping(sectors, aliases)
    assert len(tickers) == 25
    for t in tickers:
        assert reg.pattern(t).pattern == ref.pattern(t).pattern


def test_peers_and_pattern_resolve_former_and_case():
    reg = Registry.from_sec(["META", "AAPL", "MSFT", "BRK-B"], TICKERS, SIC,
                            {"META": {"former": ["FB"], "sector": "T", "aliases": ["meta"]},
                             "AAPL": {"sector": "T"}, "MSFT": {"sector": "T"}})
    assert "META" not in reg.peers("FB")
    assert reg.peers("FB") == reg.peers("META")
    assert reg.pattern("FB").pattern == reg.pattern("META").pattern
    assert reg.pattern("brk.b").pattern == reg.pattern("BRK-B").pattern


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_company_tickers(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "test-agent a@b.c")
    seen = []

    def handler(req):
        seen.append(req.headers["user-agent"])
        return httpx.Response(200, content=TICKERS.read_bytes())

    dest = tmp_path / "ct.json"
    fetch_company_tickers(_client(handler), dest)
    assert seen == ["test-agent a@b.c"]
    assert json.loads(dest.read_text()) == json.loads(TICKERS.read_text())


def test_fetch_sic_spaced_and_agent(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "test-agent a@b.c")
    seen, sleeps = [], []

    def handler(req):
        seen.append((req.url.path, req.headers["user-agent"]))
        return httpx.Response(200, json={"sic": "3571"})

    out = fetch_sic(_client(handler), {"AAPL": 320193, "XYZ": 5}, sleep=sleeps.append)
    assert out == {"AAPL": "3571", "XYZ": "3571"}
    assert seen[0][0] == "/submissions/CIK0000320193.json"
    assert len(seen) == 2 and all(ua == "test-agent a@b.c" for _, ua in seen)
    assert len(sleeps) == 2 and all(s >= 0.1 for s in sleeps)


def test_fetchers_need_user_agent(monkeypatch, tmp_path):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    c = _client(lambda r: httpx.Response(200, json={}))
    with pytest.raises(Disabled):
        fetch_company_tickers(c, tmp_path / "x.json")
    with pytest.raises(Disabled):
        fetch_sic(c, {"A": 1})


def test_fetch_company_tickers_rejects_html(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "test-agent a@b.c")
    dest = tmp_path / "ct.json"
    with pytest.raises(ValueError):
        fetch_company_tickers(_client(lambda r: httpx.Response(200, content=b"<html>denied</html>")), dest)
    assert not dest.exists() and list(tmp_path.iterdir()) == []
