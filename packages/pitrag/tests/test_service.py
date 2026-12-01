"""The local HTTP service, its health report, the data-dir lock and the CLI (Task 14)."""
import json
import os
from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from pitrag import cli, index, pipeline, service
from pitrag.config import Settings, SourceSettings
from pitrag.entities import Registry
from pitrag.records import Record
from pitrag.search import Retriever
from pitrag.sources.base import SourceError
from pitrag.store import RawStore, VectorStore
from pitrag_fixtures import StubEmbedder

REGISTRY = Registry.from_mapping({"Tech": ["AAPL", "MSFT"]}, {"AAPL": "apple", "MSFT": "microsoft"})
ALLOWED = (("alpaca", "*"), ("sec", "sec"))
T0 = pd.Timestamp("2026-11-02 15:00", tz="UTC")


def settings(tmp_path):
    return Settings(data_dir=tmp_path, universe=({"ticker": "AAPL"}, {"ticker": "MSFT"}),
                    sources=(SourceSettings("alpaca", True, "test", poll_minutes=10),
                             SourceSettings("sec", True, "test", poll_minutes=10),
                             SourceSettings("rss_wire", False, "test", poll_minutes=10)),
                    allowed=ALLOWED, stale_after_polls=3)


def rec(rid, published, headline, body=""):
    return Record(id=rid, version=0, source="alpaca", provider="benzinga", tickers=("AAPL",), headline=headline,
                  body=body, url=f"https://example.com/{rid}", publisher="Benzinga",
                  published_utc=pd.Timestamp(published), updated_utc=None, fetched_at_utc=T0, kind="news")


class FakeSource:
    def __init__(self, name, script, warnings=()):
        self.name, self.script, self.calls = name, list(script), []
        self._warn = list(warnings)
        self.warnings = []

    def fetch(self, client, registry, since, now):
        self.calls.append((since, now))
        self.warnings = list(self._warn)
        out = self.script.pop(0)
        if isinstance(out, BaseException):
            raise out
        return [replace(r, fetched_at_utc=now) for r in out]


class Svc:
    """A live index with one Apple story polled at T0 (watermark T0) and an app over it."""

    def __init__(self, tmp_path, now=T0 + pd.Timedelta(minutes=5)):
        self.settings = settings(tmp_path)
        self.paths = service.paths(tmp_path)
        pipeline.create_live(self.paths.live)
        self.con = index.connect(self.paths.live)
        self.store, self.vstore = RawStore(self.paths.raw), VectorStore(tmp_path)
        story = rec("alp:1", T0 - pd.Timedelta(hours=1), "Apple raises outlook on iPhone demand",
                    body="Apple raised its outlook. EPS was $1.20 on revenue of $90 billion.")
        out = pipeline.poll(self.settings, [FakeSource("alpaca", [[story]]), FakeSource("sec", [[]])],
                            self.store, self.vstore, self.con, REGISTRY, StubEmbedder(), None, T0)
        assert out == {"alpaca": {"new": 1}, "sec": {"new": 0}}
        self.retriever = Retriever(None, self.paths.cache, self.paths.ledger, REGISTRY, embedder=StubEmbedder(),
                                   allowed=ALLOWED, cache_salt=self.settings.version(), con=self.con)
        self.now = now
        self.app = service.create_app(self.settings, self.con, REGISTRY, self.retriever, clock=lambda: self.now)
        self.client = TestClient(self.app)

    def retrieve(self, **kw):
        body = {"ticker": "AAPL", "cutoff": T0.isoformat(), "view": "company", "query": "Apple outlook iPhone", "k": 5}
        return self.client.post("/retrieve", json={**body, **kw})


@pytest.fixture
def svc(tmp_path):
    s = Svc(tmp_path)
    yield s
    s.con.close()


def test_retrieve_roundtrip_and_complete_flag(svc):
    r = svc.retrieve()
    assert r.status_code == 200, r.text
    got = r.json()
    assert got["complete"] is True and [i["doc_id"] for i in got["items"]] == ["alp:1"]
    later = svc.retrieve(cutoff=(T0 + pd.Timedelta(hours=1)).isoformat()).json()
    assert later["complete"] is False and [i["doc_id"] for i in later["items"]] == ["alp:1"]
    assert svc.retrieve(cutoff="2026-11-02T15:00:00Z").json()["complete"] is True  # Z is an explicit offset
    recs = [json.loads(x) for x in svc.paths.ledger.read_text(encoding="utf-8").splitlines()]
    assert [x["agent"] for x in recs] == ["http"] * 3
    # citations are checked against the items a retrieve returned
    claims = [{"text": "Apple EPS was 1.20", "cites": [got["items"][0]["chunk_id"]]},
              {"text": "Apple EPS was 9.99", "cites": [got["items"][0]["chunk_id"]]}]
    v = svc.client.post("/citations/validate", json={"claims": claims, "items": got["items"]})
    assert v.status_code == 200 and [c["valid"] for c in v.json()] == [True, False]


@pytest.mark.parametrize("cutoff", ["2026-11-02T15:00:00", "2026-11-02", "2026-11-02 15:00", "not a date", ""])
def test_naive_cutoff_rejected(svc, cutoff):
    r = svc.retrieve(cutoff=cutoff)
    assert r.status_code == 422, r.text
    assert not svc.paths.ledger.exists() or svc.paths.ledger.read_text() == ""  # refused before any search


def test_bad_view_and_k_rejected(svc):
    assert svc.retrieve(view="everything").status_code == 422
    assert svc.retrieve(k=0).status_code == 422
    assert svc.client.post("/retrieve", json={"ticker": "AAPL"}).status_code == 422


def test_unknown_ticker_404(svc):
    r = svc.retrieve(ticker="ZZZZ")
    assert r.status_code == 404 and "ZZZZ" in r.json()["detail"]


def test_health_reports_degraded_source(svc):
    h = svc.client.get("/health").json()  # five minutes after both sources succeeded
    assert h["status"] == "ok" and h["watermark"] == T0.isoformat()
    assert h["sources"]["alpaca"]["status"] == "ok" and h["sources"]["alpaca"]["lag_minutes"] == 5.0
    assert h["sources"]["rss_wire"]["status"] == "off"
    assert h["counts"]["docs"] == 1 and h["counts"]["chunks"] >= 1

    # forty minutes on: alpaca fails (with a skip warning), sec succeeds
    svc.now = T0 + pd.Timedelta(minutes=40)
    alpaca = FakeSource("alpaca", [SourceError("alpaca", 503, "request to https://data.example/v1/news failed")],
                        warnings=["AAPL page 2: 503"])
    sec = FakeSource("sec", [[]], warnings=["MSFT submissions: 404"])
    poller = service.Poller(svc.settings, [alpaca, sec], svc.store, svc.vstore, StubEmbedder(), client=None,
                            registry=REGISTRY, clock=lambda: svc.now)
    out = service.run_poll(svc.app, poller)
    assert set(out) == {"alpaca", "sec"} and "error" in out["alpaca"]
    h = svc.client.get("/health").json()
    a, s, w = h["sources"]["alpaca"], h["sources"]["sec"], h["sources"]["rss_wire"]
    assert h["status"] == "degraded"
    assert a["status"] == "degraded" and "503" in a["last_error"] and a["lag_minutes"] == 40.0
    assert a["last_success"] == T0.isoformat() and a["warnings"] == ["AAPL page 2: 503"]
    assert s["status"] == "ok" and s["lag_minutes"] == 0.0 and s["last_error"] is None
    assert s["warnings"] == ["MSFT submissions: 404"]
    assert w["status"] == "off" and w["last_success"] is None

    # stale without an error: alpaca's lag passes 3 polls x 10 minutes
    svc.app.state.last_poll = {"sec": {"new": 0}}
    a = svc.client.get("/health").json()["sources"]["alpaca"]
    assert a["status"] == "degraded" and a["last_error"] is None
    svc.now = T0 + pd.Timedelta(minutes=25)
    assert svc.client.get("/health").json()["sources"]["alpaca"]["status"] == "ok"


def test_health_never_shows_secrets_or_queries(svc, monkeypatch):
    monkeypatch.setenv("APCA_API_SECRET_KEY", "sk-very-secret-value")
    svc.app.state.last_poll = {
        "alpaca": {"error": "alpaca: error: ConnectError requesting https://x.example/news?key=sk-very-secret-value"},
        "sec": {"off": "SEC_USER_AGENT not set"}}
    text = svc.client.get("/health").text
    assert "sk-very-secret-value" not in text and "?key" not in text
    h = json.loads(text)
    assert h["sources"]["sec"]["status"] == "degraded" and h["sources"]["alpaca"]["status"] == "degraded"


def test_scheduler_polls_in_background(tmp_path):
    s = Svc(tmp_path)
    try:
        alpaca = FakeSource("alpaca", [[rec("alp:2", T0, "Apple cuts prices")]] + [[]] * 5)
        sec = FakeSource("sec", [[]] * 6)
        poller = service.Poller(s.settings, [alpaca, sec], s.store, s.vstore, StubEmbedder(), client=None,
                                registry=REGISTRY, clock=lambda: T0 + pd.Timedelta(minutes=10))
        app = service.create_app(s.settings, s.con, REGISTRY, s.retriever, scheduler=poller, clock=lambda: s.now)
        with TestClient(app) as c:
            assert app.state.polled.wait(10)
            assert c.get("/health").json()["counts"]["docs"] == 2
        assert not app.state.thread.is_alive()
        assert alpaca.calls and alpaca.calls[0][1] == T0 + pd.Timedelta(minutes=10)
    finally:
        s.con.close()


def write_config(tmp_path, enabled=False):
    cfg = tmp_path / "pitrag.yaml"
    cfg.write_text(f"data_dir: {(tmp_path / 'data').as_posix()}\nuniverse: [AAPL, MSFT]\n"
                   f"sources:\n  alpaca: {{enabled: {str(enabled).lower()}, licence: test}}\n"
                   "allowed:\n  - [alpaca, benzinga]\n", encoding="utf-8")
    return cfg


def test_remote_bind_requires_token(tmp_path, monkeypatch, capsys):
    cfg = write_config(tmp_path)
    monkeypatch.delenv("PITRAG_TOKEN", raising=False)
    monkeypatch.setattr(cli, "load_registry", lambda settings, client=None: REGISTRY)
    ran = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: ran.append(kw))
    assert cli.main(["serve", "--host", "0.0.0.0", "--config", str(cfg)]) != 0
    assert "PITRAG_TOKEN" in capsys.readouterr().err and ran == []

    token = "tok-3f9a1c7e"
    monkeypatch.setenv("PITRAG_TOKEN", token)
    seen = {}

    def fake_run(app, host, port, **kw):
        seen["bind"] = (host, port)
        c = TestClient(app)
        seen["none"] = c.get("/health").status_code
        seen["wrong"] = c.get("/health", headers={"Authorization": "Bearer nope"}).status_code
        seen["basic"] = c.post("/retrieve", json={}, headers={"Authorization": f"Basic {token}"}).status_code
        seen["right"] = c.get("/health", headers={"Authorization": f"Bearer {token}"}).status_code
        seen["verify"] = c.get("/ledger/verify", headers={"Authorization": f"Bearer {token}"}).status_code

    monkeypatch.setattr("uvicorn.run", fake_run)
    assert cli.main(["serve", "--host", "0.0.0.0", "--port", "8799", "--config", str(cfg)]) == 0
    assert seen == {"bind": ("0.0.0.0", 8799), "none": 401, "wrong": 401, "basic": 401, "right": 200,
                    "verify": 200}
    out = capsys.readouterr()
    assert token not in out.out + out.err

    # the default local bind needs no token
    monkeypatch.delenv("PITRAG_TOKEN")
    local = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, **kw: local.update(
        bind=(host, port), code=TestClient(app).get("/health").status_code))
    assert cli.main(["serve", "--config", str(cfg)]) == 0
    assert local == {"bind": ("127.0.0.1", 8765), "code": 200}


def test_second_server_refused(tmp_path, monkeypatch, capsys):
    with service.lock_data_dir(tmp_path):
        assert (tmp_path / "serve.lock").read_text().strip() == str(os.getpid())
        with pytest.raises(RuntimeError, match=f"index locked by PID {os.getpid()}"):
            with service.lock_data_dir(tmp_path):
                pass
        # the CLI refuses a second server too, before binding
        cfg = write_config(tmp_path)
        data = tmp_path / "data"
        data.mkdir()
        monkeypatch.setattr(cli, "load_registry", lambda settings, client=None: REGISTRY)
        ran = []
        monkeypatch.setattr("uvicorn.run", lambda app, **kw: ran.append(kw))
        with service.lock_data_dir(data):
            assert cli.main(["serve", "--config", str(cfg)]) != 0
        assert ran == [] and f"index locked by PID {os.getpid()}" in capsys.readouterr().err
    # released: a lock file left behind whose lock is not held does not block
    (tmp_path / "serve.lock").write_text("999999")
    with service.lock_data_dir(tmp_path):
        assert (tmp_path / "serve.lock").read_text().strip() == str(os.getpid())


def test_ledger_verify_endpoint(svc, tmp_path, capsys):
    assert svc.client.get("/ledger/verify").json() == {"ok": True, "records": 0}
    svc.retrieve()
    svc.retrieve(query="Apple EPS")
    assert svc.client.get("/ledger/verify").json() == {"ok": True, "records": 2}
    cfg = tmp_path / "pitrag.yaml"
    cfg.write_text(f"data_dir: {tmp_path.as_posix()}\n", encoding="utf-8")
    assert cli.main(["verify", "--config", str(cfg)]) == 0
    lines = svc.paths.ledger.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["query"] = "edited afterwards"
    svc.paths.ledger.write_text("\n".join([json.dumps(first, sort_keys=True), lines[1]]) + "\n", encoding="utf-8")
    assert svc.client.get("/ledger/verify").json() == {"ok": False, "records": 2}
    assert cli.main(["verify", "--config", str(cfg)]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_cli_ingest_once_and_status(tmp_path, monkeypatch, capsys):
    cfg = write_config(tmp_path, enabled=True)
    monkeypatch.setattr(cli, "load_registry", lambda settings, client=None: REGISTRY)
    monkeypatch.setattr(cli, "make_embedder", lambda settings: StubEmbedder())
    monkeypatch.setattr(cli, "make_sources", lambda settings: [
        FakeSource("alpaca", [[rec("alp:9", "2026-11-30 12:00Z", "Apple opens a store")]])])
    assert cli.main(["ingest", "--once", "--config", str(cfg)]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == {"alpaca": {"new": 1}}
    assert cli.main(["status", "--config", str(cfg)]) == 0
    h = json.loads(capsys.readouterr().out)
    assert h["counts"]["docs"] == 1 and h["sources"]["alpaca"]["last_success"] is not None
    # a failed source makes ingest exit non-zero
    monkeypatch.setattr(cli, "make_sources", lambda settings: [
        FakeSource("alpaca", [SourceError("alpaca", 500, "request to https://x.example/news failed")])])
    assert cli.main(["ingest", "--once", "--config", str(cfg)]) == 1


def test_cli_usage_errors(tmp_path, capsys):
    cfg = write_config(tmp_path)
    with pytest.raises(SystemExit) as e:
        cli.main(["ingest", "--config", str(cfg)])  # neither --once nor --every
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        cli.main(["features", "--config", str(cfg)])  # --date is required
    assert e.value.code == 2
    assert cli.main(["backfill", "--config", str(cfg)]) == 2  # --source and --from, or --rebuild


# -- /features and `pitrag features` (Task 15) --

def test_features_endpoint(svc):
    r = svc.client.get("/features", params={"date": "2026-11-02"})  # 17:00 New York is after the watermark
    assert r.status_code == 422 and "not final: cutoff after watermark" in r.json()["detail"]
    index.set_watermark(svc.con, "2026-11-05 00:00Z")
    r = svc.client.get("/features", params={"date": "2026-11-02"})
    assert r.status_code == 200, r.text
    got = r.json()
    assert got["calendar"] == "business-days" and got["date"] == "2026-11-02"
    assert got["settings_version"] == svc.settings.version()
    assert [x["ticker"] for x in got["rows"]] == ["AAPL", "MSFT"]
    aapl, msft = got["rows"]
    assert aapl["session"] == "2026-11-02" and aapl["n_1d"] == 1 and msft["n_1d"] == 0
    assert aapl["burst_z"] is None  # no history: NaN becomes null
    one = svc.client.get("/features", params={"date": "2026-11-02", "tickers": "aapl"}).json()
    assert [x["ticker"] for x in one["rows"]] == ["AAPL"]
    for bad in ("2026-13-01", "11/02/2026", "2026-11-02T17:00", ""):
        assert svc.client.get("/features", params={"date": bad}).status_code == 422, bad
    assert svc.client.get("/features").status_code == 422
    assert svc.client.get("/features", params={"date": "2026-11-02", "tickers": "ZZZZ"}).status_code == 404


def test_features_endpoint_with_calendar(svc):
    days = pd.DatetimeIndex(["2026-10-29", "2026-10-30", "2026-11-02", "2026-11-04"])  # 11-03 closed
    app = service.create_app(svc.settings, svc.con, REGISTRY, svc.retriever, clock=lambda: svc.now,
                             sessions=lambda start, end: days[(days >= start) & (days <= end)])
    c = TestClient(app)
    index.set_watermark(svc.con, "2026-11-05 00:00Z")
    got = c.get("/features", params={"date": "2026-11-04"}).json()
    assert got["calendar"] == "provided" and got["rows"][0]["n_1d"] == 0  # the story was in 11-02's session
    assert c.get("/features", params={"date": "2026-11-03"}).status_code == 422  # not a session


def test_cli_features(tmp_path, monkeypatch, capsys):
    s = Svc(tmp_path)
    index.set_watermark(s.con, "2026-11-04 00:00Z")  # final through 2026-11-03
    s.con.close()
    cfg = tmp_path / "pitrag.yaml"
    cfg.write_text(f"data_dir: {tmp_path.as_posix()}\nuniverse: [AAPL, MSFT]\n"
                   "allowed:\n  - [alpaca, '*']\n", encoding="utf-8")
    monkeypatch.setattr(cli, "load_registry", lambda settings, client=None: REGISTRY)
    out = tmp_path / "f.csv"
    assert cli.main(["features", "--date", "2026-11-02", "--out", str(out), "--config", str(cfg)]) == 0
    df = pd.read_csv(out)
    assert df.ticker.tolist() == ["AAPL", "MSFT"] and df.n_1d.tolist() == [1, 0]
    # default output under data_dir/features, several sessions with --from
    assert cli.main(["features", "--date", "2026-11-03", "--from", "2026-11-02", "--config", str(cfg)]) == 0
    df = pd.read_parquet(tmp_path / "features" / "2026-11-03.parquet")
    assert df.session.dt.strftime("%Y-%m-%d").tolist() == ["2026-11-02"] * 2 + ["2026-11-03"] * 2
    assert cli.main(["features", "--date", "Nov 2", "--config", str(cfg)]) == 2
    capsys.readouterr()
    assert cli.main(["features", "--date", "2026-11-04", "--config", str(cfg)]) == 1  # after the watermark
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and "not final: cutoff after watermark" in err
    # while a server holds the index, the rows come from its /features
    asked = []

    def from_server(url, day, tickers, token):
        asked.append((url, day))
        return [{"session": day, "ticker": "AAPL", "n_1d": 7.0}]

    monkeypatch.setattr(cli, "server_features", from_server)
    with service.lock_data_dir(tmp_path):
        assert cli.main(["features", "--date", "2026-11-02", "--out", str(out), "--config", str(cfg)]) == 0
    assert asked == [("http://127.0.0.1:8765", "2026-11-02")]
    assert pd.read_csv(out).n_1d.tolist() == [7.0]
    capsys.readouterr()
    # options the server cannot take are reported as ignored; a server error is one line and exit 1
    with service.lock_data_dir(tmp_path):
        assert cli.main(["features", "--date", "2026-11-02", "--out", str(out), "--filings", "f.duckdb",
                         "--config", str(cfg)]) == 0
    assert "--filings" in capsys.readouterr().err

    def refused(url, day, tickers, token):
        raise RuntimeError(f"server answered 422 for /features?date={day}")

    monkeypatch.setattr(cli, "server_features", refused)
    with service.lock_data_dir(tmp_path):
        assert cli.main(["features", "--date", "2026-11-02", "--out", str(out), "--config", str(cfg)]) == 1
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1 and "422" in err


# -- final review fix wave --

_STALE_WAL = """import duckdb, os, sys
con = duckdb.connect(sys.argv[1])
con.execute("pragma disable_checkpoint_on_shutdown")
con.execute("set checkpoint_threshold='10GB'")
con.execute("checkpoint")
con.execute("create table junk as select 1 as x")
con.execute("insert into junk values (2), (3)")
os._exit(0)
"""


def _leave_wal(tmp_path, db):
    """A process that dies without a checkpoint, leaving db's WAL behind (as a crashed server would)."""
    import subprocess
    import sys
    script = tmp_path / "stale_wal.py"
    script.write_text(_STALE_WAL, encoding="utf-8")
    subprocess.run([sys.executable, str(script), str(db)], check=True)
    assert db.with_name(db.name + ".wal").exists()


def _tables(con):
    return sorted(r[0] for r in con.execute("select table_name from information_schema.tables").fetchall())


def test_cli_rebuild_ignores_stale_wal(tmp_path, monkeypatch, capsys):
    """C1: a stale live.duckdb.wal (and live.rebuild.duckdb.wal) never replays into the rebuilt index."""
    cfg = write_config(tmp_path, enabled=True)
    data = tmp_path / "data"
    monkeypatch.setattr(cli, "load_registry", lambda settings, client=None: REGISTRY)
    monkeypatch.setattr(cli, "make_embedder", lambda settings: StubEmbedder())
    monkeypatch.setattr(cli, "make_sources", lambda settings: [
        FakeSource("alpaca", [[rec("alp:9", "2026-11-30 12:00Z", "Apple opens a store")]])])
    assert cli.main(["ingest", "--once", "--config", str(cfg)]) == 0
    live = data / "live.duckdb"
    _leave_wal(tmp_path, live)
    stale = data / "live.rebuild.duckdb"
    _leave_wal(tmp_path, stale)
    stale.unlink()  # only its WAL is left
    capsys.readouterr()
    assert cli.main(["backfill", "--rebuild", "--config", str(cfg)]) == 0, capsys.readouterr().err
    clean = tmp_path / "clean.duckdb"
    from pitrag.config import load_settings
    pipeline.rebuild(load_settings(cfg), RawStore(data / "raw"), VectorStore(data), clean, REGISTRY)
    a, b = index.connect(live, read_only=True), index.connect(clean, read_only=True)
    try:
        assert "junk" not in _tables(a) and _tables(a) == _tables(b)
        for t in ("docs", "doc_tickers", "chunks", "postings", "vectors"):
            q = f"select * from {t} order by all"
            assert a.execute(q).fetchall() == b.execute(q).fetchall(), t
        assert index.watermark(a) == index.watermark(b)
    finally:
        a.close()
        b.close()
    assert not (data / "live.rebuild.duckdb.wal").exists() and not (data / "live.rebuild.duckdb").exists()
    bak = index.connect(data / "live.duckdb.bak", read_only=True)  # the old index keeps its own WAL
    try:
        assert "junk" in _tables(bak)
    finally:
        bak.close()


def test_rebuild_refuses_a_target_with_a_wal(tmp_path):
    db = tmp_path / "fresh.duckdb"
    db.with_name("fresh.duckdb.wal").write_bytes(b"stale")
    s = settings(tmp_path)
    with pytest.raises(FileExistsError, match="wal"):
        pipeline.rebuild(s, RawStore(tmp_path / "raw"), VectorStore(tmp_path), db, REGISTRY)


def test_live_cache_key_holds_the_filings_build(svc, tmp_path):
    """I10: the same complete query against a different filings db never shares a cached result."""
    from pitrag_fixtures import filings_index
    filings = filings_index(tmp_path, [("AAPL", "0001", "2026-10-01", "Apple EPS was $1.20.")])
    svc.retrieve()
    other = Retriever(None, svc.paths.cache, None, REGISTRY, embedder=StubEmbedder(), allowed=ALLOWED,
                      cache_salt=svc.settings.version(), con=svc.con, filings=filings)
    other.search("AAPL", T0, "company", "Apple outlook iPhone", 5)
    import sqlite3
    with sqlite3.connect(svc.paths.cache) as c:
        assert c.execute("select count(*) from results").fetchone()[0] == 2


def test_health_enabled_source_without_secret_is_degraded(svc):
    """I3: an enabled source switched off by a missing secret holds the watermark back: degraded, not off."""
    svc.app.state.last_poll = {"alpaca": {"new": 0}, "sec": {"off": "SEC_USER_AGENT not set"}}
    h = svc.client.get("/health").json()
    sec = h["sources"]["sec"]
    assert sec["status"] == "degraded" and sec["off_reason"] == "SEC_USER_AGENT not set"
    assert h["sources"]["rss_wire"]["status"] == "off"  # disabled in settings
    assert h["sources"]["rss_wire"]["off_reason"] == "disabled in settings"
    assert h["status"] == "degraded"
    assert h["watermark_lag_minutes"] == 5.0
    svc.now = T0 + pd.Timedelta(hours=2)
    assert svc.client.get("/health").json()["watermark_lag_minutes"] == 120.0


def test_health_answers_while_poll_embeds(tmp_path):
    """I5: embedding new chunks runs outside the connection lock."""
    import threading
    s = Svc(tmp_path)
    try:
        entered, release = threading.Event(), threading.Event()

        class Blocking(StubEmbedder):
            def encode(self, text, normalize_embeddings=True, **kw):
                if isinstance(text, (list, tuple)) and text:
                    entered.set()
                    release.wait(30)
                return super().encode(text, normalize_embeddings, **kw)

        alpaca = FakeSource("alpaca", [[rec("alp:2", T0, "Apple cuts prices", body="Apple cut iPhone prices.")]])
        poller = service.Poller(s.settings, [alpaca, FakeSource("sec", [[]])], s.store, s.vstore, Blocking(),
                                client=None, registry=REGISTRY, clock=lambda: T0 + pd.Timedelta(minutes=10))
        t = threading.Thread(target=service.run_poll, args=(s.app, poller))
        t.start()
        got = {}
        try:
            assert entered.wait(10)
            h = threading.Thread(target=lambda: got.update(r=s.client.get("/health")))
            h.start()
            h.join(5)
            assert not h.is_alive(), "/health waited for the embedding"
            assert got["r"].status_code == 200
        finally:
            release.set()
            t.join(30)
        assert s.app.state.last_poll["alpaca"] == {"new": 1}
        assert s.client.get("/health").json()["counts"]["docs"] == 2
    finally:
        s.con.close()


def test_scheduler_logs_and_keeps_polling(svc, caplog, monkeypatch):
    """M1: a failed poll is logged (scrubbed) on the "pitrag" logger and the thread polls on."""
    import logging
    import threading
    import time
    monkeypatch.setenv("APCA_API_SECRET_KEY", "sk-very-secret-value")
    calls = []

    class Flaky:
        sources, interval_minutes = [], 0.0005

        def run_once(self, con, lock):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("GET https://x.example/news?key=sk-very-secret-value failed")
            return {}

        def warnings(self):
            return {}

    stop = threading.Event()
    with caplog.at_level(logging.ERROR, logger="pitrag"):
        th = threading.Thread(target=service._schedule, args=(svc.app, Flaky(), stop))
        th.start()
        end = time.time() + 10
        while len(calls) < 3 and time.time() < end:
            time.sleep(0.01)
        stop.set()
        th.join(5)
    assert len(calls) >= 3 and not th.is_alive()
    logged = [r for r in caplog.records if r.name == "pitrag"]
    assert logged and "RuntimeError" in logged[0].getMessage()
    assert "sk-very-secret-value" not in caplog.text and "?key" not in caplog.text


def test_ledger_status_waits_for_the_ledger_lock(tmp_path):
    """M2: the ledger is read under its lock, so an append in progress never reads as a broken chain."""
    import threading
    from pitrag.evidence import Ledger, _exclusive
    led = Ledger(tmp_path / "ledger.jsonl")
    led.append({"a": 1})
    got = {}
    with _exclusive(led.lock):
        t = threading.Thread(target=lambda: got.update(st=service.ledger_status(led.path)))
        t.start()
        t.join(0.3)
        assert t.is_alive()
    t.join(5)
    assert got["st"] == {"ok": True, "records": 1}


def test_local_bind_checks_the_host_header(tmp_path, monkeypatch):
    """M7: without a token, a local bind answers only local Host headers (DNS rebinding)."""
    cfg = write_config(tmp_path)
    monkeypatch.delenv("PITRAG_TOKEN", raising=False)
    monkeypatch.setattr(cli, "load_registry", lambda settings, client=None: REGISTRY)
    seen = {}

    def fake_run(app, host, port, **kw):
        c = TestClient(app)
        for h in ("evil.example", "127.0.0.1:8765", "localhost", "[::1]:8765"):
            seen[h] = c.get("/health", headers={"host": h}).status_code
        seen["default"] = c.get("/health").status_code

    monkeypatch.setattr("uvicorn.run", fake_run)
    assert cli.main(["serve", "--config", str(cfg)]) == 0
    assert seen == {"evil.example": 400, "127.0.0.1:8765": 200, "localhost": 200, "[::1]:8765": 200,
                    "default": 200}


def test_serve_and_ingest_refuse_an_empty_allowlist(tmp_path, monkeypatch, capsys):
    """I9: with a source enabled and nothing allowed, nothing could ever be retrieved: refuse to start."""
    cfg = tmp_path / "pitrag.yaml"
    cfg.write_text(f"data_dir: {(tmp_path / 'data').as_posix()}\nuniverse: [AAPL]\n"
                   "sources:\n  alpaca: {enabled: true, licence: test}\n", encoding="utf-8")
    monkeypatch.setattr(cli, "load_registry", lambda settings, client=None: REGISTRY)
    monkeypatch.setattr(cli, "make_sources", lambda settings: [FakeSource("alpaca", [[]])])
    ran = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: ran.append(kw))
    assert cli.main(["serve", "--config", str(cfg)]) == 2
    assert "allowed" in capsys.readouterr().err and ran == []
    assert cli.main(["ingest", "--once", "--config", str(cfg)]) == 2
    assert "allowed" in capsys.readouterr().err
    assert not (tmp_path / "data" / "live.duckdb").exists()


def test_features_verification_unavailable_without_filings(svc):
    """I4: without a filings index nothing can be checked, so the counts are NaN (null), not 0."""
    index.set_watermark(svc.con, "2026-11-12 00:00Z")
    got = svc.client.get("/features", params={"date": "2026-11-06"}).json()  # five sessions after the story
    assert got["verification"] == "unavailable"
    aapl = got["rows"][0]
    assert aapl["n_5d"] == 1 and aapl["n_verified_5d"] is None and aapl["n_contradicted_5d"] is None


def test_serve_filings_feeds_retrieval_and_features(tmp_path, monkeypatch, capsys):
    """I4: `serve --filings PATH` gives both the Retriever and /features the filings index."""
    from pitrag_fixtures import filings_index
    cfg = write_config(tmp_path)
    monkeypatch.setattr(cli, "load_registry", lambda settings, client=None: REGISTRY)
    fdb = filings_index(tmp_path, [("AAPL", "0001", "2026-10-01", "Apple EPS was $1.20.")])
    seen = {}

    def fake_run(app, host, port, **kw):
        index.set_watermark(app.state.con, "2026-11-12 00:00Z")
        seen["filings"] = app.state.retriever.filings
        r = TestClient(app).get("/features", params={"date": "2026-11-06"})
        seen["verification"] = r.json()["verification"]
        seen["n_verified_5d"] = r.json()["rows"][0]["n_verified_5d"]

    monkeypatch.setattr("uvicorn.run", fake_run)
    assert cli.main(["serve", "--filings", str(fdb), "--config", str(cfg)]) == 0
    assert seen == {"filings": fdb, "verification": "available", "n_verified_5d": 0}
    assert cli.main(["serve", "--config", str(cfg)]) == 0
    assert seen == {"filings": None, "verification": "unavailable", "n_verified_5d": None}
    assert cli.main(["serve", "--filings", str(tmp_path / "missing.duckdb"), "--config", str(cfg)]) == 2
    assert "missing.duckdb" in capsys.readouterr().err


def test_cli_backfill_takes_offset_dates(tmp_path, monkeypatch, capsys):
    """M4: --from / --to accept dates and times with an explicit offset (parsed with index.utc)."""
    cfg = write_config(tmp_path, enabled=True)
    monkeypatch.setattr(cli, "load_registry", lambda settings, client=None: REGISTRY)
    seen = {}

    def fake_backfill(settings, source, since, until, *a, **kw):
        seen.update(since=since, until=until)
        return {"new": 0}

    monkeypatch.setattr(pipeline, "backfill", fake_backfill)
    monkeypatch.setattr(cli, "make_sources", lambda settings: [FakeSource("alpaca", [])])
    assert cli.main(["backfill", "--source", "alpaca", "--from", "2018-01-01T00:00+05:00",
                     "--to", "2018-02-01T00:00:00Z", "--config", str(cfg)]) == 0, capsys.readouterr().err
    assert seen == {"since": pd.Timestamp("2017-12-31 19:00", tz="UTC"),
                    "until": pd.Timestamp("2018-02-01", tz="UTC")}
    assert cli.main(["backfill", "--source", "alpaca", "--from", "2018-01-01", "--config", str(cfg)]) == 0
    assert seen["since"] == pd.Timestamp("2018-01-01", tz="UTC") and str(seen["until"].tz) == "UTC"
