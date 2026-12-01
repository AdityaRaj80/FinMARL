"""The `pitrag` command (spec §5.5): ingest, backfill, embed, serve, status, verify, features.

Every subcommand takes --config (default pitrag.yaml). Secrets come only from the environment. Files live
under settings.data_dir (see service.Paths). `serve`, `ingest` and `backfill --rebuild` write the live index,
so each holds data_dir/serve.lock: while a server runs it does the polling itself, and a second writer is
refused at once. `features` reads the live index itself, or asks the running server's GET /features while a
server holds the lock.

main(argv) returns the exit code: 0 success, 1 a failure (a source error, a lock held, a broken ledger),
2 a usage error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import pandas as pd

from . import features, index, pipeline, service
from .config import Disabled, Settings, load_settings
from .entities import Registry, fetch_company_tickers, fetch_sic, normalise
from .store import RawStore, VectorStore

DEFAULT_PORT = 8765


# -- pieces the tests replace ---------------------------------------------------------------------------------

def load_registry(settings: Settings, client=None) -> Registry:
    """The universe from SEC's ticker file, cached in data_dir (company_tickers.json, sic.json). The first run
    downloads them (SEC_USER_AGENT required); universe entries may override aliases, former and sector."""
    import httpx

    root = Path(settings.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    ct, sic_file = root / "company_tickers.json", root / "sic.json"
    overrides = {normalise(u["ticker"]): {k: v for k, v in u.items() if k != "ticker"} for u in settings.universe}
    own = client is None
    client = client or httpx.Client(timeout=30)
    try:
        if not ct.exists():
            fetch_company_tickers(client, ct)
        sic = json.loads(sic_file.read_text(encoding="utf-8")) if sic_file.exists() else {}
        rows = {}
        for r in json.loads(ct.read_text(encoding="utf-8")).values():
            rows.setdefault(normalise(r["ticker"]), r)
        need = {t: int(rows[t]["cik_str"]) for t, o in overrides.items()
                if t in rows and t not in sic and not o.get("sector")}
        if need:
            sic.update(fetch_sic(client, need))
            sic_file.write_text(json.dumps(sic, sort_keys=True), encoding="utf-8")
    finally:
        if own:
            client.close()
    return Registry.from_sec([u["ticker"] for u in settings.universe], ct, sic, overrides)


def make_sources(settings: Settings) -> list:
    """One adapter per configured source: alpaca, sec, and any other name as an RSS wire."""
    from .sources import AlpacaNews, RssWire, SecFilings

    out = []
    for s in settings.sources:
        out.append(AlpacaNews(s) if s.name == "alpaca" else SecFilings(s) if s.name == "sec" else RssWire(s))
    return out


class _LazyEmbedder:
    """The live embedder: loaded on first use, always on CPU (no always-on GPU, spec §5.5). The poller and
    query embedding may call it from two threads, so the model is loaded once under a lock."""

    def __init__(self, model: str):
        self.model, self._m, self._lock = model, None, threading.Lock()

    def encode(self, *a, **kw):
        if self._m is None:
            with self._lock:
                if self._m is None:
                    from sentence_transformers import SentenceTransformer
                    self._m = SentenceTransformer(self.model, device="cpu")
        return self._m.encode(*a, **kw)


def make_embedder(settings: Settings):
    return _LazyEmbedder(settings.embed_model)


# -- subcommands ---------------------------------------------------------------------------------------------

def _open_live(p: service.Paths):
    p.root.mkdir(parents=True, exist_ok=True)
    if not p.live.exists():
        pipeline.create_live(p.live)
    return index.connect(p.live)


def _http_client():
    import httpx
    return httpx.Client(timeout=30)


def _no_allowlist(settings: Settings) -> bool:
    """True (and says why) when a source is enabled but nothing is allowed: nothing could ever be retrieved."""
    if any(s.enabled for s in settings.sources) and not settings.allowed:
        print("no source is allowed: list the cleared [source, provider] pairs under `allowed` in the config, "
              "e.g. [alpaca, benzinga], [sec, sec], [rss, <feed name>] (see examples/pitrag.yaml)", file=sys.stderr)
        return True
    return False


def cmd_ingest(args, settings: Settings) -> int:
    if _no_allowlist(settings):
        return 2
    p = service.paths(settings.data_dir)
    with service.lock_data_dir(p.root):
        con = _open_live(p)
        client = _http_client()
        try:
            registry = load_registry(settings, client)
            poller = service.Poller(settings, make_sources(settings), RawStore(p.raw), VectorStore(p.root),
                                    make_embedder(settings), client, registry)
            lock = threading.Lock()
            while True:
                out = poller.run_once(con, lock)
                print(json.dumps({k: {kk: service.scrub(vv) if isinstance(vv, str) else vv
                                      for kk, vv in v.items()} for k, v in out.items()}, sort_keys=True),
                      flush=True)
                if args.every is None:
                    return 1 if any("error" in v for v in out.values()) else 0
                time.sleep(args.every * 60)
        finally:
            client.close()
            con.close()


def _wal(db: Path) -> Path:
    return db.with_name(db.name + ".wal")


def cmd_backfill(args, settings: Settings) -> int:
    p = service.paths(settings.data_dir)
    if not args.rebuild and not (args.source and args.since):
        print("backfill needs --source and --from (or --rebuild)", file=sys.stderr)
        return 2
    if args.source:
        sources = {s.name: s for s in make_sources(settings)}
        if args.source not in sources:
            print(f"unknown source {args.source!r}; configured: {sorted(sources)}", file=sys.stderr)
            return 2
        registry = load_registry(settings)
        until = pd.Timestamp(args.until, tz="UTC") if args.until else pd.Timestamp.now(tz="UTC")
        out = pipeline.backfill(settings, sources[args.source], pd.Timestamp(args.since, tz="UTC"), until,
                                p.research_raw, p.research, registry)
        print(json.dumps(out, sort_keys=True))
    if args.rebuild:  # the live index again from the raw store (spec §5.3, test T4)
        registry = load_registry(settings)
        with service.lock_data_dir(p.root):
            fresh, bak = p.live.with_name("live.rebuild.duckdb"), p.live.with_name("live.duckdb.bak")
            for f in (fresh, _wal(fresh)):  # a crashed earlier rebuild: its WAL would replay into the new one
                f.unlink(missing_ok=True)
            pipeline.rebuild(settings, RawStore(p.raw), VectorStore(p.root), fresh, registry)
            # DuckDB replays <db>.wal into whatever file is at <db>: each index moves with its own WAL
            _wal(bak).unlink(missing_ok=True)
            if p.live.exists():
                os.replace(p.live, bak)
            if _wal(p.live).exists():
                os.replace(_wal(p.live), _wal(bak))
            os.replace(fresh, p.live)
            if _wal(fresh).exists():
                os.replace(_wal(fresh), _wal(p.live))
        print(f"rebuilt {p.live} from {p.raw} (previous index kept as live.duckdb.bak, with its .wal if any)")
    return 0


def cmd_embed(args, settings: Settings) -> int:
    p = service.paths(settings.data_dir)
    if not p.research.exists():
        print(f"no research index at {p.research}: run `pitrag backfill` first", file=sys.stderr)
        return 1
    index.embed(p.research)  # refuses a live index; GPU when present
    return 0


def cmd_serve(args, settings: Settings) -> int:
    if _no_allowlist(settings):
        return 2
    token = None
    if not service.is_local(args.host):
        token = os.environ.get("PITRAG_TOKEN")
        if not token:
            print(f"refusing to bind {args.host}: a non-local bind needs the PITRAG_TOKEN environment variable "
                  "(clients then send 'Authorization: Bearer <token>')", file=sys.stderr)
            return 2
    if args.filings is not None and not args.filings.exists():
        print(f"no filings index at {args.filings}", file=sys.stderr)
        return 2
    import uvicorn

    from .search import Retriever

    p = service.paths(settings.data_dir)
    with service.lock_data_dir(p.root):
        con = _open_live(p)
        client = _http_client()
        app = None
        try:
            registry = load_registry(settings, client)
            embedder = make_embedder(settings)
            retriever = Retriever(None, p.cache, p.ledger, registry, embedder=embedder, allowed=settings.allowed,
                                  cache_salt=settings.version(), con=con, filings=args.filings)
            poller = service.Poller(settings, make_sources(settings), RawStore(p.raw), VectorStore(p.root),
                                    embedder, client, registry)
            app = service.create_app(settings, con, registry, retriever, scheduler=poller, token=token,
                                     trusted_hosts=None if token else service.TRUSTED_HOSTS)
            print(f"pitrag serving {p.live} on {args.host}:{args.port}"
                  + (" (bearer token required)" if token else ""), file=sys.stderr, flush=True)
            uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        finally:
            client.close()
            if app is not None:
                with app.state.lock:  # a request or poll still running finishes before the connection goes
                    con.close()
            else:
                con.close()
    return 0


def cmd_status(args, settings: Settings) -> int:
    p = service.paths(settings.data_dir)
    try:
        with service.lock_data_dir(p.root):
            if not p.live.exists():
                print(f"no live index at {p.live}: run `pitrag ingest --once` or `pitrag serve`", file=sys.stderr)
                return 1
            con = index.connect(p.live, read_only=True)
            try:
                h = service.health(settings, con, RawStore(p.raw))
            finally:
                con.close()
    except RuntimeError as e:  # a server holds the index: ask it instead
        print(f"{e}: the server is running; query its GET /health", file=sys.stderr)
        return 1
    h["ledger"] = service.ledger_status(p.ledger)
    print(json.dumps(h, indent=2, sort_keys=True))
    return 0


def cmd_verify(args, settings: Settings) -> int:
    st = service.ledger_status(service.paths(settings.data_dir).ledger)
    print(f"ledger {'OK' if st['ok'] else 'FAILED'}: {st['records']} records")
    return 0 if st["ok"] else 1


def server_features(url: str, day: str, tickers: str | None, token: str | None) -> list[dict]:
    """One session's rows from a running server's GET /features."""
    import httpx

    params = {"date": day, **({"tickers": tickers} if tickers else {})}
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = httpx.get(f"{url.rstrip('/')}/features", params=params, headers=headers, timeout=300)
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", "")
        except ValueError:
            detail = ""
        raise RuntimeError(f"server answered {r.status_code} for /features?date={day}"
                           + (f": {detail}" if detail else ""))
    return r.json()["rows"]


def _session_list(args) -> pd.DatetimeIndex:
    """The sessions up to --date: from --sessions (one YYYY-MM-DD per line) or Monday-Friday business days."""
    end = service.parse_date(args.date)
    start = service.parse_date(args.since) if args.since else end
    if start > end:
        raise ValueError("--from is after --date")
    lo = start - pd.Timedelta(days=service.CALENDAR_DAYS)
    if args.sessions:
        lines = [x.strip() for x in Path(args.sessions).read_text(encoding="utf-8").splitlines() if x.strip()]
        days = pd.DatetimeIndex(sorted({service.parse_date(x) for x in lines}))
        days = days[(days >= lo) & (days <= end)]
    else:
        days = service.business_days(lo, end)
    if end not in days:
        raise ValueError(f"{end.date()} is not a session in the calendar")
    first = max(0, int(days.searchsorted(start)) - features.HISTORY)
    return days[first:]


def cmd_features(args, settings: Settings) -> int:
    """Daily features (features.daily) for the sessions from --from (default --date) to --date, written to
    --out (.parquet or .csv; default data_dir/features/<date>.parquet). While a server holds the index, the
    rows come from its GET /features (its calendar and filings, one session per request)."""
    p = service.paths(settings.data_dir)
    if args.date == "today":
        args.date = pd.Timestamp.now(tz=settings.decision_time.split()[-1]).strftime("%Y-%m-%d")
    try:
        days = _session_list(args)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    start = service.parse_date(args.since) if args.since else days[-1]
    out = Path(args.out) if args.out else p.root / "features" / f"{days[-1]:%Y-%m-%d}.parquet"
    if out.suffix not in (".parquet", ".csv"):
        print("--out must end in .parquet or .csv", file=sys.stderr)
        return 2
    try:
        with service.lock_data_dir(p.root):
            if not p.live.exists():
                print(f"no live index at {p.live}: run `pitrag ingest --once` or `pitrag serve`", file=sys.stderr)
                return 1
            registry = load_registry(settings)
            tickers = args.tickers.split(",") if args.tickers else None
            con = index.connect(p.live, read_only=True)
            try:
                df = features.daily(con, registry, days, settings.decision_time, args.filings, settings.version(),
                                    allowed=settings.allowed, start=start, tickers=tickers)
            except features.NotFinal as e:
                print(str(e), file=sys.stderr)
                return 1
            finally:
                con.close()
    except RuntimeError as e:  # a server holds the index: ask it, one session at a time
        if "index locked" not in str(e):
            raise
        import httpx

        ignored = [o for o, v in (("--filings", args.filings), ("--sessions", args.sessions)) if v]
        if ignored:
            print(f"the server holds the index: {', '.join(ignored)} ignored (it uses its own)", file=sys.stderr)
        token = os.environ.get("PITRAG_TOKEN")
        try:
            rows = [r for d in days[days >= start] for r in
                    server_features(args.url, f"{d:%Y-%m-%d}", args.tickers, token)]
        except (RuntimeError, httpx.HTTPError) as e:
            print(service.scrub(f"features from {args.url} failed: {type(e).__name__}: {e}"), file=sys.stderr)
            return 1
        df = features.empty()
        if rows:
            df = pd.DataFrame(rows).reindex(columns=list(features.DTYPES))
            df["session"] = pd.to_datetime(df.session)
            df = df.astype(features.DTYPES)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_parquet(out, index=False)
    print(f"{len(df)} feature rows for {df.session.nunique() if len(df) else 0} session(s) -> {out}")
    return 0


# -- parser --------------------------------------------------------------------------------------------------

def _minutes(v: str) -> float:
    v = v.strip().lower().removesuffix("m")
    m = float(v)
    if not m > 0:
        raise argparse.ArgumentTypeError("minutes must be positive")
    return m


def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="pitrag.yaml", type=Path, help="settings file (default pitrag.yaml)")
    ap = argparse.ArgumentParser(prog="pitrag", description="Point-in-time news and filings retrieval.")
    sub = ap.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", parents=[common], help="poll every source into the live index")
    when = ing.add_mutually_exclusive_group(required=True)
    when.add_argument("--once", action="store_true", help="poll once and exit (1 if any source failed)")
    when.add_argument("--every", type=_minutes, metavar="MIN", help="poll every MIN minutes (e.g. 10 or 10m)")
    ing.set_defaults(func=cmd_ingest)

    bf = sub.add_parser("backfill", parents=[common], help="fetch history into the research index")
    bf.add_argument("--source", help="configured source name, e.g. alpaca")
    bf.add_argument("--from", dest="since", metavar="DATE", help="start (UTC date or time)")
    bf.add_argument("--to", dest="until", metavar="DATE", help="end (default now)")
    bf.add_argument("--rebuild", action="store_true", help="rebuild the live index from the raw store")
    bf.set_defaults(func=cmd_backfill)

    sub.add_parser("embed", parents=[common], help="embed the research index (GPU if present)").set_defaults(
        func=cmd_embed)

    sv = sub.add_parser("serve", parents=[common], help="run the HTTP service and the poller")
    sv.add_argument("--host", default="127.0.0.1", help="bind address (non-local needs PITRAG_TOKEN)")
    sv.add_argument("--port", type=int, default=DEFAULT_PORT)
    sv.add_argument("--filings", type=Path, help="research filings index for retrieval's filing checks and "
                                                   "/features' n_verified_5d / n_contradicted_5d (default none: "
                                                   "not checked, and those features are null)")
    sv.set_defaults(func=cmd_serve)

    sub.add_parser("status", parents=[common], help="health of the live index (server not running)").set_defaults(
        func=cmd_status)
    sub.add_parser("verify", parents=[common], help="check the ledger's hash chain").set_defaults(func=cmd_verify)

    ft = sub.add_parser("features", parents=[common], help="daily point-in-time news features per ticker")
    ft.add_argument("--date", required=True, help="the session, YYYY-MM-DD or 'today' (New York date)")
    ft.add_argument("--from", dest="since", metavar="DATE", help="first session to write (default --date)")
    ft.add_argument("--tickers", help="comma-separated subset of the universe")
    ft.add_argument("--sessions", type=Path, help="exchange calendar: a file with one YYYY-MM-DD per line "
                                                    "(default Monday-Friday business days)")
    ft.add_argument("--filings", type=Path, help="research filings index for n_verified_5d / n_contradicted_5d "
                                                   "(default none: both NaN)")
    ft.add_argument("--out", help="output .parquet or .csv (default data_dir/features/<date>.parquet)")
    ft.add_argument("--url", default=f"http://127.0.0.1:{DEFAULT_PORT}",
                    help="the running server to ask when it holds the index")
    ft.set_defaults(func=cmd_features)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        settings = load_settings(args.config)
    except (OSError, ValueError) as e:
        print(f"cannot load config {args.config}: {e}", file=sys.stderr)
        return 2
    try:
        return args.func(args, settings)
    except Disabled as e:
        print(f"{e} is not set (secrets come only from the environment)", file=sys.stderr)
        return 1
    except (RuntimeError, ValueError, OSError) as e:
        print(service.scrub(f"{type(e).__name__}: {e}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
