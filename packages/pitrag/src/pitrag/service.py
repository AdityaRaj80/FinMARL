"""The local HTTP service (spec §5.5): retrieve, citation checks, health, the ledger check and daily features.

One DuckDB connection belongs to the service process. A threading.Lock guards it, shared by the request
handlers and the scheduler thread, which polls every source every min(poll_minutes). Each source's fetch and
the embedding of new chunk texts run outside the lock, so retrieval waits only while new items are stored
and appended. A failed scheduled poll is logged (scrubbed) on the "pitrag" logger and shows in /health.

The service binds to 127.0.0.1 by default. Given a token (the CLI requires PITRAG_TOKEN for any other host),
every request must carry `Authorization: Bearer <token>`; the token is compared in constant time and never
logged. Without a token the CLI also checks the Host header (TRUSTED_HOSTS), against DNS rebinding.
lock_data_dir() keeps a second server (or an ingest) off the same data directory.
"""
# no `from __future__ import annotations`: FastAPI must see the request models defined inside create_app

import hmac
import logging
import os
import re
import threading
import traceback
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import features as _features
from . import index, pipeline
from .config import Settings
from .entities import Registry
from .evidence import read_ledger, validate_citations, verify_ledger
from .search import VIEWS, Retriever
from .store import RawStore, VectorStore

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
TRUSTED_HOSTS = ("127.0.0.1", "localhost", "::1", "[::1]", "testserver")  # Host headers a local bind answers
log = logging.getLogger("pitrag")
SECRETS = ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY", "SEC_USER_AGENT", "PITRAG_TOKEN")
MAX_K = 100
_LOCK_AT = 1 << 30  # Windows locks are mandatory: lock a byte far past the PID so others can still read it
_QUERY = re.compile(r"(https?://[^\s?#]+)[?#][^\s]*")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
CALENDAR_DAYS = 140  # calendar days that always hold features.HISTORY + 1 exchange sessions


@dataclass(frozen=True)
class Paths:
    """Where everything lives under settings.data_dir."""
    root: Path

    @property
    def live(self) -> Path:
        return self.root / "live.duckdb"

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def research(self) -> Path:
        return self.root / "research.duckdb"

    @property
    def research_raw(self) -> Path:
        return self.root / "research_raw"

    @property
    def cache(self) -> Path:
        return self.root / "cache.sqlite"

    @property
    def ledger(self) -> Path:
        return self.root / "ledger.jsonl"

    @property
    def lock(self) -> Path:
        return self.root / "serve.lock"


def paths(data_dir) -> Paths:
    return Paths(Path(data_dir))


@contextmanager
def lock_data_dir(data_dir):
    """Hold data_dir/serve.lock (an OS-level exclusive lock, released by the OS if the holder dies) and write
    the PID into it. Raises RuntimeError("index locked by PID <n>") at once if another holder has it; a lock
    file left behind by a holder that is gone does not block."""
    path = paths(data_dir).lock
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")
    try:
        if not _try_lock(f):
            f.seek(0)
            pid = f.read(32).decode("ascii", "replace").strip() or "unknown"
            raise RuntimeError(f"index locked by PID {pid}")
        try:
            f.seek(0)
            f.truncate()
            f.write(str(os.getpid()).encode())
            f.flush()
            yield path
        finally:
            f.seek(0)
            f.truncate()  # the file stays (deleting it would race a new holder); an empty file blocks nothing
            f.flush()
            _unlock(f)
    finally:
        f.close()


def _try_lock(f) -> bool:
    if os.name == "nt":
        import msvcrt
        f.seek(_LOCK_AT)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(f) -> None:
    if os.name == "nt":
        import msvcrt
        f.seek(_LOCK_AT)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_UN)


def scrub(text: str, limit: int = 300) -> str:
    """A message safe for /health and logs: query strings and fragments cut from URLs, any secret value in the
    environment masked, and the length capped."""
    text = _QUERY.sub(r"\1", str(text))
    for name in SECRETS:
        v = os.environ.get(name)
        if v and len(v) >= 4:
            text = text.replace(v, "***")
    return text[:limit]


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


# -- polling ------------------------------------------------------------------------------------------------

class _Fetched:
    """A source whose fetch already ran (outside the lock): returns its records or re-raises its error."""

    def __init__(self, name, outcome):
        self.name, self.outcome, self.warnings = name, outcome, []

    def fetch(self, client, registry, since, now):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class Poller:
    """One poll of every source into the live index, with the fetches run before the connection lock is taken.

    Each fetch asks for the window poll() would ([last success - lookback, now]); records the raw store already
    holds are dropped there as duplicates, so a slightly wider window is harmless.
    """

    def __init__(self, settings: Settings, sources, store: RawStore, vstore: VectorStore, embedder, client,
                 registry: Registry, clock: Callable[[], pd.Timestamp] = _now):
        self.settings, self.sources, self.store, self.vstore = settings, list(sources), store, vstore
        self.embedder, self.client, self.registry, self.clock = embedder, client, registry, clock

    @property
    def interval_minutes(self) -> float:
        mins = [s.poll_minutes for s in self.settings.sources if s.enabled]
        return float(min(mins)) if mins else 10.0

    def warnings(self) -> dict[str, list[str]]:
        return {s.name: [scrub(w, 200) for w in getattr(s, "warnings", [])] for s in self.sources}

    def _prefetch(self, now: pd.Timestamp) -> list:
        cfg = {s.name: s for s in self.settings.sources}
        last = pipeline.last_success(self.store)
        out = []
        for src in self.sources:
            if src.name not in cfg or not cfg[src.name].enabled:
                out.append(_Fetched(src.name, []))  # poll() reports it off without fetching
                continue
            since = last.get(src.name, now) - pipeline.lookback(self.settings, src.name)
            try:
                outcome = src.fetch(self.client, self.registry, since, now)
            except Exception as e:  # poll() turns it into "off" or "error" exactly as for a direct fetch
                outcome = e
            out.append(_Fetched(src.name, outcome))
        return out

    def _embed_ahead(self, fetched: list) -> None:
        """Vectors for every chunk text this poll may append (the fetched records and any pending batch's),
        embedded and stored before the lock is taken. Vectors are keyed by content, so this is safe; a failure
        here is left to poll(), which embeds what is still missing under the lock and reports it per source."""
        records = [r for f in fetched if isinstance(f.outcome, list) for r in f.outcome]
        try:
            pending = self.store.pending_batches()
            if pending:
                groups = self.store.records_by_batch()
                records += [r for b in pending for r in groups.get(b["batch_id"], [])]
            pipeline.embed_ahead(records, self.registry, self.vstore, self.embedder)
        except Exception:
            pass

    def run_once(self, con, lock: threading.Lock) -> dict:
        now = index.utc(self.clock())
        fetched = self._prefetch(now)
        self._embed_ahead(fetched)
        with lock:
            return pipeline.poll(self.settings, fetched, self.store, self.vstore, con, self.registry,
                                 self.embedder, self.client, now)


def run_poll(app, poller: Poller) -> dict:
    """One scheduled poll: its result and the sources' warnings become what /health reports."""
    out = poller.run_once(app.state.con, app.state.lock)
    app.state.last_poll = {k: {kk: scrub(vv) if isinstance(vv, str) else vv for kk, vv in v.items()}
                           for k, v in out.items()}
    app.state.warnings = poller.warnings()
    return out


def _schedule(app, poller: Poller, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            run_poll(app, poller)
        except Exception as e:  # never let the thread die; the error shows in /health and in the log
            log.error("%s", scrub("scheduled poll failed: " + "".join(traceback.format_exception(e)), 4000))
            app.state.last_poll = {s.name: {"error": scrub(f"poll failed: {type(e).__name__}")}
                                   for s in poller.sources}
        app.state.polled.set()
        stop.wait(poller.interval_minutes * 60)


# -- health -------------------------------------------------------------------------------------------------

def health(settings: Settings, con, store: RawStore, last_poll: dict | None = None,
           warnings: dict | None = None, now=None) -> dict:
    """Per source: last success, lag, last error, status; the watermark, its lag and index counts.

    A source is "off" only when disabled in settings. An enabled source is "degraded" when the last poll
    found it off (its secret is not set, say: it then holds the watermark back, and off_reason says why),
    the last poll failed, it has never fetched successfully, or its lag exceeds stale_after_polls x
    poll_minutes; else "ok". The whole is "degraded" when any source is. watermark_lag_minutes is
    now - watermark (None without a watermark). Only batches.jsonl is read from the raw store.
    """
    now = index.utc(now if now is not None else _now())
    last_poll, warnings = last_poll or {}, warnings or {}
    last = pipeline.last_success(store)
    out = {}
    for s in settings.sources:
        t = last.get(s.name)
        lag = None if t is None else round((now - t).total_seconds() / 60, 3)
        polled = last_poll.get(s.name, {})
        err = scrub(polled["error"]) if "error" in polled else None
        if not s.enabled:
            status = "off"
        elif "off" in polled or err is not None or lag is None or lag > settings.stale_after_polls * s.poll_minutes:
            status = "degraded"
        else:
            status = "ok"
        entry = {"last_success": None if t is None else t.isoformat(), "last_error": err, "lag_minutes": lag,
                 "status": status, "warnings": list(warnings.get(s.name, []))}
        if "off" in polled:
            entry["off_reason"] = scrub(polled["off"])
        elif not s.enabled:
            entry["off_reason"] = "disabled in settings"
        out[s.name] = entry
    mark = index.watermark(con)
    counts = {t: con.execute(f"select count(*) from {t}").fetchone()[0] for t in ("docs", "chunks", "vectors")}
    return {"status": "degraded" if any(v["status"] == "degraded" for v in out.values()) else "ok",
            "watermark": None if mark is None else mark.isoformat(),
            "watermark_lag_minutes": None if mark is None else round((now - mark).total_seconds() / 60, 3),
            "sources": out, "counts": counts}


# -- the app ------------------------------------------------------------------------------------------------

def parse_cutoff(value) -> pd.Timestamp:
    """An ISO-8601 timestamp with an explicit offset ("Z" counts); anything else is a ValueError."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("cutoff must be an ISO-8601 timestamp with an explicit UTC offset, e.g. "
                         "2026-11-02T22:00:00+00:00")
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"cutoff {value!r} is not an ISO-8601 timestamp") from None
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"cutoff {value!r} has no UTC offset: a naive time is ambiguous")
    return index.utc(dt)


def parse_date(value) -> pd.Timestamp:
    """A session date written YYYY-MM-DD; anything else is a ValueError."""
    if not isinstance(value, str) or not _DATE.fullmatch(value.strip()):
        raise ValueError(f"date must be YYYY-MM-DD, not {value!r}")
    try:
        return pd.Timestamp(datetime.strptime(value.strip(), "%Y-%m-%d"))
    except ValueError:
        raise ValueError(f"{value!r} is not a calendar date") from None


def business_days(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """The fallback calendar: Monday-Friday, exchange holidays included."""
    return pd.bdate_range(start, end)


def session_history(sessions: Callable, day: pd.Timestamp) -> pd.DatetimeIndex:
    """`day` and up to features.HISTORY sessions before it; ValueError when `day` is not a session."""
    days = pd.DatetimeIndex(sessions(day - pd.Timedelta(days=CALENDAR_DAYS), day)).normalize()
    days = days[days <= day]
    if len(days) == 0 or days[-1] != day:
        raise ValueError(f"{day.date()} is not a session in the calendar")
    return days[-(_features.HISTORY + 1):]


def create_app(settings: Settings, con, registry: Registry, retriever: Retriever, scheduler=None,
               token: str | None = None, clock: Callable[[], pd.Timestamp] = _now,
               sessions: Callable[[pd.Timestamp, pd.Timestamp], pd.DatetimeIndex] | None = None,
               trusted_hosts=None):
    """The FastAPI app over one live-index connection.

    `scheduler`, when given (a Poller), polls in a background thread started with the app and stopped with
    it. `token`, when given, is required as `Authorization: Bearer <token>` on every request.
    `sessions(start, end)` returns the exchange sessions between two dates (inclusive) for /features; without
    it the service uses Monday-Friday business days and says so ("calendar": "business-days").
    `trusted_hosts`, when given, are the only Host headers answered (400 otherwise): the CLI passes
    TRUSTED_HOSTS for a local bind without a token, against DNS rebinding.
    """
    from fastapi import Body, FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field

    class RetrieveBody(BaseModel):
        ticker: str
        cutoff: str
        view: str
        query: str
        k: int = Field(8, ge=1, le=MAX_K)

    @asynccontextmanager
    async def lifespan(app):
        stop = threading.Event()
        if scheduler is not None:
            app.state.thread = threading.Thread(target=_schedule, args=(app, scheduler, stop),
                                                name="pitrag-poll", daemon=True)
            app.state.thread.start()
        try:
            yield
        finally:
            stop.set()
            if scheduler is not None:
                app.state.thread.join(timeout=60)

    app = FastAPI(title="pitrag", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings, app.state.con, app.state.registry, app.state.retriever = settings, con, registry, retriever
    app.state.lock = threading.Lock()
    app.state.store = RawStore(paths(settings.data_dir).raw)
    app.state.last_poll, app.state.warnings = {}, {}
    app.state.polled = threading.Event()
    app.state.thread = None
    expected = f"Bearer {token}".encode() if token else None
    if trusted_hosts is not None:
        from starlette.middleware.trustedhost import TrustedHostMiddleware
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(trusted_hosts))

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if expected is not None:
            got = request.headers.get("authorization", "").encode()
            if not hmac.compare_digest(got, expected):
                return JSONResponse({"detail": "unauthorized"}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
        return await call_next(request)

    @app.post("/retrieve")
    def retrieve(body: RetrieveBody):
        try:
            cutoff = parse_cutoff(body.cutoff)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        try:
            ticker = registry.get(body.ticker).ticker
        except ValueError:
            raise HTTPException(404, f"unknown ticker {body.ticker!r}") from None
        if body.view not in VIEWS:
            raise HTTPException(422, f"unknown view {body.view!r}; one of {sorted(VIEWS)}")
        try:
            with app.state.lock:
                return retriever.search(ticker, cutoff, body.view, body.query, body.k, agent="http")
        except (ValueError, PermissionError) as e:  # a cutoff policy refusing the cutoff
            raise HTTPException(422, scrub(str(e))) from None

    @app.post("/citations/validate")
    def citations(claims: list[dict] = Body(...), items: list[dict] = Body(...)):
        return validate_citations(claims, items)

    @app.get("/health")
    def get_health():
        with app.state.lock:
            h = health(settings, con, app.state.store, app.state.last_poll, app.state.warnings, clock())
        return h

    @app.get("/features")
    def get_features(date: str | None = None, tickers: str | None = None):
        """Daily features (features.daily) for one session, every registry ticker unless `tickers` (A,B).
        The filings index is the Retriever's (`pitrag serve --filings`); without one, "verification" is
        "unavailable" and n_verified_5d / n_contradicted_5d are null."""
        try:
            day = parse_date(date)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        names = None
        if tickers is not None:
            try:
                names = [registry.get(t).ticker for t in tickers.split(",") if t.strip()]
            except ValueError as e:
                raise HTTPException(404, str(e)) from None
        try:
            days = session_history(sessions or business_days, day)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        try:
            with app.state.lock:
                df = _features.daily(con, registry, days, settings.decision_time, retriever.filings,
                                     settings.version(), allowed=settings.allowed, start=day, tickers=names)
        except _features.NotFinal as e:  # the session's cutoff is after the watermark: its row could change
            raise HTTPException(422, str(e)) from None
        return {"date": day.strftime("%Y-%m-%d"), "calendar": "provided" if sessions else "business-days",
                "decision_time": settings.decision_time, "settings_version": settings.version(),
                # without a filings index n_verified_5d / n_contradicted_5d are null: nothing was checked
                "verification": "available" if retriever.filings else "unavailable",
                "rows": feature_rows(df)}

    @app.get("/ledger/verify")
    def ledger_verify():
        path = retriever.ledger.path if retriever.ledger else paths(settings.data_dir).ledger
        return ledger_status(path)

    return app


def feature_rows(df: pd.DataFrame) -> list[dict]:
    """Feature rows as JSON-ready dicts: sessions as YYYY-MM-DD, NaN as None."""
    out = df.astype({"session": object, "ticker": object, "settings_version": object})
    out["session"] = df.session.dt.strftime("%Y-%m-%d")
    return [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()}
            for r in out.to_dict(orient="records")]


def ledger_status(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"ok": True, "records": 0}
    text = read_ledger(path)  # under the ledger's lock: an append in progress is never half read
    n = sum(1 for line in text.splitlines() if line.strip())
    try:
        ok = verify_ledger(path, text)
    except (ValueError, KeyError, TypeError):  # an unreadable line is a broken chain
        ok = False
    return {"ok": bool(ok), "records": n}


def is_local(host: str) -> bool:
    return host in LOCAL_HOSTS


__all__ = ["TRUSTED_HOSTS", "Paths", "Poller", "business_days", "create_app", "feature_rows", "health", "is_local", "ledger_status",
           "lock_data_dir", "parse_cutoff", "parse_date", "paths", "run_poll", "scrub", "session_history"]
