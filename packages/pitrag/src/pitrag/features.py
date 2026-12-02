"""Daily point-in-time news features per (session, ticker) for forecasting models (spec §5.6, G7; test T9).

    df = daily(con, registry, sessions, "17:00 America/New_York", filings_db, settings.version(),
               allowed=settings.allowed)

The caller supplies the trading sessions (pitrag has no exchange calendar). A session's cutoff is
`decision_time` on its date, converted to UTC. Session i's windows are half-open on the left:
"last 1 session" = (cutoff[i-1], cutoff[i]], "last 5 sessions" = (cutoff[i-5], cutoff[i]]. A window whose
earlier bound lies before the first session given is incomplete, and every column built on it is NaN: the
first row has no 1-session window, the first five rows no 5-session window. Pass enough earlier sessions
(HISTORY) and `start` to get fully defined rows: rows from `start` on are the same as in a run without it.

Counting unit: one per distinct document, taken in its latest version available at the cutoff. A document
arrives once, when its first version becomes available (the minimum over its versions of
max(eff_at of the version's chunks)), so an edit never counts as a new story; its flags and source come from
the latest version at the cutoff. In a live index a chunk counts only once its vector is stored, as in
retrieval. A document counts for a ticker when that version passes the (source, provider) allowlist used for
retrieval and doc_tickers gives the ticker relevance "headline" or "lead". Filings (source "sec") are left
out of the news counts.

Columns:
- n_1d, n_5d: documents arriving in the last 1 / 5 sessions.
- burst_z: (n_1d - mean) / std over the previous 63 sessions' n_1d (the current one excluded, NaN values
  dropped), sample std (ddof=1); NaN when fewer than 20 such sessions, std == 0, or n_1d is NaN.
- filing_today: 1.0 when an 8-K Item 2.02 earnings release for the ticker arrived in the last session, else
  0.0 (NaN without a 1-session window). Releases are read from the index (source "sec") and, when given, from
  `filings_db` (the research filings index), both through the allowlist; an earnings release is a filing
  whose headline names "8-K Item 2.02", as the SEC source and finance.filings write it.
- days_since_earnings_filing: calendar days (New York dates) from the latest release available at the
  cutoff to the session; NaN when there is none.
- n_verified_5d, n_contradicted_5d: figures (EPS and revenue reported for the quarter) in the documents
  counted in n_5d that finance.filings.verify, against `filings_db` at the session's cutoff, finds in /
  missing from the latest release, the same extraction (finance.numbers.numbers with the ticker's name
  pattern, per chunk) and check retrieval runs; each distinct (metric, value, unit) counts once per document.
  Without `filings_db` (None or a missing file) both are NaN: nothing could be checked, which is not the
  same as nothing checking out. The service's /features says so ("verification": "unavailable").
- share_flagged_5d: share of the documents counted in n_5d flagged hindsight, template or edited; NaN when
  there are none.
- settings_version: as given, the same on every row.

No sentiment column: gate N0 found FinBERT added nothing over counts (spec §5.6).

Final rows only (T9): on a live index every session's cutoff must be at or before index.watermark(con), else
NotFinal is raised. A row at such a cutoff never changes as the live index grows, since appends land past the
watermark. That guarantee covers the live index only: `filings_db` is a separate research index, and
rebuilding or extending it can change past rows' n_verified_5d / n_contradicted_5d, filing_today and
days_since_earnings_filing. A research index has no watermark rule.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .entities import Registry
from .finance import filings as _filings
from .finance.numbers import METRICS, numbers
from .index import check_schema, connect, watermark
from .search import allowlist

SHORT, LONG = 1, 5
BURST_SESSIONS, BURST_MIN = 63, 20
HISTORY = BURST_SESSIONS + 1  # earlier sessions a row needs for every column to be defined
RELEVANCE = ("headline", "lead")
EARNINGS = "%8-K Item 2.02%"
FLAGS = ("hindsight", "template", "edited")
DTYPES = {
    "session": "datetime64[ns]", "ticker": "string", "n_1d": "float64", "n_5d": "float64", "burst_z": "float64",
    "filing_today": "float64", "days_since_earnings_filing": "float64", "n_verified_5d": "float64",
    "n_contradicted_5d": "float64", "share_flagged_5d": "float64", "settings_version": "string",
}


class NotFinal(ValueError):
    """A session's cutoff is after the live index's watermark: its row could still change."""


def empty() -> pd.DataFrame:
    """The output frame with no rows: the columns and dtypes daily() always returns."""
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in DTYPES.items()})


def _days(sessions) -> pd.DatetimeIndex:
    days = pd.DatetimeIndex(sessions)
    if days.tz is not None:
        days = days.tz_localize(None)
    days = days.normalize()
    if len(days) > 1 and not (days[1:] > days[:-1]).all():
        raise ValueError("sessions must be strictly increasing dates")
    return days


def cutoffs(sessions, decision_time: str) -> pd.DatetimeIndex:
    """Each session's cutoff: `decision_time` ("HH:MM Area/City") on the session's date, in UTC."""
    parts = str(decision_time).split()
    if len(parts) != 2:
        raise ValueError(f"decision_time must look like '17:00 America/New_York', not {decision_time!r}")
    try:
        clock = pd.Timedelta(f"{parts[0]}:00")
        days = _days(sessions)
        return (days + clock).tz_localize(parts[1]).tz_convert("UTC")
    except (ValueError, KeyError) as e:
        raise ValueError(f"bad decision_time {decision_time!r}: {e}") from None


def _versions(con, where: str, params: dict, live: bool) -> pd.DataFrame:
    """One row per (doc_id, version) available by `hi`, for documents matching `where`, with eff_at = max over
    all its chunks: a version is available once every chunk is (as finance.filings.verify reads filings), and
    in a live index once every chunk is also embedded, as retrieval requires."""
    emb = "and count(*) = count(e.text_hash)" if live else ""
    join = "left join (select distinct text_hash from vectors) e using (text_hash)" if live else ""
    df = con.execute(f"""
        with v as (select doc_id, version, max(eff_at) as eff_at from chunks {join}
                   where doc_id in ({where}) group by doc_id, version having max(eff_at) <= $hi {emb})
        select v.doc_id, v.version, v.eff_at, d.source, d.provider, d.headline,
               coalesce(d.hindsight, false) as hindsight, coalesce(d.template, false) as template,
               coalesce(d.edited, false) as edited
        from v join docs d on d.doc_id = v.doc_id and d.version = v.version""", params).df()
    df["eff_at"] = pd.to_datetime(df.eff_at, utc=True).astype("datetime64[ns, UTC]")
    return df


def _prepare(v: pd.DataFrame, any_provider, pairs) -> pd.DataFrame:
    v = v.copy()
    v["allowed"] = v.source.isin(any_provider) | (v.source + "|" + v.provider).isin(pairs)
    v["arrival"] = v.groupby("doc_id").eff_at.transform("min")
    return v.sort_values(["arrival", "doc_id", "version"]).reset_index(drop=True)


def _window(v: pd.DataFrame, lo, hi) -> pd.DataFrame:
    """Documents arriving in (lo, hi], each in its latest version available at hi."""
    a = v.arrival.values  # datetime64[ns] in UTC
    s, e = np.searchsorted(a, lo.to_datetime64(), "right"), np.searchsorted(a, hi.to_datetime64(), "right")
    w = v.iloc[s:e]
    w = w[w.eff_at <= hi]
    return w.drop_duplicates("doc_id", keep="last")  # sorted by version within a document


def _tickers(con, doc_ids, tickers, relevance=None) -> pd.DataFrame:
    con.register("feat_ids", pd.DataFrame({"doc_id": pd.Series(list(doc_ids), dtype=object)}))
    try:
        rel = "and list_contains($rel, t.relevance)" if relevance else ""
        params = {"tick": list(tickers), **({"rel": list(relevance)} if relevance else {})}
        return con.execute(f"""select distinct t.doc_id, t.ticker from doc_tickers t semi join feat_ids using (doc_id)
                               where list_contains($tick, t.ticker) {rel}""", params).df()
    finally:
        con.unregister("feat_ids")


def daily(con, registry: Registry, sessions: pd.DatetimeIndex, decision_time: str, filings_db: Path | None,
          settings_version: str, *, allowed, start=None, tickers=None) -> pd.DataFrame:
    """One row per (session, ticker), sorted by (session, ticker); see the module docstring for every column.

    `con` is an index connection (live or research). `allowed` is the retrieval allowlist (None is refused).
    `start`: rows only for sessions on or after it; earlier sessions serve as history. `tickers`: a subset of
    the registry (default all of it).
    """
    _, any_provider, pairs = allowlist(allowed)
    days = _days(sessions)
    cuts = cutoffs(days, decision_time)
    names = [registry.get(t).ticker for t in tickers] if tickers is not None else list(registry.tickers)
    names = sorted(dict.fromkeys(names))
    emit = np.arange(len(days)) if start is None else np.flatnonzero(days >= _days([start])[0])
    if len(emit) == 0 or not names:
        return empty()
    live = check_schema(con)["index_kind"] == "live"
    mark = watermark(con) if live else None
    if live and (mark is None or cuts[-1] > mark):
        raise NotFinal(f"not final: cutoff after watermark ({cuts[-1].isoformat()} > "
                       f"{mark.isoformat() if mark is not None else 'none'}); rows could still change")
    first = max(0, int(emit[0]) - HISTORY)  # nothing arriving at or before cuts[first] is ever counted
    lo, hi = cuts[first], cuts[-1]
    nt, ix = len(names), {t: j for j, t in enumerate(names)}

    # -- news: every version of every document with a chunk arriving in (lo, hi] --
    v = _versions(con, "select doc_id from chunks where eff_at > $lo and eff_at <= $hi",
                  {"lo": lo, "hi": hi}, live)
    v = _prepare(v, any_provider, pairs)
    v = v[v.arrival > lo]
    dt = _tickers(con, v.doc_id.unique(), names, RELEVANCE)

    def counted(a, b) -> pd.DataFrame:
        w = _window(v, a, b)
        w = w[w.allowed & (w.source != "sec")]
        return w.merge(dt, on="doc_id")

    n1 = np.full((len(days), nt), np.nan)
    for i in range(first + 1, len(days)):
        c = counted(cuts[i - SHORT], cuts[i])
        n1[i] = 0
        for t, n in c.groupby("ticker").size().items():
            n1[i, ix[t]] = n

    out = {k: np.full((len(emit), nt), np.nan) for k in DTYPES if k not in ("session", "ticker", "settings_version")}
    out["n_1d"] = n1[emit]
    for r, i in enumerate(emit):
        prior = n1[max(0, i - BURST_SESSIONS):i]
        ok = ~np.isnan(prior)
        cnt = ok.sum(axis=0)
        mean = np.where(cnt > 0, np.nansum(prior, axis=0) / np.maximum(cnt, 1), np.nan)
        var = np.nansum((prior - mean) ** 2, axis=0) / np.maximum(cnt - 1, 1)
        sd = np.sqrt(var)
        good = (cnt >= BURST_MIN) & (sd > 0) & ~np.isnan(n1[i])
        out["burst_z"][r] = np.where(good, (n1[i] - mean) / np.where(sd > 0, sd, 1), np.nan)

    # -- 5-session windows: counts, flags, verification --
    fdb = Path(filings_db) if filings_db and Path(filings_db).exists() else None
    windows = {}
    for r, i in enumerate(emit):
        if i < LONG:
            continue
        c = counted(cuts[i - LONG], cuts[i])
        windows[r] = c
        size = c.groupby("ticker").size()
        flagged = c.assign(f=c[list(FLAGS)].any(axis=1)).groupby("ticker").f.sum()
        out["n_5d"][r] = 0
        if fdb is not None:  # without a filings index nothing can be checked: NaN, not 0
            out["n_verified_5d"][r] = 0
            out["n_contradicted_5d"][r] = 0
        for t, n in size.items():
            out["n_5d"][r, ix[t]] = n
            out["share_flagged_5d"][r, ix[t]] = flagged[t] / n
    if fdb is not None and windows:
        _verify(con, registry, windows, emit, cuts, fdb, out, ix)

    # -- earnings releases: the index's (allowed) filings and the filings db's --
    events = _releases(con, hi, live, any_provider, pairs, names)
    if fdb is not None:
        fc = connect(fdb, read_only=True)
        try:
            events = pd.concat([events, _releases(fc, hi, False, any_provider, pairs, names)], ignore_index=True)
        finally:
            fc.close()
    for r, i in enumerate(emit):
        known = _known(events, cuts[i])
        if i >= SHORT:
            out["filing_today"][r] = 0
            today = known[known.arrival > cuts[i - SHORT]]
            out["filing_today"][r, [ix[t] for t in today.ticker.unique()]] = 1
        last = known.groupby("ticker").arrival.max()
        for t, a in last.items():
            out["days_since_earnings_filing"][r, ix[t]] = (days[i] - a.tz_convert("America/New_York")
                                                           .tz_localize(None).normalize()).days

    df = pd.DataFrame({"session": np.repeat(days[emit].to_numpy(), nt), "ticker": names * len(emit),
                       **{k: a.ravel() for k, a in out.items()}, "settings_version": settings_version})
    df = df[list(DTYPES)].astype(DTYPES)
    return df.sort_values(["session", "ticker"], kind="stable").reset_index(drop=True)


def _releases(con, hi, live, any_provider, pairs, names) -> pd.DataFrame:
    """Every version of every 8-K Item 2.02 release (source "sec") available by `hi`, with its tickers."""
    v = _versions(con, "select doc_id from docs where source = 'sec' and headline like $pat",
                  {"hi": hi, "pat": EARNINGS}, live)
    v = _prepare(v, any_provider, pairs)
    v["release"] = v.headline.str.contains("8-K Item 2.02", regex=False)
    return v.merge(_tickers(con, v.doc_id.unique(), names), on="doc_id")


def _known(events: pd.DataFrame, cut) -> pd.DataFrame:
    """Releases available at `cut`, each judged by its latest version then (allowed and still a release)."""
    e = events[events.eff_at <= cut].sort_values(["doc_id", "version"])
    latest = e.drop_duplicates(["doc_id", "ticker"], keep="last")
    return latest[latest.allowed & latest.release]


def _verify(con, registry, windows, emit, cuts, fdb, out, ix) -> None:
    """n_verified_5d / n_contradicted_5d with finance.filings.verify at each session's cutoff."""
    keys = pd.concat([w[["doc_id", "version"]] for w in windows.values()]).drop_duplicates()
    if keys.empty:
        return
    # _versions only keeps versions whose every chunk is available (and embedded) by the cutoff; the bound
    # on the text query repeats that rule
    con.register("feat_keys", keys.astype({"doc_id": object, "version": "int64"}))
    try:
        ch = con.execute("""select c.doc_id, c.version, c.chunk_id, c.text from chunks c
                            semi join feat_keys k on k.doc_id = c.doc_id and k.version = c.version
                            where c.eff_at <= ? order by c.doc_id, c.version, c.chunk_id""",
                         [cuts[emit[max(windows)]]]).df()
    finally:
        con.unregister("feat_keys")
    texts = {k: g.text.tolist() for k, g in ch.groupby(["doc_id", "version"], sort=False)}
    figures, patterns = {}, {}
    for r, w in windows.items():
        cut = cuts[emit[r]]
        for t, g in w.groupby("ticker"):
            pat = patterns.setdefault(t, registry.pattern(t))
            items = []
            for d, ver in zip(g.doc_id, g.version):
                key = (d, int(ver), t)
                if key not in figures:
                    seen = {}
                    for text in texts.get((d, int(ver)), []):
                        for n in numbers(text, pat):
                            if n["metric"] in METRICS:
                                seen.setdefault((n["metric"], n["value"], n["unit"]), n)
                    figures[key] = list(seen.values())
                if figures[key]:
                    items.append({"numbers": [dict(n) for n in figures[key]], "conflicts": []})
            if not items:
                continue
            _filings.verify(items, t, cut, db=fdb)
            checks = [c for it in items for c in it["verification"].get("checks", [])]
            out["n_verified_5d"][r, ix[t]] = sum(c["ok"] for c in checks)
            out["n_contradicted_5d"][r, ix[t]] = sum(not c["ok"] for c in checks)
