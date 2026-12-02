"""Daily point-in-time features per ticker (spec §5.6, G7; test T9)."""
import time

import numpy as np
import pandas as pd
import pytest

from pitrag import corpus, features, index
from pitrag.entities import Registry
from pitrag.finance import filings
from pitrag_fixtures import StubEmbedder, article, at

REGISTRY = Registry.from_mapping({"Tech": ["AAPL", "MSFT"]}, {"AAPL": "apple", "MSFT": "microsoft"})
ALLOWED = (("alpaca", "*"), ("sec", "sec"))
DT = "17:00 America/New_York"
SV = "settings-v1"
STUB = StubEmbedder()
SESSIONS = pd.bdate_range("2022-01-03", periods=8)  # Jan 3-7, 10-12
COLUMNS = ["session", "ticker", "n_1d", "n_5d", "burst_z", "filing_today", "days_since_earnings_filing",
           "n_verified_5d", "n_contradicted_5d", "share_flagged_5d", "settings_version"]


def news_frames(rows):
    news = pd.DataFrame(rows)
    for c in ("published_utc", "updated_utc", "eligible_at_utc", "edit_available_at"):
        news[c] = pd.to_datetime(news[c], utc=True)
    return corpus.documents(news)


def filing_frame(rows):
    """rows: (ticker, accession, accepted day, headline item, text)."""
    f = pd.DataFrame({"ticker": [r[0] for r in rows], "issuer": ["Apple" if r[0] == "AAPL" else "Microsoft"
                                                                  for r in rows],
                      "accession": [r[1] for r in rows], "accepted": [at(r[2], 16) for r in rows],
                      "available_at": [at(r[2]) for r in rows], "url": ["https://www.sec.gov/x"] * len(rows),
                      "text": [r[4] for r in rows]})
    docs, tickers, _ = filings.filing_docs(f)
    for _, acc, day, item, _ in rows:
        if item != "2.02":  # another 8-K item: not an earnings release
            docs.loc[docs.doc_id == "sec:" + acc, "headline"] = f"Apple 8-K (Items {item}) {day}"
    return docs, tickers


def vectors(ch):
    return {h: STUB.encode(t) for h, t in zip(ch.text_hash, ch.text)}


FINAL = pd.Timestamp("2023-01-03 00:00", tz="UTC")  # a watermark past every fixture session


def live(tmp_path, rows, filing_rows=(), name="live.duckdb", mark=FINAL):
    """A live index over `rows` (and filings); its watermark is then moved to `mark` (None: as built)."""
    docs, tickers = news_frames(rows)
    if filing_rows:
        fd, ft = filing_frame(filing_rows)
        docs = pd.concat([docs, fd], ignore_index=True).sort_values(["available_at", "doc_id"]).reset_index(drop=True)
        tickers = pd.concat([tickers, ft], ignore_index=True)
    ch = corpus.chunks(docs)
    db = tmp_path / name
    index.build(docs, tickers, ch, db, kind="live", vectors=vectors(ch))
    con = index.connect(db)
    if mark is not None:
        index.set_watermark(con, mark)
    return db, con


def filings_db(tmp_path, rows):
    f = pd.DataFrame({"ticker": [r[0] for r in rows], "issuer": ["Apple"] * len(rows),
                      "accession": [r[1] for r in rows], "accepted": [at(r[2], 16) for r in rows],
                      "available_at": [at(r[2]) for r in rows], "url": ["https://www.sec.gov/x"] * len(rows),
                      "text": [r[4] for r in rows]})
    docs, tickers, chunks = filings.filing_docs(f)
    db = tmp_path / "filings.duckdb"
    index.build(docs, tickers, chunks, db, keep_body=True)
    return db


def late(row, minutes):
    row["eligible_at_utc"] = row["eligible_at_utc"] + pd.Timedelta(minutes=minutes)
    return row


LONG = " The company gave no further detail in its statement on the day."
ROWS = [
    article("a1", "2022-01-04", "Apple opens flagship store in Tokyo", body="Apple opened a store." + LONG),
    article("a2", "2022-01-04", "Supplier lands big contract", relevance="lead", body="Apple picked it." + LONG),
    article("a3", "2022-01-04", "Tech roundup for Tuesday", relevance="context", body="Apple and others." + LONG),
    article("a4", "2022-01-08", "Apple EPS beats in strong quarter",
            body="Apple posted EPS of $1.20 for the quarter." + LONG),                        # a Saturday
    article("a5", "2022-01-10", "Apple wins court ruling", source="other", body="Apple won." + LONG),
    article("a6", "2022-01-10", "Apple revenue disappoints investors", hindsight_title=True,
            body="Apple reported revenue of $75 billion." + LONG),
    late(article("a7", "2022-01-11", "Apple hires new design chief", body="Apple hired." + LONG), 1),
    article("a8", "2022-01-05", "Apple adds staff in Austin", updated=at("2022-01-05") - pd.Timedelta(hours=1),
            body="Apple is hiring." + LONG),                                                    # edited
]
RELEASE = "Apple reports first quarter results. EPS of $1.20. Total revenue of $90.1 billion for the quarter."
FILINGS = [("AAPL", "0000320193-22-000006", "2022-01-06", "2.02", RELEASE),
           ("AAPL", "0000320193-22-000007", "2022-01-07", "5.02", "Apple appoints a director.")]


def row(df, day, ticker="AAPL"):
    r = df[(df.session == pd.Timestamp(day)) & (df.ticker == ticker)]
    assert len(r) == 1
    return r.iloc[0]


def test_counts_windows_and_filters(tmp_path):
    _, con = live(tmp_path, ROWS, FILINGS)
    fdb = filings_db(tmp_path, FILINGS[:1])
    df = features.daily(con, REGISTRY, SESSIONS, DT, fdb, SV, allowed=ALLOWED)
    assert list(df.columns) == COLUMNS and len(df) == len(SESSIONS) * 2
    first = row(df, "2022-01-03")
    assert np.isnan(first.n_1d) and np.isnan(first.n_5d) and np.isnan(first.filing_today)  # no history yet
    # headline and lead only; context, a disallowed source and filings never count
    assert row(df, "2022-01-04").n_1d == 2 and row(df, "2022-01-05").n_1d == 1
    assert row(df, "2022-01-06").n_1d == 0 and row(df, "2022-01-06").filing_today == 1
    assert row(df, "2022-01-07").filing_today == 0  # an 8-K without Item 2.02
    assert np.isnan(row(df, "2022-01-07").n_5d)  # only 4 sessions back
    jan10 = row(df, "2022-01-10")
    assert jan10.n_1d == 2  # a4 (Saturday) and a6; a5's source is not allowed
    assert jan10.n_5d == 5  # a1, a2, a8, a4, a6
    assert jan10.share_flagged_5d == pytest.approx(2 / 5)  # a6 hindsight, a8 edited
    assert jan10.n_verified_5d == 1 and jan10.n_contradicted_5d == 1  # EPS 1.20 matches, revenue 75bn does not
    assert jan10.days_since_earnings_filing == 4
    assert row(df, "2022-01-06").days_since_earnings_filing == 0
    assert np.isnan(row(df, "2022-01-05").days_since_earnings_filing)
    assert row(df, "2022-01-11").n_1d == 0 and row(df, "2022-01-12").n_1d == 1  # a7 is a minute past the cutoff
    msft = df[df.ticker == "MSFT"].iloc[1:]
    assert (msft.n_1d == 0).all() and msft.share_flagged_5d.isna().all() and msft.days_since_earnings_filing.isna().all()
    assert (df.settings_version == SV).all()
    # without a filings db nothing can be verified (NaN, not 0), but the live index's filings still flag events
    plain = features.daily(con, REGISTRY, SESSIONS, DT, None, SV, allowed=ALLOWED)
    assert row(plain, "2022-01-10").n_5d > 0
    assert np.isnan(row(plain, "2022-01-10").n_verified_5d) and np.isnan(row(plain, "2022-01-10").n_contradicted_5d)
    assert row(plain, "2022-01-06").filing_today == 1
    # the allowlist decides: without ("sec", "sec") no filing events
    news_only = features.daily(con, REGISTRY, SESSIONS, DT, None, SV, allowed=[("alpaca", "benzinga")])
    assert row(news_only, "2022-01-06").filing_today == 0 and row(news_only, "2022-01-10").n_1d == 2
    with pytest.raises(ValueError):
        features.daily(con, REGISTRY, SESSIONS, DT, None, SV, allowed=None)
    con.close()


def test_features_point_in_time(tmp_path):
    """T9: appending documents after the watermark changes no row whose cutoff is at or before it, with every
    column defined on the rows compared (21+ sessions of history, a filings db)."""
    sessions = pd.bdate_range("2021-11-29", "2022-01-12")  # 2022-01-07 is index 29
    pattern = [0, 1, 2, 1, 0, 3]
    history = [article(f"h{i}_{j}", str(d.date()), f"Apple note {chr(97 + i % 26)}{chr(97 + j)} on {d:%b %d}",
                       body="Apple said something." + LONG)
               for i, d in enumerate(sessions[sessions < "2022-01-03"]) for j in range(pattern[i % 6])]
    eps = article("e1", "2022-01-07", "Apple quarterly EPS in line", body="Apple posted EPS of $1.20 for the quarter." + LONG)
    rows = history + [r for r in ROWS if r["eligible_at_utc"] <= at("2022-01-07")] + [eps]
    _, con = live(tmp_path, rows, FILINGS, mark=None)
    fdb = filings_db(tmp_path, FILINGS[:1])
    mark = index.watermark(con)
    assert mark == at("2022-01-07")
    old = sessions[features.cutoffs(sessions, DT) <= mark]
    before = features.daily(con, REGISTRY, old, DT, fdb, SV, allowed=ALLOWED)
    defined = before[(before.ticker == "AAPL") & (before.session >= "2021-12-28")]
    for col in ("n_1d", "n_5d", "burst_z", "share_flagged_5d", "filing_today", "n_verified_5d"):
        assert defined[col].notna().all(), col
    assert row(before, "2022-01-07").n_verified_5d == 1 and row(before, "2022-01-06").filing_today == 1

    new = [article("n1", "2022-01-05", "Apple backfilled story on chips", body="Apple chips." + LONG),
           article("a1", "2022-01-06", "Apple opens flagship store in Tokyo revised", hindsight_title=True,
                   body="Revised: Apple opened a store with revenue of $3 billion." + LONG),
           article("e1", "2022-01-07", "Apple quarterly EPS in line", hindsight_title=True,
                   body="Apple posted EPS of $9.99 for the quarter." + LONG)]
    docs, tickers = news_frames(new)
    fd, ft = filing_frame([("AAPL", "0000320193-22-000099", "2022-01-05", "2.02",
                            "Apple results. EPS of $9.99. Total revenue of $3 billion.")])
    docs = pd.concat([docs, fd], ignore_index=True)
    docs["version"] = np.where(docs.doc_id.isin(["a1", "e1"]), 2, 1)  # edits that set hindsight; two new docs
    tickers = pd.concat([tickers, ft], ignore_index=True)
    indexed_at = pd.Timestamp("2022-01-08 15:00", tz="UTC")
    ch = corpus.chunks(docs.assign(cluster_id=""))  # chunk text does not depend on the cluster
    index.append(con, docs, tickers, vectors(ch), indexed_at=indexed_at)
    index.set_watermark(con, at("2022-01-12"))
    after = features.daily(con, REGISTRY, sessions, DT, fdb, SV, allowed=ALLOWED)

    pd.testing.assert_frame_equal(before.reset_index(drop=True),
                                  after[after.session.isin(old)].reset_index(drop=True))
    jan10, was = row(after, "2022-01-10"), row(before, "2022-01-07")
    assert jan10.n_1d == 1 and jan10.filing_today == 1  # the backfilled story and the late filing arrive
    assert jan10.share_flagged_5d > was.share_flagged_5d  # the edits are seen from their own eff_at on
    con.close()


def test_live_refuses_sessions_after_watermark(tmp_path):
    _, con = live(tmp_path, ROWS, FILINGS, mark=None)  # watermark: a7, 2022-01-11 17:01 New York
    with pytest.raises(features.NotFinal, match="not final: cutoff after watermark"):
        features.daily(con, REGISTRY, SESSIONS, DT, None, SV, allowed=ALLOWED)
    assert len(features.daily(con, REGISTRY, SESSIONS[:-1], DT, None, SV, allowed=ALLOWED)) == 14
    con.close()
    # a research index has no watermark rule
    from pitrag_fixtures import build
    db = build(tmp_path, ROWS[:2], name="research.duckdb")
    rcon = index.connect(db, read_only=True)
    df = features.daily(rcon, REGISTRY, pd.bdate_range("2022-01-03", "2030-01-02"), DT, None, SV, allowed=ALLOWED,
                        start="2030-01-02")
    assert len(df) == 2
    rcon.close()


def test_burst_z_matches_manual(tmp_path):
    sessions = pd.bdate_range("2022-01-03", periods=40)
    pattern = [0, 1, 3, 1, 2, 0, 5, 1]
    rows = [article(f"s{i}_{j}", str(d.date()), f"Apple item {chr(97 + i % 26)}{chr(97 + j)} on {d:%b %d}",
                    body="Apple said something." + LONG)
            for i, d in enumerate(sessions) for j in range(pattern[i % 8])]
    _, con = live(tmp_path, rows)
    df = features.daily(con, REGISTRY, sessions, DT, None, SV, allowed=ALLOWED)
    aapl = df[df.ticker == "AAPL"].reset_index(drop=True)
    n = np.array([np.nan] + [pattern[i % 8] for i in range(1, 40)], dtype=float)
    np.testing.assert_array_equal(aapl.n_1d.to_numpy(), n)
    want = []
    for i in range(40):
        prior = n[max(0, i - 63):i]
        prior = prior[~np.isnan(prior)]
        sd = prior.std(ddof=1) if len(prior) >= 20 else np.nan
        want.append(np.nan if np.isnan(n[i]) or np.isnan(sd) or sd == 0 else (n[i] - prior.mean()) / sd)
    np.testing.assert_allclose(aapl.burst_z.to_numpy(), np.array(want), equal_nan=True)
    assert aapl.burst_z.notna().sum() == 40 - 21
    assert df[df.ticker == "MSFT"].burst_z.isna().all()  # no news: std 0
    # rows computed from a later start equal the same rows of the full run
    part = features.daily(con, REGISTRY, sessions, DT, None, SV, allowed=ALLOWED, start=sessions[30])
    pd.testing.assert_frame_equal(part.reset_index(drop=True),
                                  df[df.session >= sessions[30]].reset_index(drop=True))
    con.close()


def test_deterministic_twice(tmp_path):
    _, con = live(tmp_path, ROWS, FILINGS)
    fdb = filings_db(tmp_path, FILINGS[:1])
    a = features.daily(con, REGISTRY, SESSIONS, DT, fdb, SV, allowed=ALLOWED)
    b = features.daily(con, REGISTRY, SESSIONS, DT, fdb, SV, allowed=ALLOWED)
    pd.testing.assert_frame_equal(a, b)
    assert a.equals(a.sort_values(["session", "ticker"]).reset_index(drop=True))
    assert a.dtypes.astype(str).to_dict() == features.empty().dtypes.astype(str).to_dict()
    con.close()


def test_no_sentiment_column_by_default(tmp_path):
    _, con = live(tmp_path, ROWS)
    df = features.daily(con, REGISTRY, SESSIONS[:2], DT, None, SV, allowed=ALLOWED)
    assert list(df.columns) == COLUMNS
    assert not any("sentiment" in c for c in df.columns)
    assert list(features.empty().columns) == COLUMNS
    con.close()


def test_bad_sessions_and_decision_time(tmp_path):
    _, con = live(tmp_path, ROWS[:1])
    with pytest.raises(ValueError):
        features.daily(con, REGISTRY, SESSIONS[::-1], DT, None, SV, allowed=ALLOWED)
    with pytest.raises(ValueError):
        features.daily(con, REGISTRY, SESSIONS, "five pm", None, SV, allowed=ALLOWED)
    assert features.cutoffs(pd.DatetimeIndex(["2022-07-01"]), DT)[0] == pd.Timestamp("2022-07-01 21:00", tz="UTC")
    con.close()


@pytest.mark.slow
def test_300_tickers_one_session_within_budget(tmp_path):
    """Spec §5.7: the 17:00 export for 300 tickers takes at most 2 minutes."""
    tickers = [f"T{i:03d}" for i in range(300)]
    registry = Registry.from_mapping({"All": tickers}, {t: f"company{t.lower()}" for t in tickers})
    sessions = pd.bdate_range("2022-01-03", periods=features.HISTORY + 1)
    rows = []
    for d in sessions:
        for t in tickers:
            name = f"company{t.lower()}"
            rows.append({"doc_id": f"{t}-{d:%Y%m%d}", "source": "alpaca", "publisher": "Benzinga",
                         "url": "https://example.com", "headline": f"{name} update {d:%b %d}", "summary": "",
                         "body": f"{name.capitalize()} posted EPS of $1.20 for the quarter." + LONG,
                         "published_utc": at(d.date()) - pd.Timedelta(hours=2), "updated_utc": pd.NaT,
                         "ts_precision": "exact", "eligible_at": at(d.date()), "available_at": at(d.date()),
                         "hindsight": False, "edited": False, "n_symbols": 1, "tickers": t, "template": False,
                         "suspicious_instruction": False, "cluster_id": f"{t}-{d:%Y%m%d}"})
    docs = pd.DataFrame(rows)
    doc_tickers = pd.DataFrame({"doc_id": docs.doc_id, "ticker": docs.tickers, "relevance": "headline"})
    db = tmp_path / "research.duckdb"
    index.build(docs, doc_tickers, corpus.chunks(docs), db)
    f = pd.DataFrame({"ticker": tickers, "issuer": [f"company{t.lower()}" for t in tickers],
                      "accession": [f"acc-{t}" for t in tickers], "accepted": at(sessions[-3].date(), 16),
                      "available_at": at(sessions[-3].date()), "url": "https://www.sec.gov/x",
                      "text": "Results. EPS of $1.20. Total revenue of $90.1 billion."})
    fdocs, ftickers, fchunks = filings.filing_docs(f)
    fdb = tmp_path / "filings.duckdb"
    index.build(fdocs, ftickers, fchunks, fdb, keep_body=True)
    con = index.connect(db, read_only=True)
    t0 = time.perf_counter()
    df = features.daily(con, registry, sessions, DT, fdb, SV, allowed=ALLOWED, start=sessions[-1])
    took = time.perf_counter() - t0
    con.close()
    assert len(df) == 300 and (df.n_1d == 1).all() and (df.n_5d == 5).all() and (df.filing_today == 0).all()
    assert (df.n_verified_5d == 5).all()
    assert (df.days_since_earnings_filing == (sessions[-1] - sessions[-3]).days).all()
    assert took <= 120, f"{took:.1f} s"
