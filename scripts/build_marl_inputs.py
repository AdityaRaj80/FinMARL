"""Step 6 inputs: everything the agents may see, computed once, so training never calls the forecaster or RAG.

  python scripts/build_marl_inputs.py      # about 2 h the first time (RAG queries), minutes when cached

Writes data/marl/ (gitignored):
  forecasts.parquet  daily out-of-sample bag forecasts, 2019-2022 (same models as scripts/run_replay.py)
  evidence.parquet   one point-in-time RAG company check per (decision session, ticker), with its chunk ids
  news.parquet       article counts known at each decision: last 5 sessions and a trailing-63 z-score
  meta.json          model hashes, RAG corpus version, decision sessions
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from aegis.data import PROCESSED, universe  # noqa: E402
from aegis.retrieval.search import Retriever  # noqa: E402
from run_baselines import build_panel  # noqa: E402
from run_replay import EVERY, forecasts  # noqa: E402

OUT = ROOT / "data" / "marl"


def evidence_row(rag, ticker, session, issuer):
    """The same query and cutoff as the Step 5 pre-trade check, so its cached results are reused."""
    cutoff = pd.Timestamp(f"{session.date()} 17:00", tz="America/New_York")
    items = rag.retrieve(ticker, cutoff, "company", f"{issuer} outlook guidance risks", agent="marl_inputs",
                         reason="precompute")
    ages = [(cutoff - pd.Timestamp(i["available_at"])).total_seconds() / 3600 for i in items]
    conf = [i["confidence"] for i in items]
    status = [i["verification"]["status"] for i in items]
    return dict(session=session, ticker=ticker, n_items=len(items),
                n_recent=sum(a <= 72 for a in ages), newest_age_h=min(ages) if ages else np.nan,
                verified=status.count("verified"), contradicted=status.count("contradicted"),
                conflicts=sum(bool(i["conflicts"]) for i in items),
                suspicious=any(i["flags"]["suspicious_instruction"] for i in items),
                mean_conf=float(np.mean(conf)) if conf else np.nan, max_conf=max(conf) if conf else np.nan,
                max_cluster=max((i["cluster_size"] for i in items), default=0),
                chunk_ids=json.dumps([i["chunk_id"] for i in items]))


def news_counts(sessions, tickers):
    nd = pd.read_parquet(PROCESSED / "news_daily.parquet")
    wide = nd.pivot(index="session", columns="ticker", values="n_own_alpaca").reindex(columns=tickers).fillna(0)
    n5 = wide.rolling(5, min_periods=1).sum()
    base = n5.shift(5).rolling(63, min_periods=20)  # strictly before the current 5-session window
    z = ((n5 - base.mean()) / base.std().clip(lower=1)).fillna(0.0)
    keep = lambda f, name: f.reindex(sessions).stack().rename(name)  # noqa: E731
    return pd.concat([keep(n5, "news_5"), keep(z, "news_z")], axis=1).rename_axis(["session", "ticker"]).reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel, features, tickers, _, _ = build_panel()
    fc, versions = forecasts(panel, features)
    fc.to_parquet(OUT / "forecasts.parquet", index=False)
    sessions = pd.DatetimeIndex(sorted(fc.date.unique()))
    decisions = sessions[::EVERY]
    news_counts(decisions, tickers).to_parquet(OUT / "news.parquet", index=False)
    print(f"forecasts {fc.shape}; {len(decisions)} decision sessions", flush=True)

    rag = Retriever(ledger=OUT / "precompute_retrieval.jsonl")
    issuers = universe()["issuers"]
    rows = []
    for k, s in enumerate(decisions):
        rows.extend(evidence_row(rag, t, s, issuers[t]) for t in tickers)
        if k % 20 == 0:
            print(f"{k}/{len(decisions)} {s.date()}", flush=True)
    pd.DataFrame(rows).to_parquet(OUT / "evidence.parquet", index=False)
    (OUT / "meta.json").write_text(json.dumps(dict(models=versions, rag=rag.version, every=EVERY,
                                                   decisions=[str(d.date()) for d in decisions]), indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
