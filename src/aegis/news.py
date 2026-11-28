"""Frozen, headline-only news features. All time joins use the eligibility session."""

import hashlib
import re

import numpy as np
import pandas as pd

EVENT_PATTERNS = {
    "earnings": r"\b(earnings|eps|quarterly results|reports? (?:q[1-4]|first.quarter|second.quarter)|profit|revenue|sales (?:beat|miss))\b",
    "analyst": r"\b(upgrades?|downgrades?|price target|initiates? coverage|overweight|underweight)\b",
    "merger": r"\b(acquires?|acquisition|merger|buyout|takeover|to buy|deal to buy)\b",
    "capital_return": r"\b(dividend|buyback|repurchase|stock split)\b",
    "legal": r"\b(lawsuit|sues?|settlement|antitrust|investigation|subpoena|fda|regulator|recall)\b",
    "management": r"\b(ceo|cfo|chief executive|chief financial|resigns?|appoints?|steps down)\b",
    "product": r"\b(launches?|unveils?|releases? new|introduces?|patent|new product)\b",
    "macro": r"\b(federal reserve|interest rate|inflation|payrolls?|gdp|opec|tariff)\b",
}
EVENTS = [*EVENT_PATTERNS, "other"]


def event_type(text):
    for name, pattern in EVENT_PATTERNS.items():
        if re.search(pattern, str(text), re.I):
            return name
    return "other"


def text_hash(text, revision, max_length=128):
    return hashlib.sha256(f"{revision}:{max_length}:{text.strip()}".encode()).hexdigest()


def eligible_headlines(news, until, strict=True, source="alpaca", exclude_updates_after_decision=True):
    """Reject snapshots whose last edit occurred after their decision. Never use article bodies."""
    if source not in {"alpaca", "fnspid"}:
        raise ValueError("News source must be alpaca or fnspid")
    keep = ((news.source == source) & news.is_canonical & (news.eligible_session <= pd.Timestamp(until))
            & news.headline.fillna("").str.strip().ne(""))
    if exclude_updates_after_decision:
        keep &= news.updated_utc.isna() | (news.updated_utc <= news.eligible_at_utc)
    if strict:
        keep &= ~news.hindsight_title
    out = news.loc[keep].copy()
    out = out.sort_values(["eligible_session", "published_utc", "news_id"]).drop_duplicates(["article_id", "ticker"])
    out["event"] = out.headline.map(event_type)
    # Exact headline recurrence is determined from the past of this ticker only.
    norm = out.headline.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)
    out["novel"] = ~out.assign(_norm=norm).duplicated(["ticker", "_norm"])
    return out


def random_text_embeddings(keys, dimensions, seed):
    """Independent null vectors keyed by text and seed, invariant to later vocabulary."""
    if dimensions <= 0:
        raise ValueError("Embedding dimensions must be positive")
    unique, inverse = np.unique(np.asarray(keys, dtype=str), return_inverse=True)
    values = np.empty((len(unique), dimensions), dtype=np.float32)
    for i, key in enumerate(unique):
        digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
        text_seed = int.from_bytes(digest[:16], "little")
        values[i] = np.random.default_rng(text_seed).normal(size=dimensions)
    return values[inverse]


def session_features(articles, sessions, tickers, embedding_columns=()):
    """Own-company and context channels, explicit missingness, past-only count normalisation."""
    idx = pd.MultiIndex.from_product([tickers, sessions], names=["ticker", "date"])
    result = pd.DataFrame(index=idx)
    for channel, own in [("own", True), ("context", False)]:
        a = articles[(articles.relevance != "context") == own].copy()
        a["date"] = a.eligible_session
        a["sentiment"] = a.p_pos - a.p_neg
        a["positive"] = (a.p_pos > a[["p_neg", "p_neu"]].max(axis=1)).astype(float)
        a["negative"] = (a.p_neg > a[["p_pos", "p_neu"]].max(axis=1)).astype(float)
        group = a.groupby(["ticker", "date"])
        result[f"news_{channel}_count"] = group.size().reindex(idx, fill_value=0)
        for col in ["sentiment", "positive", "negative", "novel", *embedding_columns]:
            result[f"news_{channel}_{col}"] = group[col].mean().reindex(idx).fillna(0.)
        result[f"news_{channel}_missing"] = (result[f"news_{channel}_count"] == 0).astype(float)
        for event in EVENTS:
            result[f"news_{channel}_event_{event}"] = a[a.event == event].groupby(["ticker", "date"]).size().reindex(idx, fill_value=0)
        count = result[f"news_{channel}_count"]
        mean = count.groupby(level="ticker").transform(lambda s: s.shift().rolling(63, min_periods=5).mean())
        std = count.groupby(level="ticker").transform(lambda s: s.shift().rolling(63, min_periods=5).std())
        result[f"news_{channel}_count_z"] = ((count - mean) / std.clip(lower=1)).fillna(0.)
        result[f"news_{channel}_conflict"] = ((result[f"news_{channel}_positive"] > 0)
                                                & (result[f"news_{channel}_negative"] > 0)).astype(float)
    return result.reset_index()


def shuffle_features(frame, columns, mode, seed):
    """Controls preserve price rows; time shuffle can only draw from the previous 20 sessions."""
    out = frame.copy()
    rng = np.random.default_rng(seed)
    if mode == "stocks":
        for _, idx in frame.groupby("date", sort=True).groups.items():
            idx = np.asarray(list(idx))
            out.loc[idx, columns] = frame.loc[rng.permutation(idx), columns].to_numpy()
    elif mode == "time":
        for _, g in frame.groupby("ticker", sort=True):
            idx = g.sort_values("date").index.to_numpy()
            chosen = np.array([rng.integers(max(0, i - 20), i) if i else 0 for i in range(len(idx))])
            out.loc[idx, columns] = frame.loc[idx[chosen], columns].to_numpy()
    else:
        raise ValueError("mode must be stocks or time")
    return out
