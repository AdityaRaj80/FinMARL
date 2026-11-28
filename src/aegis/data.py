"""Access to the canonical tables. Development code cannot read past the end of validation."""

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"


class DevelopmentOnlyError(Exception):
    """Raised when development code asks for data from the frozen test or external periods."""


def splits():
    return yaml.safe_load((ROOT / "configs" / "splits.yaml").read_text())


def universe():
    return yaml.safe_load((ROOT / "configs" / "universe.yaml").read_text())


def dev_end():
    return pd.Timestamp(splits()["periods"]["val"][1])


def test_end():
    return pd.Timestamp(splits()["periods"]["test"][1])


def external_end():
    return pd.Timestamp(splits()["periods"]["external"][1])


def check_dev_cutoff(until, holdout=False, external=False):
    """holdout=True opens the frozen test year; external=True also opens the external period. Each is run once
    per finished model (scripts/run_test2023.py, scripts/run_external.py); the forward shadow period stays shut."""
    cut = pd.Timestamp(until)
    if pd.isna(cut):
        raise DevelopmentOnlyError("A missing cutoff cannot protect the frozen periods")
    limit, what = ((external_end(), "the end of the external period") if external else
                   (test_end(), "the end of the frozen test year") if holdout else (dev_end(), "the end of validation"))
    if cut > limit:
        raise DevelopmentOnlyError(f"{until} is after {what} ({limit.date()})")


def load_prices(until=None, holdout=False, external=False):
    until = dev_end() if until is None else pd.Timestamp(until)
    check_dev_cutoff(until, holdout, external)
    return pd.read_parquet(PROCESSED / "prices.parquet", filters=[("date", "<=", until)])


def load_riskfree(until=None, holdout=False, external=False):
    until = dev_end() if until is None else pd.Timestamp(until)
    check_dev_cutoff(until, holdout, external)
    return pd.read_parquet(PROCESSED / "riskfree.parquet").loc[:until]


def load_news(until=None, columns=None, holdout=False, external=False):
    """Local canonical news table, limited by first usable session, not publication date."""
    until = dev_end() if until is None else pd.Timestamp(until)
    check_dev_cutoff(until, holdout, external)
    return pd.read_parquet(PROCESSED / "news.parquet", columns=columns,
                           filters=[("eligible_session", "<=", until)])


def riskfree_from_tbill(tbill_pct, sessions):
    """Bond-equivalent yield from a 3-month T-bill discount rate, plus cash earned to the next session."""
    d = tbill_pct.sort_index().ffill(limit=5).reindex(sessions) / 100
    annual = 365 * d / (360 - 91 * d)
    days = pd.Series(sessions, index=sessions).diff().shift(-1).dt.days.fillna(1)
    return pd.DataFrame({"rf_annual": annual, "rf_period": annual * days / 365}, index=sessions)
