"""AEGIS's retriever: pitrag's, with the AEGIS universe, date wall, rights list and paths (docs/RAG.md §5).

    r = Retriever()
    r.retrieve("AAPL", "2022-01-27 22:00Z", "event", "Apple quarterly results EPS revenue")
"""
import re
from pathlib import Path

from pitrag import search as _search
from pitrag.entities import Registry
from pitrag.entities import name_pattern as _name_pattern
from pitrag.search import *  # noqa: F401,F403

from aegis.data import check_dev_cutoff, universe
from . import sec
from .index import DB, RAG

NY = "America/New_York"
# H10: sources cleared for this use in docs/DATA_RIGHTS.md (local, non-commercial research).
# A new source is retrievable only once it has a row there and is added here.
ALLOWED_SOURCES = ("alpaca", "fnspid")
# Names that mark a sentence as being about the issuer (for number extraction). Tickers match case-sensitively.
ALIASES = {
    "META": "meta|facebook", "NFLX": "netflix", "GOOGL": "alphabet|google", "AMZN": "amazon",
    "BKNG": "booking holdings|priceline", "PG": "procter", "WMT": "walmart|wal-mart", "XOM": "exxon",
    "CVX": "chevron", "BAC": "bank of america|bofa", "JPM": "jpmorgan|jp morgan", "C": "citigroup|citi",
    "GILD": "gilead", "PFE": "pfizer", "GE": "general electric", "BA": "boeing", "AAPL": "apple",
    "MSFT": "microsoft", "INTC": "intel", "DD": "dupont", "FCX": "freeport", "SPG": "simon property",
    "AMT": "american tower", "DUK": "duke energy", "EXC": "exelon",
}


def name_pattern(ticker: str) -> re.Pattern:
    """Issuer aliases (any case) or the ticker (exact case). A one-letter ticker ("C") counts only as
    "NYSE: C" or "$C", since a bare letter is too common ("Series C")."""
    return _name_pattern(ticker, tuple(ALIASES[ticker].split("|")) if ticker in ALIASES else ())


def dev_cutoff_policy(cutoff, holdout: bool) -> None:
    """H8: past the end of validation needs an explicit holdout request (New York calendar date)."""
    if not holdout:
        check_dev_cutoff(cutoff.tz_convert(NY).tz_localize(None).normalize())


class Retriever(_search.Retriever):
    def __init__(self, db: Path = DB, cache: Path = RAG / "rag_cache.sqlite",
                 ledger: Path | None = RAG / "ledger.jsonl", embedder=None, dense: bool = True,
                 filings: Path | None = sec.FDB):
        super().__init__(db, cache, ledger, Registry.from_mapping(universe()["universe"], ALIASES),
                         embedder=embedder, dense=dense, filings=filings, allowed=ALLOWED_SOURCES,
                         cutoff_policy=dev_cutoff_policy, cache_salt="aegis")
        self.sector = {t: self.registry.get(t).sector for t in self.registry.tickers}  # {ticker: sector}, as before
