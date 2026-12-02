"""Re-exports: the implementation moved to pitrag (packages/pitrag/src/pitrag/finance/filings.py).

AEGIS keeps its filings index path and defaults `db` to it; pitrag requires an explicit path.
"""
from pitrag.finance import filings as _filings
from pitrag.finance.filings import *  # noqa: F401,F403
from pitrag.finance.filings import _comparable  # noqa: F401

from .index import RAG

FDB = RAG / "aegis_filings.duckdb"


def verify(items: list[dict], ticker: str, cutoff, db=FDB) -> dict:
    return _filings.verify(items, ticker, cutoff, db)
