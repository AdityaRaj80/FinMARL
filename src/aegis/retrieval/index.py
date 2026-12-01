"""Re-exports: the implementation moved to pitrag (packages/pitrag).

AEGIS keeps its own paths and defaults `db` to them; pitrag requires an explicit path.
"""
from pathlib import Path

from pitrag import index as _ix
from pitrag.index import *  # noqa: F401,F403

from aegis.data import ROOT

RAG = ROOT / "data" / "rag"
DB = RAG / "aegis_rag.duckdb"


def connect(db: Path = DB, read_only: bool = False):
    return _ix.connect(db, read_only)


def build(docs, tickers, chunks, db: Path = DB, keep_body: bool = False) -> None:
    return _ix.build(docs, tickers, chunks, db, keep_body)


def import_vectors(old_db: Path, db: Path = DB) -> int:
    return _ix.import_vectors(old_db, db)


def embed(db: Path = DB, batch: int = 128) -> None:
    return _ix.embed(db, batch)
