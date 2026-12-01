"""pitrag: point-in-time retrieval for financial news and filings.

The main names are importable from the package; each loads its module on first use, so `import pitrag`
stays light (no DuckDB, pandas or model import until one is needed).
"""

__version__ = "0.1.0"

_EXPORTS = {
    "Retriever": "pitrag.search",
    "Registry": "pitrag.entities",
    "Settings": "pitrag.config",
    "load_settings": "pitrag.config",
    "Record": "pitrag.records",
    "RawStore": "pitrag.store",
    "VectorStore": "pitrag.store",
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str):
    if name in _EXPORTS:
        import importlib
        value = getattr(importlib.import_module(_EXPORTS[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'pitrag' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
