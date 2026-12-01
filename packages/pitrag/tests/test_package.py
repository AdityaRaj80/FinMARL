from pathlib import Path

import pitrag


def test_version_and_no_aegis_import():
    assert pitrag.__version__ == "0.1.0"
    src = Path(pitrag.__file__).parent
    for f in src.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert "import aegis" not in text, f
        assert "from aegis" not in text, f


def test_public_names_exported_lazily():
    """I11: the main names come from the package itself, and `import pitrag` loads none of the heavy modules."""
    import subprocess
    import sys
    from pitrag import config, entities, records, search, store
    assert pitrag.Retriever is search.Retriever and pitrag.Registry is entities.Registry
    assert pitrag.load_settings is config.load_settings and pitrag.Settings is config.Settings
    assert pitrag.Record is records.Record
    assert pitrag.RawStore is store.RawStore and pitrag.VectorStore is store.VectorStore
    assert set(pitrag.__all__) >= {"Retriever", "Registry", "load_settings", "Settings", "Record", "RawStore",
                                   "VectorStore", "__version__"}
    code = "import sys, pitrag; print(any(m in sys.modules for m in ('duckdb', 'pandas', 'pitrag.search')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
