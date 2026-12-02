from pathlib import Path

import pitrag


def test_version_and_no_aegis_import():
    assert pitrag.__version__ == "0.1.0"
    src = Path(pitrag.__file__).parent
    for f in src.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert "import aegis" not in text, f
        assert "from aegis" not in text, f
