import dataclasses
from pathlib import Path

import pytest

from pitrag.config import Disabled, Settings, load_settings, secret

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "pitrag.yaml"


def test_example_loads():
    s = load_settings(EXAMPLE)
    assert len(s.sources) == 3
    assert s.decision_time == "17:00 America/New_York"
    assert s.universe[0] == {"ticker": "AAPL"}
    assert s.universe[2]["former"] == ["FB"]
    assert ("sec", "sec") in s.allowed


def test_secrets_never_in_settings(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "SUPERSECRETVALUE123")
    monkeypatch.setenv("SEC_USER_AGENT", "agent-secret-456")
    assert "SUPERSECRETVALUE123" not in repr(load_settings(EXAMPLE))
    assert "agent-secret-456" not in repr(load_settings(EXAMPLE))


def test_version_changes_with_allowlist_not_data_dir():
    s = load_settings(EXAMPLE)
    moved = dataclasses.replace(s, data_dir=Path("/elsewhere"))
    assert moved.version() == s.version()
    fewer = dataclasses.replace(s, allowed=s.allowed[:1])
    assert fewer.version() != s.version()


def test_missing_secret_raises_disabled(monkeypatch):
    monkeypatch.delenv("PITRAG_NOPE", raising=False)
    with pytest.raises(Disabled) as e:
        secret("PITRAG_NOPE")
    assert "PITRAG_NOPE" in str(e.value)


def test_secret_returns_value(monkeypatch):
    monkeypatch.setenv("PITRAG_X", "v")
    assert secret("PITRAG_X") == "v"


def test_unknown_top_level_key_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("data_dir: x\nuniverse: [A]\nsources: {}\nbogus: 1\n")
    with pytest.raises(ValueError, match="bogus"):
        load_settings(p)


def test_missing_allowed_is_empty(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("data_dir: x\nuniverse: [A]\nsources: {}\n")
    assert load_settings(p).allowed == ()


def _load(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    return load_settings(p)


def test_empty_file_and_missing_data_dir_raise(tmp_path):
    with pytest.raises(ValueError, match="data_dir is required"):
        _load(tmp_path, "")
    with pytest.raises(ValueError, match="data_dir is required"):
        _load(tmp_path, "universe: [A]\n")


@pytest.mark.parametrize("entry", ["[alpaca]", '"ab"', "[alpaca, 3]", "[alpaca, '']", "[a, b, c]"])
def test_malformed_allowed_entries_raise(tmp_path, entry):
    with pytest.raises(ValueError, match="allowed"):
        _load(tmp_path, f"data_dir: x\nallowed:\n  - {entry}\n")


@pytest.mark.parametrize("src", [
    "{enabled: true, providers: benzinga}",
    '{enabled: "false"}',
    "{enabled: true, poll_minutes: 0}",
])
def test_bad_source_types_raise(tmp_path, src):
    with pytest.raises(ValueError):
        _load(tmp_path, f"data_dir: x\nsources:\n  alpaca: {src}\n")


def test_sources_must_be_mapping_and_stale_positive(tmp_path):
    with pytest.raises(ValueError, match="sources"):
        _load(tmp_path, "data_dir: x\nsources: [a]\n")
    with pytest.raises(ValueError, match="stale_after_polls"):
        _load(tmp_path, "data_dir: x\nstale_after_polls: 0\n")


def test_other_embed_model_refused(tmp_path):
    """I8: the index is built with one model; a different embed_model would silently mismatch it."""
    cfg = tmp_path / "p.yaml"
    cfg.write_text(EXAMPLE.read_text(encoding="utf-8").replace("embed_model: BAAI/bge-base-en-v1.5",
                                                               "embed_model: intfloat/e5-base-v2"),
                   encoding="utf-8")
    with pytest.raises(ValueError, match="only BAAI/bge-base-en-v1.5 is supported"):
        load_settings(cfg)
