"""Deployment configuration. Secrets come only from the environment, never from Settings."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


class Disabled(RuntimeError):
    """A feature is off because its secret is not set. The message names the variable only."""


def secret(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise Disabled(name)
    return v


@dataclass(frozen=True)
class SourceSettings:
    name: str
    enabled: bool
    licence: str
    poll_minutes: float = 10
    url: str | None = None
    providers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    universe: tuple[dict, ...]
    sources: tuple[SourceSettings, ...]
    decision_time: str = "17:00 America/New_York"
    embed_model: str = "BAAI/bge-base-en-v1.5"
    allowed: tuple[tuple[str, str], ...] = ()
    stale_after_polls: int = 3

    def version(self) -> str:
        """sha256 of the canonical JSON of every field except data_dir (used in cache keys)."""
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "data_dir"}
        blob = json.dumps(d, sort_keys=True, default=lambda o: o.__dict__, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()


# max_cutoff is a host-injected policy hook: accepted in YAML, not stored.
_TOP = {"data_dir", "universe", "sources", "decision_time", "embed_model", "max_cutoff",
        "allowed", "stale_after_polls"}
_SRC = {"enabled", "licence", "poll_minutes", "url", "providers"}


def _entry(e) -> dict:
    if isinstance(e, str):
        return {"ticker": e}
    if isinstance(e, dict) and "ticker" in e:
        return dict(e)
    raise ValueError(f"bad universe entry: {e!r}")


def load_settings(path: Path) -> Settings:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("config must be a mapping")
    unknown = set(raw) - _TOP
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    sources = []
    for name, cfg in (raw.get("sources") or {}).items():
        cfg = cfg or {}
        bad = set(cfg) - _SRC
        if bad:
            raise ValueError(f"unknown keys for source {name}: {sorted(bad)}")
        sources.append(SourceSettings(
            name=name, enabled=bool(cfg.get("enabled", False)), licence=str(cfg.get("licence", "")),
            poll_minutes=cfg.get("poll_minutes", 10), url=cfg.get("url"),
            providers=tuple(cfg.get("providers", ()))))
    kw = {k: raw[k] for k in ("decision_time", "embed_model", "stale_after_polls") if k in raw}
    return Settings(
        data_dir=Path(raw["data_dir"]),
        universe=tuple(_entry(e) for e in raw.get("universe") or ()),
        sources=tuple(sources),
        allowed=tuple((str(a), str(b)) for a, b in (raw.get("allowed") or ())),
        **kw)
