"""Deployment configuration. Secrets come only from the environment, never from Settings."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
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
        d = asdict(self)
        d.pop("data_dir")
        blob = json.dumps(d, sort_keys=True, separators=(",", ":"))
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


def _pos(v, name, kind=(int, float)):
    if isinstance(v, bool) or not isinstance(v, kind) or v <= 0:
        raise ValueError(f"{name} must be a positive number, got {v!r}")
    return v


def _allowed(raw) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"allowed must be a list, got {raw!r}")
    out = []
    for e in raw:
        if (not isinstance(e, (list, tuple)) or len(e) != 2
                or not all(isinstance(x, str) and x for x in e)):
            raise ValueError(f"bad allowed entry (need [source, provider]): {e!r}")
        out.append((e[0], e[1]))
    return tuple(out)


def load_settings(path: Path) -> Settings:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("config must be a mapping")
    unknown = set(raw) - _TOP
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    if not raw.get("data_dir"):
        raise ValueError("data_dir is required")
    srcs = raw.get("sources") or {}
    if not isinstance(srcs, dict):
        raise ValueError("sources must be a mapping")
    sources = []
    for name, cfg in srcs.items():
        cfg = cfg or {}
        if not isinstance(cfg, dict):
            raise ValueError(f"source {name} must be a mapping")
        bad = set(cfg) - _SRC
        if bad:
            raise ValueError(f"unknown keys for source {name}: {sorted(bad)}")
        enabled = cfg.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError(f"source {name}: enabled must be a bool, got {enabled!r}")
        prov = cfg.get("providers", [])
        if not isinstance(prov, (list, tuple)) or not all(isinstance(x, str) for x in prov):
            raise ValueError(f"source {name}: providers must be a list of strings, got {prov!r}")
        sources.append(SourceSettings(
            name=name, enabled=enabled, licence=str(cfg.get("licence", "")),
            poll_minutes=_pos(cfg.get("poll_minutes", 10), f"source {name}: poll_minutes"),
            url=cfg.get("url"), providers=tuple(prov)))
    kw = {k: raw[k] for k in ("decision_time", "embed_model") if k in raw}
    from .index import MODEL  # lazy: keeps `import pitrag.config` light
    if kw.get("embed_model", MODEL) != MODEL:
        raise ValueError(f"embed_model {kw['embed_model']!r}: only {MODEL} is supported in this version "
                         "(the index and its stored vectors are built with it)")
    if "stale_after_polls" in raw:
        kw["stale_after_polls"] = _pos(raw["stale_after_polls"], "stale_after_polls", int)
    return Settings(
        data_dir=Path(raw["data_dir"]),
        universe=tuple(_entry(e) for e in raw.get("universe") or ()),
        sources=tuple(sources),
        allowed=_allowed(raw.get("allowed")),
        **kw)
