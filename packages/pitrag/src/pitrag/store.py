"""Append-only raw store, batches log and vector store.

Raw records live in `root/<source>/<YYYY-MM-DD>.jsonl` (UTC day of fetched_at_utc). Nothing is rewritten:
every write is an appended, flushed and fsynced line, so a crash loses at most a line being written.
`root/batches.jsonl` logs `begun` and `committed` lines; a batch with no committed line is pending, and its
records are already on disk, so a restart can index them again.
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .records import Record, from_json, to_json


def _append(path: Path, lines: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as f:
        f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines).encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())


def _read(path: Path) -> Iterator[dict]:
    if path.exists():
        with open(path, "rb") as f:
            for line in f:
                if line.endswith(b"\n"):  # a torn last line (crash mid-write) is ignored
                    yield json.loads(line)


def _iso(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").isoformat()


class RawStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.log = self.root / "batches.jsonl"
        self._latest: dict[str, tuple[int, str | None]] = {}  # id -> (latest version, its updated_utc)
        self._where: dict[str, list[Path]] = {}
        self._open: dict[str, str] = {}  # source -> open batch id (this process)
        if self.root.exists():
            for path in sorted(self.root.glob("*/*.jsonl")):
                for d in _read(path):
                    self._note(d["id"], d["version"], d.get("updated_utc"), path)

    def _note(self, rid, version, updated, path) -> None:
        if rid not in self._latest or version > self._latest[rid][0]:
            self._latest[rid] = (version, updated)
        paths = self._where.setdefault(rid, [])
        if path not in paths:
            paths.append(path)

    def add(self, records: Iterable[Record]) -> list[Record]:
        """Store records not seen before; a known id gets a new version only when updated_utc differs."""
        new, out = [], {}
        for r in records:
            d = to_json(r)
            known = self._latest.get(r.id)
            if known is not None and known[1] == d["updated_utc"]:
                continue  # same stamp as the latest version: a duplicate
            d["version"] = 1 if known is None else known[0] + 1
            if r.source in self._open:
                d["batch_id"] = self._open[r.source]
            day = pd.Timestamp(r.fetched_at_utc).tz_convert("UTC").strftime("%Y-%m-%d")
            path = self.root / r.source / f"{day}.jsonl"
            out.setdefault(path, []).append(d)
            self._note(r.id, d["version"], d["updated_utc"], path)
            new.append(from_json(d))
        for path, lines in out.items():
            _append(path, lines)
        return new

    def records(self, ids: Iterable[str]) -> list[Record]:
        want = set(ids)
        paths = {p for i in want for p in self._where.get(i, [])}
        got = [from_json(d) for p in sorted(paths) for d in _read(p) if d["id"] in want]
        return sorted(got, key=lambda r: (r.id, r.version))

    def begin_batch(self, source: str, fetched_at) -> str:
        bid = uuid.uuid4().hex
        _append(self.log, [{"batch_id": bid, "source": source, "fetched_at": _iso(fetched_at), "state": "begun"}])
        self._open[source] = bid
        return bid

    def commit_batch(self, batch_id: str, indexed_at) -> None:
        _append(self.log, [{"batch_id": batch_id, "state": "committed", "indexed_at": _iso(indexed_at)}])
        self._open = {s: b for s, b in self._open.items() if b != batch_id}

    def _states(self) -> tuple[dict[str, dict], list[dict]]:
        begun, committed = {}, []
        for d in _read(self.log):
            if d["state"] == "begun":
                begun[d["batch_id"]] = d
            elif d["batch_id"] in begun:
                committed.append(d)
        return begun, committed

    def pending_batches(self) -> list[dict]:
        begun, committed = self._states()
        done = {c["batch_id"] for c in committed}
        return [d for b, d in begun.items() if b not in done]

    def batches(self) -> Iterator[dict]:
        """Committed batches in commit order, each with the ids of the records added under it."""
        begun, committed = self._states()
        members: dict[str, list[str]] = {}
        for path in sorted(self.root.glob("*/*.jsonl")):
            for d in _read(path):
                if d.get("batch_id"):
                    members.setdefault(d["batch_id"], []).append(d["id"])
        for c in committed:
            b = begun[c["batch_id"]]
            yield {**b, "state": "committed", "indexed_at": c["indexed_at"],
                   "ids": list(dict.fromkeys(members.get(b["batch_id"], [])))}


class VectorStore:
    """text_hash -> float32 vector as append-only parquet, one file per put. The first vector for a hash wins."""

    def __init__(self, root: Path):
        self.dir = Path(root) / "vectors"

    def _files(self) -> list[Path]:
        return sorted(self.dir.glob("*.parquet")) if self.dir.exists() else []

    def get(self, hashes: Iterable[str]) -> dict[str, np.ndarray]:
        want, out = set(hashes), {}
        for f in self._files():
            t = pq.read_table(f)
            for h, b in zip(t.column("hash").to_pylist(), t.column("vec").to_pylist()):
                if h in want and h not in out:
                    out[h] = np.frombuffer(b, dtype=np.float32).copy()
        return out

    def put(self, vectors: dict[str, np.ndarray]) -> None:
        have = set(self.get(vectors))
        fresh = {h: np.asarray(v, dtype=np.float32) for h, v in vectors.items() if h not in have}
        if not fresh:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        t = pa.table({"hash": list(fresh), "vec": [v.tobytes() for v in fresh.values()]})
        n = len(self._files())
        tmp = self.dir / f".{n:08d}-{uuid.uuid4().hex}.tmp"
        pq.write_table(t, tmp)
        with open(tmp, "r+b") as f:
            os.fsync(f.fileno())
        os.replace(tmp, self.dir / f"{n:08d}-{uuid.uuid4().hex[:8]}.parquet")
