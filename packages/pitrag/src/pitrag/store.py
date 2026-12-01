"""Append-only raw store, batches log and vector store.

Raw records live in `root/<source>/<YYYY-MM-DD>.jsonl` (UTC day of fetched_at_utc). Nothing is rewritten:
every write is an appended, flushed and fsynced line, so a crash loses at most a line being written.
`root/batches.jsonl` logs `begun`, `added` and `committed` lines. `added` is written once add() has put a
batch's records on disk, so a batch without it never completed its fetch and is no successful fetch. A batch
with no committed line is pending, and its records are already on disk, so a restart can index them again.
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


def _drop_torn_tail(path: Path) -> None:
    """A crash can leave a last line with no newline. Cut it, so the next append cannot merge into it."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "r+b") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        data = path.read_bytes()
        f.truncate(data.rfind(b"\n") + 1)
        f.flush()
        os.fsync(f.fileno())


def _append(path: Path, lines: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _drop_torn_tail(path)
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
    """Every stored record belongs to exactly one batch (add() requires an open one). A duplicate dropped by
    add() is not a member of the batch that re-fetched it; it stays a member of the batch that first stored it."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.log = self.root / "batches.jsonl"
        self._latest: dict[tuple[str, str], tuple[int, str | None]] = {}  # (source, id) -> (version, updated_utc)
        self._where: dict[tuple[str, str], list[Path]] = {}
        self._sources: dict[str, set[str]] = {}  # id -> sources holding it
        if self.root.exists():
            for path in sorted(self.root.glob("*/*.jsonl")):
                for d in _read(path):
                    self._note(d["source"], d["id"], d["version"], d.get("updated_utc"), path)

    def _note(self, source, rid, version, updated, path) -> None:
        key = (source, rid)
        if key not in self._latest or version > self._latest[key][0]:
            self._latest[key] = (version, updated)
        paths = self._where.setdefault(key, [])
        if path not in paths:
            paths.append(path)
        self._sources.setdefault(rid, set()).add(source)

    def add(self, records: Iterable[Record], batch_id: str) -> list[Record]:
        """Store records not seen before, tagged with `batch_id` (begun, not committed, else ValueError).
        A known (source, id) gets a new version only when updated_utc differs from its latest version's."""
        begun, committed, _ = self._states()
        if batch_id not in begun or any(c["batch_id"] == batch_id for c in committed):
            raise ValueError(f"batch {batch_id!r} is not open")
        new, out, seen = [], {}, {}
        for r in records:
            d = to_json(r)
            key = (r.source, r.id)
            known = seen.get(key) or self._latest.get(key)
            if known is not None and known[1] == d["updated_utc"]:
                continue  # same stamp as the latest version: a duplicate
            d["version"] = 1 if known is None else known[0] + 1
            d["batch_id"] = batch_id
            day = pd.Timestamp(r.fetched_at_utc).tz_convert("UTC").strftime("%Y-%m-%d")
            path = self.root / r.source / f"{day}.jsonl"
            out.setdefault(path, []).append(d)
            seen[key] = (d["version"], d["updated_utc"])
            new.append((path, d))
        for path, lines in out.items():
            _append(path, lines)  # the index changes only once the lines are on disk
        for path, d in new:
            self._note(d["source"], d["id"], d["version"], d["updated_utc"], path)
        _append(self.log, [{"batch_id": batch_id, "state": "added"}])  # the fetch's records are all on disk
        return [from_json(d) for _, d in new]

    def records(self, ids: Iterable[str]) -> list[Record]:
        want = set(ids)
        paths = {p for i in want for s in self._sources.get(i, ()) for p in self._where[(s, i)]}
        got = [from_json(d) for p in sorted(paths) for d in _read(p) if d["id"] in want]
        return sorted(got, key=lambda r: (r.id, r.source, r.version))

    def begin_batch(self, source: str, fetched_at) -> str:
        bid = uuid.uuid4().hex
        _append(self.log, [{"batch_id": bid, "source": source, "fetched_at": _iso(fetched_at), "state": "begun"}])
        return bid

    def commit_batch(self, batch_id: str, indexed_at) -> None:
        begun, committed, _ = self._states()
        if batch_id not in begun or any(c["batch_id"] == batch_id for c in committed):
            raise ValueError(f"batch {batch_id!r} is unknown or already committed")
        _append(self.log, [{"batch_id": batch_id, "state": "committed", "indexed_at": _iso(indexed_at)}])

    def _states(self) -> tuple[dict[str, dict], list[dict], set[str]]:
        begun, committed, done, added = {}, [], set(), set()
        for d in _read(self.log):
            if d["state"] == "begun":
                begun[d["batch_id"]] = d
            elif d["batch_id"] not in begun:
                continue
            elif d["state"] == "added":
                added.add(d["batch_id"])
            elif d["state"] == "committed" and d["batch_id"] not in done:  # only the first commit counts
                done.add(d["batch_id"])
                committed.append(d)
        return begun, committed, added

    def _members(self) -> dict[str, list[str]]:
        members: dict[str, list[str]] = {}
        for path in sorted(self.root.glob("*/*.jsonl")):
            for d in _read(path):
                if d.get("batch_id"):
                    members.setdefault(d["batch_id"], []).append(d["id"])
        return {b: list(dict.fromkeys(ids)) for b, ids in members.items()}

    def pending_batches(self, with_ids: bool = False) -> list[dict]:
        """Begun and not committed, with `added`. Only batches.jsonl is read; `with_ids` also gives each the ids
        of the records already stored under it, which reads every record file."""
        begun, committed, added = self._states()
        done = {c["batch_id"] for c in committed}
        members = self._members() if with_ids else None
        return [{**d, "added": b in added, **({"ids": members.get(b, [])} if with_ids else {})}
                for b, d in begun.items() if b not in done]

    def batches(self, with_ids: bool = False) -> Iterator[dict]:
        """Committed batches in commit order, each with `seq` (its position in the order batches were begun)
        and `added` (add() completed: the fetch fully stored). Only batches.jsonl is read; `with_ids` also
        gives each the ids of the records added under it, which reads every record file."""
        begun, committed, added = self._states()
        members = self._members() if with_ids else None
        seq = {b: i for i, b in enumerate(begun)}
        for c in committed:
            b = begun[c["batch_id"]]
            yield {**b, "state": "committed", "indexed_at": c["indexed_at"], "seq": seq[b["batch_id"]],
                   "added": b["batch_id"] in added,
                   **({"ids": members.get(b["batch_id"], [])} if with_ids else {})}

    def records_by_batch(self) -> dict[str, list[Record]]:
        """Every stored record grouped by the batch that added it, from one read of the store. Within a batch,
        records are in store file order (path, then line): the order added when, as in a poll, the batch's
        records share one source and one fetch day."""
        out: dict[str, list[Record]] = {}
        for path in sorted(self.root.glob("*/*.jsonl")):
            for d in _read(path):
                if d.get("batch_id"):
                    out.setdefault(d["batch_id"], []).append(from_json(d))
        return out

    def batch_records(self, batch_id: str) -> list[Record]:
        """Exactly the records stored under `batch_id` (each id and version it added); see records_by_batch."""
        return self.records_by_batch().get(batch_id, [])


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
