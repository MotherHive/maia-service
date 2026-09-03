"""On-disk persistence for the deterministic engine caches.

Stockfish (depth-limited) and Maia 3 (eval mode) both return the *same* value
for a given position every time, so their in-memory caches can be backed by a
SQLite store that survives process restarts -- without persistence every server
restart re-evaluates every position from scratch.

The in-memory dict stays the hot path: disk is consulted only on an in-memory
miss and written only when a value is freshly computed. A `DiskCache` is a plain
thread-safe string->string KV table; callers own the key/value encoding.

Disabled (``settings.persist_cache = False``) makes `get_disk_cache` return
None, so callers degrade to pure in-memory behaviour with no SQLite file.
"""

from __future__ import annotations

import atexit
import sqlite3
import threading
from pathlib import Path

from maia_service.config import settings


class DiskCache:
    """Thread-safe persistent string->string key/value store over SQLite.

    One connection is shared across threads (`check_same_thread=False`) and every
    statement runs under a lock. That is enough because disk hits are rare next to
    the work they cache -- a Stockfish search or a Maia forward pass dwarfs a
    SQLite read -- so lock contention is negligible.
    """

    def __init__(self, path: Path, table: str) -> None:
        self._lock = threading.Lock()
        self._writes_since_trim = 0
        # Quote the identifier so reserved words (e.g. "values") are legal table
        # names. All statements below interpolate self._table, so quoting here
        # covers create/select/insert uniformly. Names are hardcoded, not user
        # input, but doubling embedded quotes keeps it injection-safe regardless.
        self._table = '"' + table.replace('"', '""') + '"'
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        # WAL + NORMAL: durable across process restart (our only requirement)
        # while letting reads proceed without blocking the occasional write.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            f"CREATE TABLE IF NOT EXISTS {self._table} (k TEXT PRIMARY KEY, v TEXT NOT NULL)"
        )
        self._conn.commit()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT v FROM {self._table} WHERE k = ?", (key,)
            ).fetchone()
        return row[0] if row else None

    def get_many(self, keys: list[str]) -> dict[str, str]:
        """Fetch many keys in one query each. Returns only the keys present.

        One round trip per chunk instead of one locked SELECT per key -- the prep
        search probes thousands of leaf keys at once, so per-key reads serialize on
        the lock and dominate the disk-hit path. Chunked to stay under SQLite's
        bound-variable limit (999 on older builds).
        """
        if not keys:
            return {}
        out: dict[str, str] = {}
        with self._lock:
            for i in range(0, len(keys), 900):
                chunk = keys[i : i + 900]
                placeholders = ",".join("?" * len(chunk))
                rows = self._conn.execute(
                    f"SELECT k, v FROM {self._table} WHERE k IN ({placeholders})", chunk
                ).fetchall()
                out.update(rows)
        return out

    def set_many(self, items: list[tuple[str, str]]) -> None:
        """Upsert many (key, value) pairs in one transaction."""
        if not items:
            return
        with self._lock:
            self._conn.executemany(
                f"INSERT OR REPLACE INTO {self._table} (k, v) VALUES (?, ?)", items
            )
            self._conn.commit()
            self._writes_since_trim += len(items)

    def trim(self, max_entries: int, *, force: bool = False) -> int:
        """Periodically bound a cache table by oldest-write order.

        Maia stores millions of rows, so counting the whole table after every
        inference batch would add avoidable latency to the response path.  The
        normal call checks once per 10,000 writes; ``force`` is available for
        maintenance and deterministic tests.
        """
        limit = max(0, max_entries)
        with self._lock:
            if not force and self._writes_since_trim < 10_000:
                return 0
            self._writes_since_trim = 0
            count = self._conn.execute(
                f"SELECT COUNT(*) FROM {self._table}"
            ).fetchone()[0]
            excess = count - limit
            if excess <= 0:
                return 0
            self._conn.execute(
                f"DELETE FROM {self._table} WHERE rowid IN ("
                f"SELECT rowid FROM {self._table} ORDER BY rowid LIMIT ?)",
                (excess,),
            )
            self._conn.commit()
            return excess

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_caches: dict[tuple[str, str], DiskCache] = {}
_caches_lock = threading.Lock()


def get_disk_cache(filename: str, table: str) -> DiskCache | None:
    """Return a process-shared `DiskCache`, or None when persistence is disabled.

    Lazily opened and memoised by both filename and table so importing an engine
    module has no SQLite side effects and distinct logical caches sharing one
    database keep using their own tables.
    """
    if not settings.persist_cache:
        return None
    key = (filename, table)
    with _caches_lock:
        cache = _caches.get(key)
        if cache is None:
            cache = DiskCache(Path(settings.cache_dir) / filename, table)
            _caches[key] = cache
        return cache


@atexit.register
def _close_all() -> None:
    with _caches_lock:
        for cache in _caches.values():
            cache.close()
        _caches.clear()
