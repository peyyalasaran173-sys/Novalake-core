"""Thread-safe TTL query result cache with hit/miss/eviction metrics."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any


class QueryCache:
    """Bounded LRU + TTL cache keyed by normalized SQL string.

    Entries are invalidated wholesale whenever a table receives a DML write
    (INSERT/UPDATE/DELETE) or a materialized view refreshes, avoiding stale reads.
    """

    def __init__(self, max_entries: int = 128, ttl_seconds: float = 60.0) -> None:
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.invalidations = 0

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self.misses += 1
                self.evictions += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: str, value: Any) -> None:
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)
                self.evictions += 1

    def invalidate_all(self) -> None:
        with self._lock:
            self._store.clear()
            self.invalidations += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._store),
                "max_entries": self._max_entries,
                "ttl_seconds": self._ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "invalidations": self.invalidations,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }
