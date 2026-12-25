"""SQLite store for query execution history and cross-engine benchmark runs."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class HistoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS query_history (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    sql_text        TEXT NOT NULL,
                    statement_type  TEXT NOT NULL,
                    status          TEXT NOT NULL,
                    row_count       INTEGER NOT NULL DEFAULT 0,
                    elapsed_ms      REAL NOT NULL DEFAULT 0,
                    cache_hit       INTEGER NOT NULL DEFAULT 0,
                    mv_used         TEXT,
                    error_msg       TEXT,
                    created_at      REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    results_json TEXT NOT NULL,
                    created_at   REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def record_query(
        self,
        sql_text: str,
        statement_type: str,
        status: str,
        row_count: int = 0,
        elapsed_ms: float = 0.0,
        cache_hit: bool = False,
        mv_used: str | None = None,
        error_msg: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO query_history (
                    sql_text, statement_type, status, row_count, elapsed_ms,
                    cache_hit, mv_used, error_msg, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (sql_text, statement_type, status, row_count, elapsed_ms, int(cache_hit), mv_used, error_msg, time.time()),
            )
            self._conn.commit()

    def list_history(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM query_history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "sql": r["sql_text"],
                "statement_type": r["statement_type"],
                "status": r["status"],
                "row_count": r["row_count"],
                "elapsed_ms": r["elapsed_ms"],
                "cache_hit": bool(r["cache_hit"]),
                "mv_used": r["mv_used"],
                "error": r["error_msg"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def clear_history(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM query_history")
            self._conn.commit()

    def save_benchmark(self, results: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO benchmark_runs (results_json, created_at) VALUES (?, ?)",
                (json.dumps(results), time.time()),
            )
            self._conn.commit()

    def latest_benchmark(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT results_json, created_at FROM benchmark_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        data = json.loads(row["results_json"])
        data["recorded_at"] = row["created_at"]
        return data
