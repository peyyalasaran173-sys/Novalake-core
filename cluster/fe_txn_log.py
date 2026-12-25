"""Authoritative FE-owned SQLite WAL transaction log & confirmed replica version tracker.

The `txns` table is the SINGLE commit decision point for every 2PC write:
  PREPARING -> COMMITTED -> APPLIED
  PREPARING -> ABORTED

On FE restart:
  - Any txn still in PREPARING (undecided) is aborted across all replicas.
  - Any txn in COMMITTED (decided) is finished via idempotent commit/sync.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class FETxnLog:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS txns (
                txn_id         TEXT PRIMARY KEY,
                tablet_name    TEXT NOT NULL,
                replicas_json  TEXT NOT NULL,
                prepared_json  TEXT NOT NULL DEFAULT '[]',
                operation      TEXT NOT NULL,
                target_version INTEGER NOT NULL,
                state          TEXT NOT NULL, -- PREPARING | COMMITTED | APPLIED | ABORTED
                payload_json   TEXT NOT NULL DEFAULT '{}',
                created_at     REAL NOT NULL,
                updated_at     REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tablet_versions (
                tablet_name       TEXT PRIMARY KEY,
                committed_version INTEGER NOT NULL,
                updated_at        REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS replica_versions (
                tablet_name       TEXT NOT NULL,
                node_id           TEXT NOT NULL,
                confirmed_version INTEGER NOT NULL DEFAULT 0,
                state             TEXT NOT NULL DEFAULT 'READY', -- READY | CATCHING_UP
                updated_at        REAL NOT NULL,
                PRIMARY KEY (tablet_name, node_id)
            );

            CREATE TABLE IF NOT EXISTS batch_txns (
                batch_id        TEXT PRIMARY KEY,
                table_name      TEXT NOT NULL,
                operation       TEXT NOT NULL,
                child_txns_json TEXT NOT NULL,
                state           TEXT NOT NULL, -- PREPARING | COMMITTED | APPLIED | ABORTED
                created_at      REAL NOT NULL,
                updated_at      REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def begin_preparing(
        self,
        txn_id: str,
        tablet_name: str,
        replicas: list[str],
        operation: str,
        target_version: int,
        payload: dict[str, Any] | None = None,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO txns (
                        txn_id, tablet_name, replicas_json, prepared_json,
                        operation, target_version, state, payload_json, created_at, updated_at
                    ) VALUES (?, ?, ?, '[]', ?, ?, 'PREPARING', ?, ?, ?)
                    """,
                    (
                        txn_id,
                        tablet_name.lower(),
                        json.dumps(replicas),
                        operation.upper(),
                        int(target_version),
                        json.dumps(payload or {}),
                        now,
                        now,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_prepared(self, txn_id: str, prepared_nodes: list[str]) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE txns SET prepared_json = ?, updated_at = ? WHERE txn_id = ?",
                (json.dumps(prepared_nodes), time.time(), txn_id),
            )
            self._conn.commit()

    def decide_commit(self, txn_id: str, prepared_nodes: list[str]) -> int:
        """The single atomic FE commit decision: marks txn COMMITTED and advances committed_version."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT tablet_name, target_version, state FROM txns WHERE txn_id = ?", (txn_id,)).fetchone()
                if not row:
                    raise RuntimeError(f"Unknown txn '{txn_id}'")
                if row["state"] == "ABORTED":
                    raise RuntimeError(f"Txn '{txn_id}' already aborted")
                tname = row["tablet_name"]
                target_v = int(row["target_version"])
                self._conn.execute(
                    "UPDATE txns SET state = 'COMMITTED', prepared_json = ?, updated_at = ? WHERE txn_id = ?",
                    (json.dumps(prepared_nodes), now, txn_id),
                )
                cur = self._conn.execute(
                    "SELECT committed_version FROM tablet_versions WHERE tablet_name = ?",
                    (tname,),
                ).fetchone()
                new_v = max(target_v, int(cur["committed_version"]) if cur else 0)
                self._conn.execute(
                    """
                    INSERT INTO tablet_versions (tablet_name, committed_version, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(tablet_name) DO UPDATE SET
                        committed_version = excluded.committed_version,
                        updated_at = excluded.updated_at
                    """,
                    (tname, new_v, now),
                )
                self._conn.execute("COMMIT")
                return new_v
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def decide_abort(self, txn_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE txns SET state = 'ABORTED', updated_at = ? WHERE txn_id = ? AND state = 'PREPARING'",
                (time.time(), txn_id),
            )
            self._conn.commit()

    def mark_applied(self, txn_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE txns SET state = 'APPLIED', updated_at = ? WHERE txn_id = ? AND state = 'COMMITTED'",
                (time.time(), txn_id),
            )
            self._conn.commit()

    def mark_applied_for_fully_confirmed(self, tablet_name: str) -> int:
        """Mark any COMMITTED txn as APPLIED once all its replicas confirm >= target_version."""
        tname = tablet_name.lower()
        now = time.time()
        marked = 0
        with self._lock:
            rows = self._conn.execute(
                "SELECT txn_id, replicas_json, target_version FROM txns WHERE tablet_name = ? AND state = 'COMMITTED'",
                (tname,),
            ).fetchall()
            for r in rows:
                replicas = json.loads(r["replicas_json"])
                tv = int(r["target_version"])
                all_ok = True
                for nid in replicas:
                    rv = self._conn.execute(
                        "SELECT confirmed_version, state FROM replica_versions WHERE tablet_name = ? AND node_id = ?",
                        (tname, nid),
                    ).fetchone()
                    if not rv or int(rv["confirmed_version"]) < tv or str(rv["state"]) != "READY":
                        all_ok = False
                        break
                if all_ok:
                    self._conn.execute(
                        "UPDATE txns SET state = 'APPLIED', updated_at = ? WHERE txn_id = ?",
                        (now, r["txn_id"]),
                    )
                    marked += 1
            if marked:
                self._conn.commit()
        return marked

    def create_batch(self, batch_id: str, table_name: str, operation: str, child_txn_ids: list[str]) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO batch_txns (batch_id, table_name, operation, child_txns_json, state, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'PREPARING', ?, ?)
                """,
                (batch_id, table_name.lower(), operation.upper(), json.dumps(child_txn_ids), now, now),
            )
            self._conn.commit()

    def decide_batch_commit(self, batch_id: str, txn_prepared_map: dict[str, list[str]]) -> dict[str, int]:
        """Atomically commit ALL child bucket txns in a single SQLite BEGIN IMMEDIATE decision."""
        now = time.time()
        committed_versions: dict[str, int] = {}
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                brow = self._conn.execute(
                    "SELECT state, child_txns_json FROM batch_txns WHERE batch_id = ?",
                    (batch_id,),
                ).fetchone()
                if not brow or brow["state"] == "ABORTED":
                    raise RuntimeError(f"Batch '{batch_id}' missing or aborted")
                child_ids = json.loads(brow["child_txns_json"])
                for tid in child_ids:
                    trow = self._conn.execute(
                        "SELECT tablet_name, target_version, state FROM txns WHERE txn_id = ?",
                        (tid,),
                    ).fetchone()
                    if not trow or trow["state"] == "ABORTED":
                        raise RuntimeError(f"Child txn '{tid}' missing or aborted")
                    tname = trow["tablet_name"]
                    tv = int(trow["target_version"])
                    prep_list = txn_prepared_map.get(tid, [])
                    self._conn.execute(
                        "UPDATE txns SET state = 'COMMITTED', prepared_json = ?, updated_at = ? WHERE txn_id = ?",
                        (json.dumps(prep_list), now, tid),
                    )
                    cur = self._conn.execute(
                        "SELECT committed_version FROM tablet_versions WHERE tablet_name = ?",
                        (tname,),
                    ).fetchone()
                    new_v = max(tv, int(cur["committed_version"]) if cur else 0)
                    self._conn.execute(
                        """
                        INSERT INTO tablet_versions (tablet_name, committed_version, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(tablet_name) DO UPDATE SET
                            committed_version = excluded.committed_version,
                            updated_at = excluded.updated_at
                        """,
                        (tname, new_v, now),
                    )
                    committed_versions[tname] = new_v
                self._conn.execute(
                    "UPDATE batch_txns SET state = 'COMMITTED', updated_at = ? WHERE batch_id = ?",
                    (now, batch_id),
                )
                self._conn.execute("COMMIT")
                return committed_versions
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def decide_batch_abort(self, batch_id: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                brow = self._conn.execute(
                    "SELECT child_txns_json FROM batch_txns WHERE batch_id = ?",
                    (batch_id,),
                ).fetchone()
                if brow:
                    for tid in json.loads(brow["child_txns_json"]):
                        self._conn.execute(
                            "UPDATE txns SET state = 'ABORTED', updated_at = ? WHERE txn_id = ? AND state = 'PREPARING'",
                            (now, tid),
                        )
                self._conn.execute(
                    "UPDATE batch_txns SET state = 'ABORTED', updated_at = ? WHERE batch_id = ? AND state = 'PREPARING'",
                    (now, batch_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def mark_batch_applied(self, batch_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE batch_txns SET state = 'APPLIED', updated_at = ? WHERE batch_id = ? AND state = 'COMMITTED'",
                (time.time(), batch_id),
            )
            self._conn.commit()

    def set_committed_version(self, tablet_name: str, version: int) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tablet_versions (tablet_name, committed_version, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(tablet_name) DO UPDATE SET
                    committed_version = MAX(committed_version, excluded.committed_version),
                    updated_at = excluded.updated_at
                """,
                (tablet_name.lower(), int(version), now),
            )
            self._conn.commit()

    def committed_version(self, tablet_name: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT committed_version FROM tablet_versions WHERE tablet_name = ?",
                (tablet_name.lower(),),
            ).fetchone()
        return int(row["committed_version"]) if row else 0

    def next_version(self, tablet_name: str) -> int:
        return self.committed_version(tablet_name) + 1

    def mark_replica_confirmed(self, tablet_name: str, node_id: str, version: int, state: str = "READY") -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO replica_versions (tablet_name, node_id, confirmed_version, state, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tablet_name, node_id) DO UPDATE SET
                    confirmed_version = excluded.confirmed_version,
                    state = excluded.state,
                    updated_at = excluded.updated_at
                """,
                (tablet_name.lower(), node_id, int(version), state, now),
            )
            self._conn.commit()

    def set_replica_state(self, tablet_name: str, node_id: str, state: str) -> None:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "SELECT confirmed_version FROM replica_versions WHERE tablet_name = ? AND node_id = ?",
                (tablet_name.lower(), node_id),
            ).fetchone()
            cv = int(cur["confirmed_version"]) if cur else 0
            self._conn.execute(
                """
                INSERT INTO replica_versions (tablet_name, node_id, confirmed_version, state, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tablet_name, node_id) DO UPDATE SET
                    state = excluded.state,
                    updated_at = excluded.updated_at
                """,
                (tablet_name.lower(), node_id, cv, state, now),
            )
            self._conn.commit()

    def get_replica_info(self, tablet_name: str, node_id: str) -> tuple[int, str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT confirmed_version, state FROM replica_versions WHERE tablet_name = ? AND node_id = ?",
                (tablet_name.lower(), node_id),
            ).fetchone()
        if not row:
            return 0, "CATCHING_UP"
        return int(row["confirmed_version"]), str(row["state"])

    def pending_txns(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM txns WHERE state IN ('PREPARING', 'COMMITTED') ORDER BY created_at ASC"
            ).fetchall()
        return [
            {
                "txn_id": r["txn_id"],
                "tablet_name": r["tablet_name"],
                "replicas": json.loads(r["replicas_json"]),
                "prepared": json.loads(r["prepared_json"]),
                "operation": r["operation"],
                "target_version": int(r["target_version"]),
                "state": r["state"],
                "payload": json.loads(r["payload_json"]),
            }
            for r in rows
        ]

    def get_txn(self, txn_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM txns WHERE txn_id = ?", (txn_id,)).fetchone()
        if not r:
            return None
        return {
            "txn_id": r["txn_id"],
            "tablet_name": r["tablet_name"],
            "replicas": json.loads(r["replicas_json"]),
            "prepared": json.loads(r["prepared_json"]),
            "operation": r["operation"],
            "target_version": int(r["target_version"]),
            "state": r["state"],
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
