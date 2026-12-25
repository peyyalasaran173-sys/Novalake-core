"""SQLite-backed metadata catalog for the FE coordinator and BE workers.

Stores table schemas, primary keys, partition columns, immutable segment
metadata, per-snapshot segment + delete-vector manifests, and materialized view
definitions separately from Parquet data files.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .segments import SegmentInfo


class ConflictError(RuntimeError):
    """Raised when optimistic concurrency control detects a concurrent modification."""


@dataclass(frozen=True)
class DataFileMeta:
    file_id: int
    table_name: str
    path: str
    row_count: int
    size_bytes: int
    min_max: dict[str, list[Any]]
    null_counts: dict[str, int]
    is_base: bool
    added_version: int
    removed_version: int | None
    created_at: float
    dv_id: int | None = None
    dv_path: str | None = None
    deleted_count: int = 0
    file_role: str = "delta"  # "base" | "delta"


@dataclass(frozen=True)
class CommitResult:
    version: int
    snapshot_id: int
    request_id: str | None
    deduplicated: bool
    added_file_ids: list[int]
    row_count: int
    size_bytes: int


@dataclass(frozen=True)
class ColumnDef:
    name: str
    type: str  # INT64, DOUBLE, STRING, BOOL, DATE
    nullable: bool = True


@dataclass(frozen=True)
class TableMeta:
    name: str
    columns: list[ColumnDef]
    primary_key: str | None = None
    partition_by: str | None = None
    current_snapshot_id: int = 0
    row_count: int = 0
    size_bytes: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def column_map(self) -> dict[str, ColumnDef]:
        return {c.name: c for c in self.columns}


@dataclass(frozen=True)
class SnapshotMeta:
    snapshot_id: int
    table_name: str
    operation: str  # CREATE, INSERT, UPSERT, UPDATE, DELETE, BULK_LOAD, COMPACT
    parquet_path: str
    row_count: int
    size_bytes: int
    created_at: float
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MVSpec:
    name: str
    base_table: str
    query_sql: str
    group_by: list[str]
    aggregates: list[dict[str, str]]
    where_sql: str | None
    last_refreshed_at: float
    row_count: int
    size_bytes: int
    refresh_count: int = 1


class Catalog:
    """Thread-safe metadata catalog persisted in a single SQLite WAL database."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # In-memory active reader pins: reader_id -> (table_name, pinned_version, started_at).
        # Avoids SQLite WAL writes on every read while keeping GC pin safety intact.
        self._readers_lock = threading.Lock()
        self._active_readers: dict[str, tuple[str, int, float]] = {}
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tables (
                name                TEXT PRIMARY KEY,
                columns_json        TEXT NOT NULL,
                primary_key         TEXT,
                partition_by        TEXT,
                current_snapshot_id INTEGER NOT NULL DEFAULT 0,
                row_count           INTEGER NOT NULL DEFAULT 0,
                size_bytes          INTEGER NOT NULL DEFAULT 0,
                created_at          REAL NOT NULL,
                updated_at          REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS snapshots (
                snapshot_id   INTEGER PRIMARY KEY AUTOINCREMENT,
                table_name    TEXT NOT NULL,
                operation     TEXT NOT NULL,
                parquet_path  TEXT NOT NULL,
                row_count     INTEGER NOT NULL,
                size_bytes    INTEGER NOT NULL,
                summary_json  TEXT NOT NULL DEFAULT '{}',
                created_at    REAL NOT NULL,
                FOREIGN KEY (table_name) REFERENCES tables(name) ON DELETE CASCADE
            );

            -- Immutable Parquet segments (base or delta) tracked per table.
            CREATE TABLE IF NOT EXISTS segments (
                segment_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                table_name     TEXT NOT NULL,
                path           TEXT NOT NULL,
                row_count      INTEGER NOT NULL,
                size_bytes     INTEGER NOT NULL,
                deleted_count  INTEGER NOT NULL DEFAULT 0,
                min_max_json   TEXT NOT NULL DEFAULT '{}',
                is_base        INTEGER NOT NULL DEFAULT 0,
                active         INTEGER NOT NULL DEFAULT 1,
                created_at     REAL NOT NULL,
                FOREIGN KEY (table_name) REFERENCES tables(name) ON DELETE CASCADE
            );

            -- Snapshot manifest mapping each snapshot_id to its active segments
            -- and exact delete-vector row IDs at that point in time (legacy compat).
            CREATE TABLE IF NOT EXISTS snapshot_segments (
                snapshot_id    INTEGER NOT NULL,
                segment_id     INTEGER NOT NULL,
                delvec_json    TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (snapshot_id, segment_id),
                FOREIGN KEY (snapshot_id) REFERENCES snapshots(snapshot_id) ON DELETE CASCADE
            );

            -- Interval-versioned metadata tables (O(changed files) per commit).
            CREATE TABLE IF NOT EXISTS table_versions (
                table_name    TEXT NOT NULL,
                version       INTEGER NOT NULL,
                snapshot_id   INTEGER,
                operation     TEXT NOT NULL,
                request_id    TEXT,
                row_count     INTEGER NOT NULL,
                size_bytes    INTEGER NOT NULL,
                summary_json  TEXT NOT NULL DEFAULT '{}',
                created_at    REAL NOT NULL,
                PRIMARY KEY (table_name, version),
                UNIQUE (table_name, request_id),
                FOREIGN KEY (table_name) REFERENCES tables(name) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS data_files (
                file_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                table_name       TEXT NOT NULL,
                path             TEXT NOT NULL,
                row_count        INTEGER NOT NULL,
                size_bytes       INTEGER NOT NULL,
                min_max_json     TEXT NOT NULL DEFAULT '{}',
                null_counts_json TEXT NOT NULL DEFAULT '{}',
                is_base          INTEGER NOT NULL DEFAULT 0,
                file_role        TEXT NOT NULL DEFAULT 'delta',
                added_version    INTEGER NOT NULL,
                removed_version  INTEGER,
                created_at       REAL NOT NULL,
                FOREIGN KEY (table_name) REFERENCES tables(name) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_data_files_table_live
                ON data_files(table_name, added_version, removed_version);

            -- At most one live delete vector per data file at any version V.
            CREATE TABLE IF NOT EXISTS file_delete_vectors (
                dv_id           INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id         INTEGER NOT NULL,
                path            TEXT NOT NULL,
                deleted_count   INTEGER NOT NULL,
                added_version   INTEGER NOT NULL,
                removed_version INTEGER,
                created_at      REAL NOT NULL,
                FOREIGN KEY (file_id) REFERENCES data_files(file_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_file_dvs_live
                ON file_delete_vectors(file_id, added_version, removed_version);

            -- Pinned running queries so GC never removes files still being read.
            CREATE TABLE IF NOT EXISTS active_readers (
                reader_id      TEXT PRIMARY KEY,
                table_name     TEXT NOT NULL,
                pinned_version INTEGER NOT NULL,
                started_at     REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS materialized_views (
                name              TEXT PRIMARY KEY,
                base_table        TEXT NOT NULL,
                query_sql         TEXT NOT NULL,
                group_by_json     TEXT NOT NULL,
                aggregates_json   TEXT NOT NULL,
                where_sql         TEXT,
                last_refreshed_at REAL NOT NULL,
                row_count         INTEGER NOT NULL,
                size_bytes        INTEGER NOT NULL,
                refresh_count     INTEGER NOT NULL DEFAULT 1
            );
            """
        )
        self._conn.commit()
        # Migrate pre-B3 databases that lack data_files.file_role.
        df_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(data_files)").fetchall()}
        if "file_role" not in df_cols:
            self._conn.execute("ALTER TABLE data_files ADD COLUMN file_role TEXT NOT NULL DEFAULT 'delta'")
            self._conn.execute("UPDATE data_files SET file_role = CASE WHEN is_base = 1 THEN 'base' ELSE 'delta' END")
            self._conn.commit()

    def create_table(
        self,
        name: str,
        columns: list[ColumnDef],
        primary_key: str | None = None,
        partition_by: str | None = None,
    ) -> TableMeta:
        key = name.lower()
        now = time.time()
        cols_json = json.dumps([{"name": c.name.lower(), "type": c.type.upper(), "nullable": c.nullable} for c in columns])
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tables (name, columns_json, primary_key, partition_by, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, cols_json, primary_key.lower() if primary_key else None, partition_by.lower() if partition_by else None, now, now),
            )
            self._conn.commit()
        # Migrate pre-B3 databases that lack data_files.file_role.
        df_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(data_files)").fetchall()}
        if "file_role" not in df_cols:
            self._conn.execute("ALTER TABLE data_files ADD COLUMN file_role TEXT NOT NULL DEFAULT 'delta'")
            self._conn.execute("UPDATE data_files SET file_role = CASE WHEN is_base = 1 THEN 'base' ELSE 'delta' END")
            self._conn.commit()
        return self.get_table(key)  # type: ignore[return-value]

    def drop_table(self, name: str) -> None:
        key = name.lower()
        with self._lock:
            self._conn.execute("DELETE FROM tables WHERE name = ?", (key,))
            self._conn.execute("DELETE FROM materialized_views WHERE base_table = ?", (key,))
            self._conn.commit()
        # Migrate pre-B3 databases that lack data_files.file_role.
        df_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(data_files)").fetchall()}
        if "file_role" not in df_cols:
            self._conn.execute("ALTER TABLE data_files ADD COLUMN file_role TEXT NOT NULL DEFAULT 'delta'")
            self._conn.execute("UPDATE data_files SET file_role = CASE WHEN is_base = 1 THEN 'base' ELSE 'delta' END")
            self._conn.commit()

    def _row_to_table(self, row: sqlite3.Row) -> TableMeta:
        cols = [ColumnDef(**c) for c in json.loads(row["columns_json"])]
        return TableMeta(
            name=row["name"],
            columns=cols,
            primary_key=row["primary_key"],
            partition_by=row["partition_by"],
            current_snapshot_id=row["current_snapshot_id"],
            row_count=row["row_count"],
            size_bytes=row["size_bytes"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_table(self, name: str) -> TableMeta | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tables WHERE name = ?", (name.lower(),)).fetchone()
        return self._row_to_table(row) if row else None

    def list_tables(self) -> list[TableMeta]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM tables ORDER BY name").fetchall()
        return [self._row_to_table(r) for r in rows]

    # ---------------- Segments ----------------

    def add_segment(
        self,
        table_name: str,
        path: str,
        row_count: int,
        size_bytes: int,
        min_max: dict[str, list[Any]],
        is_base: bool = False,
    ) -> SegmentInfo:
        key = table_name.lower()
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO segments (table_name, path, row_count, size_bytes, deleted_count, min_max_json, is_base, active, created_at)
                VALUES (?, ?, ?, ?, 0, ?, ?, 1, ?)
                """,
                (key, path, row_count, size_bytes, json.dumps(min_max), int(is_base), now),
            )
            seg_id = int(cur.lastrowid)
            self._conn.commit()
        # Migrate pre-B3 databases that lack data_files.file_role.
        df_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(data_files)").fetchall()}
        if "file_role" not in df_cols:
            self._conn.execute("ALTER TABLE data_files ADD COLUMN file_role TEXT NOT NULL DEFAULT 'delta'")
            self._conn.execute("UPDATE data_files SET file_role = CASE WHEN is_base = 1 THEN 'base' ELSE 'delta' END")
            self._conn.commit()
        return SegmentInfo(
            segment_id=seg_id,
            table_name=key,
            path=path,
            row_count=row_count,
            size_bytes=size_bytes,
            deleted_count=0,
            min_max=min_max,
            created_at=now,
            active=True,
            is_base=is_base,
            deleted_rows=set(),
        )

    def update_segment_deleted_count(self, segment_id: int, deleted_count: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE segments SET deleted_count = ? WHERE segment_id = ?",
                (deleted_count, segment_id),
            )
            self._conn.commit()
        # Migrate pre-B3 databases that lack data_files.file_role.
        df_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(data_files)").fetchall()}
        if "file_role" not in df_cols:
            self._conn.execute("ALTER TABLE data_files ADD COLUMN file_role TEXT NOT NULL DEFAULT 'delta'")
            self._conn.execute("UPDATE data_files SET file_role = CASE WHEN is_base = 1 THEN 'base' ELSE 'delta' END")
            self._conn.commit()

    def set_segments_inactive(self, segment_ids: list[int]) -> None:
        if not segment_ids:
            return
        placeholders = ",".join("?" for _ in segment_ids)
        with self._lock:
            self._conn.execute(
                f"UPDATE segments SET active = 0 WHERE segment_id IN ({placeholders})",
                segment_ids,
            )
            self._conn.commit()
        # Migrate pre-B3 databases that lack data_files.file_role.
        df_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(data_files)").fetchall()}
        if "file_role" not in df_cols:
            self._conn.execute("ALTER TABLE data_files ADD COLUMN file_role TEXT NOT NULL DEFAULT 'delta'")
            self._conn.execute("UPDATE data_files SET file_role = CASE WHEN is_base = 1 THEN 'base' ELSE 'delta' END")
            self._conn.commit()

    def get_segment(self, segment_id: int) -> SegmentInfo | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM segments WHERE segment_id = ?", (segment_id,)).fetchone()
        if not r:
            return None
        return SegmentInfo(
            segment_id=r["segment_id"],
            table_name=r["table_name"],
            path=r["path"],
            row_count=r["row_count"],
            size_bytes=r["size_bytes"],
            deleted_count=r["deleted_count"],
            min_max=json.loads(r["min_max_json"]),
            created_at=r["created_at"],
            active=bool(r["active"]),
            is_base=bool(r["is_base"]),
        )

    def list_segments(self, table_name: str, active_only: bool = False) -> list[SegmentInfo]:
        query = "SELECT * FROM segments WHERE table_name = ?"
        params: tuple[Any, ...] = (table_name.lower(),)
        if active_only:
            query += " AND active = 1"
        query += " ORDER BY segment_id ASC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            SegmentInfo(
                segment_id=r["segment_id"],
                table_name=r["table_name"],
                path=r["path"],
                row_count=r["row_count"],
                size_bytes=r["size_bytes"],
                deleted_count=r["deleted_count"],
                min_max=json.loads(r["min_max_json"]),
                created_at=r["created_at"],
                active=bool(r["active"]),
                is_base=bool(r["is_base"]),
            )
            for r in rows
        ]

    # ---------------- Snapshots & Manifests ----------------

    def record_snapshot(
        self,
        table_name: str,
        operation: str,
        parquet_path: str,
        row_count: int,
        size_bytes: int,
        summary: dict[str, Any] | None = None,
        manifest: list[tuple[int, set[int]]] | None = None,
    ) -> SnapshotMeta:
        key = table_name.lower()
        now = time.time()
        summary_json = json.dumps(summary or {})
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO snapshots (table_name, operation, parquet_path, row_count, size_bytes, summary_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (key, operation, parquet_path, row_count, size_bytes, summary_json, now),
            )
            snap_id = int(cur.lastrowid)
            if manifest:
                self._conn.executemany(
                    "INSERT INTO snapshot_segments (snapshot_id, segment_id, delvec_json) VALUES (?, ?, ?)",
                    [(snap_id, seg_id, json.dumps(sorted(deleted))) for seg_id, deleted in manifest],
                )
            self._conn.execute(
                """
                UPDATE tables
                SET current_snapshot_id = ?, row_count = ?, size_bytes = ?, updated_at = ?
                WHERE name = ?
                """,
                (snap_id, row_count, size_bytes, now, key),
            )
            self._conn.commit()
        # Migrate pre-B3 databases that lack data_files.file_role.
        df_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(data_files)").fetchall()}
        if "file_role" not in df_cols:
            self._conn.execute("ALTER TABLE data_files ADD COLUMN file_role TEXT NOT NULL DEFAULT 'delta'")
            self._conn.execute("UPDATE data_files SET file_role = CASE WHEN is_base = 1 THEN 'base' ELSE 'delta' END")
            self._conn.commit()
        return SnapshotMeta(
            snapshot_id=snap_id,
            table_name=key,
            operation=operation,
            parquet_path=parquet_path,
            row_count=row_count,
            size_bytes=size_bytes,
            created_at=now,
            summary=summary or {},
        )

    def get_snapshot_manifest(self, snapshot_id: int) -> list[tuple[SegmentInfo, set[int]]]:
        """Return all `(SegmentInfo, deleted_row_ids)` entries belonging to `snapshot_id`."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.*, ss.delvec_json
                FROM snapshot_segments ss
                JOIN segments s ON ss.segment_id = s.segment_id
                WHERE ss.snapshot_id = ?
                ORDER BY s.segment_id ASC
                """,
                (snapshot_id,),
            ).fetchall()
        out: list[tuple[SegmentInfo, set[int]]] = []
        for r in rows:
            deleted = set(json.loads(r["delvec_json"]))
            seg = SegmentInfo(
                segment_id=r["segment_id"],
                table_name=r["table_name"],
                path=r["path"],
                row_count=r["row_count"],
                size_bytes=r["size_bytes"],
                deleted_count=len(deleted),
                min_max=json.loads(r["min_max_json"]),
                created_at=r["created_at"],
                active=bool(r["active"]),
                is_base=bool(r["is_base"]),
                deleted_rows=deleted,
            )
            out.append((seg, deleted))
        return out

    def get_snapshot(self, table_name: str, snapshot_id: int) -> SnapshotMeta | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM snapshots WHERE table_name = ? AND snapshot_id = ?",
                (table_name.lower(), snapshot_id),
            ).fetchone()
        if not row:
            return None
        return SnapshotMeta(
            snapshot_id=row["snapshot_id"],
            table_name=row["table_name"],
            operation=row["operation"],
            parquet_path=row["parquet_path"],
            row_count=row["row_count"],
            size_bytes=row["size_bytes"],
            created_at=row["created_at"],
            summary=json.loads(row["summary_json"]),
        )

    def list_snapshots(self, table_name: str) -> list[SnapshotMeta]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM snapshots WHERE table_name = ? ORDER BY snapshot_id ASC",
                (table_name.lower(),),
            ).fetchall()
        return [
            SnapshotMeta(
                snapshot_id=r["snapshot_id"],
                table_name=r["table_name"],
                operation=r["operation"],
                parquet_path=r["parquet_path"],
                row_count=r["row_count"],
                size_bytes=r["size_bytes"],
                created_at=r["created_at"],
                summary=json.loads(r["summary_json"]),
            )
            for r in rows
        ]

    # ---------------- Materialized Views ----------------

    def upsert_mv(self, spec: MVSpec) -> MVSpec:
        with self._lock:
            existing = self._conn.execute(
                "SELECT refresh_count FROM materialized_views WHERE name = ?",
                (spec.name.lower(),),
            ).fetchone()
            refresh_count = (existing["refresh_count"] + 1) if existing else 1
            self._conn.execute(
                """
                INSERT INTO materialized_views (
                    name, base_table, query_sql, group_by_json, aggregates_json,
                    where_sql, last_refreshed_at, row_count, size_bytes, refresh_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    base_table = excluded.base_table,
                    query_sql = excluded.query_sql,
                    group_by_json = excluded.group_by_json,
                    aggregates_json = excluded.aggregates_json,
                    where_sql = excluded.where_sql,
                    last_refreshed_at = excluded.last_refreshed_at,
                    row_count = excluded.row_count,
                    size_bytes = excluded.size_bytes,
                    refresh_count = excluded.refresh_count
                """,
                (
                    spec.name.lower(),
                    spec.base_table.lower(),
                    spec.query_sql,
                    json.dumps([g.lower() for g in spec.group_by]),
                    json.dumps(spec.aggregates),
                    spec.where_sql,
                    spec.last_refreshed_at,
                    spec.row_count,
                    spec.size_bytes,
                    refresh_count,
                ),
            )
            self._conn.commit()
        # Migrate pre-B3 databases that lack data_files.file_role.
        df_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(data_files)").fetchall()}
        if "file_role" not in df_cols:
            self._conn.execute("ALTER TABLE data_files ADD COLUMN file_role TEXT NOT NULL DEFAULT 'delta'")
            self._conn.execute("UPDATE data_files SET file_role = CASE WHEN is_base = 1 THEN 'base' ELSE 'delta' END")
            self._conn.commit()
        return self.get_mv(spec.name)  # type: ignore[return-value]

    def _row_to_mv(self, row: sqlite3.Row) -> MVSpec:
        return MVSpec(
            name=row["name"],
            base_table=row["base_table"],
            query_sql=row["query_sql"],
            group_by=json.loads(row["group_by_json"]),
            aggregates=json.loads(row["aggregates_json"]),
            where_sql=row["where_sql"],
            last_refreshed_at=row["last_refreshed_at"],
            row_count=row["row_count"],
            size_bytes=row["size_bytes"],
            refresh_count=row["refresh_count"],
        )

    def get_mv(self, name: str) -> MVSpec | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM materialized_views WHERE name = ?", (name.lower(),)).fetchone()
        return self._row_to_mv(row) if row else None

    def list_mvs(self) -> list[MVSpec]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM materialized_views ORDER BY name").fetchall()
        return [self._row_to_mv(r) for r in rows]

    def drop_mv(self, name: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM materialized_views WHERE name = ?", (name.lower(),))
            self._conn.commit()
        # Migrate pre-B3 databases that lack data_files.file_role.
        df_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(data_files)").fetchall()}
        if "file_role" not in df_cols:
            self._conn.execute("ALTER TABLE data_files ADD COLUMN file_role TEXT NOT NULL DEFAULT 'delta'")
            self._conn.execute("UPDATE data_files SET file_role = CASE WHEN is_base = 1 THEN 'base' ELSE 'delta' END")
            self._conn.commit()

    # ---------------- Interval-Versioned Metadata & Atomic OCC Commit ----------------

    def latest_version(self, table_name: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM table_versions WHERE table_name = ?",
                (table_name.lower(),),
            ).fetchone()
        return int(row["v"]) if row else 0

    def has_interval_metadata(self, table_name: str) -> bool:
        return self.latest_version(table_name) > 0

    def get_version_by_request_id(self, table_name: str, request_id: str) -> CommitResult | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM table_versions WHERE table_name = ? AND request_id = ?",
                (table_name.lower(), request_id),
            ).fetchone()
        if not row:
            return None
        return CommitResult(
            version=int(row["version"]),
            snapshot_id=int(row["snapshot_id"] or row["version"]),
            request_id=row["request_id"],
            deduplicated=True,
            added_file_ids=[],
            row_count=int(row["row_count"]),
            size_bytes=int(row["size_bytes"]),
        )

    def get_live_files_at_version(self, table_name: str, version: int | None = None) -> tuple[int, list[DataFileMeta]]:
        """Return `(version, live_files)` where each entry has at most one live delete vector."""
        key = table_name.lower()
        with self._lock:
            if version is None:
                vrow = self._conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS v FROM table_versions WHERE table_name = ?",
                    (key,),
                ).fetchone()
                v = int(vrow["v"]) if vrow else 0
            else:
                v = int(version)
            if v == 0:
                return 0, []
            rows = self._conn.execute(
                """
                SELECT df.*,
                       dv.dv_id AS live_dv_id,
                       dv.path AS live_dv_path,
                       COALESCE(dv.deleted_count, 0) AS live_deleted_count
                FROM data_files df
                LEFT JOIN file_delete_vectors dv
                  ON dv.file_id = df.file_id
                 AND dv.added_version <= ?
                 AND (dv.removed_version IS NULL OR dv.removed_version > ?)
                WHERE df.table_name = ?
                  AND df.added_version <= ?
                  AND (df.removed_version IS NULL OR df.removed_version > ?)
                ORDER BY df.file_id ASC
                """,
                (v, v, key, v, v),
            ).fetchall()
        files = [
            DataFileMeta(
                file_id=int(r["file_id"]),
                table_name=r["table_name"],
                path=r["path"],
                row_count=int(r["row_count"]),
                size_bytes=int(r["size_bytes"]),
                min_max=json.loads(r["min_max_json"]),
                null_counts=json.loads(r["null_counts_json"]),
                is_base=bool(r["is_base"]),
                added_version=int(r["added_version"]),
                removed_version=int(r["removed_version"]) if r["removed_version"] is not None else None,
                created_at=float(r["created_at"]),
                dv_id=int(r["live_dv_id"]) if r["live_dv_id"] is not None else None,
                dv_path=r["live_dv_path"],
                deleted_count=int(r["live_deleted_count"]),
                file_role=str(r["file_role"]) if "file_role" in r.keys() and r["file_role"] else ("base" if r["is_base"] else "delta"),
            )
            for r in rows
        ]
        return v, files

    def commit_version(
        self,
        table_name: str,
        operation: str,
        added_files: list[dict[str, Any]] | None = None,
        removed_file_ids: list[int] | None = None,
        updated_dvs: list[dict[str, Any]] | None = None,
        expected_dv_ids: dict[int, int | None] | None = None,
        base_version: int | None = None,
        request_id: str | None = None,
        summary: dict[str, Any] | None = None,
        primary_path: str = "",
    ) -> CommitResult:
        """Atomically publish new files, removals, and delete vectors in one BEGIN IMMEDIATE txn.

        - If `request_id` was already committed, returns that version without re-applying.
        - Requires explicit `expected_dv_ids` (mapping `file_id -> dv_id | None`) for EVERY
          file in `removed_file_ids` and `updated_dvs`. Raises `ConflictError` if any file
          is no longer live or its live `dv_id` changed since the caller read it.
        - If `base_version` is given, raises `ConflictError` if the table version advanced
          (prevents two concurrent upserts of the same NEW key from both inserting it).
        """
        key = table_name.lower()
        now = time.time()
        added = added_files or []
        removed = removed_file_ids or []
        dvs = updated_dvs or []
        exp_dvs = expected_dv_ids if expected_dv_ids is not None else {}
        sum_json = json.dumps(summary or {})

        # Fail loudly if caller omits expected_dv_ids for any removed or DV-updated file.
        required_fids = {int(fid) for fid in removed} | {int(dv["file_id"]) for dv in dvs}
        missing_fids = [fid for fid in required_fids if fid not in exp_dvs]
        if missing_fids:
            raise ValueError(
                f"commit_version({operation}) requires explicit expected_dv_ids for file_ids {sorted(missing_fids)}"
            )

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if request_id is not None:
                    dup = self._conn.execute(
                        "SELECT * FROM table_versions WHERE table_name = ? AND request_id = ?",
                        (key, request_id),
                    ).fetchone()
                    if dup:
                        self._conn.execute("ROLLBACK")
                        return CommitResult(
                            version=int(dup["version"]),
                            snapshot_id=int(dup["snapshot_id"] or dup["version"]),
                            request_id=request_id,
                            deduplicated=True,
                            added_file_ids=[],
                            row_count=int(dup["row_count"]),
                            size_bytes=int(dup["size_bytes"]),
                        )

                vrow = self._conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS v FROM table_versions WHERE table_name = ?",
                    (key,),
                ).fetchone()
                cur_v = int(vrow["v"])

                # Optional strict base-version check (used by PK inserts to stop duplicate NEW keys).
                if base_version is not None and cur_v != int(base_version):
                    raise ConflictError(
                        f"Version conflict on '{key}' (expected base_version={base_version}, actual={cur_v})"
                    )

                # Unified OCC check for ALL removed files AND ALL DV-replaced files:
                # 1. File must exist and still be live (removed_version IS NULL).
                # 2. Live dv_id (including None when no DV existed) must match expected_dv_ids[fid].
                for fid in sorted(required_fids):
                    frow = self._conn.execute(
                        "SELECT removed_version FROM data_files WHERE file_id = ? AND table_name = ?",
                        (fid, key),
                    ).fetchone()
                    if frow is None or frow["removed_version"] is not None:
                        raise ConflictError(f"File {fid} on '{key}' was already removed or modified")
                    cur_dv = self._conn.execute(
                        "SELECT dv_id FROM file_delete_vectors WHERE file_id = ? AND removed_version IS NULL",
                        (fid,),
                    ).fetchone()
                    cur_dv_id = int(cur_dv["dv_id"]) if cur_dv else None
                    expected_dv_id = exp_dvs[fid]
                    if cur_dv_id != expected_dv_id:
                        raise ConflictError(
                            f"Delete vector conflict on file {fid} (expected dv_id={expected_dv_id}, actual={cur_dv_id})"
                        )

                new_v = cur_v + 1

                # Apply removals.
                if removed:
                    ph = ",".join("?" for _ in removed)
                    self._conn.execute(
                        f"UPDATE data_files SET removed_version = ? WHERE file_id IN ({ph})",
                        [new_v, *removed],
                    )
                    self._conn.execute(
                        f"UPDATE file_delete_vectors SET removed_version = ? WHERE file_id IN ({ph}) AND removed_version IS NULL",
                        [new_v, *removed],
                    )

                # Apply delete vector replacements (one live DV per file_id).
                for dv in dvs:
                    fid = int(dv["file_id"])
                    self._conn.execute(
                        "UPDATE file_delete_vectors SET removed_version = ? WHERE file_id = ? AND removed_version IS NULL",
                        (new_v, fid),
                    )
                    self._conn.execute(
                        """
                        INSERT INTO file_delete_vectors (file_id, path, deleted_count, added_version, removed_version, created_at)
                        VALUES (?, ?, ?, ?, NULL, ?)
                        """,
                        (fid, dv["path"], int(dv["deleted_count"]), new_v, now),
                    )

                # Insert newly written immutable Parquet data files.
                added_ids: list[int] = []
                for af in added:
                    role = str(af.get("file_role") or ("base" if af.get("is_base", False) else "delta")).lower()
                    if role not in ("base", "delta"):
                        raise ValueError(f"Invalid file_role '{role}' (expected 'base' or 'delta')")
                    is_base_int = 1 if role == "base" else 0
                    cur = self._conn.execute(
                        """
                        INSERT INTO data_files (
                            table_name, path, row_count, size_bytes,
                            min_max_json, null_counts_json, is_base, file_role,
                            added_version, removed_version, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                        """,
                        (
                            key,
                            af["path"],
                            int(af["row_count"]),
                            int(af["size_bytes"]),
                            json.dumps(af.get("min_max", {})),
                            json.dumps(af.get("null_counts", {})),
                            is_base_int,
                            role,
                            new_v,
                            now,
                        ),
                    )
                    added_ids.append(int(cur.lastrowid))

                # Recompute live table row count and byte size cleanly from live entries.
                stats_row = self._conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(df.row_count - COALESCE(dv.deleted_count, 0)), 0) AS live_rows,
                        COALESCE(SUM(df.size_bytes), 0) AS total_bytes
                    FROM data_files df
                    LEFT JOIN file_delete_vectors dv
                      ON dv.file_id = df.file_id AND dv.removed_version IS NULL
                    WHERE df.table_name = ? AND df.removed_version IS NULL
                    """,
                    (key,),
                ).fetchone()
                live_rows = max(int(stats_row["live_rows"]), 0)
                total_bytes = int(stats_row["total_bytes"])
                snap_path = primary_path or (added[0]["path"] if added else "")

                scur = self._conn.execute(
                    """
                    INSERT INTO snapshots (table_name, operation, parquet_path, row_count, size_bytes, summary_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (key, operation, snap_path, live_rows, total_bytes, sum_json, now),
                )
                snap_id = int(scur.lastrowid)

                self._conn.execute(
                    """
                    INSERT INTO table_versions (
                        table_name, version, snapshot_id, operation, request_id,
                        row_count, size_bytes, summary_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (key, new_v, snap_id, operation, request_id, live_rows, total_bytes, sum_json, now),
                )
                self._conn.execute(
                    """
                    UPDATE tables
                    SET current_snapshot_id = ?, row_count = ?, size_bytes = ?, updated_at = ?
                    WHERE name = ?
                    """,
                    (snap_id, live_rows, total_bytes, now, key),
                )
                self._conn.execute("COMMIT")
                return CommitResult(
                    version=new_v,
                    snapshot_id=snap_id,
                    request_id=request_id,
                    deduplicated=False,
                    added_file_ids=added_ids,
                    row_count=live_rows,
                    size_bytes=total_bytes,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ---------------- Active Reader Pinning (In-Memory) & GC Queries ----------------

    def register_reader(self, reader_id: str, table_name: str, pinned_version: int) -> None:
        with self._readers_lock:
            self._active_readers[reader_id] = (table_name.lower(), int(pinned_version), time.time())

    def release_reader(self, reader_id: str) -> None:
        with self._readers_lock:
            self._active_readers.pop(reader_id, None)

    def min_pinned_version(self, table_name: str, lease_seconds: float = 300.0) -> int | None:
        key = table_name.lower()
        cutoff = time.time() - lease_seconds
        with self._readers_lock:
            expired = [rid for rid, (_, _, ts) in self._active_readers.items() if ts < cutoff]
            for rid in expired:
                self._active_readers.pop(rid, None)
            pins = [v for _, (t, v, _) in self._active_readers.items() if t == key]
        return min(pins) if pins else None

    def expire_old_versions(
        self,
        table_name: str,
        ttl_seconds: float,
        lease_seconds: float = 300.0,
        min_protected_version: int | None = None,
    ) -> dict[str, Any]:
        """Expire versions older than `ttl_seconds` while preserving latest + pinned versions."""
        key = table_name.lower()
        cutoff = time.time() - ttl_seconds
        min_pin = self.min_pinned_version(key, lease_seconds=lease_seconds)
        if min_protected_version is not None:
            min_pin = min_protected_version if min_pin is None else min(min_pin, int(min_protected_version))

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                latest_row = self._conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS v FROM table_versions WHERE table_name = ?",
                    (key,),
                ).fetchone()
                latest_v = int(latest_row["v"]) if latest_row else 0
                if latest_v == 0:
                    self._conn.execute("ROLLBACK")
                    return {"expired_versions": 0, "deleted_file_paths": [], "deleted_dv_paths": []}

                # Always retain the latest version and anything pinned by an active reader.
                safe_cutoff_v = latest_v
                if min_pin is not None:
                    safe_cutoff_v = min(safe_cutoff_v, min_pin)

                old_rows = self._conn.execute(
                    "SELECT version, snapshot_id FROM table_versions WHERE table_name = ? AND created_at < ? AND version < ?",
                    (key, cutoff, safe_cutoff_v),
                ).fetchall()
                if not old_rows:
                    self._conn.execute("ROLLBACK")
                    return {"expired_versions": 0, "deleted_file_paths": [], "deleted_dv_paths": []}

                expired_versions = [int(r["version"]) for r in old_rows]
                expired_snaps = [int(r["snapshot_id"]) for r in old_rows if r["snapshot_id"] is not None]

                ph_v = ",".join("?" for _ in expired_versions)
                self._conn.execute(
                    f"DELETE FROM table_versions WHERE table_name = ? AND version IN ({ph_v})",
                    [key, *expired_versions],
                )
                if expired_snaps:
                    ph_s = ",".join("?" for _ in expired_snaps)
                    self._conn.execute(
                        f"DELETE FROM snapshots WHERE table_name = ? AND snapshot_id IN ({ph_s})",
                        [key, *expired_snaps],
                    )

                oldest_row = self._conn.execute(
                    "SELECT COALESCE(MIN(version), ?) AS v FROM table_versions WHERE table_name = ?",
                    (latest_v, key),
                ).fetchone()
                oldest_retained = int(oldest_row["v"])
                if min_pin is not None:
                    oldest_retained = min(oldest_retained, min_pin)

                # Safe to remove DVs removed on or before oldest retained version.
                dead_dvs = self._conn.execute(
                    """
                    SELECT dv.dv_id, dv.path
                    FROM file_delete_vectors dv
                    JOIN data_files df ON df.file_id = dv.file_id
                    WHERE df.table_name = ?
                      AND dv.removed_version IS NOT NULL
                      AND dv.removed_version <= ?
                    """,
                    (key, oldest_retained),
                ).fetchall()
                dv_ids = [int(r["dv_id"]) for r in dead_dvs]
                dv_paths = [str(r["path"]) for r in dead_dvs]
                if dv_ids:
                    ph_d = ",".join("?" for _ in dv_ids)
                    self._conn.execute(f"DELETE FROM file_delete_vectors WHERE dv_id IN ({ph_d})", dv_ids)

                # Safe to remove data files removed on or before oldest retained version.
                dead_files = self._conn.execute(
                    """
                    SELECT file_id, path FROM data_files
                    WHERE table_name = ?
                      AND removed_version IS NOT NULL
                      AND removed_version <= ?
                    """,
                    (key, oldest_retained),
                ).fetchall()
                file_ids = [int(r["file_id"]) for r in dead_files]
                file_paths = [str(r["path"]) for r in dead_files]
                if file_ids:
                    # Also collect any remaining DV paths belonging to these files.
                    ph_f = ",".join("?" for _ in file_ids)
                    extra_dvs = self._conn.execute(
                        f"SELECT path FROM file_delete_vectors WHERE file_id IN ({ph_f})",
                        file_ids,
                    ).fetchall()
                    dv_paths.extend(str(r["path"]) for r in extra_dvs)
                    self._conn.execute(f"DELETE FROM data_files WHERE file_id IN ({ph_f})", file_ids)

                self._conn.execute("COMMIT")
                return {
                    "expired_versions": len(expired_versions),
                    "oldest_retained_version": oldest_retained,
                    "deleted_file_paths": file_paths,
                    "deleted_dv_paths": dv_paths,
                }
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def all_referenced_paths(self, table_name: str) -> set[str]:
        """Return every relative file path still referenced by metadata for `table_name`."""
        key = table_name.lower()
        refs: set[str] = set()
        with self._lock:
            for r in self._conn.execute("SELECT path FROM data_files WHERE table_name = ?", (key,)):
                refs.add(str(r["path"]))
            for r in self._conn.execute(
                "SELECT dv.path FROM file_delete_vectors dv JOIN data_files df ON df.file_id = dv.file_id WHERE df.table_name = ?",
                (key,),
            ):
                refs.add(str(r["path"]))
            for r in self._conn.execute("SELECT path FROM segments WHERE table_name = ?", (key,)):
                refs.add(str(r["path"]))
            for r in self._conn.execute("SELECT parquet_path FROM snapshots WHERE table_name = ?", (key,)):
                refs.add(str(r["parquet_path"]))
        return refs
