"""Versioned columnar Parquet storage engine for NovaLake BE workers.

Every write operation commits a brand-new immutable Snappy-compressed Parquet
file (`snap_<timestamp_ns>_<op>.parquet`). Older files stay intact so queries
can time-travel to any previous snapshot with `VERSION AS OF <id>`.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pyroaring import BitMap

from .catalog import ColumnDef


def _fsync_dir(dir_path: Path) -> None:
    """Flush directory entry metadata so renamed/created files survive a crash."""
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_bytes_durable(full_path: Path, payload: bytes, fsync: bool = True) -> None:
    """Write via temp file + fsync + atomic rename so readers never see partial files."""
    tmp_path = full_path.with_name(f".{full_path.name}.{time.time_ns()}.tmp")
    with open(tmp_path, "wb") as f:
        f.write(payload)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    os.replace(tmp_path, full_path)
    if fsync:
        _fsync_dir(full_path.parent)


ARROW_TYPE_MAP: dict[str, pa.DataType] = {
    "INT64": pa.int64(),
    "INT": pa.int64(),
    "BIGINT": pa.int64(),
    "DOUBLE": pa.float64(),
    "FLOAT": pa.float64(),
    "DECIMAL": pa.float64(),
    "STRING": pa.string(),
    "VARCHAR": pa.string(),
    "TEXT": pa.string(),
    "BOOL": pa.bool_(),
    "BOOLEAN": pa.bool_(),
    "DATE": pa.string(),
}


def build_arrow_schema(columns: list[ColumnDef]) -> pa.Schema:
    fields = []
    for col in columns:
        dtype = ARROW_TYPE_MAP.get(col.type.upper())
        if dtype is None:
            raise ValueError(f"Unsupported column type '{col.type}' for column '{col.name}'")
        fields.append(pa.field(col.name.lower(), dtype, nullable=col.nullable))
    return pa.schema(fields)


def coerce_value(value: Any, dtype: pa.DataType) -> Any:
    if value is None:
        return None
    if pa.types.is_int64(dtype):
        return int(value)
    if pa.types.is_float64(dtype):
        return float(value)
    if pa.types.is_boolean(dtype):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return bool(value)
    return str(value)


class ColumnarStorage:
    """Manages immutable Parquet snapshot files and materialized view caches."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.tables_dir = self.data_dir / "tables"
        self.mvs_dir = self.data_dir / "mvs"
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.mvs_dir.mkdir(parents=True, exist_ok=True)

    def _table_dir(self, table_name: str) -> Path:
        path = self.tables_dir / table_name.lower()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_snapshot(
        self,
        table_name: str,
        table: pa.Table,
        operation: str,
        fsync: bool = True,
        row_group_size: int = 65536,
    ) -> tuple[str, int, int]:
        """Write an Arrow table to a new immutable, fsync'd Parquet file."""
        tdir = self._table_dir(table_name)
        filename = f"seg_{time.time_ns()}_{operation.lower()}.parquet"
        full_path = tdir / filename
        tmp_path = tdir / f".{filename}.tmp"
        pq.write_table(
            table,
            tmp_path,
            compression="snappy",
            use_dictionary=True,
            row_group_size=row_group_size,
        )
        if fsync:
            with open(tmp_path, "rb") as f:
                os.fsync(f.fileno())
        os.replace(tmp_path, full_path)
        if fsync:
            _fsync_dir(tdir)
        size_bytes = full_path.stat().st_size
        rel_path = str(full_path.relative_to(self.data_dir))
        return rel_path, table.num_rows, size_bytes

    def write_delvec_roaring(
        self,
        table_name: str,
        segment_id: int,
        deleted_rows: set[int] | BitMap,
        fsync: bool = True,
    ) -> tuple[str, int, int]:
        """Write an immutable compressed Roaring bitmap file (never overwrites in place)."""
        bm = deleted_rows if isinstance(deleted_rows, BitMap) else BitMap(deleted_rows)
        payload = bm.serialize()
        tdir = self._table_dir(table_name)
        filename = f"dv_{time.time_ns()}_seg{segment_id}.roaring"
        full_path = tdir / filename
        _write_bytes_durable(full_path, payload, fsync=fsync)
        return str(full_path.relative_to(self.data_dir)), len(bm), len(payload)

    def read_delvec_roaring(self, rel_path: str) -> BitMap:
        """Load an immutable Roaring bitmap delete vector from disk."""
        full_path = self.data_dir / rel_path
        if not full_path.exists():
            return BitMap()
        return BitMap.deserialize(full_path.read_bytes())

    def write_delvec(self, table_name: str, segment_id: int, deleted_rows: set[int]) -> str:
        """Legacy helper retained for backwards compatibility; delegates to immutable Roaring."""
        rel_path, _, _ = self.write_delvec_roaring(table_name, segment_id, deleted_rows)
        return rel_path

    def read_delvec(self, table_name: str, segment_id: int) -> set[int]:
        import json

        dpath = self._table_dir(table_name) / f"delvec_seg_{segment_id}.json"
        if not dpath.exists():
            return set()
        return set(json.loads(dpath.read_text(encoding="utf-8")))

    def delete_rel_file(self, rel_path: str) -> bool:
        """Remove a data/delvec file if it exists (used exclusively by GC)."""
        full_path = self.data_dir / rel_path
        if full_path.exists():
            full_path.unlink()
            return True
        return False

    def list_table_files(self, table_name: str) -> list[tuple[str, float]]:
        """Return `(rel_path, mtime)` for all Parquet and Roaring files in a table dir."""
        tdir = self.tables_dir / table_name.lower()
        if not tdir.exists():
            return []
        out: list[tuple[str, float]] = []
        for p in tdir.iterdir():
            if p.is_file() and p.suffix in (".parquet", ".roaring", ".json"):
                out.append((str(p.relative_to(self.data_dir)), p.stat().st_mtime))
        return out

    def read_row_at(self, rel_path: str, row_idx: int, columns: list[str] | None = None) -> pa.Table:
        """Read ONLY the single Parquet row group containing `row_idx`, then slice 1 row."""
        full_path = self.data_dir / rel_path
        if not full_path.exists():
            raise FileNotFoundError(f"Snapshot file missing: {rel_path}")
        pf = pq.ParquetFile(full_path)
        offset = 0
        for rg in range(pf.metadata.num_row_groups):
            rg_rows = pf.metadata.row_group(rg).num_rows
            if row_idx < offset + rg_rows:
                rg_tbl = pf.read_row_group(rg, columns=columns if columns else None)
                return rg_tbl.slice(row_idx - offset, 1)
            offset += rg_rows
        raise IndexError(f"row_idx {row_idx} out of bounds for {rel_path} ({offset} rows)")

    def read_snapshot(
        self,
        rel_path: str,
        columns: list[str] | None = None,
        filters: Any | None = None,
    ) -> pa.Table:
        """Read Parquet data with optional column projection pruning and predicate pushdown."""
        full_path = self.data_dir / rel_path
        if not full_path.exists():
            raise FileNotFoundError(f"Snapshot file missing: {rel_path}")
        return pq.read_table(
            full_path,
            columns=columns if columns else None,
            filters=filters,
        )

    def inspect_parquet_metadata(self, rel_path: str) -> dict[str, Any]:
        """Return Parquet row-group count, compression, and column statistics."""
        full_path = self.data_dir / rel_path
        pf = pq.ParquetFile(full_path)
        md = pf.metadata
        return {
            "num_row_groups": md.num_row_groups,
            "num_rows": md.num_rows,
            "num_columns": md.num_columns,
            "created_by": md.created_by,
            "file_size_bytes": full_path.stat().st_size,
        }

    def drop_table_files(self, table_name: str) -> None:
        tdir = self.tables_dir / table_name.lower()
        if tdir.exists():
            shutil.rmtree(tdir)

    def write_mv(self, mv_name: str, table: pa.Table) -> tuple[str, int, int]:
        full_path = self.mvs_dir / f"{mv_name.lower()}.parquet"
        tmp_path = self.mvs_dir / f".{mv_name.lower()}.tmp.parquet"
        pq.write_table(table, tmp_path, compression="snappy", use_dictionary=True)
        tmp_path.replace(full_path)
        return str(full_path.relative_to(self.data_dir)), table.num_rows, full_path.stat().st_size

    def read_mv(
        self,
        mv_name: str,
        columns: list[str] | None = None,
        filters: Any | None = None,
    ) -> pa.Table:
        full_path = self.mvs_dir / f"{mv_name.lower()}.parquet"
        if not full_path.exists():
            raise FileNotFoundError(f"Materialized view file missing: {mv_name}")
        return pq.read_table(
            full_path,
            columns=columns if columns else None,
            filters=filters,
        )

    def drop_mv_file(self, mv_name: str) -> None:
        full_path = self.mvs_dir / f"{mv_name.lower()}.parquet"
        if full_path.exists():
            full_path.unlink()

    def total_storage_bytes(self) -> int:
        total = 0
        for p in self.data_dir.rglob("*.parquet"):
            total += p.stat().st_size
        return total
