"""Hardened interval-versioned storage layer with Roaring delete vectors,
in-memory PK index, fsync durability, OCC retries, request_id idempotency,
and PK-sorted background compaction.
"""

from __future__ import annotations

import fcntl
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# Track OS locks held by this process so two helper objects inside the same process
# share cleanly while any SECOND OS process fails loudly with RuntimeError.
_PROC_OS_LOCKS_GUARD = threading.Lock()
_PROC_OS_LOCKS: dict[Path, Any] = {}

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pyroaring import BitMap

from .catalog import Catalog, CommitResult, ConflictError, DataFileMeta
from .segments import compute_null_counts, compute_zone_maps, segment_matches_predicates
from .sql_parser import Predicate
from .storage import ColumnarStorage, build_arrow_schema, coerce_value
from .storage_config import StorageConfig, load_storage_config


def _dv_keep_mask(num_rows: int, bm: BitMap) -> pa.Array:
    """Vectorized NumPy boolean keep-mask aligned to original Parquet file row positions."""
    mask = np.ones(num_rows, dtype=bool)
    if len(bm) > 0:
        del_idxs = np.fromiter(bm, dtype=np.int64, count=len(bm))
        valid = del_idxs[(del_idxs >= 0) & (del_idxs < num_rows)]
        mask[valid] = False
    return pa.array(mask)


def _sort_by_pk(table: pa.Table, pk: str | None) -> pa.Table:
    if pk and pk in table.column_names and table.num_rows > 1:
        return table.sort_by([(pk, "ascending")])
    return table


def _predicate_mask(table: pa.Table, preds: list[Predicate]) -> pa.Array:
    if not preds or table.num_rows == 0:
        return pa.array([True] * table.num_rows, type=pa.bool_())
    mask: pa.Array | None = None
    cols = {c.lower(): c for c in table.column_names}
    for p in preds:
        arr = table[cols[p.column.lower()]]
        if p.op == "=":
            cur = pc.equal(arr, p.value)
        elif p.op == "!=":
            cur = pc.not_equal(arr, p.value)
        elif p.op == "<":
            cur = pc.less(arr, p.value)
        elif p.op == "<=":
            cur = pc.less_equal(arr, p.value)
        elif p.op == ">":
            cur = pc.greater(arr, p.value)
        elif p.op == ">=":
            cur = pc.greater_equal(arr, p.value)
        elif p.op == "IN":
            cur = pc.is_in(arr, value_set=pa.array(p.value))
        else:
            raise ValueError(f"Unsupported predicate operator '{p.op}'")
        cur = pc.fill_null(cur, False)
        mask = cur if mask is None else pc.and_(mask, cur)
    return mask  # type: ignore[return-value]


class VersionedStore:
    """Coordinates immutable Parquet files, immutable Roaring DVs, PK index, and OCC commits."""

    def __init__(
        self,
        catalog: Catalog,
        storage: ColumnarStorage,
        config: StorageConfig | None = None,
        enforce_os_lock: bool = True,
    ) -> None:
        self.catalog = catalog
        self.storage = storage
        self.config = config or load_storage_config()
        self._lock_path = self.storage.data_dir.resolve() / ".novalake_v2.lock"
        self._owns_os_lock = False
        if enforce_os_lock:
            self._acquire_os_lock()
        # In-memory Primary Key index: table_name -> {pk_val: (file_id, row_idx)}.
        self._pk_indexes: dict[str, dict[Any, tuple[int, int]]] = {}
        self._pk_versions: dict[str, int] = {}
        self._idx_lock = threading.Lock()
        # Per-table fallback RW gate: normal writes run lock-free under OCC; only when
        # compaction exhausts OCC retries does it escalate to exclusive mode briefly.
        self._table_gates_lock = threading.Lock()
        self._table_locks: dict[str, threading.Lock] = {}
        self._table_conds: dict[str, tuple[threading.Condition, dict[str, int]]] = {}
        self.occ_retries = 0
        self.compaction_runs = 0
        self.minor_compactions = 0
        self.major_compactions = 0
        self.base_rewrites = 0
        self.lock_fallback_compactions = 0
        self.max_write_pause_ms = 0.0
        self.pk_rebuild_log: list[dict[str, Any]] = []
        # Real cumulative bytes written (NOT file-size growth!).
        self.bytes_written_parquet = 0
        self.bytes_written_dv = 0
        self.bytes_written_compact = 0
        self.bytes_written_meta_est = 0

    def _acquire_os_lock(self) -> None:
        key = self.storage.data_dir.resolve()
        with _PROC_OS_LOCKS_GUARD:
            if key in _PROC_OS_LOCKS:
                return
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            f = open(self._lock_path, "a+")
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                f.close()
                raise RuntimeError(
                    f"Data directory '{key}' is already locked by another process (.novalake_v2.lock)"
                ) from exc
            f.seek(0)
            f.truncate()
            f.write(f"{os.getpid()}\n")
            f.flush()
            _PROC_OS_LOCKS[key] = f
            self._owns_os_lock = True

    def close(self) -> None:
        key = self.storage.data_dir.resolve()
        with _PROC_OS_LOCKS_GUARD:
            f = _PROC_OS_LOCKS.pop(key, None) if self._owns_os_lock else None
        if f is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            finally:
                f.close()
            self._owns_os_lock = False

    def _get_table_gate(self, table_name: str) -> tuple[threading.Condition, dict[str, int]]:
        key = table_name.lower()
        with self._table_gates_lock:
            if key not in self._table_conds:
                self._table_conds[key] = (threading.Condition(threading.Lock()), {"writers": 0, "exclusive": 0})
            return self._table_conds[key]

    @contextmanager
    def _writer_slot(self, table_name: str) -> Iterator[None]:
        cond, st = self._get_table_gate(table_name)
        t_wait = time.perf_counter()
        with cond:
            while st["exclusive"] > 0:
                cond.wait()
            waited_ms = (time.perf_counter() - t_wait) * 1000
            if waited_ms > self.max_write_pause_ms:
                self.max_write_pause_ms = waited_ms
            st["writers"] += 1
        try:
            yield
        finally:
            with cond:
                st["writers"] -= 1
                if st["writers"] == 0:
                    cond.notify_all()

    @contextmanager
    def _exclusive_table_lock(self, table_name: str) -> Iterator[None]:
        cond, st = self._get_table_gate(table_name)
        with cond:
            while st["exclusive"] > 0:
                cond.wait()
            st["exclusive"] = 1
            while st["writers"] > 0:
                cond.wait()
        try:
            yield
        finally:
            with cond:
                st["exclusive"] = 0
                cond.notify_all()

    def _record_meta_bytes(self, added_files: list[dict[str, Any]], dv_count: int) -> None:
        import json

        est = 256  # SQLite table_versions + snapshots row payload estimate
        for af in added_files:
            est += len(json.dumps(af.get("min_max", {})).encode("utf-8"))
            est += len(json.dumps(af.get("null_counts", {})).encode("utf-8"))
            est += len(af.get("path", "")) + 128
        est += dv_count * 128
        self.bytes_written_meta_est += est

    def bytes_written_summary(self) -> dict[str, int]:
        total = self.bytes_written_parquet + self.bytes_written_dv + self.bytes_written_meta_est
        return {
            "parquet_delta_bytes": self.bytes_written_parquet - self.bytes_written_compact,
            "parquet_compact_bytes": self.bytes_written_compact,
            "parquet_total_bytes": self.bytes_written_parquet,
            "dv_bytes": self.bytes_written_dv,
            "meta_est_bytes": self.bytes_written_meta_est,
            "total_bytes_written": total,
        }

    def _load_dv(self, f: DataFileMeta) -> BitMap:
        if not f.dv_path:
            return BitMap()
        return self.storage.read_delvec_roaring(f.dv_path)

    def _ensure_pk_index(
        self,
        table_name: str,
        version: int,
        live_files: list[DataFileMeta],
        reason: str = "cache_miss_or_mismatch",
    ) -> dict[Any, tuple[int, int]]:
        """Keep `_pk_indexes` synchronized with `version`, logging every full rebuild with its reason."""
        key = table_name.lower()
        meta = self.catalog.get_table(key)
        if not meta or not meta.primary_key:
            return {}
        with self._idx_lock:
            cached_v = self._pk_versions.get(key)
            if key in self._pk_indexes and cached_v == version:
                return self._pk_indexes[key]
            t0 = time.perf_counter()
            rebuild_reason = (
                "startup_or_cold"
                if key not in self._pk_indexes
                else f"version_mismatch(cached={cached_v},target={version})"
            )
            if reason and reason != "cache_miss_or_mismatch":
                rebuild_reason = f"{reason}({rebuild_reason})"
            idx: dict[Any, tuple[int, int]] = {}
            pk_col = meta.primary_key
            for f in live_files:
                if f.row_count == 0:
                    continue
                dv = self._load_dv(f) if f.deleted_count > 0 else BitMap()
                tbl = self.storage.read_snapshot(f.path, columns=[pk_col])
                for r_idx, pk_val in enumerate(tbl[pk_col].to_pylist()):
                    if r_idx not in dv:
                        idx[pk_val] = (f.file_id, r_idx)
            dur_ms = round((time.perf_counter() - t0) * 1000, 2)
            self._pk_indexes[key] = idx
            self._pk_versions[key] = version
            self.pk_rebuild_log.append(
                {
                    "ts": time.time(),
                    "table": key,
                    "reason": rebuild_reason,
                    "cached_version": cached_v,
                    "target_version": version,
                    "rows_indexed": len(idx),
                    "duration_ms": dur_ms,
                }
            )
            return idx

    def _update_pk_index_cache(self, table_name: str, version: int, idx: dict[Any, tuple[int, int]]) -> None:
        with self._idx_lock:
            self._pk_indexes[table_name.lower()] = idx
            self._pk_versions[table_name.lower()] = version

    def pk_index_memory_bytes(self, table_name: str) -> int:
        """Approximate Python memory footprint of `_pk_indexes[table_name]`."""
        import sys

        with self._idx_lock:
            idx = self._pk_indexes.get(table_name.lower())
            if not idx:
                return 0
            total = sys.getsizeof(idx)
            sample = list(idx.items())[:200]
            if sample:
                avg_entry = sum(
                    sys.getsizeof(k) + sys.getsizeof(v) + sum(sys.getsizeof(x) for x in v)
                    for k, v in sample
                ) / len(sample)
                total += int(avg_entry * len(idx))
            return total

    def invalidate_pk_index(self, table_name: str) -> None:
        with self._idx_lock:
            self._pk_indexes.pop(table_name.lower(), None)
            self._pk_versions.pop(table_name.lower(), None)

    def read_table(
        self,
        table_name: str,
        columns: list[str] | None = None,
        filters: list[Predicate] | None = None,
        version: int | None = None,
        stats_out: dict[str, int] | None = None,
    ) -> tuple[int, pa.Table]:
        """Pin snapshot version, prune files by min/max, mask Roaring DVs, return live Arrow table."""
        meta = self.catalog.get_table(table_name)
        if not meta:
            raise ValueError(f"Unknown table '{table_name}'")
        schema = build_arrow_schema(meta.columns)
        target_schema = pa.schema([schema.field(c.lower()) for c in columns]) if columns else schema

        pinned_v, files = self.catalog.get_live_files_at_version(table_name, version=version)
        reader_id = f"r_{uuid.uuid4().hex[:10]}"
        if pinned_v > 0:
            self.catalog.register_reader(reader_id, table_name, pinned_v)
        try:
            parts: list[pa.Table] = []
            pruned = 0
            scanned = 0
            masked = 0
            for f in files:
                if f.row_count == 0:
                    pruned += 1
                    continue
                if filters and not segment_matches_predicates(f.min_max, filters):
                    pruned += 1
                    continue
                scanned += 1
                dv = self._load_dv(f) if f.deleted_count > 0 else BitMap()
                if len(dv) > 0:
                    needed = None
                    if columns:
                        needed = list(dict.fromkeys([c.lower() for c in columns] + [p.column.lower() for p in (filters or [])]))
                    tbl = self.storage.read_snapshot(f.path, columns=needed)
                    # Apply NumPy DV mask on original file row positions BEFORE any filter.
                    tbl = tbl.filter(_dv_keep_mask(tbl.num_rows, dv))
                    masked += len(dv)
                    if filters:
                        tbl = tbl.filter(_predicate_mask(tbl, filters))
                    if columns:
                        tbl = tbl.select([c.lower() for c in columns])
                else:
                    pq_filters = [(p.column.lower(), "in" if p.op == "IN" else p.op, p.value) for p in filters] if filters else None
                    tbl = self.storage.read_snapshot(f.path, columns=columns, filters=pq_filters)
                if tbl.num_rows > 0:
                    parts.append(tbl)

            if stats_out is not None:
                stats_out["files_total"] = len(files)
                stats_out["files_pruned"] = pruned
                stats_out["files_scanned"] = scanned
                stats_out["deleted_rows_masked"] = masked

            if not parts:
                return pinned_v, pa.table({f.name: pa.array([], type=f.type) for f in target_schema}, schema=target_schema)
            return pinned_v, pa.concat_tables(parts)
        finally:
            if pinned_v > 0:
                self.catalog.release_reader(reader_id)

    def insert_rows(
        self,
        table_name: str,
        records: list[dict[str, Any]],
        request_id: str | None = None,
        operation: str = "INSERT",
        is_base: bool = False,
    ) -> dict[str, Any]:
        """Append-only INSERT (upserts existing PKs via immutable Roaring DV) with OCC + idempotency."""
        if request_id:
            dup = self.catalog.get_version_by_request_id(table_name, request_id)
            if dup:
                return {"version": dup.version, "snapshot_id": dup.snapshot_id, "deduplicated": True, "rows_written": 0, "delta_bytes": 0}

        meta = self.catalog.get_table(table_name)
        if not meta:
            raise ValueError(f"Unknown table '{table_name}'")
        schema = build_arrow_schema(meta.columns)
        cols: dict[str, list[Any]] = {f.name: [] for f in schema}
        for rec in records:
            low = {k.lower(): v for k, v in rec.items()}
            for f in schema:
                cols[f.name].append(coerce_value(low.get(f.name), f.type) if f.name in low else None)
        raw_tbl = pa.table(cols, schema=schema)

        # Deduplicate duplicate PKs inside the same incoming batch (last row wins).
        if meta.primary_key and raw_tbl.num_rows > 0:
            pks = raw_tbl[meta.primary_key].to_pylist()
            last_pos: dict[Any, int] = {pk_v: i for i, pk_v in enumerate(pks)}
            if len(last_pos) < len(pks):
                keep = sorted(last_pos.values())
                raw_tbl = raw_tbl.take(pa.array(keep, type=pa.int64()))
        delta_tbl = _sort_by_pk(raw_tbl, meta.primary_key)

        # Write & fsync the immutable delta Parquet file once (reused across OCC retries).
        d_path, d_rows, d_size = self.storage.write_snapshot(table_name, delta_tbl, "DELTA", fsync=self.config.fsync_writes)
        self.bytes_written_parquet += d_size
        role = "base" if (is_base or operation.upper() in ("REPLACE", "SEED")) else "delta"
        new_file_spec = {
            "path": d_path,
            "row_count": d_rows,
            "size_bytes": d_size,
            "min_max": compute_zone_maps(delta_tbl),
            "null_counts": compute_null_counts(delta_tbl),
            "is_base": role == "base",
            "file_role": role,
        }

        for attempt in range(self.config.occ_max_retries):
            with self._writer_slot(table_name):
                base_v, live_files = self.catalog.get_live_files_at_version(table_name)
                updated_dvs: list[dict[str, Any]] = []
                expected_dv_ids: dict[int, int | None] = {}
                overwritten = 0

                if meta.primary_key and d_rows > 0:
                    pk_idx = self._ensure_pk_index(table_name, base_v, live_files)
                    files_by_id = {f.file_id: f for f in live_files}
                    touched: dict[int, set[int]] = {}
                    for pk_val in delta_tbl[meta.primary_key].to_pylist():
                        hit = pk_idx.get(pk_val)
                        if hit and hit[0] in files_by_id:
                            touched.setdefault(hit[0], set()).add(hit[1])
                            overwritten += 1
                    for fid, del_positions in touched.items():
                        fmeta = files_by_id[fid]
                        bm = self._load_dv(fmeta)
                        bm.update(del_positions)
                        dv_path, dv_cnt, dv_sz = self.storage.write_delvec_roaring(table_name, fid, bm, fsync=self.config.fsync_writes)
                        self.bytes_written_dv += dv_sz
                        expected_dv_ids[fid] = fmeta.dv_id
                        updated_dvs.append(
                            {"file_id": fid, "expected_dv_id": fmeta.dv_id, "path": dv_path, "deleted_count": dv_cnt}
                        )

                try:
                    res: CommitResult = self.catalog.commit_version(
                        table_name=table_name,
                        operation="UPSERT" if (overwritten > 0 and operation == "INSERT") else operation,
                        added_files=[new_file_spec],
                        updated_dvs=updated_dvs,
                        expected_dv_ids=expected_dv_ids,
                        base_version=base_v if meta.primary_key else None,
                        request_id=request_id,
                        summary={"rows_written": d_rows, "overwritten": overwritten, "delta_bytes": d_size, "attempts": attempt + 1},
                        primary_path=d_path,
                    )
                    self._record_meta_bytes([new_file_spec], len(updated_dvs))
                except ConflictError:
                    self.occ_retries += 1
                    self.invalidate_pk_index(table_name)
                    time.sleep(min(0.05 * (attempt + 1), 0.25))
                    continue

                if meta.primary_key and not res.deduplicated and res.added_file_ids:
                    new_fid = res.added_file_ids[0]
                    key = table_name.lower()
                    with self._idx_lock:
                        cached_v = self._pk_versions.get(key)
                        if cached_v in (base_v, res.version - 1) and key in self._pk_indexes:
                            cached = self._pk_indexes[key]
                            for r_i, pk_v in enumerate(delta_tbl[meta.primary_key].to_pylist()):
                                cached[pk_v] = (new_fid, r_i)
                            self._pk_versions[key] = res.version
                        else:
                            self._pk_indexes.pop(key, None)
                            self._pk_versions.pop(key, None)
                else:
                    self.invalidate_pk_index(table_name)
                return {
                    "version": res.version,
                    "snapshot_id": res.snapshot_id,
                    "deduplicated": res.deduplicated,
                    "rows_written": d_rows,
                    "overwritten": overwritten,
                    "delta_bytes": d_size,
                    "total_rows": res.row_count,
                    "attempts": attempt + 1,
                }

        raise ConflictError(f"INSERT on '{table_name}' exceeded {self.config.occ_max_retries} OCC retries")

    def delete_where(
        self,
        table_name: str,
        predicates: list[Predicate],
        request_id: str | None = None,
        after_read_hook: Any = None,
    ) -> dict[str, Any]:
        """Mark matching rows deleted via immutable Roaring DVs in one OCC commit."""
        if request_id:
            dup = self.catalog.get_version_by_request_id(table_name, request_id)
            if dup:
                return {"version": dup.version, "snapshot_id": dup.snapshot_id, "deduplicated": True, "rows_deleted": 0, "delta_bytes": 0}

        meta = self.catalog.get_table(table_name)
        if not meta:
            raise ValueError(f"Unknown table '{table_name}'")

        for attempt in range(self.config.occ_max_retries):
            with self._writer_slot(table_name):
                base_v, live_files = self.catalog.get_live_files_at_version(table_name)
                if after_read_hook is not None:
                    after_read_hook("delete", attempt, base_v)
                updated_dvs: list[dict[str, Any]] = []
                expected_dv_ids: dict[int, int | None] = {}
                deleted_count = 0
                dv_bytes = 0

                # Incrementally remove deleted PKs from _pk_indexes if it matches base_v.
                deleted_pks: list[Any] = []
                for f in live_files:
                    if f.row_count == 0 or (predicates and not segment_matches_predicates(f.min_max, predicates)):
                        continue
                    tbl = self.storage.read_snapshot(f.path)
                    match_mask = _predicate_mask(tbl, predicates).to_pylist()
                    bm = self._load_dv(f) if f.deleted_count > 0 else BitMap()
                    new_hits = [i for i, m in enumerate(match_mask) if m and i not in bm]
                    if not new_hits:
                        continue
                    if meta.primary_key:
                        pks_col = tbl[meta.primary_key].to_pylist()
                        deleted_pks.extend(pks_col[i] for i in new_hits)
                    bm.update(new_hits)
                    deleted_count += len(new_hits)
                    dv_path, dv_cnt, b_sz = self.storage.write_delvec_roaring(table_name, f.file_id, bm, fsync=self.config.fsync_writes)
                    self.bytes_written_dv += b_sz
                    dv_bytes += b_sz
                    expected_dv_ids[f.file_id] = f.dv_id
                    updated_dvs.append({"file_id": f.file_id, "expected_dv_id": f.dv_id, "path": dv_path, "deleted_count": dv_cnt})

                if not updated_dvs:
                    return {"version": base_v, "snapshot_id": base_v, "deduplicated": False, "rows_deleted": 0, "delta_bytes": 0, "attempts": attempt + 1}

                try:
                    res = self.catalog.commit_version(
                        table_name=table_name,
                        operation="DELETE",
                        updated_dvs=updated_dvs,
                        expected_dv_ids=expected_dv_ids,
                        request_id=request_id,
                        summary={"rows_deleted": deleted_count, "dv_bytes": dv_bytes, "attempts": attempt + 1},
                    )
                    self._record_meta_bytes([], len(updated_dvs))
                    if meta.primary_key and not res.deduplicated:
                        key = table_name.lower()
                        with self._idx_lock:
                            cached_v = self._pk_versions.get(key)
                            if cached_v in (base_v, res.version - 1) and key in self._pk_indexes:
                                cached = self._pk_indexes[key]
                                for pk_v in deleted_pks:
                                    cached.pop(pk_v, None)
                                self._pk_versions[key] = res.version
                            else:
                                self._pk_indexes.pop(key, None)
                                self._pk_versions.pop(key, None)
                    else:
                        self.invalidate_pk_index(table_name)
                    return {
                        "version": res.version,
                        "snapshot_id": res.snapshot_id,
                        "deduplicated": res.deduplicated,
                        "rows_deleted": deleted_count,
                        "dv_bytes": dv_bytes,
                        "total_rows": res.row_count,
                        "attempts": attempt + 1,
                    }
                except ConflictError:
                    self.occ_retries += 1
                    self.invalidate_pk_index(table_name)
                    time.sleep(min(0.05 * (attempt + 1), 0.25))
                    continue

        raise ConflictError(f"DELETE on '{table_name}' exceeded {self.config.occ_max_retries} OCC retries")

    def update_where(
        self,
        table_name: str,
        assignments: dict[str, Any],
        predicates: list[Predicate],
        request_id: str | None = None,
        after_read_hook: Any = None,
    ) -> dict[str, Any]:
        """Atomic single-commit UPDATE: new Roaring DV(s) + new delta Parquet file in ONE txn."""
        if request_id:
            dup = self.catalog.get_version_by_request_id(table_name, request_id)
            if dup:
                return {"version": dup.version, "snapshot_id": dup.snapshot_id, "deduplicated": True, "rows_updated": 0, "delta_bytes": 0}

        meta = self.catalog.get_table(table_name)
        if not meta:
            raise ValueError(f"Unknown table '{table_name}'")
        schema = build_arrow_schema(meta.columns)

        for attempt in range(self.config.occ_max_retries):
            with self._writer_slot(table_name):
                base_v, live_files = self.catalog.get_live_files_at_version(table_name)
                if after_read_hook is not None:
                    after_read_hook("update", attempt, base_v)
                updated_dvs: list[dict[str, Any]] = []
                expected_dv_ids: dict[int, int | None] = {}
                updated_parts: list[pa.Table] = []

                single_pk_lookup = (
                    meta.primary_key is not None
                    and len(predicates) == 1
                    and predicates[0].op == "="
                    and predicates[0].column.lower() == meta.primary_key
                )
                if single_pk_lookup:
                    pk_col = meta.primary_key
                    target_pk = coerce_value(predicates[0].value, schema.field(pk_col).type)
                    pk_idx = self._ensure_pk_index(table_name, base_v, live_files)
                    hit = pk_idx.get(target_pk)
                    if hit is not None:
                        files_by_id = {f.file_id: f for f in live_files}
                        f = files_by_id.get(hit[0])
                        if f is not None:
                            bm = self._load_dv(f) if f.deleted_count > 0 else BitMap()
                            if hit[1] not in bm:
                                bm.add(hit[1])
                                dv_path, dv_cnt, dv_sz = self.storage.write_delvec_roaring(
                                    table_name, f.file_id, bm, fsync=self.config.fsync_writes
                                )
                                self.bytes_written_dv += dv_sz
                                expected_dv_ids[f.file_id] = f.dv_id
                                updated_dvs.append(
                                    {"file_id": f.file_id, "expected_dv_id": f.dv_id, "path": dv_path, "deleted_count": dv_cnt}
                                )
                                sub = self.storage.read_row_at(f.path, hit[1])
                                new_cols = {
                                    field.name: (
                                        pa.array([coerce_value(assignments[field.name], field.type)], type=field.type)
                                        if field.name in assignments
                                        else sub[field.name]
                                    )
                                    for field in schema
                                }
                                updated_parts.append(pa.table(new_cols, schema=schema))
                else:
                    for f in live_files:
                        if f.row_count == 0 or (predicates and not segment_matches_predicates(f.min_max, predicates)):
                            continue
                        tbl = self.storage.read_snapshot(f.path)
                        match_mask = _predicate_mask(tbl, predicates).to_pylist()
                        bm = self._load_dv(f) if f.deleted_count > 0 else BitMap()
                        hits = [i for i, m in enumerate(match_mask) if m and i not in bm]
                        if not hits:
                            continue
                        bm.update(hits)
                        dv_path, dv_cnt, dv_sz = self.storage.write_delvec_roaring(table_name, f.file_id, bm, fsync=self.config.fsync_writes)
                        self.bytes_written_dv += dv_sz
                        expected_dv_ids[f.file_id] = f.dv_id
                        updated_dvs.append({"file_id": f.file_id, "expected_dv_id": f.dv_id, "path": dv_path, "deleted_count": dv_cnt})

                        sub = tbl.take(pa.array(hits, type=pa.int64()))
                        new_cols = {
                            field.name: (
                                pa.array([coerce_value(assignments[field.name], field.type)] * sub.num_rows, type=field.type)
                                if field.name in assignments
                                else sub[field.name]
                            )
                            for field in schema
                        }
                        updated_parts.append(pa.table(new_cols, schema=schema))

                if not updated_parts:
                    return {"version": base_v, "snapshot_id": base_v, "deduplicated": False, "rows_updated": 0, "delta_bytes": 0, "attempts": attempt + 1}

                delta_tbl = _sort_by_pk(pa.concat_tables(updated_parts), meta.primary_key)
                d_path, d_rows, d_size = self.storage.write_snapshot(table_name, delta_tbl, "UPDATE_DELTA", fsync=self.config.fsync_writes)
                self.bytes_written_parquet += d_size
                new_file_spec = {
                    "path": d_path,
                    "row_count": d_rows,
                    "size_bytes": d_size,
                    "min_max": compute_zone_maps(delta_tbl),
                    "null_counts": compute_null_counts(delta_tbl),
                    "is_base": False,
                    "file_role": "delta",
                }

                try:
                    res = self.catalog.commit_version(
                        table_name=table_name,
                        operation="UPDATE",
                        added_files=[new_file_spec],
                        updated_dvs=updated_dvs,
                        expected_dv_ids=expected_dv_ids,
                        request_id=request_id,
                        summary={"rows_updated": d_rows, "delta_bytes": d_size, "attempts": attempt + 1},
                        primary_path=d_path,
                    )
                    self._record_meta_bytes([new_file_spec], len(updated_dvs))
                except ConflictError:
                    self.occ_retries += 1
                    self.invalidate_pk_index(table_name)
                    time.sleep(min(0.05 * (attempt + 1), 0.25))
                    continue

                if meta.primary_key and not res.deduplicated and res.added_file_ids:
                    new_fid = res.added_file_ids[0]
                    key = table_name.lower()
                    with self._idx_lock:
                        cached_v = self._pk_versions.get(key)
                        if cached_v in (base_v, res.version - 1) and key in self._pk_indexes:
                            cached = self._pk_indexes[key]
                            for r_i, pk_v in enumerate(delta_tbl[meta.primary_key].to_pylist()):
                                cached[pk_v] = (new_fid, r_i)
                            self._pk_versions[key] = res.version
                        else:
                            self._pk_indexes.pop(key, None)
                            self._pk_versions.pop(key, None)
                else:
                    self.invalidate_pk_index(table_name)
                return {
                    "version": res.version,
                    "snapshot_id": res.snapshot_id,
                    "deduplicated": res.deduplicated,
                    "rows_updated": d_rows,
                    "delta_bytes": d_size,
                    "total_rows": res.row_count,
                    "attempts": attempt + 1,
                }

        raise ConflictError(f"UPDATE on '{table_name}' exceeded {self.config.occ_max_retries} OCC retries")

    def _compact_once(self, table_name: str, mode: str, request_id: str | None, attempt: int, after_read_hook: Any = None) -> dict[str, Any]:
        meta = self.catalog.get_table(table_name)
        assert meta is not None
        base_v, live_files = self.catalog.get_live_files_at_version(table_name)
        if after_read_hook is not None:
            after_read_hook("compact", attempt, base_v)
        if not live_files:
            return {"version": base_v, "merged_files": 0, "dropped_deleted_rows": 0, "live_rows": 0, "attempts": attempt + 1, "skipped": False, "level": "none"}

        base_files = [f for f in live_files if f.file_role == "base"]
        delta_files = [f for f in live_files if f.file_role != "base"]
        total_base_bytes = sum(f.size_bytes for f in base_files)
        total_delta_bytes = sum(f.size_bytes for f in delta_files)
        del_thresh = self.config.compact_delete_ratio
        delta_ratio_thresh = self.config.compact_delta_to_base_ratio
        base_excess_deletes = any(f.row_count > 0 and (f.deleted_count / f.row_count) > del_thresh for f in base_files)
        deltas_exceed_base = (
            len(base_files) > 0
            and total_base_bytes > 0
            and (total_delta_bytes / total_base_bytes) > delta_ratio_thresh
        )
        needs_major = base_excess_deletes or deltas_exceed_base

        if mode == "minor":
            targets = delta_files
            level = "minor"
            if len(targets) <= 1 and not (targets and targets[0].deleted_count > 0):
                return {"version": base_v, "merged_files": 0, "dropped_deleted_rows": 0, "live_rows": -1, "attempts": attempt + 1, "skipped": True, "reason": "nothing_to_compact", "level": "none"}
        elif mode == "major":
            targets = live_files
            level = "major"
        elif mode == "all":
            targets = live_files
            level = "major" if base_files else "minor"
        else:  # auto
            if needs_major:
                targets = live_files
                level = "major"
            elif len(delta_files) > 1:
                targets = delta_files
                level = "minor"
            else:
                return {"version": base_v, "merged_files": 0, "dropped_deleted_rows": 0, "live_rows": -1, "attempts": attempt + 1, "skipped": True, "reason": "nothing_to_compact", "level": "none"}

        if mode == "auto" and len(targets) <= 1 and not (targets and targets[0].deleted_count > 0):
            return {"version": base_v, "merged_files": 0, "dropped_deleted_rows": 0, "live_rows": -1, "attempts": attempt + 1, "skipped": True, "reason": "nothing_to_compact", "level": "none"}

        parts: list[pa.Table] = []
        removed_ids: list[int] = []
        expected_dv_ids: dict[int, int | None] = {}
        dropped_deleted = 0
        for f in targets:
            removed_ids.append(f.file_id)
            expected_dv_ids[f.file_id] = f.dv_id
            dv = self._load_dv(f) if f.deleted_count > 0 else BitMap()
            dropped_deleted += len(dv)
            if f.row_count == 0:
                continue
            tbl = self.storage.read_snapshot(f.path)
            if len(dv) > 0:
                tbl = tbl.filter(_dv_keep_mask(tbl.num_rows, dv))
            if tbl.num_rows > 0:
                parts.append(tbl)

        schema = build_arrow_schema(meta.columns)
        merged = _sort_by_pk(
            pa.concat_tables(parts) if parts else pa.table({f.name: pa.array([], type=f.type) for f in schema}, schema=schema),
            meta.primary_key,
        )
        op_tag = "COMPACT_MAJOR" if level == "major" else "COMPACT_MINOR"
        c_path, c_rows, c_size = self.storage.write_snapshot(table_name, merged, op_tag, fsync=self.config.fsync_writes)
        self.bytes_written_parquet += c_size
        self.bytes_written_compact += c_size
        bases_in_targets = sum(1 for f in targets if f.file_role == "base")
        new_file_spec = {
            "path": c_path,
            "row_count": c_rows,
            "size_bytes": c_size,
            "min_max": compute_zone_maps(merged),
            "null_counts": compute_null_counts(merged),
            "is_base": level == "major",
            "file_role": "base" if level == "major" else "delta",
        }

        res = self.catalog.commit_version(
            table_name=table_name,
            operation="COMPACT",
            added_files=[new_file_spec],
            removed_file_ids=removed_ids,
            expected_dv_ids=expected_dv_ids,
            request_id=request_id,
            summary={
                "level": level,
                "merged_files": len(removed_ids),
                "base_files_rewritten": bases_in_targets,
                "dropped_deleted_rows": dropped_deleted,
                "size_bytes": c_size,
                "attempts": attempt + 1,
            },
            primary_path=c_path,
        )
        self._record_meta_bytes([new_file_spec], 0)
        self.compaction_runs += 1
        self.base_rewrites += bases_in_targets
        if level == "major":
            self.major_compactions += 1
        else:
            self.minor_compactions += 1

        # Incrementally update _pk_indexes ONLY for moved keys — NEVER full rebuild on compaction,
        # even when another non-conflicting write committed between `base_v` and `res.version`!
        if meta.primary_key and res.added_file_ids:
            new_fid = res.added_file_ids[0]
            removed_set = set(removed_ids)
            moved_pks = merged[meta.primary_key].to_pylist()
            key = table_name.lower()
            with self._idx_lock:
                cached_v = self._pk_versions.get(key)
                if key in self._pk_indexes and cached_v == base_v and level == "major":
                    # All live rows are in `merged` (already in memory — zero extra read).
                    self._pk_indexes[key] = {pk_v: (new_fid, r_i) for r_i, pk_v in enumerate(moved_pks)}
                    self._pk_versions[key] = res.version
                elif key in self._pk_indexes and cached_v in (base_v, res.version - 1):
                    # Rewrite ONLY pointers whose old file_id was compacted away in `removed_set`.
                    # Keys deleted or updated to newer files in (base_v, res.version-1] are untouched!
                    cached = self._pk_indexes[key]
                    for r_i, pk_v in enumerate(moved_pks):
                        cur = cached.get(pk_v)
                        if cur is not None and cur[0] in removed_set:
                            cached[pk_v] = (new_fid, r_i)
                    self._pk_versions[key] = res.version
                else:
                    self._pk_indexes.pop(key, None)
                    self._pk_versions.pop(key, None)
        else:
            self.invalidate_pk_index(table_name)
        return {
            "version": res.version,
            "snapshot_id": res.snapshot_id,
            "level": level,
            "merged_files": len(removed_ids),
            "dropped_deleted_rows": dropped_deleted,
            "live_rows": c_rows,
            "size_bytes": c_size,
            "attempts": attempt + 1,
            "skipped": False,
        }

    def compact(
        self,
        table_name: str,
        request_id: str | None = None,
        after_read_hook: Any = None,
        mode: str = "all",
        allow_lock_fallback: bool = True,
    ) -> dict[str, Any]:
        """OCC-safe, PK-sorted 2-level compaction (minor vs. major).

        If OCC retries run out and `allow_lock_fallback=True`, escalates briefly to a
        per-table exclusive write lock so compaction completes without losing updates.
        """
        meta = self.catalog.get_table(table_name)
        if not meta:
            raise ValueError(f"Unknown table '{table_name}'")

        for attempt in range(self.config.occ_max_retries):
            try:
                return self._compact_once(table_name, mode, request_id, attempt, after_read_hook=after_read_hook)
            except ConflictError:
                self.occ_retries += 1
                self.invalidate_pk_index(table_name)
                time.sleep(min(0.05 * (attempt + 1), 0.25))
                continue

        if allow_lock_fallback:
            with self._exclusive_table_lock(table_name):
                self.lock_fallback_compactions += 1
                out = self._compact_once(table_name, mode, request_id, self.config.occ_max_retries, after_read_hook=None)
                out["used_lock_fallback"] = True
                return out

        return {
            "version": self.catalog.latest_version(table_name),
            "merged_files": 0,
            "dropped_deleted_rows": 0,
            "live_rows": -1,
            "attempts": self.config.occ_max_retries,
            "skipped": True,
            "reason": "occ_retries_exhausted",
        }

    def needs_compaction(self, table_name: str) -> bool:
        _, files = self.catalog.get_live_files_at_version(table_name)
        base_files = [f for f in files if f.file_role == "base"]
        delta_files = [f for f in files if f.file_role != "base"]
        if len(delta_files) >= self.config.compact_min_segments:
            return True
        if any(f.row_count > 0 and (f.deleted_count / f.row_count) > self.config.compact_delete_ratio for f in base_files):
            return True
        total_base_bytes = sum(f.size_bytes for f in base_files)
        total_delta_bytes = sum(f.size_bytes for f in delta_files)
        if base_files and total_base_bytes > 0 and (total_delta_bytes / total_base_bytes) > self.config.compact_delta_to_base_ratio:
            return True
        return False
