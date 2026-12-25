"""Standalone NovaLake Backend (BE) worker process.

Each BE manages its own isolated data directory (`data/be1`, `data/be2`, `data/be3`),
runs its own columnar delta-segment engine + background compaction loop, participates
in 2PC replicated writes, and executes parallel query fragments returning binary
Apache Arrow IPC buffers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from engine.catalog import ColumnDef, ConflictError
from engine.executor import (
    EngineError,
    NovaLakeEngine,
    _apply_predicates_arrow,
    _item_output_name,
    _strip_alias,
)
from engine.gc import run_gc_for_table
from engine.segments import compute_null_counts, compute_zone_maps
from engine.sql_parser import DeleteStmt, Predicate, SelectStmt, UpdateStmt, parse_sql
from engine.storage import _fsync_dir, build_arrow_schema, coerce_value
from engine.v2_store import VersionedStore, _dv_keep_mask, _predicate_mask, _sort_by_pk
from pyroaring import BitMap

from .arrow_ipc import ARROW_IPC_MEDIA_TYPE, ipc_bytes_to_table, table_to_ipc_bytes


class EnsureTabletRequest(BaseModel):
    tablet_name: str
    columns: list[dict[str, str]]
    primary_key: str | None = None
    partition_by: str | None = None
    storage_format: str = "legacy"  # "legacy" | "v2"


class PrepareTxnRequest(BaseModel):
    txn_id: str
    tablet_name: str
    operation: str  # INSERT | UPDATE | DELETE | REPLACE
    rows: list[dict[str, Any]] = Field(default_factory=list)
    sql: str | None = None
    target_version: int | None = None


class CommitTxnRequest(BaseModel):
    txn_id: str


class FragmentRequest(BaseModel):
    table_name: str
    tablets: list[str]
    sql: str
    partial_agg: bool = False
    broadcast_dim_tablet: str | None = None
    min_versions: dict[str, int] = Field(default_factory=dict)


class CompactRequest(BaseModel):
    tablets: list[str] = Field(default_factory=list)


class SetFormatRequest(BaseModel):
    tablet_name: str
    target_format: str  # "legacy" | "v2"


def _rewrite_sql_for_tablet(sql: str, logical_table: str, tablet_name: str) -> str:
    """Replace the target logical table reference with a shard tablet name."""
    import re

    pattern = re.compile(rf"\b{re.escape(logical_table)}\b", re.IGNORECASE)
    return pattern.sub(tablet_name, sql, count=1)


def _partial_agg_arrow(table: pa.Table, stmt: SelectStmt) -> tuple[pa.Table, list[dict[str, str]]]:
    """Compute Fragment-1 local partial aggregates for 2-phase local-global aggregation.

    For AVG(col), we emit local SUM(col) and COUNT(col) so the FE computes an exact
    weighted global average rather than averaging averages.
    """
    group_cols = [_strip_alias(g) for g in stmt.group_by]
    specs: list[dict[str, str]] = []
    agg_ops: list[tuple[str, str, str]] = []  # (src_col, arrow_fn, partial_out_name)

    for item in stmt.items:
        if item.kind != "agg":
            continue
        out_name = _item_output_name(item)
        func = (item.func or "").upper()
        if func == "COUNT" and item.column == "*":
            pname = f"__p_cnt_{out_name}"
            agg_ops.append(("__count_all__", "count_all", pname))
            specs.append({"out": out_name, "func": "COUNT_ALL", "partial": pname})
        elif func == "AVG":
            col = _strip_alias(item.column or "")
            p_sum = f"__p_sum_{out_name}"
            p_cnt = f"__p_cnt_{out_name}"
            agg_ops.append((col, "sum", p_sum))
            agg_ops.append((col, "count", p_cnt))
            specs.append({"out": out_name, "func": "AVG", "partial_sum": p_sum, "partial_cnt": p_cnt})
        else:
            col = _strip_alias(item.column or "")
            fn = {"COUNT": "count", "SUM": "sum", "MIN": "min", "MAX": "max"}[func]
            pname = f"__p_{fn}_{out_name}"
            agg_ops.append((col, fn, pname))
            specs.append({"out": out_name, "func": func, "partial": pname})

    if table.num_rows == 0:
        empty_fields: list[pa.Field] = [table.schema.field(g) for g in group_cols if g in table.column_names]
        for _, fn, pname in agg_ops:
            dtype = pa.int64() if fn in ("count", "count_all") else pa.float64()
            empty_fields.append(pa.field(pname, dtype))
        return pa.table({f.name: pa.array([], type=f.type) for f in empty_fields}, schema=pa.schema(empty_fields)), specs

    if group_cols:
        grouped = table.group_by(group_cols)
        arrow_aggs = []
        rename_map: dict[str, str] = {}
        seen_keys: set[tuple[str, str]] = set()
        duplicate_aliases: list[tuple[str, str]] = []
        for col, fn, pname in agg_ops:
            key = (col, fn)
            if fn == "count_all":
                raw_name = "count_all"
                if key in seen_keys:
                    duplicate_aliases.append((raw_name, pname))
                else:
                    seen_keys.add(key)
                    arrow_aggs.append(([], "count_all"))
                    rename_map[raw_name] = pname
            else:
                raw_name = f"{col}_{fn}"
                if key in seen_keys:
                    duplicate_aliases.append((raw_name, pname))
                else:
                    seen_keys.add(key)
                    arrow_aggs.append((col, fn))
                    rename_map[raw_name] = pname
        res = grouped.aggregate(arrow_aggs)
        # Preserve original lookup names before renaming so duplicates can copy cleanly.
        orig_cols = {n: res[n] for n in res.column_names}
        new_cols = {rename_map.get(n, n): res[n] for n in res.column_names}
        for raw_name, pname in duplicate_aliases:
            new_cols[pname] = orig_cols[raw_name]
        return pa.table(new_cols), specs

    data: dict[str, pa.Array] = {}
    for col, fn, pname in agg_ops:
        val = table.num_rows if fn == "count_all" else getattr(pc, fn)(table[col]).as_py()
        dtype = pa.int64() if fn in ("count", "count_all") else pa.float64()
        data[pname] = pa.array([val], type=dtype)
    return pa.table(data), specs


class BEWorkerState:
    def __init__(self, node_id: str, port: int, data_dir: Path) -> None:
        self.node_id = node_id
        self.port = port
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.engine = NovaLakeEngine(self.data_dir, auto_compact=False)
        # Share the BE's catalog/storage behind an OS flock so GC respects in-memory reader pins.
        self.v2_store = VersionedStore(self.engine.catalog, self.engine.storage)
        self.started_at = time.time()
        self.active_queries = 0
        self.fragments_served = 0
        self.bytes_sent = 0
        self._lock = threading.Lock()
        self._versions_path = self.data_dir / "tablet_versions.json"
        self._formats_path = self.data_dir / "tablet_formats.json"
        self._reservations_path = self.data_dir / "reservations.json"
        self._applied_path = self.data_dir / "applied_txns.json"
        self._aborted_path = self.data_dir / "aborted_txns.json"
        self._versions: dict[str, int] = self._load_versions()
        self._formats: dict[str, str] = {k: str(v) for k, v in self._load_json_dict(self._formats_path).items()}
        # Durable per-bucket reservation: tablet_name -> txn_id (survives BE restart).
        self._reservations: dict[str, str] = {k: str(v) for k, v in self._load_json_dict(self._reservations_path).items()}
        # Per-tablet mutual exclusion between compaction and PREPARE reservation acquisition:
        # guarantees compaction can NEVER commit between PREPARE and COMMIT.
        self._tablet_op_locks: dict[str, threading.Lock] = {}
        self._applied_txns: dict[str, dict[str, Any]] = self._load_json_dict(self._applied_path)
        self._aborted_txns: set[str] = set(self._load_json_dict(self._aborted_path).keys())
        self._pending_dir = self.data_dir / "pending_txns"
        self._pending_dir.mkdir(parents=True, exist_ok=True)
        self._pending_txns: dict[str, dict[str, Any]] = {}
        # Active catch-up / repair transfer pins: transfer_id -> (tablet_name, pinned_version).
        self._active_transfers: dict[str, tuple[str, int]] = {}
        # Track pending-txn snapshot reader pins so GC never drops files for undecided PREPARED txns.
        self._load_pending_txns_from_disk()
        # Readiness gate: do NOT report READY on restart until all v2 _pk_indexes are built.
        self.ready = False
        self._rebuild_v2_pk_indexes()
        self.ready = True
        self._stop_event = threading.Event()
        self._compact_thread = threading.Thread(target=self._background_compaction_loop, daemon=True)
        self._compact_thread.start()

    def is_v2(self, tablet_name: str) -> bool:
        return self._formats.get(tablet_name.lower(), "legacy") == "v2"

    def _save_formats(self) -> None:
        self._fsync_write(self._formats_path, json.dumps(self._formats, indent=2))

    def _save_reservations(self) -> None:
        self._fsync_write(self._reservations_path, json.dumps(self._reservations, indent=2))

    def _rebuild_v2_pk_indexes(self) -> None:
        for tname, fmt in list(self._formats.items()):
            if fmt != "v2":
                continue
            if not self.engine.catalog.get_table(tname):
                continue
            v, live_files = self.v2_store.catalog.get_live_files_at_version(tname)
            if v > 0:
                self.v2_store._ensure_pk_index(tname, v, live_files)

    def pk_index_memory_bytes(self) -> int:
        return sum(
            self.v2_store.pk_index_memory_bytes(tname)
            for tname, fmt in list(self._formats.items())
            if fmt == "v2"
        )

    def _read_tablet_arrow(
        self,
        tname: str,
        columns: list[str] | None = None,
        filters: list[Predicate] | None = None,
        stats_out: dict[str, int] | None = None,
    ) -> pa.Table:
        if self.is_v2(tname):
            _, tbl = self.v2_store.read_table(tname, columns=columns, filters=filters, stats_out=stats_out)
            return tbl
        return self.engine._read_table_arrow(tname, columns=columns, filters=filters, stats_out=stats_out)

    def _fsync_write(self, path: Path, text: str) -> None:
        tmp = path.with_suffix(f".{time.time_ns()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _load_json_dict(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _load_versions(self) -> dict[str, int]:
        if not self._versions_path.exists():
            return {}
        try:
            return {k: int(v) for k, v in json.loads(self._versions_path.read_text(encoding="utf-8")).items()}
        except Exception:
            return {}

    def _save_versions(self) -> None:
        self._fsync_write(self._versions_path, json.dumps(self._versions, indent=2))

    def _save_applied(self) -> None:
        # Cap history length while retaining recent recovery ids.
        if len(self._applied_txns) > 5000:
            keys = list(self._applied_txns.keys())[-4000:]
            self._applied_txns = {k: self._applied_txns[k] for k in keys}
        self._fsync_write(self._applied_path, json.dumps(self._applied_txns))

    def _save_aborted(self) -> None:
        items = sorted(self._aborted_txns)[-5000:]
        self._aborted_txns = set(items)
        self._fsync_write(self._aborted_path, json.dumps({k: True for k in items}))

    def get_version(self, tablet_name: str) -> int:
        return self._versions.get(tablet_name.lower(), 0)

    def set_version(self, tablet_name: str, version: int) -> None:
        self._versions[tablet_name.lower()] = version
        self._save_versions()

    def _tablet_op_lock(self, tname: str) -> threading.Lock:
        key = tname.lower()
        with self._lock:
            lk = self._tablet_op_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._tablet_op_locks[key] = lk
            return lk

    def _load_pending_txns_from_disk(self) -> None:
        """Reload staged pending txn metadata after restart so GC protects their files."""
        for p in self._pending_dir.glob("*.json"):
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
                tid = str(payload.get("txn_id") or p.stem)
                self._pending_txns[tid] = payload
            except Exception:
                continue

    def _protected_for_gc(self, tname: str) -> tuple[set[str], int | None]:
        """Collect staged file paths & min version protected by pending txns and active transfers."""
        key = tname.lower()
        paths: set[str] = set()
        min_v: int | None = None
        with self._lock:
            pending_list = list(self._pending_txns.values())
            transfer_pins = [v for t, v in self._active_transfers.values() if t == key]
        for payload in pending_list:
            if str(payload.get("tablet_name", "")).lower() != key:
                continue
            staged = payload.get("v2_staged") or {}
            sfv = staged.get("staged_from_version")
            if sfv is not None:
                sv = int(sfv)
                min_v = sv if min_v is None else min(min_v, sv)
            for af in staged.get("added_files") or []:
                if af.get("path"):
                    paths.add(str(af["path"]))
            for dv in staged.get("updated_dvs") or []:
                if dv.get("path"):
                    paths.add(str(dv["path"]))
        for tv in transfer_pins:
            min_v = tv if min_v is None else min(min_v, tv)
        return paths, min_v

    def set_tablet_format(self, tablet_name: str, target_format: str) -> dict[str, Any]:
        """Convert a single tablet between `legacy` and `v2` without losing rows or snapshots.

        - legacy -> v2: registers existing live Parquet files in place into `data_files`
          (zero Parquet rewrite; old `snapshots` / `segments` stay untouched).
        - v2 -> legacy: writes a clean new legacy base snapshot from the CURRENT live `v2`
          rows (preserving ALL post-migration inserts, updates, and deletes!).
        """
        tname = tablet_name.lower()
        target = target_format.lower()
        if target not in ("legacy", "v2"):
            raise ValueError(f"Unsupported storage format '{target_format}'")
        meta = self.engine.catalog.get_table(tname)
        if not meta:
            raise EngineError(f"Tablet '{tname}' not found on {self.node_id}")

        with self._tablet_op_lock(tname):
            with self._lock:
                if tname in self._reservations:
                    raise PermissionError(f"BUCKET_RESERVED: {tname} reserved by {self._reservations[tname]}")
                cur_fmt = self._formats.get(tname, "legacy")
                if cur_fmt == target:
                    return {
                        "status": f"ALREADY_{target.upper()}",
                        "node_id": self.node_id,
                        "tablet_name": tname,
                        "storage_format": cur_fmt,
                        "version": self.get_version(tname),
                    }

            if target == "v2":
                manifest = self.engine._get_live_manifest(tname)
                added_files: list[dict[str, Any]] = []
                dv_items: list[tuple[int, set[int]]] = []
                for idx, (seg, deleted_rows) in enumerate(manifest):
                    if seg.segment_id < 0:
                        continue
                    role = "base" if seg.is_base else "delta"
                    added_files.append(
                        {
                            "path": seg.path,
                            "row_count": seg.row_count,
                            "size_bytes": seg.size_bytes,
                            "min_max": seg.min_max,
                            "null_counts": {},
                            "is_base": seg.is_base,
                            "file_role": role,
                        }
                    )
                    if deleted_rows:
                        dv_items.append((idx, set(deleted_rows)))
                # If legacy table had an inline single-file snapshot with no segments row, register it.
                if not added_files and meta.current_snapshot_id > 0:
                    snap = self.engine.catalog.get_snapshot(tname, meta.current_snapshot_id)
                    if snap and snap.parquet_path:
                        added_files.append(
                            {
                                "path": snap.parquet_path,
                                "row_count": snap.row_count,
                                "size_bytes": snap.size_bytes,
                                "min_max": {},
                                "null_counts": {},
                                "is_base": True,
                                "file_role": "base",
                            }
                        )
                # Ensure any prior v2 live files are retired cleanly if re-migrating after a rollback.
                prev_v, prev_live = self.v2_store.catalog.get_live_files_at_version(tname)
                removed_ids = [f.file_id for f in prev_live]
                exp_dvs = {f.file_id: f.dv_id for f in prev_live}
                cres = self.v2_store.catalog.commit_version(
                    table_name=tname,
                    operation="MIGRATE_TO_V2",
                    added_files=added_files,
                    removed_file_ids=removed_ids,
                    expected_dv_ids=exp_dvs,
                    summary={"migrated_files": len(added_files), "from_format": "legacy"},
                )
                # Attach any non-empty legacy delete vectors as immutable Roaring DVs.
                if dv_items:
                    upd_dvs = []
                    dv_exp: dict[int, int | None] = {}
                    for idx, del_set in dv_items:
                        fid = cres.added_file_ids[idx]
                        dv_path, dv_cnt, dv_sz = self.engine.storage.write_delvec_roaring(tname, fid, del_set, fsync=True)
                        self.v2_store.bytes_written_dv += dv_sz
                        upd_dvs.append({"file_id": fid, "path": dv_path, "deleted_count": dv_cnt})
                        dv_exp[fid] = None
                    self.v2_store.catalog.commit_version(
                        table_name=tname,
                        operation="MIGRATE_DVS",
                        updated_dvs=upd_dvs,
                        expected_dv_ids=dv_exp,
                        summary={"dv_files": len(upd_dvs)},
                    )
                self.v2_store.invalidate_pk_index(tname)
                bv, lf = self.v2_store.catalog.get_live_files_at_version(tname)
                if bv > 0:
                    self.v2_store._ensure_pk_index(tname, bv, lf, reason="migrate_to_v2")
                row_count = sum(f.row_count - f.deleted_count for f in lf)
                with self._lock:
                    self._formats[tname] = "v2"
                    self._save_formats()
                return {
                    "status": "MIGRATED",
                    "node_id": self.node_id,
                    "tablet_name": tname,
                    "storage_format": "v2",
                    "files_registered": len(added_files),
                    "dvs_migrated": len(dv_items),
                    "row_count": max(row_count, 0),
                    "version": self.get_version(tname),
                }

            # Rollback: v2 -> legacy WITHOUT losing any writes made while on v2!
            _, live_tbl = self.v2_store.read_table(tname)
            rel_path, rows, size = self.engine.storage.write_snapshot(tname, live_tbl, "ROLLBACK_BASE", fsync=True)
            seg = self.engine.catalog.add_segment(
                tname, rel_path, rows, size, compute_zone_maps(live_tbl), is_base=True
            )
            self.engine.catalog.record_snapshot(
                tname,
                "ROLLBACK_TO_LEGACY",
                rel_path,
                rows,
                size,
                summary={"from_format": "v2", "rows": rows},
                manifest=[(seg.segment_id, set())],
            )
            self.engine._delvecs[seg.segment_id] = set()
            self.engine._pk_indexes.pop(tname, None)
            self.v2_store.invalidate_pk_index(tname)
            with self._lock:
                self._formats[tname] = "legacy"
                self._save_formats()
            return {
                "status": "ROLLED_BACK",
                "node_id": self.node_id,
                "tablet_name": tname,
                "storage_format": "legacy",
                "row_count": rows,
                "version": self.get_version(tname),
            }

    def run_gc(self, tablets: list[str] | None = None, config: Any | None = None, now_ts: float | None = None) -> list[dict[str, Any]]:
        """Run safe GC on v2 tablets, protecting retained snapshots, readers, transfers, and pending txns."""
        targets = [t.lower() for t in tablets] if tablets else [t.name for t in self.engine.catalog.list_tables()]
        results: list[dict[str, Any]] = []
        for tname in targets:
            if not self.is_v2(tname) or not self.engine.catalog.get_table(tname):
                continue
            lk = self._tablet_op_lock(tname)
            with lk:
                protected_paths, min_prot_v = self._protected_for_gc(tname)
                results.append(
                    run_gc_for_table(
                        self.v2_store.catalog,
                        self.engine.storage,
                        tname,
                        config=config or self.v2_store.config,
                        now_ts=now_ts,
                        protected_paths=protected_paths,
                        min_protected_version=min_prot_v,
                    )
                )
        return results

    def _background_compaction_loop(self) -> None:
        """Independently compact hot delta segments and run safe GC on this BE."""
        while not self._stop_event.wait(10.0):
            try:
                for tbl in self.engine.catalog.list_tables():
                    lk = self._tablet_op_lock(tbl.name)
                    if not lk.acquire(blocking=False):
                        continue
                    try:
                        with self._lock:
                            reserved = tbl.name in self._reservations
                        if self.is_v2(tbl.name):
                            if not reserved and self.v2_store.needs_compaction(tbl.name):
                                self.v2_store.compact(tbl.name, mode="auto", allow_lock_fallback=True)
                            protected_paths, min_prot_v = self._protected_for_gc(tbl.name)
                            run_gc_for_table(
                                self.v2_store.catalog,
                                self.engine.storage,
                                tbl.name,
                                config=self.v2_store.config,
                                protected_paths=protected_paths,
                                min_protected_version=min_prot_v,
                            )
                            continue
                        if reserved:
                            continue
                        manifest = self.engine._get_live_manifest(tbl.name)
                        real_segs = [s for s, _ in manifest if s.segment_id > 0]
                        total_rows = sum(s.row_count for s in real_segs)
                        total_del = sum(len(d) for _, d in manifest)
                        ratio = (total_del / total_rows) if total_rows else 0.0
                        if len(real_segs) >= self.engine.compact_min_segments or (
                            total_rows > 0 and ratio >= self.engine.compact_delete_ratio
                        ):
                            self.engine.compact_table(tbl.name)
                    finally:
                        lk.release()
            except Exception:
                continue

    def tablet_health(self) -> list[dict[str, Any]]:
        out = []
        for t in self.engine.catalog.list_tables():
            if self.is_v2(t.name):
                _, files = self.v2_store.catalog.get_live_files_at_version(t.name)
                total_rows = sum(f.row_count for f in files)
                del_rows = sum(f.deleted_count for f in files)
                out.append(
                    {
                        "tablet_name": t.name,
                        "storage_format": "v2",
                        "version": self.get_version(t.name),
                        "row_count": max(total_rows - del_rows, 0),
                        "segment_count": len(files),
                        "deleted_rows": del_rows,
                        "delete_ratio": round(del_rows / total_rows, 4) if total_rows else 0.0,
                        "size_bytes": sum(f.size_bytes for f in files),
                    }
                )
                continue
            manifest = self.engine._get_live_manifest(t.name)
            total_rows = sum(s.row_count for s, _ in manifest)
            del_rows = sum(len(d) for _, d in manifest)
            out.append(
                {
                    "tablet_name": t.name,
                    "storage_format": "legacy",
                    "version": self.get_version(t.name),
                    "row_count": t.row_count,
                    "segment_count": len(manifest),
                    "deleted_rows": del_rows,
                    "delete_ratio": round(del_rows / total_rows, 4) if total_rows else 0.0,
                    "size_bytes": t.size_bytes,
                }
            )
        return out

    def ensure_tablet(self, req: EnsureTabletRequest) -> dict[str, Any]:
        tname = req.tablet_name.lower()
        fmt = "v2" if req.storage_format == "v2" else "legacy"
        existing = self.engine.catalog.get_table(tname)
        if existing is not None:
            return {"tablet_name": tname, "version": self.get_version(tname), "existed": True, "storage_format": self._formats.get(tname, "legacy")}
        cols_sql = ", ".join(f"{c['name']} {c['type']}" for c in req.columns)
        clauses = [f"CREATE TABLE IF NOT EXISTS {tname} ({cols_sql})"]
        if req.primary_key:
            clauses.append(f"PRIMARY KEY ({req.primary_key})")
        if req.partition_by:
            clauses.append(f"PARTITION BY ({req.partition_by})")
        self.engine.execute(" ".join(clauses), use_cache=False)
        with self._lock:
            self._formats[tname] = fmt
            self._save_formats()
            if fmt == "v2":
                # Commit initial empty v1 row into interval metadata.
                self.v2_store.catalog.commit_version(tname, "CREATE", added_files=[], summary={"storage_format": "v2"})
            self.set_version(tname, 1)
        return {"tablet_name": tname, "version": 1, "existed": False, "storage_format": fmt}

    def _stage_v2_files(self, req: PrepareTxnRequest) -> dict[str, Any]:
        """PREPARE phase for v2 tablets: write & fsync all Parquet + Roaring DV files BEFORE acking."""
        tname = req.tablet_name.lower()
        op = req.operation.upper()
        meta = self.engine.catalog.get_table(tname)
        assert meta is not None
        schema = build_arrow_schema(meta.columns)
        base_v, live_files = self.v2_store.catalog.get_live_files_at_version(tname)
        added_files: list[dict[str, Any]] = []
        removed_file_ids: list[int] = []
        updated_dvs: list[dict[str, Any]] = []
        expected_dv_ids: dict[int, int | None] = {}
        rows_affected = 0
        require_base_version: int | None = None
        pk_added_keys: list[Any] = []
        pk_deleted_keys: list[Any] = []

        if op in ("INSERT", "REPLACE"):
            cols: dict[str, list[Any]] = {f.name: [] for f in schema}
            for rec in req.rows:
                low = {k.lower(): v for k, v in rec.items()}
                for f in schema:
                    cols[f.name].append(coerce_value(low.get(f.name), f.type) if f.name in low else None)
            raw_tbl = pa.table(cols, schema=schema)
            if meta.primary_key and raw_tbl.num_rows > 0:
                pks = raw_tbl[meta.primary_key].to_pylist()
                last_pos = {pk_v: i for i, pk_v in enumerate(pks)}
                if len(last_pos) < len(pks):
                    raw_tbl = raw_tbl.take(pa.array(sorted(last_pos.values()), type=pa.int64()))
            delta_tbl = _sort_by_pk(raw_tbl, meta.primary_key)
            if op == "REPLACE":
                for f in live_files:
                    removed_file_ids.append(f.file_id)
                    expected_dv_ids[f.file_id] = f.dv_id
            elif meta.primary_key and delta_tbl.num_rows > 0:
                require_base_version = base_v
                pk_idx = self.v2_store._ensure_pk_index(tname, base_v, live_files)
                files_by_id = {f.file_id: f for f in live_files}
                touched: dict[int, set[int]] = {}
                for pk_v in delta_tbl[meta.primary_key].to_pylist():
                    hit = pk_idx.get(pk_v)
                    if hit and hit[0] in files_by_id:
                        touched.setdefault(hit[0], set()).add(hit[1])
                for fid, del_pos in touched.items():
                    fmeta = files_by_id[fid]
                    bm = self.v2_store._load_dv(fmeta)
                    bm.update(del_pos)
                    dv_path, dv_cnt, dv_sz = self.engine.storage.write_delvec_roaring(tname, fid, bm, fsync=True)
                    self.v2_store.bytes_written_dv += dv_sz
                    expected_dv_ids[fid] = fmeta.dv_id
                    updated_dvs.append({"file_id": fid, "expected_dv_id": fmeta.dv_id, "path": dv_path, "deleted_count": dv_cnt})
            if delta_tbl.num_rows > 0 or op == "REPLACE":
                d_path, d_rows, d_size = self.engine.storage.write_snapshot(tname, delta_tbl, "DELTA", fsync=True)
                self.v2_store.bytes_written_parquet += d_size
                role = "base" if op == "REPLACE" else "delta"
                added_files.append({
                    "path": d_path, "row_count": d_rows, "size_bytes": d_size,
                    "min_max": compute_zone_maps(delta_tbl), "null_counts": compute_null_counts(delta_tbl),
                    "is_base": role == "base",
                    "file_role": role,
                })
                if meta.primary_key and d_rows > 0:
                    pk_added_keys = delta_tbl[meta.primary_key].to_pylist()
                rows_affected = d_rows
        elif op in ("UPDATE", "DELETE"):
            sql = req.sql or ""
            stmt = parse_sql(sql)
            assert isinstance(stmt, (UpdateStmt, DeleteStmt))
            updated_parts: list[pa.Table] = []
            single_pk_update = (
                op == "UPDATE"
                and meta.primary_key is not None
                and len(stmt.where) == 1
                and stmt.where[0].op == "="
                and stmt.where[0].column.lower() == meta.primary_key
            )
            if single_pk_update:
                assert isinstance(stmt, UpdateStmt)
                pk_col = meta.primary_key
                target_pk = coerce_value(stmt.where[0].value, schema.field(pk_col).type)
                pk_idx = self.v2_store._ensure_pk_index(tname, base_v, live_files, reason="be_stage_pk_update")
                hit = pk_idx.get(target_pk)
                if hit is not None:
                    files_by_id = {f.file_id: f for f in live_files}
                    f = files_by_id.get(hit[0])
                    if f is not None:
                        bm = self.v2_store._load_dv(f) if f.deleted_count > 0 else BitMap()
                        if hit[1] not in bm:
                            bm.add(hit[1])
                            dv_path, dv_cnt, dv_sz = self.engine.storage.write_delvec_roaring(tname, f.file_id, bm, fsync=True)
                            self.v2_store.bytes_written_dv += dv_sz
                            expected_dv_ids[f.file_id] = f.dv_id
                            updated_dvs.append({"file_id": f.file_id, "expected_dv_id": f.dv_id, "path": dv_path, "deleted_count": dv_cnt})
                            rows_affected = 1
                            sub = self.engine.storage.read_row_at(f.path, hit[1])
                            new_cols = {
                                field.name: (
                                    pa.array([coerce_value(stmt.assignments[field.name], field.type)], type=field.type)
                                    if field.name in stmt.assignments
                                    else sub[field.name]
                                )
                                for field in schema
                            }
                            updated_parts.append(pa.table(new_cols, schema=schema))
            else:
                for f in live_files:
                    if f.row_count == 0:
                        continue
                    tbl = self.engine.storage.read_snapshot(f.path)
                    match_mask = _predicate_mask(tbl, stmt.where).to_pylist()
                    bm = self.v2_store._load_dv(f) if f.deleted_count > 0 else BitMap()
                    hits = [i for i, m in enumerate(match_mask) if m and i not in bm]
                    if not hits:
                        continue
                    bm.update(hits)
                    dv_path, dv_cnt, dv_sz = self.engine.storage.write_delvec_roaring(tname, f.file_id, bm, fsync=True)
                    self.v2_store.bytes_written_dv += dv_sz
                    expected_dv_ids[f.file_id] = f.dv_id
                    updated_dvs.append({"file_id": f.file_id, "expected_dv_id": f.dv_id, "path": dv_path, "deleted_count": dv_cnt})
                    rows_affected += len(hits)
                    if op == "DELETE" and meta.primary_key:
                        pks_col = tbl[meta.primary_key].to_pylist()
                        pk_deleted_keys.extend(pks_col[i] for i in hits)
                    if op == "UPDATE":
                        assert isinstance(stmt, UpdateStmt)
                        sub = tbl.take(pa.array(hits, type=pa.int64()))
                        new_cols = {
                            field.name: (
                                pa.array([coerce_value(stmt.assignments[field.name], field.type)] * sub.num_rows, type=field.type)
                                if field.name in stmt.assignments
                                else sub[field.name]
                            )
                            for field in schema
                        }
                        updated_parts.append(pa.table(new_cols, schema=schema))
            if op == "UPDATE" and updated_parts:
                delta_tbl = _sort_by_pk(pa.concat_tables(updated_parts), meta.primary_key)
                d_path, d_rows, d_size = self.engine.storage.write_snapshot(tname, delta_tbl, "UPDATE_DELTA", fsync=True)
                self.v2_store.bytes_written_parquet += d_size
                added_files.append({
                    "path": d_path, "row_count": d_rows, "size_bytes": d_size,
                    "min_max": compute_zone_maps(delta_tbl), "null_counts": compute_null_counts(delta_tbl),
                    "is_base": False,
                    "file_role": "delta",
                })
                if meta.primary_key and d_rows > 0:
                    pk_added_keys = delta_tbl[meta.primary_key].to_pylist()
        # Final directory fsync ensures staged Parquet & Roaring files survive a crash before ACK.
        _fsync_dir(self.engine.storage._table_dir(tname))
        return {
            "added_files": added_files,
            "removed_file_ids": removed_file_ids,
            "updated_dvs": updated_dvs,
            "expected_dv_ids": {str(k): v for k, v in expected_dv_ids.items()},
            "base_version": require_base_version,
            "rows_affected": rows_affected,
            "staged_from_version": base_v,
            "pk_added_keys": pk_added_keys,
            "pk_deleted_keys": pk_deleted_keys,
        }

    def prepare_txn(self, req: PrepareTxnRequest) -> dict[str, Any]:
        tname = req.tablet_name.lower()
        if not self.engine.catalog.get_table(tname):
            raise EngineError(f"Tablet '{tname}' not found on {self.node_id}")
        # Wait for any in-flight local compaction on this tablet to finish BEFORE reading
        # base_v and acquiring the durable reservation.
        with self._tablet_op_lock(tname):
            with self._lock:
                if req.txn_id in self._aborted_txns:
                    raise EngineError(f"Txn '{req.txn_id}' already aborted on {self.node_id}")
                if req.txn_id in self._applied_txns:
                    return {"status": "ALREADY_COMMITTED", "node_id": self.node_id, "txn_id": req.txn_id, "tablet_name": tname}
                holder = self._reservations.get(tname)
                if holder is not None and holder != req.txn_id:
                    raise PermissionError(f"BUCKET_RESERVED: {tname} reserved by {holder} on {self.node_id}")
                self._reservations[tname] = req.txn_id
                self._save_reservations()
            try:
                payload = req.model_dump()
                if self.is_v2(tname):
                    payload["v2_staged"] = self._stage_v2_files(req)
                txn_file = self._pending_dir / f"{req.txn_id}.json"
                self._fsync_write(txn_file, json.dumps(payload))
                with self._lock:
                    self._pending_txns[req.txn_id] = payload
            except Exception:
                with self._lock:
                    if self._reservations.get(tname) == req.txn_id:
                        self._reservations.pop(tname, None)
                        self._save_reservations()
                raise
        return {
            "status": "PREPARED",
            "node_id": self.node_id,
            "txn_id": req.txn_id,
            "tablet_name": tname,
            "storage_format": self._formats.get(tname, "legacy"),
        }

    def commit_txn(self, txn_id: str) -> dict[str, Any]:
        with self._lock:
            # Idempotency: FE restart recovery may replay commit for an already-applied txn.
            if txn_id in self._applied_txns:
                return {**self._applied_txns[txn_id], "status": "ALREADY_COMMITTED"}
            if txn_id in self._aborted_txns:
                raise EngineError(f"Cannot commit aborted txn '{txn_id}' on {self.node_id}")
            payload = self._pending_txns.pop(txn_id, None)
        txn_file = self._pending_dir / f"{txn_id}.json"
        if payload is None and txn_file.exists():
            payload = json.loads(txn_file.read_text(encoding="utf-8"))
        if payload is None:
            raise EngineError(f"Unknown prepared txn '{txn_id}' on {self.node_id}")

        tname = payload["tablet_name"].lower()
        op = payload["operation"].upper()
        stats: dict[str, Any] = {}

        if self.is_v2(tname):
            staged = payload.get("v2_staged") or {}
            exp_dvs = {int(k): v for k, v in staged.get("expected_dv_ids", {}).items()}
            # With the durable per-bucket reservation held since PREPARE, a FE-committed
            # txn MUST commit cleanly here without hitting an OCC conflict.
            cres = self.v2_store.catalog.commit_version(
                table_name=tname,
                operation=op,
                added_files=staged.get("added_files", []),
                removed_file_ids=staged.get("removed_file_ids", []),
                updated_dvs=staged.get("updated_dvs", []),
                expected_dv_ids=exp_dvs,
                base_version=staged.get("base_version"),
                request_id=txn_id,
                summary={"txn_id": txn_id, "fe_target_version": payload.get("target_version")},
            )
            rows_affected = int(staged.get("rows_affected", 0))
            staged_from_v = staged.get("staged_from_version")
            pk_added = staged.get("pk_added_keys") or []
            pk_deleted = staged.get("pk_deleted_keys") or []
            with self.v2_store._idx_lock:
                cur_cached = self.v2_store._pk_indexes.get(tname)
                if op == "REPLACE":
                    new_fid = cres.added_file_ids[0] if cres.added_file_ids else None
                    if new_fid is not None:
                        self.v2_store._pk_indexes[tname] = {k: (new_fid, i) for i, k in enumerate(pk_added)}
                    else:
                        self.v2_store._pk_indexes[tname] = {}
                    self.v2_store._pk_versions[tname] = cres.version
                elif cur_cached is not None and self.v2_store._pk_versions.get(tname) == staged_from_v:
                    for k in pk_deleted:
                        cur_cached.pop(k, None)
                    if cres.added_file_ids and pk_added:
                        new_fid = cres.added_file_ids[0]
                        for i, k in enumerate(pk_added):
                            cur_cached[k] = (new_fid, i)
                    self.v2_store._pk_versions[tname] = cres.version
                else:
                    # Version mismatch only -> fall back to full rebuild safely.
                    self.v2_store._pk_indexes.pop(tname, None)
                    self.v2_store._pk_versions.pop(tname, None)
            if tname not in self.v2_store._pk_indexes:
                _bv, _lf = self.v2_store.catalog.get_live_files_at_version(tname)
                if _bv > 0:
                    self.v2_store._ensure_pk_index(tname, _bv, _lf)
            stats = {"v2_version": cres.version, "deduplicated": cres.deduplicated}
        elif op == "INSERT":
            stats = self.engine.bulk_load_rows(tname, payload["rows"], operation="INSERT")
            rows_affected = int(stats.get("rows_loaded", len(payload["rows"])))
        elif op == "REPLACE":
            meta = self.engine.catalog.get_table(tname)
            assert meta is not None
            col_types = [(c.name, c.type) for c in meta.columns]
            pk = meta.primary_key
            self.engine.execute(f"DROP TABLE {tname}", use_cache=False)
            self.ensure_tablet(
                EnsureTabletRequest(
                    tablet_name=tname,
                    columns=[{"name": n, "type": t} for n, t in col_types],
                    primary_key=pk,
                )
            )
            stats = self.engine.bulk_load_rows(tname, payload["rows"], operation="SEED") if payload["rows"] else {"rows_loaded": 0}
            rows_affected = int(stats.get("rows_loaded", 0))
        elif op in ("UPDATE", "DELETE"):
            sql = payload.get("sql")
            if not sql:
                raise EngineError(f"Missing SQL for {op} txn '{txn_id}'")
            res = self.engine.execute(sql, use_cache=False)
            stats = res.storage_stats
            rows_affected = res.row_count
        else:
            raise EngineError(f"Unsupported txn operation '{op}'")

        with self._lock:
            cur_v = self.get_version(tname)
            next_v = payload.get("target_version") or (cur_v + 1)
            new_v = max(cur_v + 1, int(next_v))
            self.set_version(tname, new_v)
            result = {
                "status": "COMMITTED",
                "node_id": self.node_id,
                "txn_id": txn_id,
                "tablet_name": tname,
                "version": new_v,
                "rows_affected": rows_affected,
                "storage_stats": stats,
            }
            self._applied_txns[txn_id] = result
            self._save_applied()
            if self._reservations.get(tname) == txn_id:
                self._reservations.pop(tname, None)
                self._save_reservations()

        if txn_file.exists():
            txn_file.unlink()

        return result

    def abort_txn(self, txn_id: str) -> dict[str, Any]:
        with self._lock:
            if txn_id in self._applied_txns:
                return {"status": "ALREADY_COMMITTED", "node_id": self.node_id, "txn_id": txn_id}
            self._pending_txns.pop(txn_id, None)
            self._aborted_txns.add(txn_id)
            self._save_aborted()
            # Release any reservation held by this aborted txn.
            released = [tb for tb, h in self._reservations.items() if h == txn_id]
            for tb in released:
                self._reservations.pop(tb, None)
            if released:
                self._save_reservations()
        txn_file = self._pending_dir / f"{txn_id}.json"
        if txn_file.exists():
            txn_file.unlink()
        return {"status": "ABORTED", "node_id": self.node_id, "txn_id": txn_id}

    def tablet_checksum(self, tablet_name: str) -> dict[str, Any]:
        tname = tablet_name.lower()
        meta = self.engine.catalog.get_table(tname)
        if not meta:
            raise EngineError(f"Tablet '{tname}' not found on {self.node_id}")
        tbl = self._read_tablet_arrow(tname)
        rows = tbl.to_pylist()
        if meta.primary_key:
            rows.sort(key=lambda r: str(r.get(meta.primary_key, "")))
        else:
            rows.sort(key=lambda r: json.dumps(r, sort_keys=True))
        canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        return {
            "node_id": self.node_id,
            "tablet_name": tname,
            "version": self.get_version(tname),
            "row_count": len(rows),
            "checksum_sha256": digest,
        }

    def execute_fragment(self, req: FragmentRequest) -> tuple[bytes, dict[str, str]]:
        t0 = time.perf_counter()
        self.active_queries += 1
        try:
            # Strict freshness guard: never serve a stale replica if FE requests version >= V.
            for tname, req_v in (req.min_versions or {}).items():
                local_v = self.get_version(tname)
                if local_v < int(req_v):
                    raise PermissionError(
                        f"STALE_REPLICA: {self.node_id} has {tname} at v{local_v} < required v{req_v}"
                    )

            stmt = parse_sql(req.sql)
            if not isinstance(stmt, SelectStmt):
                raise EngineError("Fragment RPC supports SELECT statements only")
            if stmt.version_as_of is not None:
                raise EngineError("VERSION AS OF is not supported in cluster mode")

            # Read requested local shard tablets with zone-map pruning + delvec masking.
            parts: list[pa.Table] = []
            storage_stats: dict[str, int] = {}
            pushdown = [p for p in stmt.where if "." not in p.column] if stmt.join is None else [
                Predicate(
                    column=_strip_alias(p.column),
                    op=p.op,
                    value=p.value,
                )
                for p in stmt.where
                if p.column.lower().startswith(f"{(stmt.table_alias or stmt.table).lower()}.")
                or "." not in p.column
            ]
            # Only pass predicates whose bare column exists on the shard table.
            if req.tablets:
                first_meta = self.engine.catalog.get_table(req.tablets[0])
                valid_cols = {c.name.lower() for c in first_meta.columns} if first_meta else set()
                pushdown = [p for p in pushdown if p.column.lower() in valid_cols]

            scan_cols: list[str] | None = None
            if stmt.join is None and not any(i.kind == "star" for i in stmt.items):
                needed: set[str] = set()
                for i in stmt.items:
                    if i.column and i.column != "*":
                        needed.add(_strip_alias(i.column))
                for g in stmt.group_by:
                    needed.add(_strip_alias(g))
                for p in stmt.where:
                    needed.add(_strip_alias(p.column))
                for o in stmt.order_by:
                    col = _strip_alias(o.column)
                    if col in (valid_cols if req.tablets else set()):
                        needed.add(col)
                scan_cols = sorted(needed & valid_cols) if needed else None

            served_tablets: list[str] = []
            for tname in req.tablets:
                if not self.engine.catalog.get_table(tname):
                    continue
                tbl = self._read_tablet_arrow(
                    tname,
                    columns=scan_cols if stmt.join is None else None,
                    filters=pushdown,
                    stats_out=storage_stats,
                )
                served_tablets.append(tname)
                if tbl.num_rows > 0 or not parts:
                    parts.append(tbl)

            if not parts:
                raise EngineError(f"No requested tablets {req.tablets} found on {self.node_id}")
            table = pa.concat_tables(parts) if len(parts) > 1 else parts[0]

            # Broadcast join executes locally on each BE against its local `<dim>__dim` copy.
            if stmt.join is not None and req.broadcast_dim_tablet:
                dim_tbl = self._read_tablet_arrow(req.broadcast_dim_tablet, stats_out=storage_stats)
                table = self.engine._execute_join(table, dim_tbl, stmt)
                table = _apply_predicates_arrow(table, stmt.where)

            partial_specs: list[dict[str, str]] = []
            if req.partial_agg:
                table, partial_specs = _partial_agg_arrow(table, stmt)
            elif stmt.join is None and stmt.where:
                # Apply any predicates not pushed down into Parquet.
                table = _apply_predicates_arrow(table, stmt.where)
                if not any(i.kind == "star" for i in stmt.items) and not stmt.group_by:
                    table = self.engine._execute_project(table, stmt)
                # Push local Top-N sort/limit when feasible to minimize IPC transfer.
                if stmt.order_by and stmt.limit is not None and not stmt.group_by:
                    try:
                        table = self.engine._apply_order_and_limit(table, stmt)
                    except EngineError:
                        pass
            elif not any(i.kind == "star" for i in stmt.items) and not stmt.group_by:
                table = self.engine._execute_project(table, stmt)

            ipc_bytes = table_to_ipc_bytes(table)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            self.fragments_served += 1
            self.bytes_sent += len(ipc_bytes)

            headers = {
                "X-Node-Id": self.node_id,
                "X-Tablets": ",".join(served_tablets),
                "X-Rows": str(table.num_rows),
                "X-Bytes": str(len(ipc_bytes)),
                "X-Elapsed-Ms": str(elapsed_ms),
                "X-Pruned-Segments": str(storage_stats.get("segments_pruned", storage_stats.get("files_pruned", 0))),
                "X-Scanned-Segments": str(storage_stats.get("segments_scanned", storage_stats.get("files_scanned", 0))),
                "X-Masked-Rows": str(storage_stats.get("deleted_rows_masked", 0)),
                "X-Partial-Specs": json.dumps(partial_specs),
            }
            return ipc_bytes, headers
        finally:
            self.active_queries = max(0, self.active_queries - 1)


def create_be_app(node_id: str, port: int, data_dir: Path) -> FastAPI:
    state = BEWorkerState(node_id=node_id, port=port, data_dir=data_dir)
    app = FastAPI(title=f"NovaLake BE Worker ({node_id})", version="1.0.0")

    @app.get("/rpc/heartbeat")
    def heartbeat() -> dict[str, Any]:
        return {
            "node_id": state.node_id,
            "status": "ALIVE",
            "ready": state.ready,
            "port": state.port,
            "uptime_seconds": round(time.time() - state.started_at, 1),
            "tablet_count": len(state.engine.catalog.list_tables()),
            "tablet_versions": dict(state._versions),
            "tablet_formats": dict(state._formats),
            "pk_index_memory_bytes": state.pk_index_memory_bytes(),
            "storage_bytes": state.engine.storage.total_storage_bytes(),
            "compaction_runs": state.engine.compaction_runs + state.v2_store.compaction_runs,
            "v2_minor_compactions": state.v2_store.minor_compactions,
            "v2_major_compactions": state.v2_store.major_compactions,
            "v2_base_rewrites": state.v2_store.base_rewrites,
            "v2_bytes_written": state.v2_store.bytes_written_summary(),
            "v2_pk_rebuilds": len(state.v2_store.pk_rebuild_log),
            "reservations": dict(state._reservations),
            "active_queries": state.active_queries,
            "fragments_served": state.fragments_served,
            "bytes_sent": state.bytes_sent,
        }

    @app.get("/rpc/stats")
    def stats() -> dict[str, Any]:
        return {
            "node_id": state.node_id,
            "engine": state.engine.engine_stats(),
            "tablets": state.tablet_health(),
            "fragments_served": state.fragments_served,
            "bytes_sent": state.bytes_sent,
            "v2_bytes_written": state.v2_store.bytes_written_summary(),
            "v2_minor_compactions": state.v2_store.minor_compactions,
            "v2_major_compactions": state.v2_store.major_compactions,
            "v2_base_rewrites": state.v2_store.base_rewrites,
            "v2_pk_rebuild_log": list(state.v2_store.pk_rebuild_log),
            "reservations": dict(state._reservations),
        }

    @app.get("/rpc/tablet/reservation/{tablet_name}")
    def tablet_reservation(tablet_name: str) -> dict[str, Any]:
        tname = tablet_name.lower()
        with state._lock:
            return {"node_id": state.node_id, "tablet_name": tname, "txn_id": state._reservations.get(tname)}

    @app.post("/rpc/tablet/gc")
    def gc_tablets(req: CompactRequest) -> dict[str, Any]:
        results = state.run_gc(req.tablets or None)
        return {"node_id": state.node_id, "gc": results, "storage_bytes": state.engine.storage.total_storage_bytes()}

    @app.get("/rpc/tablet/format/{tablet_name}")
    def get_tablet_format(tablet_name: str) -> dict[str, Any]:
        tname = tablet_name.lower()
        return {"node_id": state.node_id, "tablet_name": tname, "storage_format": state._formats.get(tname, "legacy")}

    @app.post("/rpc/tablet/format")
    def set_tablet_format(req: SetFormatRequest) -> dict[str, Any]:
        try:
            return state.set_tablet_format(req.tablet_name, req.target_format)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (EngineError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/rpc/tablet/ensure")
    def ensure_tablet(req: EnsureTabletRequest) -> dict[str, Any]:
        try:
            return state.ensure_tablet(req)
        except (EngineError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/rpc/txn/prepare")
    def prepare_txn(req: PrepareTxnRequest) -> dict[str, Any]:
        try:
            return state.prepare_txn(req)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (EngineError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/rpc/txn/commit")
    def commit_txn(req: CommitTxnRequest) -> dict[str, Any]:
        try:
            return state.commit_txn(req.txn_id)
        except (EngineError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/rpc/txn/abort")
    def abort_txn(req: CommitTxnRequest) -> dict[str, Any]:
        return state.abort_txn(req.txn_id)

    @app.post("/rpc/fragment/execute")
    def execute_fragment(req: FragmentRequest) -> Response:
        try:
            payload, headers = state.execute_fragment(req)
            return Response(content=payload, media_type=ARROW_IPC_MEDIA_TYPE, headers=headers)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (EngineError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/rpc/tablet/checksum/{tablet_name}")
    def tablet_checksum(tablet_name: str) -> dict[str, Any]:
        try:
            return state.tablet_checksum(tablet_name)
        except (EngineError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/rpc/tablet/compact")
    def compact_tablets(req: CompactRequest) -> dict[str, Any]:
        targets = req.tablets or [t.name for t in state.engine.catalog.list_tables()]
        results = []
        for tname in targets:
            with state._tablet_op_lock(tname):
                with state._lock:
                    if tname in state._reservations:
                        results.append({"table": tname, "skipped": True, "reason": f"reserved_by_{state._reservations[tname]}"})
                        continue
                if state.engine.catalog.get_table(tname):
                    if state.is_v2(tname):
                        results.append(state.v2_store.compact(tname, mode="all", allow_lock_fallback=True))
                    else:
                        results.append(state.engine.compact_table(tname))
        return {"node_id": state.node_id, "compacted": results}

    @app.get("/rpc/tablet/version/{tablet_name}")
    def tablet_version(tablet_name: str) -> dict[str, Any]:
        return {"node_id": state.node_id, "tablet_name": tablet_name.lower(), "version": state.get_version(tablet_name)}

    @app.get("/rpc/tablet/export/{tablet_name}")
    def export_tablet(tablet_name: str) -> Response:
        tname = tablet_name.lower()
        meta = state.engine.catalog.get_table(tname)
        if not meta:
            raise HTTPException(status_code=404, detail=f"Tablet '{tname}' not found")
        pin_id = f"export_{time.time_ns()}"
        pinned_v = state.v2_store.catalog.latest_version(tname) if state.is_v2(tname) else 0
        if pinned_v > 0:
            with state._lock:
                state._active_transfers[pin_id] = (tname, pinned_v)
            state.v2_store.catalog.register_reader(pin_id, tname, pinned_v)
        try:
            tbl = state._read_tablet_arrow(tname)
            payload = table_to_ipc_bytes(tbl)
            schema_json = json.dumps([{"name": c.name, "type": c.type} for c in meta.columns])
            return Response(
                content=payload,
                media_type=ARROW_IPC_MEDIA_TYPE,
                headers={
                    "X-Tablet-Name": tname,
                    "X-Tablet-Version": str(state.get_version(tname)),
                    "X-Tablet-Schema": schema_json,
                    "X-Primary-Key": meta.primary_key or "",
                    "X-Storage-Format": state._formats.get(tname, "legacy"),
                    "X-Rows": str(tbl.num_rows),
                },
            )
        finally:
            if pinned_v > 0:
                state.v2_store.catalog.release_reader(pin_id)
                with state._lock:
                    state._active_transfers.pop(pin_id, None)

    @app.post("/rpc/tablet/sync")
    async def sync_tablet(
        request: Request,
        tablet_name: str = Query(...),
        version: int = Query(...),
        primary_key: str = Query(default=""),
        schema_json: str = Query(...),
        storage_format: str = Query(default=""),
        resolved_txn_id: str = Query(default=""),
        resolved_txn_state: str = Query(default=""),
        resolved_txn_version: int = Query(default=0),
    ) -> dict[str, Any]:
        """Atomically replace local tablet contents from a surviving replica's IPC snapshot.

        Clears a held reservation ONLY after the FE log confirms the holding transaction
        is COMMITTED/APPLIED (and `version >= resolved_txn_version`) or ABORTED.
        """
        tname = tablet_name.lower()
        fmt = storage_format or state._formats.get(tname, "legacy")
        raw = await request.body()
        tbl = ipc_bytes_to_table(raw)
        col_defs = json.loads(schema_json)
        pk = primary_key or None
        with state._tablet_op_lock(tname), state._lock:
            holder = state._reservations.get(tname)
            clear_holder = False
            if holder is not None:
                r_state = resolved_txn_state.upper()
                if resolved_txn_id != holder or r_state not in ("COMMITTED", "APPLIED", "ABORTED"):
                    raise HTTPException(
                        status_code=409,
                        detail=f"RESERVATION_UNDECIDED: {tname} reserved by {holder}; FE must confirm COMMITTED or ABORTED before sync",
                    )
                if r_state in ("COMMITTED", "APPLIED") and int(version) < int(resolved_txn_version):
                    raise HTTPException(
                        status_code=409,
                        detail=f"SYNC_MISSING_COMMITTED_TXN: sync v{version} < committed {holder} v{resolved_txn_version}",
                    )
                clear_holder = True
            if state.engine.catalog.get_table(tname):
                state.engine.execute(f"DROP TABLE {tname}", use_cache=False)
            cols = [ColumnDef(name=c["name"], type=c["type"]) for c in col_defs]
            arrow_schema = build_arrow_schema(cols)
            state.engine.catalog.create_table(tname, cols, primary_key=pk)
            if tbl.num_rows == 0:
                tbl = pa.table({f.name: pa.array([], type=f.type) for f in arrow_schema}, schema=arrow_schema)
            state._formats[tname] = fmt
            state._save_formats()
            if fmt == "v2":
                sorted_tbl = _sort_by_pk(tbl, pk)
                rel_path, rows, size = state.engine.storage.write_snapshot(tname, sorted_tbl, "SYNC_BASE", fsync=True)
                state.v2_store.catalog.commit_version(
                    tname,
                    "SYNC",
                    added_files=[{
                        "path": rel_path, "row_count": rows, "size_bytes": size,
                        "min_max": compute_zone_maps(sorted_tbl), "null_counts": compute_null_counts(sorted_tbl),
                        "is_base": True,
                        "file_role": "base",
                    }],
                    summary={"synced_from_version": version},
                    primary_path=rel_path,
                )
                state.v2_store.invalidate_pk_index(tname)
                bv, lf = state.v2_store.catalog.get_live_files_at_version(tname)
                state.v2_store._ensure_pk_index(tname, bv, lf, reason="sync_tablet")
            else:
                rel_path, rows, size = state.engine.storage.write_snapshot(tname, tbl, "SYNC_BASE")
                seg = state.engine.catalog.add_segment(tname, rel_path, rows, size, compute_zone_maps(tbl), is_base=True)
                state.engine.catalog.record_snapshot(
                    tname, "SYNC", rel_path, rows, size,
                    summary={"synced_from_version": version},
                    manifest=[(seg.segment_id, set())],
                )
                state.engine._pk_indexes.pop(tname, None)
                state.engine._delvecs[seg.segment_id] = set()
            state.set_version(tname, version)
            if clear_holder and holder is not None:
                state._reservations.pop(tname, None)
                state._save_reservations()
                state._pending_txns.pop(holder, None)
                pfile = state._pending_dir / f"{holder}.json"
                if pfile.exists():
                    pfile.unlink()
                if resolved_txn_state.upper() == "ABORTED":
                    state._aborted_txns.add(holder)
                    state._save_aborted()
                else:
                    state._applied_txns[holder] = {
                        "status": "COMMITTED",
                        "node_id": state.node_id,
                        "txn_id": holder,
                        "tablet_name": tname,
                        "version": version,
                        "synced": True,
                    }
                    state._save_applied()
        return {"status": "SYNCED", "node_id": state.node_id, "tablet_name": tname, "version": version, "rows": rows, "storage_format": fmt}

    @app.on_event("shutdown")
    def _shutdown() -> None:
        state._stop_event.set()
        state.v2_store.close()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a NovaLake Core BE worker node.")
    parser.add_argument("--node-id", required=True, help="Worker ID (e.g., be1, be2, be3)")
    parser.add_argument("--port", type=int, required=True, help="HTTP RPC listen port")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP RPC listen host")
    parser.add_argument("--data-dir", required=True, help="Isolated storage dir for this BE")
    args = parser.parse_args()

    app = create_be_app(args.node_id, args.port, Path(args.data_dir))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
