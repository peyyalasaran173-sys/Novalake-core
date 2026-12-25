"""Vectorized Apache Arrow execution engine for NovaLake BE workers and single-node mode.

Storage Model (Step A Upgrade)
------------------------------
Instead of rewriting an entire table Parquet file on every mutation:
  - Every INSERT / UPSERT / UPDATE appends ONLY a **tiny immutable delta segment**.
  - An in-memory **Primary Key Index** (`pk_value -> (segment_id, row_index)`)
    tracks live row locations across active segments.
  - Superseded or deleted rows are masked in **Delete Vectors** (`delvec`) —
    compact integer row-index sets persisted per segment.
  - Every segment stores column **[min, max] Zone Maps** for scan pruning.
  - Every snapshot records a manifest (`snapshot_segments`) mapping
    `segment_id -> delvec` so historical `VERSION AS OF` time travel remains
    100% lossless even after incremental mutations and compaction!
  - **Threshold-Driven Compaction** (`COMPACT TABLE` or automatic background
    trigger when active segments >= 6 OR delete ratio >= 20%) merges live rows
    into one clean Snappy Parquet base segment.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from .cache import QueryCache
from .catalog import Catalog, ColumnDef, MVSpec
from .planner import _predicates_signature, _strip_alias, build_plan
from .segments import SegmentInfo, compute_zone_maps, segment_matches_predicates
from .sql_parser import (
    CompactStmt,
    CreateMVStmt,
    CreateTableStmt,
    DeleteStmt,
    DescribeStmt,
    DropMVStmt,
    DropTableStmt,
    ExplainStmt,
    InsertStmt,
    Predicate,
    RefreshMVStmt,
    SelectItem,
    SelectStmt,
    ShowStmt,
    UpdateStmt,
    parse_sql,
)
from .storage import ColumnarStorage, build_arrow_schema, coerce_value

COMPACT_MIN_SEGMENTS = 6
COMPACT_DELETE_RATIO = 0.20


class EngineError(RuntimeError):
    """Raised on semantic errors (unknown table, missing column, bad snapshot, etc.)."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    statement_type: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    mv_used: str | None = None
    explain_text: str | None = None
    plan: dict[str, Any] | None = None
    message: str | None = None
    storage_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "statement_type": self.statement_type,
            "timings_ms": self.timings_ms,
            "cache_hit": self.cache_hit,
            "mv_used": self.mv_used,
            "explain_text": self.explain_text,
            "plan": self.plan,
            "message": self.message,
            "storage_stats": self.storage_stats,
        }


def _to_parquet_filters(preds: list[Predicate]) -> list[tuple[str, str, Any]] | None:
    if not preds:
        return None
    out: list[tuple[str, str, Any]] = []
    for p in preds:
        op = "in" if p.op == "IN" else p.op
        out.append((p.column.lower(), op, p.value))
    return out


def _predicate_mask(table: pa.Table, preds: list[Predicate]) -> pa.Array:
    """Return a boolean Arrow mask for rows satisfying all `preds`."""
    if not preds or table.num_rows == 0:
        return pa.array([True] * table.num_rows, type=pa.bool_())
    mask: pa.Array | None = None
    col_names = {c.lower(): c for c in table.column_names}
    for p in preds:
        col_key = p.column.lower()
        if col_key not in col_names:
            col_key = _strip_alias(col_key)
        if col_key not in col_names:
            raise EngineError(f"Unknown column '{p.column}' in WHERE clause")
        arr = table[col_names[col_key]]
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
        elif p.op == "LIKE":
            pattern = str(p.value).replace("%", ".*").replace("_", ".")
            cur = pc.match_substring_regex(arr.cast(pa.string()), f"^{pattern}$", ignore_case=True)
        else:
            raise EngineError(f"Unsupported operator '{p.op}'")
        cur = pc.fill_null(cur, False)
        mask = cur if mask is None else pc.and_(mask, cur)
    return mask  # type: ignore[return-value]


def _apply_predicates_arrow(table: pa.Table, preds: list[Predicate]) -> pa.Table:
    if not preds or table.num_rows == 0:
        return table
    return table.filter(_predicate_mask(table, preds))


def _item_output_name(item: SelectItem) -> str:
    if item.alias:
        return item.alias.lower()
    if item.kind == "agg":
        target = "all" if item.column == "*" else _strip_alias(item.column or "")
        return f"{item.func.lower()}_{target}"
    return _strip_alias(item.column or "col")


class NovaLakeEngine:
    """High-level entry point coordinating catalog, delta storage, PK index, planner, and cache."""

    def __init__(
        self,
        data_dir: Path,
        cache_ttl: float = 60.0,
        auto_compact: bool = True,
        compact_min_segments: int = COMPACT_MIN_SEGMENTS,
        compact_delete_ratio: float = COMPACT_DELETE_RATIO,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.catalog = Catalog(self.data_dir / "catalog.db")
        self.storage = ColumnarStorage(self.data_dir)
        self.cache = QueryCache(max_entries=128, ttl_seconds=cache_ttl)
        self._write_lock = threading.Lock()
        self.auto_compact = auto_compact
        self.compact_min_segments = compact_min_segments
        self.compact_delete_ratio = compact_delete_ratio

        # In-memory Primary Key indexes: table_name -> {pk_val: (segment_id, row_idx)}.
        self._pk_indexes: dict[str, dict[Any, tuple[int, int]]] = {}
        # Active delete vectors cached in memory: segment_id -> set[row_idx].
        self._delvecs: dict[int, set[int]] = {}
        self.compaction_runs = 0
        self.total_queries = 0
        self.started_at = time.time()

    # ---------------- PK Index & Delete Vector Helpers ----------------

    def _get_live_manifest(self, table_name: str) -> list[tuple[SegmentInfo, set[int]]]:
        """Return active `(SegmentInfo, deleted_rows)` pairs for the current snapshot."""
        meta = self.catalog.get_table(table_name)
        if not meta:
            raise EngineError(f"Unknown table '{table_name}'")
        manifest = self.catalog.get_snapshot_manifest(meta.current_snapshot_id)
        if manifest:
            for seg, deleted in manifest:
                self._delvecs[seg.segment_id] = set(deleted)
            return manifest

        # Legacy fallback for tables written before segment manifests existed.
        snap = self.catalog.get_snapshot(table_name, meta.current_snapshot_id)
        if not snap:
            return []
        legacy_seg = SegmentInfo(
            segment_id=-snap.snapshot_id,
            table_name=table_name.lower(),
            path=snap.parquet_path,
            row_count=snap.row_count,
            size_bytes=snap.size_bytes,
            deleted_count=0,
            min_max={},
            created_at=snap.created_at,
            active=True,
            is_base=True,
            deleted_rows=set(),
        )
        return [(legacy_seg, set())]

    def _ensure_pk_index(self, table_name: str) -> dict[Any, tuple[int, int]]:
        key = table_name.lower()
        if key in self._pk_indexes:
            return self._pk_indexes[key]
        meta = self.catalog.get_table(key)
        if not meta or not meta.primary_key:
            return {}
        idx: dict[Any, tuple[int, int]] = {}
        for seg, deleted in self._get_live_manifest(key):
            if seg.row_count == 0 or seg.segment_id < 0:
                continue
            pk_tbl = self.storage.read_snapshot(seg.path, columns=[meta.primary_key])
            pks = pk_tbl[meta.primary_key].to_pylist()
            for r_idx, pk_val in enumerate(pks):
                if r_idx not in deleted:
                    idx[pk_val] = (seg.segment_id, r_idx)
        self._pk_indexes[key] = idx
        return idx

    def _maybe_schedule_compaction(self, table_name: str) -> None:
        if not self.auto_compact:
            return
        manifest = self._get_live_manifest(table_name)
        real_segs = [s for s, _ in manifest if s.segment_id > 0]
        total_rows = sum(s.row_count for s in real_segs)
        total_deleted = sum(len(d) for _, d in manifest)
        ratio = (total_deleted / total_rows) if total_rows else 0.0
        if len(real_segs) >= self.compact_min_segments or (total_rows > 0 and ratio >= self.compact_delete_ratio):
            t = threading.Thread(target=self.compact_table, args=(table_name,), daemon=True)
            t.start()

    # ---------------- Public SQL Entry Point ----------------

    def execute(self, sql: str, use_cache: bool = True) -> QueryResult:
        t_start = time.perf_counter()
        self.total_queries += 1

        t_parse0 = time.perf_counter()
        stmt = parse_sql(sql)
        parse_ms = round((time.perf_counter() - t_parse0) * 1000, 2)

        if isinstance(stmt, SelectStmt):
            norm_key = " ".join(sql.strip().rstrip(";").split()).lower()
            if use_cache:
                cached = self.cache.get(norm_key)
                if cached is not None:
                    res: QueryResult = cached
                    total = round((time.perf_counter() - t_start) * 1000, 2)
                    return QueryResult(
                        columns=res.columns,
                        rows=res.rows,
                        row_count=res.row_count,
                        statement_type="SELECT",
                        timings_ms={"parse_ms": parse_ms, "plan_ms": 0.0, "scan_ms": 0.0, "exec_ms": 0.0, "total_ms": total},
                        cache_hit=True,
                        mv_used=res.mv_used,
                        explain_text=res.explain_text,
                        plan=res.plan,
                        storage_stats=res.storage_stats,
                    )
            result = self._run_select(stmt, parse_ms, t_start)
            if use_cache and result.row_count <= 2000:
                self.cache.set(norm_key, result)
            return result

        if isinstance(stmt, ExplainStmt):
            plan = build_plan(stmt.inner, self.catalog)
            text = plan.explain_text()
            total = round((time.perf_counter() - t_start) * 1000, 2)
            return QueryResult(
                columns=["plan"],
                rows=[{"plan": line} for line in text.splitlines()],
                row_count=len(text.splitlines()),
                statement_type="EXPLAIN",
                timings_ms={"parse_ms": parse_ms, "total_ms": total},
                mv_used=plan.mv_rewrite.name if plan.mv_rewrite else None,
                explain_text=text,
                plan=plan.root.to_dict(),
            )

        if isinstance(stmt, CreateTableStmt):
            return self._run_create_table(stmt, parse_ms, t_start)
        if isinstance(stmt, DropTableStmt):
            return self._run_drop_table(stmt, parse_ms, t_start)
        if isinstance(stmt, InsertStmt):
            return self._run_insert(stmt, parse_ms, t_start)
        if isinstance(stmt, UpdateStmt):
            return self._run_update(stmt, parse_ms, t_start)
        if isinstance(stmt, DeleteStmt):
            return self._run_delete(stmt, parse_ms, t_start)
        if isinstance(stmt, CompactStmt):
            stats = self.compact_table(stmt.table)
            total = round((time.perf_counter() - t_start) * 1000, 2)
            return QueryResult(
                [], [], stats["live_rows"], "COMPACT TABLE",
                {"parse_ms": parse_ms, "total_ms": total},
                message=f"Compacted '{stmt.table}': {stats['merged_segments']} segments -> 1 base segment ({stats['dropped_deleted_rows']} deleted rows reclaimed, snapshot {stats['snapshot_id']})",
                storage_stats=stats,
            )
        if isinstance(stmt, CreateMVStmt):
            return self._run_create_mv(stmt, parse_ms, t_start)
        if isinstance(stmt, RefreshMVStmt):
            return self._run_refresh_mv(stmt.name, parse_ms, t_start)
        if isinstance(stmt, DropMVStmt):
            return self._run_drop_mv(stmt, parse_ms, t_start)
        if isinstance(stmt, ShowStmt):
            return self._run_show(stmt, parse_ms, t_start)
        if isinstance(stmt, DescribeStmt):
            return self._run_describe(stmt, parse_ms, t_start)

        raise EngineError(f"Unsupported statement type: {type(stmt).__name__}")

    # ---------------- Query Execution (with Zone-Map Pruning & DelVec Masking) ----------------

    def _read_table_arrow(
        self,
        table_name: str,
        columns: list[str] | None = None,
        filters: list[Predicate] | None = None,
        version_as_of: int | None = None,
        stats_out: dict[str, int] | None = None,
    ) -> pa.Table:
        meta = self.catalog.get_table(table_name)
        if not meta:
            raise EngineError(f"Unknown table '{table_name}'")
        snap_id = version_as_of if version_as_of is not None else meta.current_snapshot_id
        snap = self.catalog.get_snapshot(table_name, snap_id)
        if not snap:
            raise EngineError(f"Snapshot {snap_id} not found for table '{table_name}'")

        manifest = self.catalog.get_snapshot_manifest(snap_id)
        schema = build_arrow_schema(meta.columns)
        if columns:
            target_schema = pa.schema([schema.field(c.lower()) for c in columns])
        else:
            target_schema = schema

        # Legacy single-file snapshot fallback (for data seeded prior to Step A).
        if not manifest:
            pq_filters = _to_parquet_filters(filters or [])
            tbl = self.storage.read_snapshot(snap.parquet_path, columns=columns, filters=pq_filters)
            if stats_out is not None:
                stats_out["segments_total"] = stats_out.get("segments_total", 0) + 1
                stats_out["segments_scanned"] = stats_out.get("segments_scanned", 0) + 1
            return tbl

        parts: list[pa.Table] = []
        total_segs = len(manifest)
        pruned_segs = 0
        scanned_segs = 0
        masked_rows = 0

        for seg, deleted in manifest:
            if seg.row_count == 0:
                pruned_segs += 1
                continue
            # Zone-map pruning: skip entire segment file when [min, max] cannot match.
            if filters and not segment_matches_predicates(seg.min_max, filters):
                pruned_segs += 1
                continue

            scanned_segs += 1
            # When delete vectors exist for this segment, apply the delvec mask BEFORE
            # filtering so row indices always correspond accurately to file offsets.
            if deleted:
                read_cols = None
                if columns:
                    needed = list(dict.fromkeys([c.lower() for c in columns] + [p.column.lower() for p in (filters or []) if "." not in p.column]))
                    read_cols = needed
                seg_tbl = self.storage.read_snapshot(seg.path, columns=read_cols)
                mask = [i not in deleted for i in range(seg_tbl.num_rows)]
                masked_rows += len(deleted)
                seg_tbl = seg_tbl.filter(pa.array(mask, type=pa.bool_()))
                if filters:
                    seg_tbl = _apply_predicates_arrow(seg_tbl, filters)
                if columns:
                    seg_tbl = seg_tbl.select([c.lower() for c in columns])
            else:
                pq_filters = _to_parquet_filters(filters or [])
                seg_tbl = self.storage.read_snapshot(seg.path, columns=columns, filters=pq_filters)

            if seg_tbl.num_rows > 0:
                parts.append(seg_tbl)

        if stats_out is not None:
            stats_out["segments_total"] = stats_out.get("segments_total", 0) + total_segs
            stats_out["segments_pruned"] = stats_out.get("segments_pruned", 0) + pruned_segs
            stats_out["segments_scanned"] = stats_out.get("segments_scanned", 0) + scanned_segs
            stats_out["deleted_rows_masked"] = stats_out.get("deleted_rows_masked", 0) + masked_rows

        if not parts:
            return pa.table({f.name: pa.array([], type=f.type) for f in target_schema}, schema=target_schema)
        return pa.concat_tables(parts)

    def _run_select(self, stmt: SelectStmt, parse_ms: float, t_start: float) -> QueryResult:
        t_plan0 = time.perf_counter()
        plan = build_plan(stmt, self.catalog)
        plan_ms = round((time.perf_counter() - t_plan0) * 1000, 2)
        storage_stats: dict[str, int] = {}

        t_scan0 = time.perf_counter()
        if plan.mv_rewrite is not None:
            table = self.storage.read_mv(plan.mv_rewrite.name)
            scan_ms = round((time.perf_counter() - t_scan0) * 1000, 2)
            t_exec0 = time.perf_counter()
            table = self._project_from_mv(table, stmt, plan.mv_rewrite)
            table = self._apply_order_and_limit(table, stmt)
            exec_ms = round((time.perf_counter() - t_exec0) * 1000, 2)
        else:
            left_table = self._read_table_arrow(
                stmt.table,
                columns=plan.scan_columns if stmt.join is None else None,
                filters=plan.pushdown_predicates,
                version_as_of=stmt.version_as_of,
                stats_out=storage_stats,
            )
            if stmt.join is not None:
                right_table = self._read_table_arrow(stmt.join.table, stats_out=storage_stats)
            scan_ms = round((time.perf_counter() - t_scan0) * 1000, 2)

            t_exec0 = time.perf_counter()
            table = self._execute_join(left_table, right_table, stmt) if stmt.join is not None else left_table
            remaining = [p for p in stmt.where if p not in plan.pushdown_predicates]
            table = _apply_predicates_arrow(table, remaining)

            has_agg = any(i.kind == "agg" for i in stmt.items)
            table = self._execute_aggregate(table, stmt) if (has_agg or stmt.group_by) else self._execute_project(table, stmt)
            table = self._apply_order_and_limit(table, stmt)
            exec_ms = round((time.perf_counter() - t_exec0) * 1000, 2)

        rows = table.to_pylist()
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return QueryResult(
            columns=table.column_names,
            rows=rows,
            row_count=len(rows),
            statement_type="SELECT",
            timings_ms={"parse_ms": parse_ms, "plan_ms": plan_ms, "scan_ms": scan_ms, "exec_ms": exec_ms, "total_ms": total_ms},
            cache_hit=False,
            mv_used=plan.mv_rewrite.name if plan.mv_rewrite else None,
            explain_text=plan.explain_text(),
            plan=plan.root.to_dict(),
            storage_stats=storage_stats,
        )

    def _execute_join(self, left: pa.Table, right: pa.Table, stmt: SelectStmt) -> pa.Table:
        assert stmt.join is not None
        right_alias = (stmt.join.alias or stmt.join.table).lower()
        left_key = _strip_alias(stmt.join.left_col)
        right_key = _strip_alias(stmt.join.right_col)
        if stmt.join.left_col.startswith(f"{right_alias}."):
            left_key, right_key = right_key, left_key
        if left_key not in left.column_names or right_key not in right.column_names:
            raise EngineError(f"Join key missing: {left_key} / {right_key}")
        rename_map = [
            f"{right_alias}_{col}" if (col in left.column_names and col != right_key) else col
            for col in right.column_names
        ]
        right_renamed = right.rename_columns(rename_map)
        jtype = "left outer" if stmt.join.join_type == "LEFT" else "inner"
        return left.join(right_renamed, keys=left_key, right_keys=right_key, join_type=jtype)

    def _execute_aggregate(self, table: pa.Table, stmt: SelectStmt) -> pa.Table:
        group_cols = [_strip_alias(g) for g in stmt.group_by]
        agg_specs: list[tuple[str, str, str]] = []
        for item in stmt.items:
            if item.kind == "agg":
                out_name = _item_output_name(item)
                if item.func == "COUNT" and item.column == "*":
                    agg_specs.append(("__count_all__", "count_all", out_name))
                else:
                    col = _strip_alias(item.column or "")
                    fn = {"COUNT": "count", "SUM": "sum", "AVG": "mean", "MIN": "min", "MAX": "max"}[item.func or "COUNT"]
                    agg_specs.append((col, fn, out_name))

        if group_cols:
            grouped = table.group_by(group_cols)
            arrow_aggs = []
            rename_pairs: dict[str, str] = {}
            for col, fn, out_name in agg_specs:
                if fn == "count_all":
                    arrow_aggs.append(([], "count_all"))
                    rename_pairs["count_all"] = out_name
                else:
                    arrow_aggs.append((col, fn))
                    rename_pairs[f"{col}_{fn}"] = out_name
            res = grouped.aggregate(arrow_aggs)
            res = res.rename_columns([rename_pairs.get(n, n) for n in res.column_names])
        else:
            data: dict[str, pa.Array] = {}
            for col, fn, out_name in agg_specs:
                val = table.num_rows if fn == "count_all" else getattr(pc, fn)(table[col]).as_py()
                data[out_name] = pa.array([val])
            res = pa.table(data)

        ordered_cols: list[str] = []
        arrays: list[pa.Array] = []
        for item in stmt.items:
            out_name = _item_output_name(item)
            if out_name in res.column_names:
                arr = res[out_name]
            elif item.kind == "column":
                arr = res[_strip_alias(item.column or "")]
            else:
                raise EngineError(f"Aggregate column '{out_name}' missing from result")
            if pa.types.is_floating(arr.type):
                arr = pc.round(arr, ndigits=2)
            ordered_cols.append(out_name)
            arrays.append(arr)
        return pa.table(dict(zip(ordered_cols, arrays)))

    def _execute_project(self, table: pa.Table, stmt: SelectStmt) -> pa.Table:
        if any(i.kind == "star" for i in stmt.items):
            return table
        available = {c.lower(): c for c in table.column_names}
        cols: dict[str, pa.Array] = {}
        for item in stmt.items:
            bare = _strip_alias(item.column or "")
            if bare not in available:
                raise EngineError(f"Unknown column '{item.column}'")
            cols[_item_output_name(item)] = table[available[bare]]
        return pa.table(cols)

    def _project_from_mv(self, mv_table: pa.Table, stmt: SelectStmt, mv: MVSpec) -> pa.Table:
        mv_map = {(a["func"], "*" if a["col"] == "*" else a["col"].lower()): a["alias"] for a in mv.aggregates}
        cols: dict[str, pa.Array] = {}
        for item in stmt.items:
            out_name = _item_output_name(item)
            if item.kind == "agg":
                key = (item.func or "", "*" if item.column == "*" else _strip_alias(item.column or ""))
                cols[out_name] = mv_table[mv_map[key]]
            else:
                cols[out_name] = mv_table[_strip_alias(item.column or "")]
        return pa.table(cols)

    def _apply_order_and_limit(self, table: pa.Table, stmt: SelectStmt) -> pa.Table:
        if stmt.order_by and table.num_rows > 0:
            sort_keys = []
            for o in stmt.order_by:
                col = _strip_alias(o.column)
                if col not in table.column_names:
                    raise EngineError(f"ORDER BY column '{o.column}' not in result set")
                sort_keys.append((col, "descending" if o.direction == "DESC" else "ascending"))
            table = table.sort_by(sort_keys)
        if stmt.limit is not None:
            table = table.slice(0, stmt.limit)
        return table

    # ---------------- DDL & Incremental Delta DML ----------------

    def _commit_delta_manifest(
        self,
        table_name: str,
        operation: str,
        manifest: list[tuple[int, set[int]]],
        primary_path: str,
        total_live_rows: int,
        summary: dict[str, Any],
    ) -> Any:
        total_bytes = sum(
            (s.size_bytes for s in self.catalog.list_segments(table_name) if any(s.segment_id == sid for sid, _ in manifest))
        )
        return self.catalog.record_snapshot(
            table_name=table_name,
            operation=operation,
            parquet_path=primary_path,
            row_count=total_live_rows,
            size_bytes=total_bytes,
            summary=summary,
            manifest=manifest,
        )

    def _run_create_table(self, stmt: CreateTableStmt, parse_ms: float, t_start: float) -> QueryResult:
        with self._write_lock:
            if self.catalog.get_table(stmt.table) is not None:
                if stmt.if_not_exists:
                    return QueryResult([], [], 0, "CREATE TABLE", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)}, message=f"Table '{stmt.table}' already exists")
                raise EngineError(f"Table '{stmt.table}' already exists")

            cols = [ColumnDef(name=n, type=t) for n, t in stmt.columns]
            schema = build_arrow_schema(cols)
            self.catalog.create_table(stmt.table, cols, primary_key=stmt.primary_key, partition_by=stmt.partition_by)
            empty_table = pa.table({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)
            rel_path, rows, size = self.storage.write_snapshot(stmt.table, empty_table, "BASE")
            seg = self.catalog.add_segment(stmt.table, rel_path, rows, size, {}, is_base=True)
            snap = self.catalog.record_snapshot(
                stmt.table, "CREATE", rel_path, rows, size,
                manifest=[(seg.segment_id, set())],
            )
            self._pk_indexes[stmt.table.lower()] = {}
            self._delvecs[seg.segment_id] = set()
            total = round((time.perf_counter() - t_start) * 1000, 2)
            return QueryResult([], [], 0, "CREATE TABLE", {"parse_ms": parse_ms, "total_ms": total}, message=f"Created table '{stmt.table}' (snapshot {snap.snapshot_id}, segment {seg.segment_id})")

    def _run_drop_table(self, stmt: DropTableStmt, parse_ms: float, t_start: float) -> QueryResult:
        with self._write_lock:
            if not self.catalog.get_table(stmt.table):
                if stmt.if_exists:
                    return QueryResult([], [], 0, "DROP TABLE", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)}, message=f"Table '{stmt.table}' does not exist")
                raise EngineError(f"Unknown table '{stmt.table}'")
            for mv in self.catalog.list_mvs():
                if mv.base_table == stmt.table.lower():
                    self.storage.drop_mv_file(mv.name)
            for seg in self.catalog.list_segments(stmt.table):
                self._delvecs.pop(seg.segment_id, None)
            self._pk_indexes.pop(stmt.table.lower(), None)
            self.catalog.drop_table(stmt.table)
            self.storage.drop_table_files(stmt.table)
            self.cache.invalidate_all()
            return QueryResult([], [], 0, "DROP TABLE", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)}, message=f"Dropped table '{stmt.table}'")

    def replace_table_arrow(self, table_name: str, table: pa.Table, operation: str = "BULK_LOAD") -> dict[str, Any]:
        """Atomically replace a table's active contents with a fresh base Parquet segment."""
        with self._write_lock:
            meta = self.catalog.get_table(table_name)
            if not meta:
                raise EngineError(f"Unknown table '{table_name}'")
            old_active = [s.segment_id for s in self.catalog.list_segments(table_name, active_only=True)]
            rel_path, rows, size = self.storage.write_snapshot(table_name, table, operation)
            zone_maps = compute_zone_maps(table)
            new_seg = self.catalog.add_segment(table_name, rel_path, rows, size, zone_maps, is_base=True)
            self.catalog.set_segments_inactive(old_active)
            snap = self.catalog.record_snapshot(
                table_name, operation, rel_path, rows, size,
                summary={"total_rows": rows, "bytes_written": size},
                manifest=[(new_seg.segment_id, set())],
            )
            self._delvecs[new_seg.segment_id] = set()
            self._pk_indexes.pop(table_name.lower(), None)
            if meta.primary_key:
                self._ensure_pk_index(table_name)
            self.cache.invalidate_all()
            return {"snapshot_id": snap.snapshot_id, "segment_id": new_seg.segment_id, "total_rows": rows, "size_bytes": size}

    def bulk_load_rows(self, table_name: str, records: list[dict[str, Any]], operation: str = "INSERT") -> dict[str, Any]:
        """Write ONLY an incremental delta segment and flip delete vectors for overwritten PKs."""
        with self._write_lock:
            meta = self.catalog.get_table(table_name)
            if not meta:
                raise EngineError(f"Unknown table '{table_name}'")
            schema = build_arrow_schema(meta.columns)
            incoming_cols: dict[str, list[Any]] = {f.name: [] for f in schema}
            for rec in records:
                lower_rec = {k.lower(): v for k, v in rec.items()}
                for f in schema:
                    incoming_cols[f.name].append(coerce_value(lower_rec.get(f.name), f.type) if f.name in lower_rec else None)
            delta_tbl = pa.table(incoming_cols, schema=schema)

            # Ensure table is on segment-manifest format (migrates legacy single-file tables lazily).
            current_manifest = self._get_live_manifest(table_name)
            if current_manifest and current_manifest[0][0].segment_id < 0:
                legacy_tbl = self._read_table_arrow(table_name)
                b_path, b_rows, b_size = self.storage.write_snapshot(table_name, legacy_tbl, "BASE")
                b_seg = self.catalog.add_segment(table_name, b_path, b_rows, b_size, compute_zone_maps(legacy_tbl), is_base=True)
                self._delvecs[b_seg.segment_id] = set()
                current_manifest = [(b_seg, set())]
                self._pk_indexes.pop(table_name.lower(), None)

            new_manifest_map: dict[int, set[int]] = {seg.segment_id: set(deleted) for seg, deleted in current_manifest if seg.row_count > 0}
            overwritten = 0

            # Write ONLY the tiny incoming delta segment!
            d_path, d_rows, d_size = self.storage.write_snapshot(table_name, delta_tbl, "DELTA")
            d_seg = self.catalog.add_segment(table_name, d_path, d_rows, d_size, compute_zone_maps(delta_tbl), is_base=False)
            new_manifest_map[d_seg.segment_id] = set()
            self._delvecs[d_seg.segment_id] = set()

            if meta.primary_key:
                pk_idx = self._ensure_pk_index(table_name)
                pks = delta_tbl[meta.primary_key].to_pylist()
                # If a batch contains duplicate PKs, keep only the latest occurrence inside this delta.
                last_pos: dict[Any, int] = {}
                for i, pk_val in enumerate(pks):
                    if pk_val in last_pos:
                        new_manifest_map[d_seg.segment_id].add(last_pos[pk_val])
                        overwritten += 1
                    last_pos[pk_val] = i

                for pk_val, new_row_idx in last_pos.items():
                    if pk_val in pk_idx:
                        old_seg_id, old_row_idx = pk_idx[pk_val]
                        if old_seg_id in new_manifest_map:
                            new_manifest_map[old_seg_id].add(old_row_idx)
                            overwritten += 1
                    pk_idx[pk_val] = (d_seg.segment_id, new_row_idx)

            # Persist updated delete vectors for touched segments.
            for sid, dset in new_manifest_map.items():
                self._delvecs[sid] = dset
                if dset:
                    self.storage.write_delvec(table_name, sid, dset)
                self.catalog.update_segment_deleted_count(sid, len(dset))

            manifest_list = list(new_manifest_map.items())
            live_rows = sum(
                (self.catalog.get_segment(sid).row_count - len(dset))  # type: ignore[union-attr]
                for sid, dset in manifest_list
            )
            op_label = "UPSERT" if (meta.primary_key and overwritten > 0 and operation == "INSERT") else operation
            snap = self._commit_delta_manifest(
                table_name, op_label, manifest_list, d_path, live_rows,
                summary={"rows_written": len(records), "overwritten": overwritten, "delta_bytes": d_size, "delta_segment_id": d_seg.segment_id},
            )
            self.cache.invalidate_all()
            result = {
                "snapshot_id": snap.snapshot_id,
                "segment_id": d_seg.segment_id,
                "rows_written": len(records),
                "overwritten": overwritten,
                "delta_bytes": d_size,
                "total_rows": live_rows,
                "size_bytes": d_size,
            }
        self._maybe_schedule_compaction(table_name)
        return result

    def _run_insert(self, stmt: InsertStmt, parse_ms: float, t_start: float) -> QueryResult:
        meta = self.catalog.get_table(stmt.table)
        if not meta:
            raise EngineError(f"Unknown table '{stmt.table}'")
        col_names = stmt.columns if stmt.columns else [c.name for c in meta.columns]
        records = []
        for vals in stmt.rows:
            if len(vals) != len(col_names):
                raise EngineError(f"Expected {len(col_names)} values, got {len(vals)}")
            records.append(dict(zip(col_names, vals)))
        res = self.bulk_load_rows(stmt.table, records, operation="INSERT")
        total = round((time.perf_counter() - t_start) * 1000, 2)
        return QueryResult(
            [], [], res["rows_written"], "INSERT",
            {"parse_ms": parse_ms, "total_ms": total},
            message=f"Delta seg #{res['segment_id']} ({res['delta_bytes']} B, {res['overwritten']} PK overwritten) -> snapshot {res['snapshot_id']}",
            storage_stats=res,
        )

    def _run_update(self, stmt: UpdateStmt, parse_ms: float, t_start: float) -> QueryResult:
        """Incremental UPDATE: marks old row IDs in delete vectors and appends ONLY changed rows."""
        with self._write_lock:
            meta = self.catalog.get_table(stmt.table)
            if not meta:
                raise EngineError(f"Unknown table '{stmt.table}'")
            schema = build_arrow_schema(meta.columns)
            manifest = self._get_live_manifest(stmt.table)
            if manifest and manifest[0][0].segment_id < 0:
                legacy_tbl = self._read_table_arrow(stmt.table)
                b_path, b_rows, b_size = self.storage.write_snapshot(stmt.table, legacy_tbl, "BASE")
                b_seg = self.catalog.add_segment(stmt.table, b_path, b_rows, b_size, compute_zone_maps(legacy_tbl), is_base=True)
                manifest = [(b_seg, set())]
                self._delvecs[b_seg.segment_id] = set()
                self._pk_indexes.pop(stmt.table.lower(), None)

            new_manifest_map: dict[int, set[int]] = {seg.segment_id: set(deleted) for seg, deleted in manifest if seg.row_count > 0}
            updated_parts: list[pa.Table] = []
            pruned = 0
            for seg, deleted in manifest:
                if seg.row_count == 0:
                    continue
                if stmt.where and not segment_matches_predicates(seg.min_max, stmt.where):
                    pruned += 1
                    continue
                seg_tbl = self.storage.read_snapshot(seg.path)
                match_mask = _predicate_mask(seg_tbl, stmt.where).to_pylist()
                matched_idxs = [i for i, m in enumerate(match_mask) if m and i not in deleted]
                if not matched_idxs:
                    continue
                new_manifest_map[seg.segment_id].update(matched_idxs)
                sub = seg_tbl.take(pa.array(matched_idxs, type=pa.int64()))
                new_cols = {}
                for f in schema:
                    if f.name in stmt.assignments:
                        new_val = coerce_value(stmt.assignments[f.name], f.type)
                        new_cols[f.name] = pa.array([new_val] * sub.num_rows, type=f.type)
                    else:
                        new_cols[f.name] = sub[f.name]
                updated_parts.append(pa.table(new_cols, schema=schema))

            if not updated_parts:
                return QueryResult([], [], 0, "UPDATE", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)}, message="0 rows matched UPDATE predicate")

            delta_tbl = pa.concat_tables(updated_parts)
            d_path, d_rows, d_size = self.storage.write_snapshot(stmt.table, delta_tbl, "UPDATE_DELTA")
            d_seg = self.catalog.add_segment(stmt.table, d_path, d_rows, d_size, compute_zone_maps(delta_tbl), is_base=False)
            new_manifest_map[d_seg.segment_id] = set()
            self._delvecs[d_seg.segment_id] = set()

            if meta.primary_key:
                pk_idx = self._ensure_pk_index(stmt.table)
                for i, pk_val in enumerate(delta_tbl[meta.primary_key].to_pylist()):
                    pk_idx[pk_val] = (d_seg.segment_id, i)

            for sid, dset in new_manifest_map.items():
                self._delvecs[sid] = dset
                if dset:
                    self.storage.write_delvec(stmt.table, sid, dset)
                self.catalog.update_segment_deleted_count(sid, len(dset))

            manifest_list = list(new_manifest_map.items())
            live_rows = sum(self.catalog.get_segment(sid).row_count - len(dset) for sid, dset in manifest_list)  # type: ignore[union-attr]
            snap = self._commit_delta_manifest(
                stmt.table, "UPDATE", manifest_list, d_path, live_rows,
                summary={"rows_updated": d_rows, "delta_bytes": d_size, "segments_pruned": pruned, "delta_segment_id": d_seg.segment_id},
            )
            self.cache.invalidate_all()
            total = round((time.perf_counter() - t_start) * 1000, 2)
        self._maybe_schedule_compaction(stmt.table)
        return QueryResult(
            [], [], d_rows, "UPDATE", {"parse_ms": parse_ms, "total_ms": total},
            message=f"Updated {d_rows} rows via delta seg #{d_seg.segment_id} ({d_size} B, {pruned} segs pruned) -> snapshot {snap.snapshot_id}",
            storage_stats={"rows_updated": d_rows, "delta_bytes": d_size, "segments_pruned": pruned, "snapshot_id": snap.snapshot_id},
        )

    def _run_delete(self, stmt: DeleteStmt, parse_ms: float, t_start: float) -> QueryResult:
        """Delete-vector DELETE: writes zero Parquet data — marks row IDs deleted in delvec."""
        with self._write_lock:
            meta = self.catalog.get_table(stmt.table)
            if not meta:
                raise EngineError(f"Unknown table '{stmt.table}'")
            manifest = self._get_live_manifest(stmt.table)
            if manifest and manifest[0][0].segment_id < 0:
                legacy_tbl = self._read_table_arrow(stmt.table)
                b_path, b_rows, b_size = self.storage.write_snapshot(stmt.table, legacy_tbl, "BASE")
                b_seg = self.catalog.add_segment(stmt.table, b_path, b_rows, b_size, compute_zone_maps(legacy_tbl), is_base=True)
                manifest = [(b_seg, set())]
                self._delvecs[b_seg.segment_id] = set()
                self._pk_indexes.pop(stmt.table.lower(), None)

            new_manifest_map: dict[int, set[int]] = {seg.segment_id: set(deleted) for seg, deleted in manifest if seg.row_count > 0}
            deleted_count = 0
            pk_idx = self._ensure_pk_index(stmt.table) if meta.primary_key else {}

            for seg, deleted in manifest:
                if seg.row_count == 0:
                    continue
                if stmt.where and not segment_matches_predicates(seg.min_max, stmt.where):
                    continue
                seg_tbl = self.storage.read_snapshot(seg.path)
                match_mask = _predicate_mask(seg_tbl, stmt.where).to_pylist()
                newly_deleted = [i for i, m in enumerate(match_mask) if m and i not in deleted]
                if not newly_deleted:
                    continue
                new_manifest_map[seg.segment_id].update(newly_deleted)
                deleted_count += len(newly_deleted)
                if meta.primary_key:
                    pks = seg_tbl[meta.primary_key].to_pylist()
                    for i in newly_deleted:
                        pk_idx.pop(pks[i], None)

            for sid, dset in new_manifest_map.items():
                self._delvecs[sid] = dset
                if dset:
                    self.storage.write_delvec(stmt.table, sid, dset)
                self.catalog.update_segment_deleted_count(sid, len(dset))

            manifest_list = list(new_manifest_map.items())
            live_rows = sum(self.catalog.get_segment(sid).row_count - len(dset) for sid, dset in manifest_list)  # type: ignore[union-attr]
            primary_path = manifest[0][0].path if manifest else ""
            snap = self._commit_delta_manifest(
                stmt.table, "DELETE", manifest_list, primary_path, live_rows,
                summary={"rows_deleted": deleted_count, "delta_bytes": 0},
            )
            self.cache.invalidate_all()
            total = round((time.perf_counter() - t_start) * 1000, 2)
        self._maybe_schedule_compaction(stmt.table)
        return QueryResult(
            [], [], deleted_count, "DELETE", {"parse_ms": parse_ms, "total_ms": total},
            message=f"Marked {deleted_count} rows deleted via delete vector (0 Parquet bytes written) -> snapshot {snap.snapshot_id}",
            storage_stats={"rows_deleted": deleted_count, "delta_bytes": 0, "snapshot_id": snap.snapshot_id},
        )

    def compact_table(self, table_name: str) -> dict[str, Any]:
        """Merge all active segments into one clean Snappy Parquet base segment, dropping deleted rows."""
        with self._write_lock:
            meta = self.catalog.get_table(table_name)
            if not meta:
                raise EngineError(f"Unknown table '{table_name}'")
            manifest = self._get_live_manifest(table_name)
            old_seg_ids = [s.segment_id for s, _ in manifest if s.segment_id > 0]
            dropped_deleted = sum(len(d) for _, d in manifest)

            live_tbl = self._read_table_arrow(table_name)
            c_path, c_rows, c_size = self.storage.write_snapshot(table_name, live_tbl, "COMPACT")
            new_seg = self.catalog.add_segment(table_name, c_path, c_rows, c_size, compute_zone_maps(live_tbl), is_base=True)
            # Mark old segments inactive (files remain on disk for historical snapshot time travel!).
            self.catalog.set_segments_inactive(old_seg_ids)

            snap = self.catalog.record_snapshot(
                table_name, "COMPACT", c_path, c_rows, c_size,
                summary={"merged_segments": len(old_seg_ids), "dropped_deleted_rows": dropped_deleted, "new_segment_id": new_seg.segment_id},
                manifest=[(new_seg.segment_id, set())],
            )
            self._delvecs[new_seg.segment_id] = set()
            self._pk_indexes.pop(table_name.lower(), None)
            if meta.primary_key:
                self._ensure_pk_index(table_name)
            self.compaction_runs += 1
            self.cache.invalidate_all()
            return {
                "table": table_name.lower(),
                "snapshot_id": snap.snapshot_id,
                "new_segment_id": new_seg.segment_id,
                "merged_segments": len(old_seg_ids),
                "dropped_deleted_rows": dropped_deleted,
                "live_rows": c_rows,
                "size_bytes": c_size,
            }

    # ---------------- Materialized Views ----------------

    def _materialize_mv(self, name: str, query: SelectStmt, query_sql: str) -> MVSpec:
        if query.join is not None:
            raise EngineError("Materialized views currently support single-table aggregations only")
        base_table = self._read_table_arrow(query.table, filters=query.where)
        result = self._execute_aggregate(base_table, query)
        _, row_count, size_bytes = self.storage.write_mv(name, result)
        aggregates = [
            {"func": i.func or "", "col": "*" if i.column == "*" else _strip_alias(i.column or ""), "alias": _item_output_name(i)}
            for i in query.items if i.kind == "agg"
        ]
        spec = MVSpec(
            name=name.lower(),
            base_table=query.table.lower(),
            query_sql=query_sql,
            group_by=[_strip_alias(g) for g in query.group_by],
            aggregates=aggregates,
            where_sql=_predicates_signature(query.where) or None,
            last_refreshed_at=time.time(),
            row_count=row_count,
            size_bytes=size_bytes,
        )
        saved = self.catalog.upsert_mv(spec)
        self.cache.invalidate_all()
        return saved

    def _run_create_mv(self, stmt: CreateMVStmt, parse_ms: float, t_start: float) -> QueryResult:
        with self._write_lock:
            spec = self._materialize_mv(stmt.name, stmt.query, stmt.query_sql)
            return QueryResult([], [], spec.row_count, "CREATE MATERIALIZED VIEW", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)}, message=f"Created materialized view '{spec.name}' ({spec.row_count} rows)")

    def refresh_mv(self, name: str) -> MVSpec:
        with self._write_lock:
            existing = self.catalog.get_mv(name)
            if not existing:
                raise EngineError(f"Unknown materialized view '{name}'")
            inner = parse_sql(existing.query_sql)
            assert isinstance(inner, SelectStmt)
            return self._materialize_mv(existing.name, inner, existing.query_sql)

    def _run_refresh_mv(self, name: str, parse_ms: float, t_start: float) -> QueryResult:
        spec = self.refresh_mv(name)
        return QueryResult([], [], spec.row_count, "REFRESH MATERIALIZED VIEW", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)}, message=f"Refreshed '{spec.name}' ({spec.row_count} rows, refresh #{spec.refresh_count})")

    def _run_drop_mv(self, stmt: DropMVStmt, parse_ms: float, t_start: float) -> QueryResult:
        with self._write_lock:
            if not self.catalog.get_mv(stmt.name):
                if stmt.if_exists:
                    return QueryResult([], [], 0, "DROP MATERIALIZED VIEW", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)}, message=f"MV '{stmt.name}' does not exist")
                raise EngineError(f"Unknown materialized view '{stmt.name}'")
            self.catalog.drop_mv(stmt.name)
            self.storage.drop_mv_file(stmt.name)
            self.cache.invalidate_all()
            return QueryResult([], [], 0, "DROP MATERIALIZED VIEW", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)}, message=f"Dropped materialized view '{stmt.name}'")

    # ---------------- Metadata Introspection ----------------

    def _run_show(self, stmt: ShowStmt, parse_ms: float, t_start: float) -> QueryResult:
        if stmt.target == "TABLES":
            rows = [
                {
                    "table_name": t.name,
                    "primary_key": t.primary_key,
                    "partition_by": t.partition_by,
                    "row_count": t.row_count,
                    "size_bytes": t.size_bytes,
                    "current_snapshot": t.current_snapshot_id,
                }
                for t in self.catalog.list_tables()
            ]
            cols = ["table_name", "primary_key", "partition_by", "row_count", "size_bytes", "current_snapshot"]
        elif stmt.target == "MATERIALIZED_VIEWS":
            rows = [
                {"mv_name": m.name, "base_table": m.base_table, "row_count": m.row_count, "size_bytes": m.size_bytes, "refresh_count": m.refresh_count}
                for m in self.catalog.list_mvs()
            ]
            cols = ["mv_name", "base_table", "row_count", "size_bytes", "refresh_count"]
        elif stmt.target == "SEGMENTS":
            assert stmt.table is not None
            manifest = self._get_live_manifest(stmt.table)
            rows = [
                {
                    "segment_id": seg.segment_id,
                    "is_base": seg.is_base,
                    "row_count": seg.row_count,
                    "deleted_count": len(deleted),
                    "live_rows": max(seg.row_count - len(deleted), 0),
                    "size_bytes": seg.size_bytes,
                }
                for seg, deleted in manifest
            ]
            cols = ["segment_id", "is_base", "row_count", "deleted_count", "live_rows", "size_bytes"]
        else:
            assert stmt.table is not None
            rows = [
                {"snapshot_id": s.snapshot_id, "operation": s.operation, "row_count": s.row_count, "size_bytes": s.size_bytes, "created_at": s.created_at}
                for s in self.catalog.list_snapshots(stmt.table)
            ]
            cols = ["snapshot_id", "operation", "row_count", "size_bytes", "created_at"]

        return QueryResult(cols, rows, len(rows), "SHOW", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)})

    def _run_describe(self, stmt: DescribeStmt, parse_ms: float, t_start: float) -> QueryResult:
        meta = self.catalog.get_table(stmt.table)
        if not meta:
            raise EngineError(f"Unknown table '{stmt.table}'")
        rows = [
            {"column_name": c.name, "type": c.type, "nullable": c.nullable, "is_primary_key": c.name == meta.primary_key, "is_partition": c.name == meta.partition_by}
            for c in meta.columns
        ]
        return QueryResult(["column_name", "type", "nullable", "is_primary_key", "is_partition"], rows, len(rows), "DESCRIBE", {"parse_ms": parse_ms, "total_ms": round((time.perf_counter() - t_start) * 1000, 2)})

    def engine_stats(self) -> dict[str, Any]:
        tables = self.catalog.list_tables()
        mvs = self.catalog.list_mvs()
        return {
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "table_count": len(tables),
            "mv_count": len(mvs),
            "total_rows": sum(t.row_count for t in tables),
            "storage_bytes": self.storage.total_storage_bytes(),
            "total_queries": self.total_queries,
            "compaction_runs": self.compaction_runs,
            "cache": self.cache.stats(),
        }
