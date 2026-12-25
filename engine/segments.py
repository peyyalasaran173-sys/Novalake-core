"""Delta segment helpers: zone-map statistics, pruning, and delete-vector utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from .sql_parser import Predicate


@dataclass
class SegmentInfo:
    """Metadata describing one immutable columnar segment file belonging to a table."""

    segment_id: int
    table_name: str
    path: str
    row_count: int
    size_bytes: int
    deleted_count: int
    min_max: dict[str, list[Any]]
    created_at: float
    active: bool = True
    is_base: bool = False
    deleted_rows: set[int] = field(default_factory=set)

    @property
    def live_rows(self) -> int:
        return max(self.row_count - len(self.deleted_rows), 0)

    @property
    def delete_ratio(self) -> float:
        return (len(self.deleted_rows) / self.row_count) if self.row_count else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "table_name": self.table_name,
            "path": self.path,
            "row_count": self.row_count,
            "live_rows": self.live_rows,
            "deleted_count": len(self.deleted_rows),
            "delete_ratio": round(self.delete_ratio, 4),
            "size_bytes": self.size_bytes,
            "is_base": self.is_base,
            "active": self.active,
            "min_max": self.min_max,
            "created_at": self.created_at,
        }


def compute_zone_maps(table: pa.Table) -> dict[str, list[Any]]:
    """Compute per-column [min, max] bounds stored with each segment for scan pruning."""
    zone_maps: dict[str, list[Any]] = {}
    if table.num_rows == 0:
        return zone_maps
    for name in table.column_names:
        arr = table[name]
        if pa.types.is_boolean(arr.type):
            continue
        try:
            mm = pc.min_max(arr).as_py()
            if mm and mm.get("min") is not None and mm.get("max") is not None:
                zone_maps[name.lower()] = [mm["min"], mm["max"]]
        except Exception:
            # Skip non-comparable nested/binary types safely.
            continue
    return zone_maps


def compute_null_counts(table: pa.Table) -> dict[str, int]:
    """Compute per-column null counts for file pruning."""
    return {name.lower(): int(table[name].null_count) for name in table.column_names}


def segment_matches_predicates(
    min_max: dict[str, list[Any]],
    predicates: list[Predicate],
) -> bool:
    """Return False when a segment's zone map proves NO row can satisfy `predicates`."""
    if not predicates or not min_max:
        return True

    for pred in predicates:
        col = pred.column.split(".", 1)[1].lower() if "." in pred.column else pred.column.lower()
        bounds = min_max.get(col)
        if not bounds or len(bounds) != 2:
            continue
        lo, hi = bounds[0], bounds[1]
        val = pred.value
        op = pred.op

        try:
            if op == "=" and (val < lo or val > hi):
                return False
            if op == "<" and lo >= val:
                return False
            if op == "<=" and lo > val:
                return False
            if op == ">" and hi <= val:
                return False
            if op == ">=" and hi < val:
                return False
            if op == "IN" and isinstance(val, list) and val:
                if all(v < lo or v > hi for v in val):
                    return False
        except TypeError:
            # Mixed types (e.g. comparing int literal to string column): fail open.
            continue
    return True
