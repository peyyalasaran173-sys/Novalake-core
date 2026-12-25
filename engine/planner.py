"""Logical-to-physical query planner with projection pruning, predicate pushdown,
and automatic materialized view rewrite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .catalog import Catalog, MVSpec
from .sql_parser import Predicate, SelectStmt


@dataclass
class PlanNode:
    operator: str
    details: dict[str, Any] = field(default_factory=dict)
    children: list["PlanNode"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "details": self.details,
            "children": [c.to_dict() for c in self.children],
        }

    def format_text(self, indent: int = 0) -> str:
        pad = "  " * indent
        props = ", ".join(f"{k}={v}" for k, v in self.details.items() if v is not None)
        line = f"{pad}{self.operator}({props})" if props else f"{pad}{self.operator}"
        lines = [line]
        for child in self.children:
            lines.append(child.format_text(indent + 1))
        return "\n".join(lines)


@dataclass
class PhysicalPlan:
    root: PlanNode
    base_table: str
    scan_columns: list[str]
    pushdown_predicates: list[Predicate]
    mv_rewrite: MVSpec | None = None
    version_as_of: int | None = None

    def explain_text(self) -> str:
        header = (
            f"MV_REWRITE: YES ({self.mv_rewrite.name})"
            if self.mv_rewrite
            else "MV_REWRITE: NO"
        )
        return f"{header}\n{self.root.format_text()}"


def _strip_alias(col: str) -> str:
    return col.split(".", 1)[1].lower() if "." in col else col.lower()


def _predicates_signature(preds: list[Predicate]) -> str:
    if not preds:
        return ""
    parts = sorted(f"{_strip_alias(p.column)} {p.op} {p.value!r}" for p in preds)
    return " AND ".join(parts)


def find_matching_mv(stmt: SelectStmt, catalog: Catalog) -> MVSpec | None:
    """Return a materialized view whose pre-aggregated result satisfies `stmt`.

    Eligible only when querying the latest snapshot without a JOIN and where the
    view matches the base table, WHERE signature, GROUP BY keys, and every
    requested aggregate `(func, col)`.
    """
    if stmt.join is not None or stmt.version_as_of is not None:
        return None
    if not any(i.kind == "agg" for i in stmt.items):
        return None

    req_groups = sorted(_strip_alias(g) for g in stmt.group_by)
    req_where = _predicates_signature(stmt.where)
    req_aggs = {
        (i.func, "*" if i.column == "*" else _strip_alias(i.column or ""))
        for i in stmt.items
        if i.kind == "agg"
    }

    for mv in catalog.list_mvs():
        if mv.base_table != stmt.table.lower():
            continue
        if (mv.where_sql or "") != req_where:
            continue
        if sorted(mv.group_by) != req_groups:
            continue
        mv_aggs = {
            (a["func"], "*" if a["col"] == "*" else a["col"].lower())
            for a in mv.aggregates
        }
        if req_aggs.issubset(mv_aggs):
            return mv
    return None


def compute_scan_columns(stmt: SelectStmt, catalog: Catalog) -> list[str]:
    """Determine the minimal subset of columns needed from the base Parquet file."""
    if any(i.kind == "star" for i in stmt.items):
        meta = catalog.get_table(stmt.table)
        return [c.name for c in meta.columns] if meta else []

    needed: set[str] = set()
    left_alias = (stmt.table_alias or stmt.table).lower()
    right_alias = (stmt.join.alias or stmt.join.table).lower() if stmt.join else None

    def add_col(ref: str | None) -> None:
        if not ref or ref == "*":
            return
        if "." in ref:
            prefix, col = ref.split(".", 1)
            if prefix.lower() == right_alias:
                return
            if prefix.lower() == left_alias:
                needed.add(col.lower())
        else:
            needed.add(ref.lower())

    for item in stmt.items:
        if item.column and item.column != "*":
            add_col(item.column)
    for pred in stmt.where:
        add_col(pred.column)
    for grp in stmt.group_by:
        add_col(grp)
    if stmt.join:
        add_col(stmt.join.left_col)
        add_col(stmt.join.right_col)

    # Filter out columns belonging strictly to the right-side join table.
    base_meta = catalog.get_table(stmt.table)
    if base_meta:
        valid = {c.name for c in base_meta.columns}
        pruned = sorted(c for c in needed if c in valid)
        if pruned:
            return pruned
        # COUNT(*) with no column references still needs one column to measure rows.
        return [base_meta.columns[0].name] if base_meta.columns else []
    return sorted(needed)


def build_plan(stmt: SelectStmt, catalog: Catalog) -> PhysicalPlan:
    """Compile a parsed `SelectStmt` into an optimized `PhysicalPlan`."""
    mv = find_matching_mv(stmt, catalog)
    if mv is not None:
        node = PlanNode(
            operator="MaterializedViewScan",
            details={
                "mv": mv.name,
                "base_table": mv.base_table,
                "mv_rows": mv.row_count,
                "speedup_hint": "pre-aggregated",
            },
        )
        if stmt.order_by:
            node = PlanNode(
                operator="Sort",
                details={"keys": [f"{o.column} {o.direction}" for o in stmt.order_by]},
                children=[node],
            )
        if stmt.limit is not None:
            node = PlanNode(
                operator="Limit",
                details={"count": stmt.limit},
                children=[node],
            )
        return PhysicalPlan(
            root=node,
            base_table=stmt.table,
            scan_columns=[],
            pushdown_predicates=[],
            mv_rewrite=mv,
            version_as_of=None,
        )

    scan_cols = compute_scan_columns(stmt, catalog)
    pushdown = [p for p in stmt.where if p.op != "LIKE" and "." not in p.column]

    node = PlanNode(
        operator="ParquetScan",
        details={
            "table": stmt.table,
            "snapshot": stmt.version_as_of or "LATEST",
            "pruned_columns": scan_cols,
            "pushed_filters": [f"{p.column} {p.op} {p.value!r}" for p in pushdown] or None,
        },
    )

    if stmt.join is not None:
        node = PlanNode(
            operator="HashJoin",
            details={
                "type": stmt.join.join_type,
                "right_table": stmt.join.table,
                "on": f"{stmt.join.left_col} = {stmt.join.right_col}",
            },
            children=[
                node,
                PlanNode(operator="ParquetScan", details={"table": stmt.join.table, "snapshot": "LATEST"}),
            ],
        )

    remaining_filters = [p for p in stmt.where if p not in pushdown]
    if remaining_filters:
        node = PlanNode(
            operator="Filter",
            details={"predicates": [f"{p.column} {p.op} {p.value!r}" for p in remaining_filters]},
            children=[node],
        )

    has_agg = any(i.kind == "agg" for i in stmt.items)
    if has_agg or stmt.group_by:
        node = PlanNode(
            operator="HashAggregate",
            details={
                "group_by": stmt.group_by or None,
                "aggs": [f"{i.func}({i.column})" for i in stmt.items if i.kind == "agg"],
            },
            children=[node],
        )

    if stmt.order_by:
        node = PlanNode(
            operator="Sort",
            details={"keys": [f"{o.column} {o.direction}" for o in stmt.order_by]},
            children=[node],
        )

    if stmt.limit is not None:
        node = PlanNode(
            operator="Limit",
            details={"count": stmt.limit},
            children=[node],
        )

    return PhysicalPlan(
        root=node,
        base_table=stmt.table,
        scan_columns=scan_cols,
        pushdown_predicates=pushdown,
        mv_rewrite=None,
        version_as_of=stmt.version_as_of,
    )
