"""Materialized view lifecycle and refresh endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from engine.executor import EngineError
from engine.sql_parser import SQLSyntaxError

from ..deps import engine
from ..models import CreateMVRequest

router = APIRouter(prefix="/api/mvs", tags=["Materialized Views"])


@router.get("")
def list_mvs() -> dict[str, Any]:
    mvs = engine.catalog.list_mvs()
    return {
        "count": len(mvs),
        "materialized_views": [
            {
                "name": m.name,
                "base_table": m.base_table,
                "query_sql": m.query_sql,
                "group_by": m.group_by,
                "aggregates": m.aggregates,
                "where_sql": m.where_sql,
                "row_count": m.row_count,
                "size_bytes": m.size_bytes,
                "refresh_count": m.refresh_count,
                "last_refreshed_at": m.last_refreshed_at,
            }
            for m in mvs
        ],
    }


@router.post("")
def create_mv(req: CreateMVRequest) -> dict[str, Any]:
    stmt = f"CREATE MATERIALIZED VIEW {req.name} AS {req.sql}"
    try:
        res = engine.execute(stmt, use_cache=False)
    except (SQLSyntaxError, EngineError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"message": res.message, "row_count": res.row_count, "elapsed_ms": res.timings_ms.get("total_ms", 0.0)}


@router.post("/{mv_name}/refresh")
def refresh_mv(mv_name: str) -> dict[str, Any]:
    try:
        spec = engine.refresh_mv(mv_name)
    except EngineError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "name": spec.name,
        "row_count": spec.row_count,
        "size_bytes": spec.size_bytes,
        "refresh_count": spec.refresh_count,
        "last_refreshed_at": spec.last_refreshed_at,
    }


@router.delete("/{mv_name}")
def drop_mv(mv_name: str) -> dict[str, str]:
    try:
        res = engine.execute(f"DROP MATERIALIZED VIEW {mv_name}", use_cache=False)
    except EngineError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"message": res.message or f"Dropped '{mv_name}'"}
