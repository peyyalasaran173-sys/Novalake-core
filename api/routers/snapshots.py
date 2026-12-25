"""Immutable snapshot lineage and time-travel endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from engine.executor import EngineError

from ..deps import engine

router = APIRouter(prefix="/api/tables", tags=["Snapshots & Time Travel"])


@router.get("/{table_name}/snapshots")
def list_snapshots(table_name: str) -> dict[str, Any]:
    meta = engine.catalog.get_table(table_name)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found")
    snaps = engine.catalog.list_snapshots(table_name)
    return {
        "table": meta.name,
        "current_snapshot_id": meta.current_snapshot_id,
        "count": len(snaps),
        "snapshots": [
            {
                "snapshot_id": s.snapshot_id,
                "operation": s.operation,
                "row_count": s.row_count,
                "size_bytes": s.size_bytes,
                "summary": s.summary,
                "created_at": s.created_at,
            }
            for s in snaps
        ],
    }


@router.get("/{table_name}/snapshots/{snapshot_id}/preview")
def preview_snapshot(
    table_name: str,
    snapshot_id: int,
    limit: int = Query(default=25, ge=1, le=200),
) -> dict[str, Any]:
    try:
        res = engine.execute(
            f"SELECT * FROM {table_name} VERSION AS OF {snapshot_id} LIMIT {limit}",
            use_cache=False,
        )
    except EngineError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return res.to_dict()
