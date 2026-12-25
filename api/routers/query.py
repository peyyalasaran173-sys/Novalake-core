"""SQL execution, EXPLAIN plan inspection, and query history endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from engine.executor import EngineError
from engine.sql_parser import SQLSyntaxError

from ..deps import engine, history
from ..models import QueryRequest

router = APIRouter(prefix="/api", tags=["Query Workbench"])


@router.post("/query")
def run_query(req: QueryRequest) -> dict[str, Any]:
    try:
        res = engine.execute(req.sql, use_cache=req.use_cache)
    except (SQLSyntaxError, EngineError, ValueError) as exc:
        history.record_query(req.sql, "ERROR", "error", error_msg=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    history.record_query(
        sql_text=req.sql,
        statement_type=res.statement_type,
        status="ok",
        row_count=res.row_count,
        elapsed_ms=res.timings_ms.get("total_ms", 0.0),
        cache_hit=res.cache_hit,
        mv_used=res.mv_used,
    )
    return res.to_dict()


@router.post("/explain")
def explain_query(req: QueryRequest) -> dict[str, Any]:
    sql = req.sql.strip()
    if not sql.upper().startswith("EXPLAIN"):
        sql = f"EXPLAIN {sql}"
    try:
        res = engine.execute(sql, use_cache=False)
    except (SQLSyntaxError, EngineError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return res.to_dict()


@router.get("/history")
def get_history(limit: int = Query(default=40, ge=1, le=200)) -> dict[str, Any]:
    items = history.list_history(limit=limit)
    return {"count": len(items), "items": items}


@router.delete("/history")
def clear_history() -> dict[str, str]:
    history.clear_history()
    return {"status": "cleared"}
