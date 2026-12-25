"""Table lifecycle, schema inspection, row ingestion, and CSV upload endpoints."""

from __future__ import annotations

import csv
import io
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from engine.catalog import ColumnDef
from engine.executor import EngineError

from ..deps import engine
from ..models import CreateTableRequest, InsertRowsRequest

router = APIRouter(prefix="/api/tables", tags=["Tables & Ingestion"])


@router.get("")
def list_tables() -> dict[str, Any]:
    tables = engine.catalog.list_tables()
    return {
        "count": len(tables),
        "tables": [
            {
                "name": t.name,
                "primary_key": t.primary_key,
                "partition_by": t.partition_by,
                "row_count": t.row_count,
                "size_bytes": t.size_bytes,
                "current_snapshot_id": t.current_snapshot_id,
                "column_count": len(t.columns),
                "updated_at": t.updated_at,
            }
            for t in tables
        ],
    }


@router.post("")
def create_table(req: CreateTableRequest) -> dict[str, Any]:
    cols = ", ".join(f"{c.name} {c.type}" for c in req.columns)
    clauses = [f"CREATE TABLE {req.name} ({cols})"]
    if req.primary_key:
        clauses.append(f"PRIMARY KEY ({req.primary_key})")
    if req.partition_by:
        clauses.append(f"PARTITION BY ({req.partition_by})")
    sql = " ".join(clauses)
    try:
        res = engine.execute(sql, use_cache=False)
    except (EngineError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"message": res.message, "table": req.name.lower()}


@router.get("/{table_name}")
def get_table(table_name: str) -> dict[str, Any]:
    meta = engine.catalog.get_table(table_name)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found")
    snap = engine.catalog.get_snapshot(table_name, meta.current_snapshot_id)
    pq_meta = engine.storage.inspect_parquet_metadata(snap.parquet_path) if snap else None
    return {
        "name": meta.name,
        "primary_key": meta.primary_key,
        "partition_by": meta.partition_by,
        "row_count": meta.row_count,
        "size_bytes": meta.size_bytes,
        "current_snapshot_id": meta.current_snapshot_id,
        "columns": [
            {
                "name": c.name,
                "type": c.type,
                "nullable": c.nullable,
                "is_primary_key": c.name == meta.primary_key,
                "is_partition": c.name == meta.partition_by,
            }
            for c in meta.columns
        ],
        "parquet": pq_meta,
    }


@router.delete("/{table_name}")
def drop_table(table_name: str) -> dict[str, str]:
    try:
        res = engine.execute(f"DROP TABLE {table_name}", use_cache=False)
    except EngineError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"message": res.message or f"Dropped '{table_name}'"}


@router.get("/{table_name}/preview")
def preview_table(table_name: str, limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    try:
        res = engine.execute(f"SELECT * FROM {table_name} LIMIT {limit}", use_cache=False)
    except EngineError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return res.to_dict()


@router.post("/{table_name}/rows")
def ingest_rows(table_name: str, req: InsertRowsRequest) -> dict[str, Any]:
    try:
        return engine.bulk_load_rows(table_name, req.rows, operation="INSERT")
    except (EngineError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{table_name}/csv")
async def upload_csv(table_name: str, file: UploadFile = File(...)) -> dict[str, Any]:
    meta = engine.catalog.get_table(table_name)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found")
    content = await file.read()
    try:
        text = content.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        rows = [dict(r) for r in reader]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc
    if not rows:
        raise HTTPException(status_code=400, detail="CSV contains no data rows")
    try:
        res = engine.bulk_load_rows(table_name, rows, operation="BULK_LOAD")
    except (EngineError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    res["filename"] = file.filename
    return res


@router.get("/{table_name}/segments")
def list_table_segments(table_name: str) -> dict[str, Any]:
    try:
        res = engine.execute(f"SHOW SEGMENTS FROM {table_name}", use_cache=False)
    except EngineError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    total_rows = sum(int(r["row_count"]) for r in res.rows)
    total_del = sum(int(r["deleted_count"]) for r in res.rows)
    return {
        "table": table_name.lower(),
        "segment_count": res.row_count,
        "total_rows": total_rows,
        "deleted_rows": total_del,
        "delete_ratio": round(total_del / total_rows, 4) if total_rows else 0.0,
        "segments": res.rows,
    }


@router.post("/{table_name}/compact")
def compact_table(table_name: str) -> dict[str, Any]:
    try:
        return engine.compact_table(table_name)
    except EngineError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
