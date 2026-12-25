"""REST endpoints for the 1 FE + 3 BE distributed NovaLake Core cluster."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from cluster.coordinator import ClusterCoordinator
from engine.executor import EngineError

router = APIRouter(prefix="/api/cluster", tags=["Distributed Cluster"])

_coordinator: ClusterCoordinator | None = None


def get_coordinator() -> ClusterCoordinator:
    global _coordinator
    if _coordinator is None:
        _coordinator = ClusterCoordinator(start_heartbeat=True)
    return _coordinator


class ClusterQueryRequest(BaseModel):
    sql: str


class ClusterCompactRequest(BaseModel):
    table_name: str | None = None


@router.get("/status")
def cluster_status() -> dict[str, Any]:
    return get_coordinator().status_snapshot()


@router.get("/tablets")
def cluster_tablets() -> dict[str, Any]:
    return get_coordinator().tablet_matrix()


@router.post("/heartbeat")
def poll_heartbeat() -> dict[str, Any]:
    coord = get_coordinator()
    coord.poll_heartbeats_once()
    return coord.status_snapshot()


@router.post("/query")
def run_cluster_query(req: ClusterQueryRequest) -> dict[str, Any]:
    coord = get_coordinator()
    try:
        upper = req.sql.strip().upper()
        if upper.startswith("UPDATE ") or upper.startswith("DELETE "):
            return coord.execute_dml(req.sql)
        return coord.execute_query(req.sql)
    except (EngineError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/trace/latest")
def latest_trace() -> dict[str, Any]:
    trace = get_coordinator().latest_trace
    return trace or {"fragment_trace": [], "message": "No distributed queries executed yet"}


@router.post("/compact")
def compact_cluster(req: ClusterCompactRequest | None = None) -> dict[str, Any]:
    table = req.table_name if req else None
    return get_coordinator().compact_all(table_name=table)


@router.post("/repair")
def repair_cluster() -> dict[str, Any]:
    return get_coordinator().repair_replicas()
