"""FastAPI entrypoint serving NovaLake Core's REST API and Studio UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .routers import analytics, cluster, mvs, query, snapshots, tables

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title="NovaLake Core API",
    version="2.0.0",
    description=(
        "Standalone distributed columnar OLAP engine built from scratch on Apache Arrow & Parquet: "
        "1 FE + 3 BE MPP cluster, hash-sharded tablets with replication, 2PC writes, Arrow IPC "
        "scatter-gather + 2-phase aggregation, heartbeat failover, delta segments & delete vectors, "
        "materialized views, snapshot time travel, and Studio UI."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analytics.router)
app.include_router(cluster.router)
app.include_router(query.router)
app.include_router(tables.router)
app.include_router(snapshots.router)
app.include_router(mvs.router)


@app.on_event("startup")
def _start_cluster_heartbeat() -> None:
    cluster.get_coordinator()


@app.on_event("shutdown")
def _stop_cluster_heartbeat() -> None:
    if cluster._coordinator is not None:
        cluster._coordinator.stop()

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def studio_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
