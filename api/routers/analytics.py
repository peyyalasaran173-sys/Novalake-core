"""Overview KPIs, health, cache metrics, and live benchmark runner endpoints."""

from __future__ import annotations

import statistics
import time
from typing import Any

from fastapi import APIRouter, HTTPException

from engine.executor import EngineError

from ..deps import engine, history

router = APIRouter(prefix="/api", tags=["Analytics & Health"])


@router.get("/health")
def health() -> dict[str, Any]:
    return {"engine": "NovaLake Core", "version": "1.0.0", "status": "healthy", **engine.engine_stats()}


@router.get("/overview")
def overview() -> dict[str, Any]:
    stats = engine.engine_stats()
    revenue_by_region: list[dict[str, Any]] = []
    status_breakdown: list[dict[str, Any]] = []
    total_revenue = 0.0
    total_orders = 0

    if engine.catalog.get_table("orders"):
        r1 = engine.execute(
            "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue "
            "FROM orders GROUP BY region ORDER BY revenue DESC",
            use_cache=True,
        )
        revenue_by_region = r1.rows
        total_revenue = round(sum(float(r["revenue"] or 0) for r in r1.rows), 2)
        total_orders = sum(int(r["orders"] or 0) for r in r1.rows)

        r2 = engine.execute(
            "SELECT status, COUNT(*) AS orders, SUM(amount) AS revenue "
            "FROM orders GROUP BY status ORDER BY orders DESC",
            use_cache=True,
        )
        status_breakdown = r2.rows

    return {
        "stats": stats,
        "total_orders": total_orders,
        "total_revenue": total_revenue,
        "revenue_by_region": revenue_by_region,
        "status_breakdown": status_breakdown,
    }


def _time_query(sql: str, runs: int = 5, use_cache: bool = False) -> dict[str, Any]:
    times: list[float] = []
    row_count = 0
    mv_used = None
    for _ in range(runs):
        t0 = time.perf_counter()
        res = engine.execute(sql, use_cache=use_cache)
        times.append(round((time.perf_counter() - t0) * 1000, 2))
        row_count = res.row_count
        mv_used = res.mv_used
    return {
        "runs": runs,
        "row_count": row_count,
        "mv_used": mv_used,
        "min_ms": min(times),
        "p50_ms": round(statistics.median(times), 2),
        "max_ms": max(times),
        "samples_ms": times,
    }


@router.post("/benchmarks/run")
def run_benchmarks() -> dict[str, Any]:
    if not engine.catalog.get_table("orders"):
        raise HTTPException(status_code=400, detail="Seed the 'orders' table first via scripts/seed_ecommerce.py")

    queries = [
        {
            "id": "agg_region",
            "label": "Regional Revenue Rollup (GROUP BY + MV Rewrite)",
            "sql": "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue FROM orders GROUP BY region ORDER BY revenue DESC",
        },
        {
            "id": "filter_pushdown",
            "label": "Filtered Scan (Predicate Pushdown)",
            "sql": "SELECT order_id, region, category, amount FROM orders WHERE status = 'completed' AND amount > 500 ORDER BY amount DESC LIMIT 50",
        },
        {
            "id": "hash_join",
            "label": "Hash Join (orders ⋈ customers)",
            "sql": "SELECT c.tier, COUNT(*) AS orders, SUM(o.amount) AS revenue FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.tier ORDER BY revenue DESC",
        },
        {
            "id": "top_categories",
            "label": "Category Aggregation (100k vectorized scan)",
            "sql": "SELECT category, COUNT(*) AS orders, AVG(amount) AS avg_order, SUM(amount) AS revenue FROM orders GROUP BY category ORDER BY revenue DESC",
        },
    ]

    results = []
    for q in queries:
        try:
            cold = _time_query(q["sql"], runs=5, use_cache=False)
            # Warm cache once before measuring cached latency.
            engine.execute(q["sql"], use_cache=True)
            warm = _time_query(q["sql"], runs=5, use_cache=True)
            results.append(
                {
                    "id": q["id"],
                    "label": q["label"],
                    "sql": q["sql"],
                    "uncached": cold,
                    "cached": warm,
                }
            )
        except EngineError as exc:
            results.append({"id": q["id"], "label": q["label"], "error": str(exc)})

    payload = {
        "row_count": engine.catalog.get_table("orders").row_count,  # type: ignore[union-attr]
        "benchmarks": results,
    }
    history.save_benchmark(payload)
    return payload


@router.get("/benchmarks/latest")
def latest_benchmark() -> dict[str, Any]:
    latest = history.latest_benchmark()
    if not latest:
        return {"benchmarks": [], "row_count": 0}
    return latest
