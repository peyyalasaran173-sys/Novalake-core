#!/usr/bin/env python3
"""Seed NovaLake Core with a realistic 100k-row e-commerce dataset.

Creates and populates:
  - customers            (5,000 rows, PK: customer_id)
  - orders               (100,000 rows, PK: order_id, + a follow-up upsert batch for time travel)
  - returns              (12,000 rows, PK: return_id)
  - mv_revenue_by_region (materialized view enabling automatic query rewrite)
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import random
import sys
import time
from pathlib import Path

import pyarrow as pa

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import NovaLakeEngine
from engine.storage import build_arrow_schema

REGIONS = ["north-america", "europe", "asia-pacific", "latam"]
REGION_WEIGHTS = [0.42, 0.28, 0.21, 0.09]
CATEGORIES = ["electronics", "apparel", "home-kitchen", "sports", "beauty", "books"]
CAT_PRICE_RANGE = {
    "electronics": (89.0, 1499.0),
    "apparel": (24.0, 210.0),
    "home-kitchen": (32.0, 480.0),
    "sports": (28.0, 620.0),
    "beauty": (15.0, 145.0),
    "books": (10.0, 65.0),
}
STATUSES = ["completed", "shipped", "processing", "returned", "cancelled"]
STATUS_WEIGHTS = [0.58, 0.20, 0.08, 0.10, 0.04]
TIERS = ["free", "pro", "enterprise"]
TIER_WEIGHTS = [0.62, 0.28, 0.10]
RETURN_REASONS = ["damaged", "wrong_size", "not_as_described", "late_delivery", "changed_mind"]

BASE_DATE = dt.date(2025, 1, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate local e-commerce source tables in data/.")
    parser.add_argument("--force", action="store_true", help="Allow dropping and overwriting existing tables.")
    args = parser.parse_args()

    rng = random.Random(42)
    data_dir = Path(os.environ.get("NOVALAKE_DATA_DIR", str(ROOT / "data")))
    engine = NovaLakeEngine(data_dir)

    existing = [tbl for tbl in ("returns", "orders", "customers") if engine.catalog.get_table(tbl) is not None]
    if existing and not args.force:
        print(
            f"ERROR: Existing table(s) {existing} found in {data_dir}. "
            f"Refusing to overwrite existing data (pass --force to override).",
            file=sys.stderr,
        )
        sys.exit(1)

    t0 = time.perf_counter()
    print(f"Seeding NovaLake Core data directory: {data_dir}")

    # Recreate tables cleanly for idempotent seeding.
    for tbl in ("returns", "orders", "customers"):
        engine.execute(f"DROP TABLE IF EXISTS {tbl}", use_cache=False)

    engine.execute(
        "CREATE TABLE customers (customer_id INT64, region STRING, tier STRING, signup_date STRING) PRIMARY KEY (customer_id)",
        use_cache=False,
    )
    engine.execute(
        "CREATE TABLE orders (order_id INT64, customer_id INT64, region STRING, category STRING, amount DOUBLE, status STRING, order_date STRING) PRIMARY KEY (order_id) PARTITION BY (region)",
        use_cache=False,
    )
    engine.execute(
        "CREATE TABLE returns (return_id INT64, order_id INT64, reason STRING, refund_amount DOUBLE, return_date STRING) PRIMARY KEY (return_id)",
        use_cache=False,
    )

    # 1. Customers (5,000 rows)
    n_customers = 5_000
    c_ids = list(range(1, n_customers + 1))
    c_regions = rng.choices(REGIONS, weights=REGION_WEIGHTS, k=n_customers)
    c_tiers = rng.choices(TIERS, weights=TIER_WEIGHTS, k=n_customers)
    c_dates = [(BASE_DATE - dt.timedelta(days=rng.randint(1, 730))).isoformat() for _ in range(n_customers)]

    cust_schema = build_arrow_schema(engine.catalog.get_table("customers").columns)  # type: ignore[union-attr]
    cust_table = pa.table(
        {"customer_id": c_ids, "region": c_regions, "tier": c_tiers, "signup_date": c_dates},
        schema=cust_schema,
    )
    res_c = engine.replace_table_arrow("customers", cust_table, operation="BULK_LOAD")
    print(f"  customers: {res_c['total_rows']:,} rows ({res_c['size_bytes'] / 1024:.1f} KB)")

    # 2. Orders (100,000 rows)
    n_orders = 100_000
    o_ids = list(range(1, n_orders + 1))
    o_custs = [rng.randint(1, n_customers) for _ in range(n_orders)]
    o_regions = [c_regions[cid - 1] for cid in o_custs]
    o_cats = [CATEGORIES[rng.randrange(len(CATEGORIES))] for _ in range(n_orders)]
    o_amounts = [round(rng.uniform(*CAT_PRICE_RANGE[cat]), 2) for cat in o_cats]
    o_statuses = rng.choices(STATUSES, weights=STATUS_WEIGHTS, k=n_orders)
    o_dates = [(BASE_DATE + dt.timedelta(days=rng.randint(0, 720))).isoformat() for _ in range(n_orders)]

    ord_schema = build_arrow_schema(engine.catalog.get_table("orders").columns)  # type: ignore[union-attr]
    ord_table = pa.table(
        {
            "order_id": o_ids,
            "customer_id": o_custs,
            "region": o_regions,
            "category": o_cats,
            "amount": o_amounts,
            "status": o_statuses,
            "order_date": o_dates,
        },
        schema=ord_schema,
    )
    res_o = engine.replace_table_arrow("orders", ord_table, operation="BULK_LOAD")
    print(f"  orders:    {res_o['total_rows']:,} rows ({res_o['size_bytes'] / 1024 / 1024:.2f} MB)")

    # Apply a small follow-up upsert batch so snapshot history demonstrates time travel immediately.
    upsert_batch = [
        {
            "order_id": 100_000 + i,
            "customer_id": i,
            "region": c_regions[i - 1],
            "category": "electronics",
            "amount": round(rng.uniform(450.0, 1299.0), 2),
            "status": "completed",
            "order_date": "2026-12-24",
        }
        for i in range(1, 26)
    ]
    res_u = engine.bulk_load_rows("orders", upsert_batch, operation="INSERT")
    print(f"  orders upsert snapshot #{res_u['snapshot_id']}: +{res_u['rows_written']} rows ({res_u['total_rows']:,} total)")

    # 3. Returns (12,000 rows tied to real order IDs)
    n_returns = 12_000
    sampled_order_ids = rng.sample(o_ids, k=n_returns)
    r_ids = list(range(1, n_returns + 1))
    r_reasons = [RETURN_REASONS[rng.randrange(len(RETURN_REASONS))] for _ in range(n_returns)]
    r_refunds = [round(o_amounts[oid - 1] * rng.uniform(0.5, 1.0), 2) for oid in sampled_order_ids]
    r_dates = [(BASE_DATE + dt.timedelta(days=rng.randint(14, 725))).isoformat() for _ in range(n_returns)]

    ret_schema = build_arrow_schema(engine.catalog.get_table("returns").columns)  # type: ignore[union-attr]
    ret_table = pa.table(
        {
            "return_id": r_ids,
            "order_id": sampled_order_ids,
            "reason": r_reasons,
            "refund_amount": r_refunds,
            "return_date": r_dates,
        },
        schema=ret_schema,
    )
    res_r = engine.replace_table_arrow("returns", ret_table, operation="BULK_LOAD")
    print(f"  returns:   {res_r['total_rows']:,} rows ({res_r['size_bytes'] / 1024:.1f} KB)")

    # 4. Pre-aggregated Materialized View for automatic query rewrite.
    mv_res = engine.execute(
        "CREATE MATERIALIZED VIEW mv_revenue_by_region AS "
        "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue FROM orders GROUP BY region",
        use_cache=False,
    )
    print(f"  {mv_res.message}")

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.2f}s. Total Parquet storage: {engine.storage.total_storage_bytes() / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
