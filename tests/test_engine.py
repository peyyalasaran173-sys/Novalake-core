"""Unit & integration test suite for NovaLake Core engine and FastAPI routes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from engine import NovaLakeEngine
from engine.sql_parser import SQLSyntaxError, parse_sql


@pytest.fixture()
def eng(tmp_path: Path) -> NovaLakeEngine:
    e = NovaLakeEngine(tmp_path / "data")
    e.execute(
        "CREATE TABLE customers (customer_id INT64, region STRING, tier STRING) PRIMARY KEY (customer_id)"
    )
    e.execute(
        "CREATE TABLE orders (order_id INT64, customer_id INT64, region STRING, amount DOUBLE, status STRING) PRIMARY KEY (order_id)"
    )
    e.execute(
        "INSERT INTO customers VALUES (1, 'us-east', 'enterprise'), (2, 'europe', 'pro')"
    )
    e.execute(
        "INSERT INTO orders VALUES "
        "(10, 1, 'us-east', 200.0, 'completed'), "
        "(11, 1, 'us-east', 100.0, 'pending'), "
        "(12, 2, 'europe', 350.0, 'completed')"
    )
    return e


def test_parser_rejects_bad_sql() -> None:
    with pytest.raises(SQLSyntaxError):
        parse_sql("FROBULATE orders")


def test_pk_upsert_update_delete_and_time_travel(eng: NovaLakeEngine) -> None:
    snaps_before = eng.catalog.list_snapshots("orders")
    snap_initial = snaps_before[-1].snapshot_id

    # Primary Key upsert overwrites order 11 in place.
    eng.execute("INSERT INTO orders VALUES (11, 1, 'us-east', 175.0, 'completed')")
    r = eng.execute("SELECT amount, status FROM orders WHERE order_id = 11", use_cache=False)
    assert r.rows == [{"amount": 175.0, "status": "completed"}]

    # Update & delete.
    eng.execute("UPDATE orders SET amount = 250.0 WHERE order_id = 10")
    eng.execute("DELETE FROM orders WHERE order_id = 12")
    assert eng.execute("SELECT COUNT(*) AS cnt FROM orders", use_cache=False).rows[0]["cnt"] == 2

    # Time travel back to pre-mutation snapshot sees all 3 original rows.
    hist = eng.execute(
        f"SELECT * FROM orders VERSION AS OF {snap_initial} ORDER BY order_id",
        use_cache=False,
    )
    assert hist.row_count == 3
    assert hist.rows[1]["status"] == "pending"


def test_projection_pruning_and_predicate_pushdown(eng: NovaLakeEngine) -> None:
    exp = eng.execute(
        "EXPLAIN SELECT region, amount FROM orders WHERE status = 'completed' AND amount > 150"
    )
    assert "pruned_columns=['amount', 'region', 'status']" in (exp.explain_text or "")
    assert "pushed_filters=" in (exp.explain_text or "")

    res = eng.execute(
        "SELECT region, amount FROM orders WHERE status = 'completed' AND amount > 150 ORDER BY amount DESC"
    )
    assert res.row_count == 2
    assert res.rows[0]["region"] == "europe"


def test_hash_join(eng: NovaLakeEngine) -> None:
    res = eng.execute(
        "SELECT c.tier, COUNT(*) AS orders, SUM(o.amount) AS revenue "
        "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
        "GROUP BY c.tier ORDER BY revenue DESC"
    )
    assert res.rows[0]["tier"] == "pro"
    assert res.rows[0]["revenue"] == 350.0
    assert res.rows[1]["tier"] == "enterprise"
    assert res.rows[1]["revenue"] == 300.0


def test_materialized_view_auto_rewrite(eng: NovaLakeEngine) -> None:
    eng.execute(
        "CREATE MATERIALIZED VIEW mv_reg AS "
        "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue FROM orders GROUP BY region"
    )
    res = eng.execute(
        "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue FROM orders GROUP BY region ORDER BY revenue DESC",
        use_cache=False,
    )
    assert res.mv_used == "mv_reg"
    assert "MV_REWRITE: YES (mv_reg)" in (res.explain_text or "")
    assert res.rows[0]["region"] == "europe"


def test_ttl_cache_hit_and_invalidation(eng: NovaLakeEngine) -> None:
    sql = "SELECT COUNT(*) AS cnt FROM orders"
    r1 = eng.execute(sql, use_cache=True)
    r2 = eng.execute(sql, use_cache=True)
    assert r1.cache_hit is False
    assert r2.cache_hit is True

    # Write must invalidate cache so reads never return stale counts.
    eng.execute("INSERT INTO orders VALUES (99, 2, 'europe', 50.0, 'completed')")
    r3 = eng.execute(sql, use_cache=True)
    assert r3.cache_hit is False
    assert r3.rows[0]["cnt"] == 4


def test_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ["NOVALAKE_DATA_DIR"] = str(tmp_path / "api_data")
    import importlib
    import api.deps as deps
    import api.main as main_mod

    importlib.reload(deps)
    importlib.reload(main_mod)
    client = TestClient(main_mod.app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200

    # Create table & ingest rows via REST API.
    r = client.post(
        "/api/tables",
        json={
            "name": "shipments",
            "columns": [
                {"name": "id", "type": "INT64"},
                {"name": "carrier", "type": "STRING"},
                {"name": "cost", "type": "DOUBLE"},
            ],
            "primary_key": "id",
        },
    )
    assert r.status_code == 200

    r_ins = client.post(
        "/api/tables/shipments/rows",
        json={"rows": [{"id": 1, "carrier": "ups", "cost": 12.5}, {"id": 2, "carrier": "fedex", "cost": 19.0}]},
    )
    assert r_ins.status_code == 200
    assert r_ins.json()["total_rows"] == 2

    r_q = client.post("/api/query", json={"sql": "SELECT carrier, SUM(cost) AS total FROM shipments GROUP BY carrier ORDER BY total DESC"})
    assert r_q.status_code == 200
    assert r_q.json()["rows"][0]["carrier"] == "fedex"

    r_snaps = client.get("/api/tables/shipments/snapshots")
    assert r_snaps.status_code == 200
    assert r_snaps.json()["count"] == 2


def test_delta_segments_delvec_zone_maps_and_compaction(tmp_path: Path) -> None:
    e = NovaLakeEngine(tmp_path / "seg_data", auto_compact=False)
    e.execute(
        "CREATE TABLE items (id INT64, name STRING, price DOUBLE) PRIMARY KEY (id)"
    )
    # Write 2 distinct delta segments with non-overlapping ID ranges for zone-map pruning.
    e.execute("INSERT INTO items VALUES (1, 'a', 10.0), (2, 'b', 20.0)")
    e.execute("INSERT INTO items VALUES (100, 'c', 30.0), (101, 'd', 40.0)")
    snap_before_mut = e.catalog.list_snapshots("items")[-1].snapshot_id

    # Zone-map pruning should skip the [1..2] segment when filtering id = 100.
    q = e.execute("SELECT name FROM items WHERE id = 100", use_cache=False)
    assert q.rows == [{"name": "c"}]
    assert q.storage_stats.get("segments_pruned", 0) >= 1

    # DELETE marks row in delete vector with 0 Parquet bytes written.
    d = e.execute("DELETE FROM items WHERE id = 1")
    assert d.storage_stats["delta_bytes"] == 0
    assert e.execute("SELECT COUNT(*) AS cnt FROM items", use_cache=False).rows[0]["cnt"] == 3

    # UPDATE writes only a 1-row delta segment.
    u = e.execute("UPDATE items SET price = 99.0 WHERE id = 2")
    assert u.row_count == 1
    assert u.storage_stats["delta_bytes"] > 0

    # SHOW SEGMENTS exposes active base + delta segments and delete counts.
    segs = e.execute("SHOW SEGMENTS FROM items", use_cache=False)
    assert segs.row_count >= 3
    assert sum(r["deleted_count"] for r in segs.rows) == 2

    # COMPACT merges into 1 clean base segment with 0 deleted rows.
    c = e.execute("COMPACT TABLE items")
    assert c.storage_stats["dropped_deleted_rows"] == 2
    segs_after = e.execute("SHOW SEGMENTS FROM items", use_cache=False)
    assert segs_after.row_count == 1
    assert segs_after.rows[0]["deleted_count"] == 0
    assert segs_after.rows[0]["live_rows"] == 3

    # Time travel back to pre-mutation snapshot STILL sees all 4 original rows!
    hist = e.execute(f"SELECT * FROM items VERSION AS OF {snap_before_mut} ORDER BY id", use_cache=False)
    assert hist.row_count == 4
    assert hist.rows[0]["name"] == "a"
    assert hist.rows[1]["price"] == 20.0
