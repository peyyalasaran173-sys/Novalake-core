"""Tests for the distributed 1 FE + 3 BE NovaLake Core cluster."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pyarrow as pa
import pytest

from cluster.arrow_ipc import ipc_bytes_to_table, table_to_ipc_bytes
from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
from cluster.placement import bucket_for_key, build_table_placement
from engine import NovaLakeEngine

PROJECT_DIR = Path(__file__).resolve().parent.parent


def test_stable_hash_placement_and_fault_tolerance() -> None:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", 9101),
        BENodeConfig("be2", "127.0.0.1", 9102),
        BENodeConfig("be3", "127.0.0.1", 9103),
    )
    placements = build_table_placement("orders", nodes, num_buckets=6, replication_factor=2)
    assert len(placements) == 6
    for p in placements:
        assert len(p.replicas) == 2
        assert len(set(p.replicas)) == 2  # primary & replica on distinct BEs

    # Killing any single BE must leave >= 1 live replica for every single bucket.
    for dead_node in ("be1", "be2", "be3"):
        for p in placements:
            survivors = [r for r in p.replicas if r != dead_node]
            assert len(survivors) >= 1

    # Hash routing is deterministic for identical keys.
    assert bucket_for_key(42, 6) == bucket_for_key("42", 6)
    assert 0 <= bucket_for_key(999, 6) < 6


def test_arrow_ipc_roundtrip_and_size() -> None:
    tbl = pa.table(
        {
            "region": ["us-east", "eu-west", "ap-south"] * 50,
            "orders": list(range(150)),
            "revenue": [round(i * 12.5, 2) for i in range(150)],
        }
    )
    ipc_buf = table_to_ipc_bytes(tbl)
    decoded = ipc_bytes_to_table(ipc_buf)
    assert decoded.num_rows == tbl.num_rows
    assert decoded.column_names == tbl.column_names
    assert decoded.to_pylist() == tbl.to_pylist()
    json_size = len(json.dumps(tbl.to_pylist()).encode("utf-8"))
    assert len(ipc_buf) < json_size


def _wait_be(port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/rpc/heartbeat", timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"BE on :{port} did not come up within {timeout}s")


def _spawn_be(node_id: str, port: int, data_dir: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "cluster.be_worker",
            "--node-id",
            node_id,
            "--port",
            str(port),
            "--data-dir",
            str(data_dir),
        ],
        cwd=str(PROJECT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@pytest.mark.parametrize("storage_format", ["legacy", "v2"])
def test_distributed_2pc_agg_join_failover_and_catchup(tmp_path: Path, storage_format: str) -> None:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", 19101),
        BENodeConfig("be2", "127.0.0.1", 19102),
        BENodeConfig("be3", "127.0.0.1", 19103),
    )
    procs: dict[str, subprocess.Popen[bytes]] = {}
    try:
        for n in nodes:
            procs[n.node_id] = _spawn_be(n.node_id, n.port, tmp_path / n.node_id)
        for n in nodes:
            _wait_be(n.port)

        cfg = ClusterConfig(
            fe_host="127.0.0.1",
            fe_port=18080,
            be_nodes=nodes,
            num_buckets=6,
            replication_factor=3,
            heartbeat_interval_s=5.0,
            heartbeat_timeout_s=1.0,
            rpc_timeout_s=10.0,
            data_root=tmp_path,
        )
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        assert set(coord.alive_nodes()) == {"be1", "be2", "be3"}

        # Seed matching single-node reference engine for exact correctness checks.
        ref = NovaLakeEngine(tmp_path / "ref", auto_compact=False)
        ref.execute("CREATE TABLE customers (customer_id INT64, tier STRING) PRIMARY KEY (customer_id)")
        ref.execute("CREATE TABLE orders (order_id INT64, customer_id INT64, region STRING, amount DOUBLE, status STRING) PRIMARY KEY (order_id)")

        customers = [
            {"customer_id": 1, "tier": "enterprise"},
            {"customer_id": 2, "tier": "pro"},
            {"customer_id": 3, "tier": "free"},
        ]
        orders = [
            {"order_id": i, "customer_id": (i % 3) + 1, "region": ["us-east", "eu-west", "ap-south"][i % 3], "amount": float((i + 1) * 10), "status": "completed"}
            for i in range(60)
        ]
        ref.bulk_load_rows("customers", customers)
        ref.bulk_load_rows("orders", orders)

        # Create broadcast dim + hash-sharded fact table via real 2PC RPCs.
        coord.create_dim_table(
            "customers",
            [{"name": "customer_id", "type": "INT64"}, {"name": "tier", "type": "STRING"}],
            primary_key="customer_id",
        )
        coord.ingest_rows("customers", customers, replace=True)

        coord.create_distributed_table(
            "orders",
            [
                {"name": "order_id", "type": "INT64"},
                {"name": "customer_id", "type": "INT64"},
                {"name": "region", "type": "STRING"},
                {"name": "amount", "type": "DOUBLE"},
                {"name": "status", "type": "STRING"},
            ],
            primary_key="order_id",
            storage_format=storage_format,
        )
        seed_res = coord.ingest_rows("orders", orders, replace=True)
        assert seed_res["buckets_written"] == 6

        # 1) 2-Phase Aggregation matches single-node engine exactly.
        agg_sql = "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue, AVG(amount) AS avg_amt FROM orders GROUP BY region ORDER BY revenue DESC"
        ref_agg = ref.execute(agg_sql, use_cache=False).rows
        dist_agg = coord.execute_query(agg_sql)
        assert dist_agg["mode"] == "2-phase-agg"
        assert dist_agg["rows"] == ref_agg
        assert len(dist_agg["fragment_trace"]) == 3

        # 2) Broadcast join matches single-node engine exactly.
        join_sql = "SELECT c.tier, COUNT(*) AS orders, SUM(o.amount) AS revenue FROM orders o JOIN customers c ON o.customer_id = c.customer_id GROUP BY c.tier ORDER BY revenue DESC"
        ref_join = ref.execute(join_sql, use_cache=False).rows
        dist_join = coord.execute_query(join_sql)
        assert dist_join["broadcast_join"] is True
        assert dist_join["rows"] == ref_join

        # 3) Hash-bucket pruning on PK lookup touches exactly 1 of 6 buckets.
        pk_res = coord.execute_query("SELECT order_id, region, amount FROM orders WHERE order_id = 42")
        assert pk_res["buckets_scanned"] == 1
        assert pk_res["buckets_pruned"] == 5
        assert pk_res["row_count"] == 1
        assert pk_res["rows"][0]["order_id"] == 42

        # 4) Kill BE-3 live -> automatic replica failover keeps results 100% exact.
        procs["be3"].terminate()
        procs["be3"].wait(timeout=5)
        coord.poll_heartbeats_once()
        assert coord.nodes["be3"].status == "DEAD"

        fo_res = coord.execute_query(agg_sql)
        assert fo_res["failover_used"] is True
        assert fo_res["rows"] == ref_agg

        # 5) Write an UPDATE while BE-3 is dead (succeeds via surviving replica quorum).
        upd = coord.execute_dml("UPDATE orders SET amount = 9999.0 WHERE order_id = 2")
        assert upd["buckets_targeted"] == 1
        assert upd["rows_affected"] == 1

        # 6) Restart BE-3 -> heartbeat detects recovery and catches up stale tablets automatically.
        procs["be3"] = _spawn_be("be3", 19103, tmp_path / "be3")
        _wait_be(19103)
        coord.poll_heartbeats_once()
        assert coord.nodes["be3"].status == "ALIVE"
        assert len(coord.catchup_events) >= 1

        # Verify BE-3 itself now serves the updated row.
        target_bucket = bucket_for_key(2, 6)
        resp = httpx.post(
            "http://127.0.0.1:19103/rpc/fragment/execute",
            json={
                "table_name": "orders",
                "tablets": [f"orders__b{target_bucket}"],
                "sql": "SELECT order_id, amount FROM orders WHERE order_id = 2",
                "partial_agg": False,
            },
            timeout=5.0,
        )
        assert resp.status_code == 200
        tbl = ipc_bytes_to_table(resp.content)
        assert tbl.to_pylist() == [{"order_id": 2, "amount": 9999.0}]
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
        for p in procs.values():
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()
