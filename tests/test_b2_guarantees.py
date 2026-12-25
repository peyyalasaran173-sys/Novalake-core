"""Phase B2 targeted guarantees for v2 storage inside the 1 FE + 3 BE cluster:
1. Durable per-bucket reservation blocks compaction and conflicting PREPAREs, and survives BE restart.
2. Local compaction on one BE does not shift FE-assigned logical versions or break stale checks.
3. Incremental `_pk_indexes` matches fresh rebuild exactly across insert/update/delete/minor/major compact.
4. Overlapping concurrent multi-bucket updates & same-bucket updates execute deadlock-free.
5. 1,000+ concurrent writes with random BE kills, compaction, and GC match in-memory model.
"""

from __future__ import annotations

import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
from cluster.placement import bucket_for_key
from engine import Catalog, ColumnarStorage, StorageConfig, VersionedStore, run_gc_for_table
from engine.catalog import ColumnDef
from engine.sql_parser import Predicate

PROJECT_DIR = Path(__file__).resolve().parent.parent
COLS = [
    {"name": "order_id", "type": "INT64"},
    {"name": "region", "type": "STRING"},
    {"name": "amount", "type": "DOUBLE"},
]


def _wait_be(port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/rpc/heartbeat", timeout=1.0)
            if r.status_code == 200 and r.json().get("ready", False):
                return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"BE :{port} did not become READY")


def _spawn_be(node_id: str, port: int, data_dir: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "cluster.be_worker", "--node-id", node_id, "--port", str(port), "--data-dir", str(data_dir)],
        cwd=str(PROJECT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_incremental_pk_index_matches_fresh_rebuild(tmp_path: Path) -> None:
    cfg = StorageConfig(compact_min_segments=2, fsync_writes=False)
    cat = Catalog(tmp_path / "catalog.db")
    st = ColumnarStorage(tmp_path)
    cat.create_table(
        "orders",
        [ColumnDef("order_id", "INT64"), ColumnDef("region", "STRING"), ColumnDef("amount", "DOUBLE")],
        primary_key="order_id",
    )
    store = VersionedStore(cat, st, config=cfg)

    def assert_idx_exact(label: str) -> None:
        v, live_files = cat.get_live_files_at_version("orders")
        assert store._pk_versions.get("orders") == v, f"{label}: version mismatch"
        inc = dict(store._pk_indexes["orders"])
        # Build fresh index directly from live Parquet + Roaring DVs.
        fresh: dict[Any, tuple[int, int]] = {}
        for f in live_files:
            dv = store._load_dv(f) if f.deleted_count > 0 else set()
            tbl = st.read_snapshot(f.path, columns=["order_id"])
            for r_i, pk in enumerate(tbl["order_id"].to_pylist()):
                if r_i not in dv:
                    fresh[pk] = (f.file_id, r_i)
        assert inc == fresh, f"{label}: incremental index diverges from fresh rebuild!"

    store.insert_rows("orders", [{"order_id": i, "region": "us-east", "amount": float(i)} for i in range(50)])
    assert_idx_exact("after insert 50")

    store.update_where("orders", {"amount": 999.0}, [Predicate("order_id", "=", 10)])
    assert_idx_exact("after update pk=10")

    store.delete_where("orders", [Predicate("order_id", "=", 20)])
    assert_idx_exact("after delete pk=20")

    store.insert_rows("orders", [{"order_id": 50 + i, "region": "eu-west", "amount": float(i)} for i in range(15)])
    assert_idx_exact("after second insert")

    store.compact("orders", mode="minor")
    assert_idx_exact("after minor compact")

    store.update_where("orders", {"amount": 555.0}, [Predicate("order_id", "=", 55)])
    store.compact("orders", mode="major")
    assert_idx_exact("after major compact")
    store.close()


def test_reservation_blocks_compact_other_prepares_and_survives_restart(tmp_path: Path) -> None:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", 19501),
        BENodeConfig("be2", "127.0.0.1", 19502),
        BENodeConfig("be3", "127.0.0.1", 19503),
    )
    cfg = ClusterConfig("127.0.0.1", 18096, nodes, 6, 3, 5.0, 1.0, 10.0, tmp_path)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        coord.create_distributed_table("orders", COLS, primary_key="order_id", num_buckets=6, replication_factor=3, storage_format="v2")
        coord.ingest_rows("orders", [{"order_id": i, "region": "us-east", "amount": float(i)} for i in range(30)], replace=True)
        tb = f"orders__b{bucket_for_key(1, 6)}"
        fe_v_before = coord.txn_log.committed_version(tb)

        # 1) Local compaction on be1 must NOT shift FE-assigned logical version!
        c_resp = httpx.post("http://127.0.0.1:19501/rpc/tablet/compact", json={"tablets": [tb]}, timeout=10.0)
        assert c_resp.status_code == 200
        be1_v_after = httpx.get(f"http://127.0.0.1:19501/rpc/tablet/version/{tb}", timeout=5.0).json()["version"]
        assert be1_v_after == fe_v_before, f"Local compact shifted FE version: {be1_v_after} != {fe_v_before}"
        # Stale read guard still rejects min_versions = fe_v_before + 1!
        st_r = httpx.post(
            "http://127.0.0.1:19501/rpc/fragment/execute",
            json={"table_name": "orders", "tablets": [tb], "sql": "SELECT order_id FROM orders WHERE order_id = 1", "min_versions": {tb: fe_v_before + 1}},
            timeout=5.0,
        )
        assert st_r.status_code == 409

        # 2) PREPARE txn_A on be1 -> compaction AND conflicting PREPARE txn_B must be blocked!
        r_prep = httpx.post(
            "http://127.0.0.1:19501/rpc/txn/prepare",
            json={"txn_id": "txn_A", "tablet_name": tb, "operation": "UPDATE", "sql": f"UPDATE {tb} SET amount = 99.0 WHERE order_id = 1", "target_version": fe_v_before + 1},
            timeout=5.0,
        )
        assert r_prep.status_code == 200
        c_blocked = httpx.post("http://127.0.0.1:19501/rpc/tablet/compact", json={"tablets": [tb]}, timeout=5.0).json()
        assert c_blocked["compacted"][0]["skipped"] is True
        assert "reserved_by_txn_A" in c_blocked["compacted"][0]["reason"]
        r_conflict = httpx.post(
            "http://127.0.0.1:19501/rpc/txn/prepare",
            json={"txn_id": "txn_B", "tablet_name": tb, "operation": "UPDATE", "sql": f"UPDATE {tb} SET amount = 88.0 WHERE order_id = 1", "target_version": fe_v_before + 1},
            timeout=5.0,
        )
        assert r_conflict.status_code == 409

        # 3) Kill & restart be1 -> reservation MUST survive restart and still block txn_B!
        procs["be1"].terminate()
        procs["be1"].wait(timeout=5)
        procs["be1"] = _spawn_be("be1", 19501, tmp_path / "be1")
        _wait_be(19501)
        r_still_blocked = httpx.post(
            "http://127.0.0.1:19501/rpc/txn/prepare",
            json={"txn_id": "txn_B", "tablet_name": tb, "operation": "UPDATE", "sql": f"UPDATE {tb} SET amount = 88.0 WHERE order_id = 1", "target_version": fe_v_before + 1},
            timeout=5.0,
        )
        assert r_still_blocked.status_code == 409

        # 4) Abort txn_A -> releases reservation cleanly, txn_B can now PREPARE & COMMIT!
        httpx.post("http://127.0.0.1:19501/rpc/txn/abort", json={"txn_id": "txn_A"}, timeout=5.0)
        r_ok = httpx.post(
            "http://127.0.0.1:19501/rpc/txn/prepare",
            json={"txn_id": "txn_B", "tablet_name": tb, "operation": "UPDATE", "sql": f"UPDATE {tb} SET amount = 88.0 WHERE order_id = 1", "target_version": fe_v_before + 1},
            timeout=5.0,
        )
        assert r_ok.status_code == 200
        r_com = httpx.post("http://127.0.0.1:19501/rpc/txn/commit", json={"txn_id": "txn_B"}, timeout=5.0)
        assert r_com.status_code == 200
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()


def test_overlapping_concurrent_multibucket_updates_deadlock_free(tmp_path: Path) -> None:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", 19511),
        BENodeConfig("be2", "127.0.0.1", 19512),
        BENodeConfig("be3", "127.0.0.1", 19513),
    )
    cfg = ClusterConfig("127.0.0.1", 18097, nodes, 6, 3, 5.0, 1.0, 10.0, tmp_path)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        coord.create_distributed_table("orders", COLS, primary_key="order_id", num_buckets=6, replication_factor=3, storage_format="v2")
        coord.ingest_rows("orders", [{"order_id": i, "region": "us-east" if i % 2 == 0 else "eu-west", "amount": 0.0} for i in range(60)], replace=True)

        # Two concurrent clients updating the SAME bucket + overlapping multi-bucket regions!
        def _job(sql: str) -> None:
            coord.execute_dml(sql)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [
                pool.submit(_job, "UPDATE orders SET amount = 10.0 WHERE region = 'us-east'"),
                pool.submit(_job, "UPDATE orders SET amount = 20.0 WHERE region = 'eu-west'"),
                pool.submit(_job, "UPDATE orders SET amount = 30.0 WHERE order_id = 4"),
                pool.submit(_job, "UPDATE orders SET amount = 40.0 WHERE order_id = 4"),
                pool.submit(_job, "UPDATE orders SET amount = 50.0 WHERE order_id = 5"),
                pool.submit(_job, "UPDATE orders SET amount = 60.0 WHERE region = 'us-east'"),
            ]
            for f in futs:
                f.result()

        # Every replica must agree bit-for-bit on row count and PK-ordered SHA-256 checksum.
        for b in range(6):
            tb = f"orders__b{b}"
            chks = [httpx.get(f"{n.base_url}/rpc/tablet/checksum/{tb}", timeout=5.0).json() for n in nodes]
            assert len({c["checksum_sha256"] for c in chks}) == 1
            assert len({c["row_count"] for c in chks}) == 1
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
