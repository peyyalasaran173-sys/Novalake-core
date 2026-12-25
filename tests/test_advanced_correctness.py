"""Advanced correctness tests:
1. Multi-bucket UPDATE with FE crash (after PREPARE and after COMMIT) -> all-or-nothing.
2. Kill a BE after its PREPARE ack but before COMMIT -> survives cleanly & marks APPLIED on catch-up.
3. 1,050 randomized writes with random BE kill/restart and compaction vs. in-memory dict model.
4. Explicit repl=2 with 1 dead BE aborts cleanly (never commits with 1 ack).
5. Per-bucket replica health reporting (e.g., 2/3 vs 3/3) and SHA-256 verified repair.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest

from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
from engine.executor import EngineError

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
            if httpx.get(f"http://127.0.0.1:{port}/rpc/heartbeat", timeout=1.0).status_code == 200:
                return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"BE :{port} failed to start")


def _spawn_be(node_id: str, port: int, data_dir: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "cluster.be_worker", "--node-id", node_id, "--port", str(port), "--data-dir", str(data_dir)],
        cwd=str(PROJECT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _chk(nodes: tuple[BENodeConfig, ...], tablet: str, alive: list[str]) -> dict[str, dict[str, Any]]:
    return {
        n.node_id: httpx.get(f"{n.base_url}/rpc/tablet/checksum/{tablet}", timeout=5.0).json()
        for n in nodes
        if n.node_id in alive
    }


def _all_match(report: dict[str, dict[str, Any]]) -> None:
    vals = list(report.values())
    assert len(vals) >= 1
    first = vals[0]
    for other in vals[1:]:
        assert other["row_count"] == first["row_count"]
        assert other["checksum_sha256"] == first["checksum_sha256"]


def _make_cfg(tmp_path: Path, ports: tuple[int, int, int], repl: int = 3) -> tuple[tuple[BENodeConfig, ...], ClusterConfig]:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", ports[0]),
        BENodeConfig("be2", "127.0.0.1", ports[1]),
        BENodeConfig("be3", "127.0.0.1", ports[2]),
    )
    cfg = ClusterConfig("127.0.0.1", 18090, nodes, 6, repl, 5.0, 1.0, 10.0, tmp_path)
    return nodes, cfg


@pytest.mark.parametrize("storage_format", ["legacy", "v2"])
def test_repl2_with_1_dead_be_aborts(tmp_path: Path, storage_format: str) -> None:
    nodes, cfg = _make_cfg(tmp_path, (19301, 19302, 19303), repl=2)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        coord.create_distributed_table("orders", COLS, primary_key="order_id", num_buckets=6, replication_factor=2, storage_format=storage_format)
        coord.ingest_rows("orders", [{"order_id": i, "region": "us-east", "amount": float(i)} for i in range(12)], replace=True)

        procs["be3"].terminate()
        procs["be3"].wait(timeout=5)
        coord.poll_heartbeats_once()
        before = coord.execute_query("SELECT order_id, amount FROM orders WHERE order_id = 2")["rows"]
        with pytest.raises(EngineError, match="only 1/2 replicas prepared \\(quorum=2\\)"):
            coord.execute_dml("UPDATE orders SET amount = 9999.0 WHERE order_id = 2")
        after = coord.execute_query("SELECT order_id, amount FROM orders WHERE order_id = 2")["rows"]
        assert before == after
        print("\n  [REPL=2 TEST] 1 dead BE cleanly aborted write (1/2 < quorum=2); zero visible change.")
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()


@pytest.mark.parametrize("storage_format", ["legacy", "v2"])
def test_multibucket_fe_crash_and_kill_be_after_prepare_and_repair(tmp_path: Path, storage_format: str) -> None:
    nodes, cfg = _make_cfg(tmp_path, (19311, 19312, 19313), repl=3)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        coord.create_distributed_table("orders", COLS, primary_key="order_id", num_buckets=6, replication_factor=3, storage_format=storage_format)
        coord.ingest_rows(
            "orders",
            [{"order_id": i, "region": "us-east", "amount": float(i + 1)} for i in range(60)],
            replace=True,
        )

        # Verify multi-bucket UPDATE spans all 6 buckets & FE crash AFTER PREPARE rolls back ALL 6 buckets!
        pre_sum = coord.execute_query("SELECT SUM(amount) AS total FROM orders")["rows"][0]["total"]
        crash_prep = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(PROJECT_DIR)!r})
from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
nodes = (BENodeConfig('be1','127.0.0.1',19311), BENodeConfig('be2','127.0.0.1',19312), BENodeConfig('be3','127.0.0.1',19313))
cfg = ClusterConfig('127.0.0.1', 18090, nodes, 6, 3, 5.0, 1.0, 10.0, Path({str(tmp_path)!r}))
c = ClusterCoordinator(config=cfg, start_heartbeat=False)
c.execute_dml("UPDATE orders SET amount = 500.0 WHERE region = 'us-east'", on_phase=lambda ph, bid: os._exit(99) if ph == 'after_prepare' else None)
"""
        cp1 = subprocess.run([sys.executable, "-c", crash_prep], capture_output=True, text=True)
        assert cp1.returncode == 99, cp1.stderr
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        rec1 = coord.recover_pending_txns()
        post_sum1 = coord.execute_query("SELECT SUM(amount) AS total FROM orders")["rows"][0]["total"]
        assert post_sum1 == pre_sum
        assert rec1["aborted"] == 6 and rec1["finished"] == 0
        print(f"\n  [MULTI-BUCKET CRASH AFTER PREPARE] aborted={rec1['aborted']} buckets; SUM unchanged ({post_sum1}).")

        # Multi-bucket FE crash AFTER COMMIT decision finishes ALL 6 buckets!
        crash_commit = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(PROJECT_DIR)!r})
from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
nodes = (BENodeConfig('be1','127.0.0.1',19311), BENodeConfig('be2','127.0.0.1',19312), BENodeConfig('be3','127.0.0.1',19313))
cfg = ClusterConfig('127.0.0.1', 18090, nodes, 6, 3, 5.0, 1.0, 10.0, Path({str(tmp_path)!r}))
c = ClusterCoordinator(config=cfg, start_heartbeat=False)
c.execute_dml("UPDATE orders SET amount = 500.0 WHERE region = 'us-east'", on_phase=lambda ph, bid: os._exit(99) if ph == 'after_commit_decision' else None)
"""
        cp2 = subprocess.run([sys.executable, "-c", crash_commit], capture_output=True, text=True)
        assert cp2.returncode == 99, cp2.stderr
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        rec2 = coord.recover_pending_txns()
        post_sum2 = coord.execute_query("SELECT SUM(amount) AS total FROM orders")["rows"][0]["total"]
        assert post_sum2 == 60 * 500.0
        assert rec2["finished"] == 6
        for b in range(6):
            _all_match(_chk(nodes, f"orders__b{b}", ["be1", "be2", "be3"]))
        print(f"  [MULTI-BUCKET CRASH AFTER COMMIT] finished={rec2['finished']} buckets; ALL 60 rows = 500.0 (SUM={post_sum2}).")

        # Kill BE-3 AFTER its PREPARE ack, BEFORE /rpc/txn/commit!
        def _kill_be3_hook(phase: str, _bid: str) -> None:
            if phase == "after_commit_decision":
                procs["be3"].terminate()
                procs["be3"].wait(timeout=5)

        res_kill = coord.execute_dml("UPDATE orders SET amount = 777.0 WHERE order_id = 5", on_phase=_kill_be3_hook)
        assert len(res_kill["txns"][0]["committed"]) == 2
        assert res_kill["txns"][0]["stale_replicas"] == ["be3"]
        coord.poll_heartbeats_once()

        # Check per-bucket replica health reports 2/3 for bucket containing order_id=5!
        mat = coord.tablet_matrix()
        health_map = {b["bucket_id"]: b["replica_health"] for b in mat["tables"][0]["buckets"]}
        assert "2/3" in health_map.values()
        print(f"  [KILL AFTER PREPARE] 2/3 committed; per-bucket health={health_map}")

        # Restart BE-3 -> catch-up syncs it AND marks txn APPLIED (no stuck COMMITTED!).
        procs["be3"] = _spawn_be("be3", 19313, tmp_path / "be3")
        _wait_be(19313)
        coord.poll_heartbeats_once()
        repair_rep = coord.repair_replicas()
        assert repair_rep["errors"] == []
        with coord.txn_log._lock:
            stuck = coord.txn_log._conn.execute("SELECT COUNT(*) AS c FROM txns WHERE state = 'COMMITTED'").fetchone()["c"]
        assert stuck == 0, f"Found {stuck} txns still stuck in COMMITTED after catch-up!"
        for b in range(6):
            _all_match(_chk(nodes, f"orders__b{b}", ["be1", "be2", "be3"]))
        print(f"  [REPAIR + NO STUCK TXN] stuck_committed={stuck}, verified_ok={repair_rep['verified_ok']}, repaired={len(repair_rep['repaired'])}")
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()


@pytest.mark.parametrize("storage_format", ["legacy", "v2"])
def test_1050_randomized_writes_with_be_kills_and_compaction(tmp_path: Path, storage_format: str) -> None:
    """Run 1,050 randomized writes against a real 3-BE cluster with BE kills & compaction,
    then verify exact row-for-row match against a simple in-memory dict model."""
    nodes, cfg = _make_cfg(tmp_path, (19321, 19322, 19323), repl=3)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        coord.create_distributed_table("orders", COLS, primary_key="order_id", num_buckets=6, replication_factor=3, storage_format=storage_format)
        coord.ingest_rows("orders", [], replace=True)

        rng = random.Random(12345)
        model: dict[int, dict[str, Any]] = {}
        regions = ["us-east", "eu-west", "ap-south"]
        write_lock = threading.Lock()
        compactions_done = 0

        def _do_op(step: int) -> None:
            nonlocal compactions_done
            pk = rng.randint(1, 200)
            op = rng.choices(["insert", "update", "delete"], weights=[45, 40, 15])[0]
            with write_lock:
                if op == "insert":
                    row = {"order_id": pk, "region": rng.choice(regions), "amount": float(step + rng.randint(1, 50))}
                    coord.ingest_rows("orders", [row])
                    model[pk] = row
                elif op == "update":
                    amt = float(step * 2 + 1)
                    coord.execute_dml(f"UPDATE orders SET amount = {amt} WHERE order_id = {pk}")
                    if pk in model:
                        model[pk]["amount"] = amt
                else:
                    coord.execute_dml(f"DELETE FROM orders WHERE order_id = {pk}")
                    model.pop(pk, None)
                if step > 0 and step % 200 == 0:
                    coord.compact_all("orders")
                    compactions_done += 1

        # First 400 writes with all 3 BEs alive
        for i in range(400):
            _do_op(i)

        # Kill BE-3 mid-run, perform 350 more writes (2/3 quorum!)
        procs["be3"].terminate()
        procs["be3"].wait(timeout=5)
        coord.poll_heartbeats_once()
        for i in range(400, 750):
            _do_op(i)

        # Restart BE-3, catch up, perform final 300 writes (total = 1,050!)
        procs["be3"] = _spawn_be("be3", 19323, tmp_path / "be3")
        _wait_be(19323)
        coord.poll_heartbeats_once()
        for i in range(750, 1050):
            _do_op(i)

        # Verify exact parity vs in-memory dict model AND identical SHA-256 across all 3 BEs!
        actual_rows = coord.execute_query("SELECT order_id, region, amount FROM orders")["rows"]
        actual_map = {r["order_id"]: r for r in actual_rows}
        assert len(actual_rows) == len(actual_map), "Duplicate PK rows detected!"
        assert actual_map == model, f"Mismatch vs model: len actual={len(actual_map)} expected={len(model)}"
        for b in range(6):
            _all_match(_chk(nodes, f"orders__b{b}", ["be1", "be2", "be3"]))
        print(
            f"\n  [1,050-WRITE FUZZ] live_rows={len(actual_map)} compactions={compactions_done} "
            f"matches_model=True all_6_buckets_sha256_match=True"
        )
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
