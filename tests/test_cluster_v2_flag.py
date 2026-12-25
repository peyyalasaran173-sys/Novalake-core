"""Phase B tests: full distributed 2PC, crash recovery, quorum abort, stale guard,
catch-up, compaction, and fuzz testing with `storage_format='v2'` ENABLED on test tables,
plus coexisting `storage_format='legacy'` table check.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
from cluster.placement import bucket_for_key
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
            r = httpx.get(f"http://127.0.0.1:{port}/rpc/heartbeat", timeout=1.0)
            if r.status_code == 200 and r.json().get("ready", False):
                return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"BE :{port} did not become READY within {timeout}s")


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
    first = vals[0]
    for other in vals[1:]:
        assert other["row_count"] == first["row_count"]
        assert other["checksum_sha256"] == first["checksum_sha256"]


def test_cluster_v2_flag_full_correctness_and_legacy_coexistence(tmp_path: Path) -> None:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", 19401),
        BENodeConfig("be2", "127.0.0.1", 19402),
        BENodeConfig("be3", "127.0.0.1", 19403),
    )
    cfg = ClusterConfig("127.0.0.1", 18095, nodes, 6, 3, 5.0, 1.0, 10.0, tmp_path)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()

        # Create ONE v2 table and ONE legacy table side by side.
        coord.create_distributed_table("orders_v2", COLS, primary_key="order_id", num_buckets=6, replication_factor=3, storage_format="v2")
        coord.create_distributed_table("orders_leg", COLS, primary_key="order_id", num_buckets=6, replication_factor=3, storage_format="legacy")

        seed = [{"order_id": i, "region": "us-east", "amount": float(i + 1)} for i in range(60)]
        coord.ingest_rows("orders_v2", seed, replace=True)
        coord.ingest_rows("orders_leg", seed, replace=True)

        # Verify legacy table works identically with flag OFF.
        leg_q = coord.execute_query("SELECT COUNT(*) AS cnt, SUM(amount) AS total FROM orders_leg")
        assert leg_q["rows"] == [{"cnt": 60, "total": 1830.0}]

        # Verify BE heartbeat reports pk_index_memory_bytes & ready=True for v2!
        coord.poll_heartbeats_once()
        for n in nodes:
            hb = httpx.get(f"{n.base_url}/rpc/heartbeat", timeout=5.0).json()
            assert hb["ready"] is True
            assert hb["pk_index_memory_bytes"] > 0
            print(f"  [V2 HEARTBEAT] {n.node_id}: ready={hb['ready']} pk_index_bytes={hb['pk_index_memory_bytes']:,}")

        # 1) Multi-bucket UPDATE with FE crash AFTER PREPARE -> all-or-nothing abort (nothing visible!)
        pre_sum = coord.execute_query("SELECT SUM(amount) AS total FROM orders_v2")["rows"][0]["total"]
        crash_prep = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(PROJECT_DIR)!r})
from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
nodes = (BENodeConfig('be1','127.0.0.1',19401), BENodeConfig('be2','127.0.0.1',19402), BENodeConfig('be3','127.0.0.1',19403))
cfg = ClusterConfig('127.0.0.1', 18095, nodes, 6, 3, 5.0, 1.0, 10.0, Path({str(tmp_path)!r}))
c = ClusterCoordinator(config=cfg, start_heartbeat=False)
c.execute_dml("UPDATE orders_v2 SET amount = 500.0 WHERE region = 'us-east'", on_phase=lambda ph, bid: os._exit(99) if ph == 'after_prepare' else None)
"""
        cp1 = subprocess.run([sys.executable, "-c", crash_prep], capture_output=True, text=True)
        assert cp1.returncode == 99, cp1.stderr
        # Confirm staged .roaring files were written during PREPARE!
        roaring_files = list((tmp_path / "be1" / "tables").rglob("*.roaring"))
        assert len(roaring_files) > 0, "Expected staged .roaring DV written & fsynced during PREPARE!"
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        rec1 = coord.recover_pending_txns()
        assert rec1["aborted"] == 6 and rec1["finished"] == 0
        assert coord.execute_query("SELECT SUM(amount) AS total FROM orders_v2")["rows"][0]["total"] == pre_sum
        print(f"  [V2 CRASH AFTER PREPARE] staged_roaring={len(roaring_files)} aborted={rec1['aborted']} SUM unchanged={pre_sum}")

        # 2) Multi-bucket UPDATE with FE crash AFTER COMMIT -> finishes all 6 buckets idempotently!
        crash_commit = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(PROJECT_DIR)!r})
from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
nodes = (BENodeConfig('be1','127.0.0.1',19401), BENodeConfig('be2','127.0.0.1',19402), BENodeConfig('be3','127.0.0.1',19403))
cfg = ClusterConfig('127.0.0.1', 18095, nodes, 6, 3, 5.0, 1.0, 10.0, Path({str(tmp_path)!r}))
c = ClusterCoordinator(config=cfg, start_heartbeat=False)
c.execute_dml("UPDATE orders_v2 SET amount = 500.0 WHERE region = 'us-east'", on_phase=lambda ph, bid: os._exit(99) if ph == 'after_commit_decision' else None)
"""
        cp2 = subprocess.run([sys.executable, "-c", crash_commit], capture_output=True, text=True)
        assert cp2.returncode == 99, cp2.stderr
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        rec2 = coord.recover_pending_txns()
        assert rec2["finished"] == 6
        assert coord.execute_query("SELECT SUM(amount) AS total FROM orders_v2")["rows"][0]["total"] == 30000.0
        for b in range(6):
            _all_match(_chk(nodes, f"orders_v2__b{b}", ["be1", "be2", "be3"]))
        print(f"  [V2 CRASH AFTER COMMIT] finished={rec2['finished']} SUM=30000.0 all_buckets_match=True")

        # 3) Kill BE-3 between PREPARE ACK and COMMIT -> 2/3 commits, stale guard HTTP 409, catch-up syncs!
        tb = f"orders_v2__b{bucket_for_key(5, 6)}"
        def _kill_be3(ph: str, _bid: str) -> None:
            if ph == "after_commit_decision":
                procs["be3"].terminate()
                procs["be3"].wait(timeout=5)
        kres = coord.execute_dml("UPDATE orders_v2 SET amount = 777.0 WHERE order_id = 5", on_phase=_kill_be3)
        assert len(kres["txns"][0]["committed"]) == 2
        new_v = coord.txn_log.committed_version(tb)
        # Kill BE-2 -> 1/3 alive -> quorum abort!
        procs["be2"].terminate()
        procs["be2"].wait(timeout=5)
        coord.poll_heartbeats_once()
        with pytest.raises(EngineError, match="only 1/3 replicas prepared \\(quorum=2\\)"):
            coord.execute_dml("UPDATE orders_v2 SET amount = 888.0 WHERE order_id = 5")
        # Restart BE-2 & BE-3 -> verify HTTP 409 stale guard before catch-up on BE-3, then catch up!
        procs["be2"] = _spawn_be("be2", 19402, tmp_path / "be2")
        procs["be3"] = _spawn_be("be3", 19403, tmp_path / "be3")
        _wait_be(19402)
        _wait_be(19403)
        stale = httpx.post(
            "http://127.0.0.1:19403/rpc/fragment/execute",
            json={"table_name": "orders_v2", "tablets": [tb], "sql": "SELECT order_id, amount FROM orders_v2 WHERE order_id = 5", "min_versions": {tb: new_v}},
            timeout=5.0,
        )
        assert stale.status_code == 409
        coord.poll_heartbeats_once()
        for b in range(6):
            _all_match(_chk(nodes, f"orders_v2__b{b}", ["be1", "be2", "be3"]))
        print(f"  [V2 QUORUM+STALE+CATCHUP] abort_1/3=OK stale_409=OK all_buckets_match=True")

        # 4) Randomized 200 writes + compaction (different compaction on be1 only!) vs in-memory model!
        rng = random.Random(99)
        model = {i: {"order_id": i, "region": "us-east", "amount": 500.0 if i != 5 else 777.0} for i in range(60)}
        for step in range(200):
            pk = rng.randint(0, 80)
            op = rng.choices(["insert", "update", "delete"], weights=[45, 40, 15])[0]
            if op == "insert":
                row = {"order_id": pk, "region": rng.choice(["us-east", "eu-west"]), "amount": float(step + 1)}
                coord.ingest_rows("orders_v2", [row])
                model[pk] = row
            elif op == "update":
                amt = float(step * 3 + 2)
                coord.execute_dml(f"UPDATE orders_v2 SET amount = {amt} WHERE order_id = {pk}")
                if pk in model:
                    model[pk]["amount"] = amt
            else:
                coord.execute_dml(f"DELETE FROM orders_v2 WHERE order_id = {pk}")
                model.pop(pk, None)
            if step in (60, 140):
                # Compact ONLY be1 so replicas have DIFFERENT physical layouts (proves PK-ordered checksums!).
                httpx.post("http://127.0.0.1:19401/rpc/tablet/compact", json={}, timeout=15.0)
        actual = {r["order_id"]: r for r in coord.execute_query("SELECT order_id, region, amount FROM orders_v2")["rows"]}
        assert actual == model
        for b in range(6):
            _all_match(_chk(nodes, f"orders_v2__b{b}", ["be1", "be2", "be3"]))
        print(f"  [V2 200-WRITE FUZZ + ASYMMETRIC COMPACT] live_rows={len(actual)} matches_model=True all_6_buckets_sha256_match=True")
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
