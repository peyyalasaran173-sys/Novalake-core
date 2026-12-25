"""Strict correctness proofs for repl=3 / quorum=2, FE crash recovery,
confirmed-version read routing, catching-up gate, and non-broadcast join errors.
"""

from __future__ import annotations

import os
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

ORDER_COLS = [
    {"name": "order_id", "type": "INT64"},
    {"name": "region", "type": "STRING"},
    {"name": "amount", "type": "DOUBLE"},
]
RETURN_COLS = [
    {"name": "return_id", "type": "INT64"},
    {"name": "order_id", "type": "INT64"},
    {"name": "refund", "type": "DOUBLE"},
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


def _checksum_report(nodes: tuple[BENodeConfig, ...], tablet: str, alive: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for n in nodes:
        if n.node_id not in alive:
            continue
        r = httpx.get(f"{n.base_url}/rpc/tablet/checksum/{tablet}", timeout=5.0)
        r.raise_for_status()
        out[n.node_id] = r.json()
    return out


def _assert_replicas_match(label: str, report: dict[str, dict[str, Any]]) -> None:
    vals = list(report.values())
    print(f"  [CHECKSUMS {label}]")
    for nid, info in sorted(report.items()):
        print(f"    {nid}: v{info['version']} rows={info['row_count']} sha256={info['checksum_sha256'][:16]}...")
    assert len(vals) >= 1
    first = vals[0]
    for other in vals[1:]:
        assert other["row_count"] == first["row_count"], f"Row count mismatch in {label}: {report}"
        assert other["checksum_sha256"] == first["checksum_sha256"], f"Checksum mismatch in {label}: {report}"


def _make_cfg(tmp_path: Path, ports: tuple[int, int, int]) -> tuple[tuple[BENodeConfig, ...], ClusterConfig]:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", ports[0]),
        BENodeConfig("be2", "127.0.0.1", ports[1]),
        BENodeConfig("be3", "127.0.0.1", ports[2]),
    )
    cfg = ClusterConfig(
        fe_host="127.0.0.1",
        fe_port=18088,
        be_nodes=nodes,
        num_buckets=6,
        replication_factor=3,
        heartbeat_interval_s=5.0,
        heartbeat_timeout_s=1.0,
        rpc_timeout_s=10.0,
        data_root=tmp_path,
    )
    return nodes, cfg


def _seed_base(coord: ClusterCoordinator, storage_format: str = "legacy") -> int:
    coord.create_distributed_table("orders", ORDER_COLS, primary_key="order_id", num_buckets=6, replication_factor=3, storage_format=storage_format)
    coord.create_distributed_table("returns", RETURN_COLS, primary_key="return_id", num_buckets=6, replication_factor=3, storage_format=storage_format)
    rows = [{"order_id": i, "region": ["us-east", "eu-west"][i % 2], "amount": float((i + 1) * 10)} for i in range(30)]
    coord.ingest_rows("orders", rows, replace=True)
    return bucket_for_key(2, 6)


@pytest.mark.parametrize("storage_format", ["legacy", "v2"])
def test_quorum_crash_recovery_catchup_and_join_errors(tmp_path: Path, storage_format: str) -> None:
    nodes, cfg = _make_cfg(tmp_path, (19201, 19202, 19203))
    procs: dict[str, subprocess.Popen[bytes]] = {}
    coord: ClusterCoordinator | None = None
    try:
        for n in nodes:
            procs[n.node_id] = _spawn_be(n.node_id, n.port, tmp_path / n.node_id)
        for n in nodes:
            _wait_be(n.port)

        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        target_b = _seed_base(coord, storage_format=storage_format)
        tb = f"orders__b{target_b}"
        print(f"\nTarget bucket: {tb} (repl=3, quorum=2)")
        base_chk = _checksum_report(nodes, tb, ["be1", "be2", "be3"])
        _assert_replicas_match("baseline-3/3", base_chk)

        # ---- CHECK 4: Non-broadcast, non-colocated join returns clear error ----
        with pytest.raises(EngineError, match="neither a broadcast dimension table nor colocated"):
            coord.execute_query("SELECT o.order_id, r.refund FROM orders o JOIN returns r ON o.order_id = r.order_id")
        print("  [JOIN GUARD] Non-broadcast/non-colocated join rejected cleanly.")

        # ---- TEST 1: Kill 1 BE, then write -> succeeds with 2 acks ----
        procs["be3"].terminate()
        procs["be3"].wait(timeout=5)
        coord.poll_heartbeats_once()
        t1_res = coord.execute_dml("UPDATE orders SET amount = 1111.0 WHERE order_id = 2")
        txn1 = t1_res["txns"][0]
        print(f"  [TEST 1: 1 BE DEAD] prepared={txn1['prepared']} committed={txn1['committed']} quorum={txn1['quorum']} stale={txn1['stale_replicas']}")
        assert len(txn1["committed"]) == 2
        assert txn1["quorum"] == 2
        assert txn1["stale_replicas"] == ["be3"]
        chk1 = _checksum_report(nodes, tb, ["be1", "be2"])
        _assert_replicas_match("after-kill-1-be-write", chk1)

        # ---- TEST 2: Kill 2 BEs, then write -> fails cleanly, nothing visible ----
        procs["be2"].terminate()
        procs["be2"].wait(timeout=5)
        coord.poll_heartbeats_once()
        before_be1 = _checksum_report(nodes, tb, ["be1"])
        with pytest.raises(EngineError, match="only 1/3 replicas prepared \\(quorum=2\\)"):
            coord.execute_dml("UPDATE orders SET amount = 2222.0 WHERE order_id = 2")
        after_be1 = _checksum_report(nodes, tb, ["be1"])
        assert after_be1["be1"] == before_be1["be1"]
        q_still = coord.execute_query("SELECT order_id, amount FROM orders WHERE order_id = 2")
        assert q_still["rows"] == [{"order_id": 2, "amount": 1111.0}]
        print(f"  [TEST 2: 2 BEs DEAD] write aborted (1/3 < quorum=2); be1 unchanged amount={q_still['rows'][0]['amount']}")
        _assert_replicas_match("after-failed-1/3-write", after_be1)

        # Restart BE-2 and BE-3 so catch-up runs before crash tests
        for nid, port in (("be2", 19202), ("be3", 19203)):
            procs[nid] = _spawn_be(nid, port, tmp_path / nid)
            _wait_be(port)
        coord.poll_heartbeats_once()
        chk_all = _checksum_report(nodes, tb, ["be1", "be2", "be3"])
        _assert_replicas_match("after-be2-be3-catchup", chk_all)

        # ---- TEST 3A: Kill real FE child process AFTER PREPARE (before commit decision) ----
        crash_script_prep = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(PROJECT_DIR)!r})
from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
nodes = (
    BENodeConfig("be1", "127.0.0.1", 19201),
    BENodeConfig("be2", "127.0.0.1", 19202),
    BENodeConfig("be3", "127.0.0.1", 19203),
)
cfg = ClusterConfig("127.0.0.1", 18088, nodes, 6, 3, 5.0, 1.0, 10.0, Path({str(tmp_path)!r}))
c = ClusterCoordinator(config=cfg, start_heartbeat=False)
def hook(phase, txn_id):
    if phase == "after_prepare":
        print("CRASH_TXN=" + txn_id, flush=True)
        os._exit(99)
c._two_phase_commit({tb!r}, ["be1", "be2", "be3"], "UPDATE", sql="UPDATE {tb} SET amount = 3333.0 WHERE order_id = 2", target_version={chk_all['be1']['version'] + 1}, on_phase=hook)
"""
        pre_prep = _checksum_report(nodes, tb, ["be1", "be2", "be3"])
        cp1 = subprocess.run([sys.executable, "-c", crash_script_prep], capture_output=True, text=True)
        assert cp1.returncode == 99, cp1.stderr
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        rec1 = coord.recover_pending_txns()
        print(f"  [TEST 3A: FE CRASH AFTER PREPARE] exit=99 recovered={rec1}")
        assert rec1["aborted"] == 1
        post_prep = _checksum_report(nodes, tb, ["be1", "be2", "be3"])
        _assert_replicas_match("after-fe-crash-prepare-abort", post_prep)
        assert post_prep["be1"]["checksum_sha256"] == pre_prep["be1"]["checksum_sha256"]

        # ---- TEST 3B: Kill real FE child process JUST AFTER metadata COMMIT decision ----
        crash_script_commit = f"""
import os, sys
from pathlib import Path
sys.path.insert(0, {str(PROJECT_DIR)!r})
from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
nodes = (
    BENodeConfig("be1", "127.0.0.1", 19201),
    BENodeConfig("be2", "127.0.0.1", 19202),
    BENodeConfig("be3", "127.0.0.1", 19203),
)
cfg = ClusterConfig("127.0.0.1", 18088, nodes, 6, 3, 5.0, 1.0, 10.0, Path({str(tmp_path)!r}))
c = ClusterCoordinator(config=cfg, start_heartbeat=False)
def hook(phase, txn_id):
    if phase == "after_commit_decision":
        print("CRASH_TXN=" + txn_id, flush=True)
        os._exit(99)
c._two_phase_commit({tb!r}, ["be1", "be2", "be3"], "UPDATE", sql="UPDATE {tb} SET amount = 4444.0 WHERE order_id = 2", target_version={post_prep['be1']['version'] + 1}, on_phase=hook)
"""
        cp2 = subprocess.run([sys.executable, "-c", crash_script_commit], capture_output=True, text=True)
        assert cp2.returncode == 99, cp2.stderr
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        rec2 = coord.recover_pending_txns()
        print(f"  [TEST 3B: FE CRASH AFTER COMMIT] exit=99 recovered={rec2}")
        assert rec2["finished"] == 1
        post_commit = _checksum_report(nodes, tb, ["be1", "be2", "be3"])
        _assert_replicas_match("after-fe-crash-commit-finish", post_commit)
        q_after = coord.execute_query("SELECT order_id, amount FROM orders WHERE order_id = 2")
        assert q_after["rows"] == [{"order_id": 2, "amount": 4444.0}]

        # ---- TEST 4: Write while BE-3 is down, restart it, query DURING catch-up -> zero stale rows ----
        procs["be3"].terminate()
        procs["be3"].wait(timeout=5)
        coord.poll_heartbeats_once()
        coord.execute_dml("UPDATE orders SET amount = 5555.0 WHERE order_id = 2")
        new_v = coord.txn_log.committed_version(tb)

        procs["be3"] = _spawn_be("be3", 19203, tmp_path / "be3")
        _wait_be(19203)

        # Direct BE stale guard proof: BE-3 is still at new_v - 1 and must reject min_versions=new_v with HTTP 409!
        stale_resp = httpx.post(
            "http://127.0.0.1:19203/rpc/fragment/execute",
            json={
                "table_name": "orders",
                "tablets": [tb],
                "sql": "SELECT order_id, amount FROM orders WHERE order_id = 2",
                "partial_agg": False,
                "min_versions": {tb: new_v},
            },
            timeout=5.0,
        )
        assert stale_resp.status_code == 409, f"Expected 409 STALE_REPLICA, got {stale_resp.status_code}"
        print(f"  [TEST 4: STALE BE GUARD] Direct read on stale be3 returned HTTP {stale_resp.status_code}: {stale_resp.json()['detail']}")

        # Mark be3 explicitly CATCHING_UP while alive -> FE must NEVER route reads to be3!
        coord.nodes["be3"].status = "ALIVE"
        coord.txn_log.mark_replica_confirmed(tb, "be3", new_v - 1, "CATCHING_UP")
        mid_q = coord.execute_query("SELECT order_id, amount FROM orders WHERE order_id = 2")
        served_by = [t["node_id"] for t in mid_q["fragment_trace"]]
        print(f"  [TEST 4: DURING CATCH-UP] served_by={served_by} rows={mid_q['rows']}")
        assert "be3" not in served_by
        assert mid_q["rows"] == [{"order_id": 2, "amount": 5555.0}]

        # Now run catch-up -> BE-3 syncs and becomes READY with identical checksum!
        synced = coord._catch_up_node("be3")
        assert synced >= 1
        final_chk = _checksum_report(nodes, tb, ["be1", "be2", "be3"])
        _assert_replicas_match("final-after-catchup", final_chk)
    finally:
        if coord is not None:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
        for p in procs.values():
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()
