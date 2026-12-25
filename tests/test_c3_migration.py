"""Phase C3 migration & lossless rollback tests (legacy <-> v2)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from cluster.config import BENodeConfig, ClusterConfig
from cluster.coordinator import ClusterCoordinator
from engine.executor import EngineError

PROJECT_DIR = Path(__file__).resolve().parent.parent
COLS = [
    {"name": "return_id", "type": "INT64"},
    {"name": "reason", "type": "STRING"},
    {"name": "refund_amount", "type": "DOUBLE"},
]


def _spawn_be(nid: str, port: int, ddir: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "cluster.be_worker", "--node-id", nid, "--port", str(port), "--data-dir", str(ddir)],
        cwd=str(PROJECT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _wait_be(port: int, timeout: float = 12.0) -> None:
    dl = time.time() + timeout
    while time.time() < dl:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/rpc/heartbeat", timeout=1.0)
            if r.status_code == 200 and r.json().get("ready"):
                return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"BE :{port} did not become READY")


def test_table_migration_rollback_and_be_kill(tmp_path: Path) -> None:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", 19911),
        BENodeConfig("be2", "127.0.0.1", 19912),
        BENodeConfig("be3", "127.0.0.1", 19913),
    )
    cfg = ClusterConfig("127.0.0.1", 18099, nodes, 6, 3, 5.0, 1.0, 15.0, tmp_path)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        coord.create_distributed_table("returns", COLS, primary_key="return_id", num_buckets=6, replication_factor=3, storage_format="legacy")
        init_rows = [{"return_id": i, "reason": "damaged", "refund_amount": float(i) + 1.0} for i in range(60)]
        coord.ingest_rows("returns", init_rows, replace=True)
        model = {r["return_id"]: dict(r) for r in init_rows}

        # Migrate legacy -> v2
        mig = coord.set_table_format("returns", "v2")
        assert mig["converted_replicas"] == 18
        assert mig["pending_catchup_replicas"] == []

        # Write on v2: insert + update + delete
        new_row = {"return_id": 1001, "reason": "late", "refund_amount": 55.5}
        coord.ingest_rows("returns", [new_row])
        model[1001] = new_row
        coord.execute_dml("UPDATE returns SET refund_amount = 999.0 WHERE return_id = 10")
        model[10]["refund_amount"] = 999.0
        coord.execute_dml("DELETE FROM returns WHERE return_id = 20")
        model.pop(20)

        # Roll back v2 -> legacy while BE-3 is dead; must preserve all writes & converge on restart!
        procs["be3"].terminate()
        procs["be3"].wait(timeout=5)
        coord.poll_heartbeats_once()
        rb = coord.set_table_format("returns", "legacy")
        assert len(rb["pending_catchup_replicas"]) == 6

        procs["be3"] = _spawn_be("be3", 19913, tmp_path / "be3")
        _wait_be(19913)
        coord.poll_heartbeats_once()

        for n in nodes:
            for b in range(6):
                fmt = httpx.get(f"{n.base_url}/rpc/tablet/format/returns__b{b}", timeout=5.0).json()["storage_format"]
                assert fmt == "legacy"

        got = {r["return_id"]: r for r in coord.execute_query("SELECT return_id, reason, refund_amount FROM returns")["rows"]}
        assert got == model

        # Below quorum (1/3 alive) must abort cleanly and keep be1 legacy.
        procs["be2"].terminate()
        procs["be2"].wait(timeout=5)
        procs["be3"].terminate()
        procs["be3"].wait(timeout=5)
        coord.poll_heartbeats_once()
        with pytest.raises(EngineError, match="only 1/3 replicas converted"):
            coord.set_table_format("returns", "v2")
        assert httpx.get("http://127.0.0.1:19911/rpc/tablet/format/returns__b0", timeout=5.0).json()["storage_format"] == "legacy"
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()


def test_cluster_version_as_of_rejected_on_all_paths(tmp_path: Path) -> None:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", 19921),
        BENodeConfig("be2", "127.0.0.1", 19922),
        BENodeConfig("be3", "127.0.0.1", 19923),
    )
    cfg = ClusterConfig("127.0.0.1", 18099, nodes, 6, 3, 5.0, 1.0, 15.0, tmp_path)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        coord.create_distributed_table("returns", COLS, primary_key="return_id", num_buckets=6, replication_factor=3, storage_format="legacy")
        coord.ingest_rows("returns", [{"return_id": 1, "reason": "ok", "refund_amount": 10.0}], replace=True)

        # Path 1: FE ClusterCoordinator.execute_query()
        with pytest.raises(EngineError, match="not supported in cluster mode"):
            coord.execute_query("SELECT COUNT(*) AS cnt FROM returns VERSION AS OF 1")

        # Path 2: Direct BE /rpc/fragment/execute
        r = httpx.post(
            "http://127.0.0.1:19921/rpc/fragment/execute",
            json={"table_name": "returns", "tablets": ["returns__b0"], "sql": "SELECT COUNT(*) AS cnt FROM returns VERSION AS OF 1"},
            timeout=5.0,
        )
        assert r.status_code == 400
        assert "not supported in cluster mode" in r.text
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()


def test_gc_preserves_legacy_snapshots_after_migration_and_major_compact(tmp_path: Path) -> None:
    from cluster.be_worker import BEWorkerState, EnsureTabletRequest, PrepareTxnRequest
    from engine.storage_config import StorageConfig

    be = BEWorkerState("be1", 19931, tmp_path / "be1")
    try:
        be.ensure_tablet(EnsureTabletRequest(tablet_name="returns__b0", columns=COLS, primary_key="return_id", storage_format="legacy"))
        p1 = PrepareTxnRequest(
            txn_id="t1",
            tablet_name="returns__b0",
            operation="REPLACE",
            rows=[{"return_id": i, "reason": "orig", "refund_amount": float(i)} for i in range(30)],
            target_version=2,
        )
        be.prepare_txn(p1)
        be.commit_txn("t1")
        old_snap_id = be.engine.catalog.get_table("returns__b0").current_snapshot_id  # type: ignore[union-attr]
        assert old_snap_id > 0

        # Migrate legacy -> v2, update rows, force major compaction.
        be.set_tablet_format("returns__b0", "v2")
        p2 = PrepareTxnRequest(
            txn_id="t2",
            tablet_name="returns__b0",
            operation="UPDATE",
            sql="UPDATE returns__b0 SET refund_amount = 999.0 WHERE return_id = 5",
            target_version=3,
        )
        be.prepare_txn(p2)
        be.commit_txn("t2")
        be.v2_store.compact("returns__b0", mode="major")

        # Age all v2 versions far into the past and run GC with TTL=0, grace=0.
        old_ts = time.time() - 100_000
        be.v2_store.catalog._conn.execute("UPDATE table_versions SET created_at = ?", (old_ts,))
        be.v2_store.catalog._conn.commit()
        be.run_gc(["returns__b0"], config=StorageConfig(snapshot_ttl_seconds=0.0, orphan_grace_seconds=0.0))

        # Pre-migration legacy snapshot MUST still be intact and readable!
        old_rows = be.engine.execute(f"SELECT return_id, refund_amount FROM returns__b0 VERSION AS OF {old_snap_id}", use_cache=False).rows
        assert len(old_rows) == 30
        assert {r["return_id"]: r["refund_amount"] for r in old_rows}[5] == 5.0
    finally:
        be._stop_event.set()
        be.v2_store.close()


def test_fe_crash_before_cluster_meta_write_converges_both_directions(tmp_path: Path) -> None:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", 19941),
        BENodeConfig("be2", "127.0.0.1", 19942),
        BENodeConfig("be3", "127.0.0.1", 19943),
    )
    cfg = ClusterConfig("127.0.0.1", 18099, nodes, 6, 3, 5.0, 1.0, 15.0, tmp_path)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        coord.create_distributed_table("returns", COLS, primary_key="return_id", num_buckets=6, replication_factor=3, storage_format="legacy")
        rows = [{"return_id": i, "reason": "damaged", "refund_amount": float(i) + 1.0} for i in range(60)]
        coord.ingest_rows("returns", rows, replace=True)
        model = {r["return_id"]: dict(r) for r in rows}

        # Case A1: partial BEs converted legacy -> v2, FE crashed before saving cluster_meta.json (still legacy).
        for n in nodes[:2]:
            for b in range(6):
                assert httpx.post(f"{n.base_url}/rpc/tablet/format", json={"tablet_name": f"returns__b{b}", "target_format": "v2"}, timeout=10.0).status_code == 200
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        for n in nodes:
            for b in range(6):
                assert httpx.get(f"{n.base_url}/rpc/tablet/format/returns__b{b}", timeout=5.0).json()["storage_format"] == "legacy"
        assert {r["return_id"]: r for r in coord.execute_query("SELECT * FROM returns")["rows"]} == model

        # Case A2: ALL 3 BEs converted legacy -> v2, FE crashed before saving cluster_meta.json (still legacy).
        for n in nodes:
            for b in range(6):
                assert httpx.post(f"{n.base_url}/rpc/tablet/format", json={"tablet_name": f"returns__b{b}", "target_format": "v2"}, timeout=10.0).status_code == 200
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        for n in nodes:
            for b in range(6):
                assert httpx.get(f"{n.base_url}/rpc/tablet/format/returns__b{b}", timeout=5.0).json()["storage_format"] == "legacy"
        assert {r["return_id"]: r for r in coord.execute_query("SELECT * FROM returns")["rows"]} == model

        # Cleanly switch to v2 in cluster_meta.json, add a write on v2.
        coord.set_table_format("returns", "v2")
        new_r = {"return_id": 777, "reason": "after_v2", "refund_amount": 88.8}
        coord.ingest_rows("returns", [new_r])
        model[777] = new_r

        # Case B1: partial BEs rolled back v2 -> legacy, FE crashed before saving cluster_meta.json (still v2).
        for n in nodes[:2]:
            for b in range(6):
                assert httpx.post(f"{n.base_url}/rpc/tablet/format", json={"tablet_name": f"returns__b{b}", "target_format": "legacy"}, timeout=10.0).status_code == 200
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        for n in nodes:
            for b in range(6):
                assert httpx.get(f"{n.base_url}/rpc/tablet/format/returns__b{b}", timeout=5.0).json()["storage_format"] == "v2"
        assert {r["return_id"]: r for r in coord.execute_query("SELECT * FROM returns")["rows"]} == model

        # Case B2: ALL 3 BEs rolled back v2 -> legacy, FE crashed before saving cluster_meta.json (still v2).
        for n in nodes:
            for b in range(6):
                assert httpx.post(f"{n.base_url}/rpc/tablet/format", json={"tablet_name": f"returns__b{b}", "target_format": "legacy"}, timeout=10.0).status_code == 200
        coord.stop()
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        for n in nodes:
            for b in range(6):
                assert httpx.get(f"{n.base_url}/rpc/tablet/format/returns__b{b}", timeout=5.0).json()["storage_format"] == "v2"
        assert {r["return_id"]: r for r in coord.execute_query("SELECT * FROM returns")["rows"]} == model
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
