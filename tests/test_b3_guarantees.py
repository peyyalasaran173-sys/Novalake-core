"""Phase B3 targeted guarantees for v2 storage & BE worker:
1. Catalog `file_role` ('base' vs 'delta') and configurable compaction rules:
   - Minor compaction merges ONLY delta files (never rewrites a base, even a tiny base).
   - Major compaction triggers only when base deleted > compact_delete_ratio OR
     total live deltas > compact_delta_to_base_ratio * base size.
2. Safe BE GC never deletes files used by:
   - a retained snapshot
   - a running read
   - a catch-up or repair copy (active export transfer pin)
   - a PREPARED but undecided transaction (including across BE restart)
   And DOES delete expired, unpinned, unreferenced files past grace period.
3. `be_worker._stage_v2_files()` uses `_pk_indexes` + `read_row_at()` for PK UPDATEs.
4. `sync_tablet()` clears a reservation ONLY after FE confirms COMMITTED or ABORTED,
   and if COMMITTED requires synced version >= committed txn version.
   Catch-up skips a tablet while its reservation holds an undecided PREPARING txn.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pyarrow as pa

from cluster.be_worker import BEWorkerState, PrepareTxnRequest, create_be_app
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


def test_role_based_compaction_and_configurable_thresholds(tmp_path: Path) -> None:
    cfg = StorageConfig(
        compact_min_segments=5,
        compact_delete_ratio=0.25,
        compact_delta_to_base_ratio=0.50,
        fsync_writes=False,
    )
    cat = Catalog(tmp_path / "catalog.db")
    st = ColumnarStorage(tmp_path)
    cat.create_table(
        "orders",
        [ColumnDef("order_id", "INT64"), ColumnDef("region", "STRING"), ColumnDef("amount", "DOUBLE")],
        primary_key="order_id",
    )
    store = VersionedStore(cat, st, config=cfg)

    # Seed a realistic base file (~100 KB) so 5 single-row deltas stay well under 50% of base size.
    store.insert_rows(
        "orders",
        [{"order_id": i, "region": f"region_{i % 20}", "amount": float(i) * 1.37} for i in range(5000)],
        operation="SEED",
        is_base=True,
    )
    _, lf0 = cat.get_live_files_at_version("orders")
    assert len(lf0) == 1
    assert lf0[0].file_role == "base"
    base_fid = lf0[0].file_id

    # Check raw SQLite catalog column directly.
    raw_role = cat._conn.execute("SELECT file_role FROM data_files WHERE file_id = ?", (base_fid,)).fetchone()["file_role"]
    assert raw_role == "base"

    # Perform 5 single-row updates -> 5 delta files (0.1% deleted, small delta/base ratio).
    for i in range(5):
        store.update_where("orders", {"amount": 900.0 + i}, [Predicate("order_id", "=", i)])
    _, lf1 = cat.get_live_files_at_version("orders")
    assert sum(1 for f in lf1 if f.file_role == "base") == 1
    assert sum(1 for f in lf1 if f.file_role == "delta") == 5
    assert store.needs_compaction("orders") is True

    # Auto compaction MUST run MINOR only and MUST NOT rewrite the base file!
    res_minor = store.compact("orders", mode="auto")
    assert res_minor["level"] == "minor"
    assert store.base_rewrites == 0
    _, lf2 = cat.get_live_files_at_version("orders")
    assert any(f.file_id == base_fid and f.file_role == "base" for f in lf2)
    assert sum(1 for f in lf2 if f.file_role == "delta") == 1

    # Delete enough rows to exceed compact_delete_ratio=0.25 (1,300 of 5,000 base rows = 26%).
    store.delete_where("orders", [Predicate("order_id", "<", 1300)])
    assert store.needs_compaction("orders") is True
    res_major = store.compact("orders", mode="auto")
    assert res_major["level"] == "major"
    assert store.base_rewrites == 1
    _, lf3 = cat.get_live_files_at_version("orders")
    assert len(lf3) == 1 and lf3[0].file_role == "base" and lf3[0].file_id != base_fid

    # Now test delta-to-base size trigger (compact_delta_to_base_ratio=0.50).
    base_size = lf3[0].size_bytes
    big_delta_rows = [{"order_id": 10000 + i, "region": f"reg_{i % 50}", "amount": float(i) * 1.13} for i in range(4000)]
    store.insert_rows("orders", big_delta_rows)
    _, lf4 = cat.get_live_files_at_version("orders")
    delta_bytes = sum(f.size_bytes for f in lf4 if f.file_role == "delta")
    assert delta_bytes > base_size * 0.50
    res_major2 = store.compact("orders", mode="auto")
    assert res_major2["level"] == "major"
    assert store.base_rewrites == 2
    store.close()


def test_be_gc_protects_snapshot_reader_transfer_and_prepared_txn(tmp_path: Path) -> None:
    be = BEWorkerState("be1", 19611, tmp_path / "be1")
    try:
        from cluster.be_worker import EnsureTabletRequest

        be.ensure_tablet(EnsureTabletRequest(tablet_name="orders__b0", columns=COLS, primary_key="order_id", storage_format="v2"))
        # Commit v1 (base) -> v2 (delta update) -> v3 (major compact).
        p1 = PrepareTxnRequest(
            txn_id="t1",
            tablet_name="orders__b0",
            operation="REPLACE",
            rows=[{"order_id": i, "region": "us-east", "amount": float(i)} for i in range(20)],
            target_version=2,
        )
        be.prepare_txn(p1)
        be.commit_txn("t1")
        v_base, base_files = be.v2_store.catalog.get_live_files_at_version("orders__b0")
        base_rel_path = base_files[0].path

        p2 = PrepareTxnRequest(
            txn_id="t2",
            tablet_name="orders__b0",
            operation="UPDATE",
            sql="UPDATE orders__b0 SET amount = 555.0 WHERE order_id = 1",
            target_version=3,
        )
        be.prepare_txn(p2)
        be.commit_txn("t2")
        be.v2_store.compact("orders__b0", mode="major")
        v_after_compact, _ = be.v2_store.catalog.get_live_files_at_version("orders__b0")

        # 1) Retained snapshot (TTL large): base file MUST stay.
        be.run_gc(["orders__b0"], config=StorageConfig(snapshot_ttl_seconds=3600, orphan_grace_seconds=3600))
        assert (be.data_dir / base_rel_path).exists()

        # Age all versions far into the past for TTL=0 tests.
        old_ts = time.time() - 10_000
        be.v2_store.catalog._conn.execute("UPDATE table_versions SET created_at = ?", (old_ts,))
        be.v2_store.catalog._conn.commit()
        agg_cfg = StorageConfig(snapshot_ttl_seconds=0.0, orphan_grace_seconds=0.0, reader_lease_seconds=300.0)

        # 2) Running read pin protects `v_base` base file even when TTL=0!
        be.v2_store.catalog.register_reader("r_active", "orders__b0", v_base)
        be.run_gc(["orders__b0"], config=agg_cfg)
        assert (be.data_dir / base_rel_path).exists()
        be.v2_store.catalog.release_reader("r_active")

        # 3) Catch-up / repair transfer pin protects `v_base` even when TTL=0!
        be._active_transfers["exp_1"] = ("orders__b0", v_base)
        be.run_gc(["orders__b0"], config=agg_cfg)
        assert (be.data_dir / base_rel_path).exists()
        be._active_transfers.pop("exp_1", None)

        # 4) PREPARED undecided transaction protects BOTH staged files AND `staged_from_version`!
        p3 = PrepareTxnRequest(
            txn_id="t_undecided",
            tablet_name="orders__b0",
            operation="UPDATE",
            sql="UPDATE orders__b0 SET amount = 777.0 WHERE order_id = 2",
            target_version=4,
        )
        be.prepare_txn(p3)
        staged = be._pending_txns["t_undecided"]["v2_staged"]
        staged_paths = [af["path"] for af in staged["added_files"]] + [dv["path"] for dv in staged["updated_dvs"]]
        assert staged_paths, "expected staged Parquet & Roaring files"
        # Backdate staged files mtime so they would look like old orphans without protection!
        for sp in staged_paths:
            os.utime(be.data_dir / sp, (old_ts, old_ts))

        # Run GC with TTL=0, grace=0 while t_undecided is PREPARED.
        be.run_gc(["orders__b0"], config=agg_cfg)
        for sp in staged_paths:
            assert (be.data_dir / sp).exists(), f"GC deleted staged file {sp} of PREPARED txn!"
        # Also verify the version t_undecided was staged from is still intact.
        _, cur_files_at_stage = be.v2_store.catalog.get_live_files_at_version("orders__b0", version=v_after_compact)
        assert cur_files_at_stage and all((be.data_dir / f.path).exists() for f in cur_files_at_stage)

        # Simulate BE restart while t_undecided is still pending on disk -> still protected!
        be._stop_event.set()
        be.v2_store.close()
        be = BEWorkerState("be1", 19611, tmp_path / "be1")
        be.run_gc(["orders__b0"], config=agg_cfg)
        for sp in staged_paths:
            assert (be.data_dir / sp).exists(), f"GC deleted staged file {sp} after BE restart!"

        # Commit t_undecided cleanly, then verify v_base is gone and expired orphan is removed!
        be.commit_txn("t_undecided")
        # Also create & age an obsolete snapshot + major compact so GC has an expired dead data file to delete now.
        be.v2_store.compact("orders__b0", mode="major")
        be.v2_store.catalog._conn.execute("UPDATE table_versions SET created_at = ?", (old_ts,))
        be.v2_store.catalog._conn.commit()
        orphan = be.data_dir / "tables" / "orders__b0" / "seg_999_orphan.parquet"
        orphan.write_bytes(b"orphan")
        os.utime(orphan, (old_ts, old_ts))
        gc_res = be.run_gc(["orders__b0"], config=agg_cfg)[0]
        assert not (be.data_dir / base_rel_path).exists(), "GC should remove expired unpinned base file"
        assert not orphan.exists(), "GC should remove expired unreferenced orphan"
        assert gc_res["removed_data_files"] >= 1
        assert gc_res["removed_orphan_files"] >= 1
    finally:
        be._stop_event.set()
        be.v2_store.close()


def test_be_stage_v2_uses_pk_index_and_read_row_at(tmp_path: Path) -> None:
    be = BEWorkerState("be1", 19612, tmp_path / "be1")
    try:
        from cluster.be_worker import EnsureTabletRequest

        be.ensure_tablet(EnsureTabletRequest(tablet_name="orders__b0", columns=COLS, primary_key="order_id", storage_format="v2"))
        p1 = PrepareTxnRequest(
            txn_id="t1",
            tablet_name="orders__b0",
            operation="REPLACE",
            rows=[{"order_id": i, "region": "us-east", "amount": float(i)} for i in range(50)],
            target_version=2,
        )
        be.prepare_txn(p1)
        be.commit_txn("t1")

        # Spy on read_row_at and read_snapshot during a single-PK UPDATE.
        orig_read_row = be.engine.storage.read_row_at
        orig_read_snap = be.engine.storage.read_snapshot
        calls = {"row_at": 0, "full_snap": 0}

        def spy_row_at(*a, **kw):
            calls["row_at"] += 1
            return orig_read_row(*a, **kw)

        def spy_full_snap(*a, **kw):
            calls["full_snap"] += 1
            raise AssertionError("PK UPDATE must not call full read_snapshot()!")

        be.engine.storage.read_row_at = spy_row_at  # type: ignore[method-assign]
        be.engine.storage.read_snapshot = spy_full_snap  # type: ignore[method-assign]

        p2 = PrepareTxnRequest(
            txn_id="t2",
            tablet_name="orders__b0",
            operation="UPDATE",
            sql="UPDATE orders__b0 SET amount = 1234.5 WHERE order_id = 17",
            target_version=3,
        )
        be.prepare_txn(p2)
        be.commit_txn("t2")
        assert calls["row_at"] == 1
        assert calls["full_snap"] == 0

        # Restore read_snapshot before reading back the updated table for verification.
        be.engine.storage.read_snapshot = orig_read_snap  # type: ignore[method-assign]
        tbl = be._read_tablet_arrow("orders__b0")
        rows = {r["order_id"]: r["amount"] for r in tbl.to_pylist()}
        assert rows[17] == 1234.5
        assert len(rows) == 50
    finally:
        be._stop_event.set()
        be.v2_store.close()


def test_sync_tablet_respects_undecided_and_committed_reservations(tmp_path: Path) -> None:
    nodes = (
        BENodeConfig("be1", "127.0.0.1", 19621),
        BENodeConfig("be2", "127.0.0.1", 19622),
        BENodeConfig("be3", "127.0.0.1", 19623),
    )
    cfg = ClusterConfig("127.0.0.1", 18098, nodes, 6, 3, 5.0, 1.0, 10.0, tmp_path)
    procs = {n.node_id: _spawn_be(n.node_id, n.port, tmp_path / n.node_id) for n in nodes}
    coord = None
    try:
        for n in nodes:
            _wait_be(n.port)
        coord = ClusterCoordinator(config=cfg, start_heartbeat=False)
        coord.poll_heartbeats_once()
        coord.create_distributed_table("orders", COLS, primary_key="order_id", num_buckets=6, replication_factor=3, storage_format="v2")
        coord.ingest_rows("orders", [{"order_id": i, "region": "us-east", "amount": 10.0} for i in range(18)], replace=True)
        tb = f"orders__b{bucket_for_key(1, 6)}"
        base_v = coord.txn_log.committed_version(tb)
        schema_json = json.dumps(COLS)

        # Create a PREPARING (undecided) txn in FE log and prepare it on be3.
        tid_undecided = "txn_undecided_b3"
        coord.txn_log.begin_preparing(tid_undecided, tb, ["be1", "be2", "be3"], "UPDATE", base_v + 1, {})
        pr = httpx.post(
            "http://127.0.0.1:19623/rpc/txn/prepare",
            json={"txn_id": tid_undecided, "tablet_name": tb, "operation": "UPDATE", "sql": f"UPDATE {tb} SET amount = 99.0 WHERE order_id = 1", "target_version": base_v + 1},
            timeout=5.0,
        )
        assert pr.status_code == 200

        # 1) Direct sync without FE confirmation -> 409 RESERVATION_UNDECIDED; reservation stays!
        exp = httpx.get(f"http://127.0.0.1:19621/rpc/tablet/export/{tb}", timeout=5.0)
        bad_sync = httpx.post(
            "http://127.0.0.1:19623/rpc/tablet/sync",
            params={"tablet_name": tb, "version": base_v, "primary_key": "order_id", "schema_json": schema_json, "storage_format": "v2"},
            content=exp.content,
            headers={"Content-Type": "application/vnd.apache.arrow.stream"},
            timeout=5.0,
        )
        assert bad_sync.status_code == 409
        assert "RESERVATION_UNDECIDED" in bad_sync.text
        assert httpx.get(f"http://127.0.0.1:19623/rpc/tablet/reservation/{tb}", timeout=5.0).json()["txn_id"] == tid_undecided

        # Refresh heartbeats so all 6 buckets report current version before forcing tb=0.
        coord.poll_heartbeats_once()
        # 2) FE catch-up while txn is STILL PREPARING -> MUST skip syncing be3 & keep reservation!
        coord.nodes["be3"].tablet_versions[tb] = 0  # pretend be3 looks behind
        synced = coord._catch_up_node("be3")
        assert synced == 0
        assert httpx.get(f"http://127.0.0.1:19623/rpc/tablet/reservation/{tb}", timeout=5.0).json()["txn_id"] == tid_undecided

        # 3) FE commits txn on be1 & be2 only (be3 still holds reservation).
        for nid in ("be1", "be2"):
            assert httpx.post(
                f"{cfg.node_map[nid].base_url}/rpc/txn/prepare",
                json={"txn_id": tid_undecided, "tablet_name": tb, "operation": "UPDATE", "sql": f"UPDATE {tb} SET amount = 99.0 WHERE order_id = 1", "target_version": base_v + 1},
                timeout=5.0,
            ).status_code == 200
        coord.txn_log.decide_commit(tid_undecided, ["be1", "be2", "be3"])
        for nid in ("be1", "be2"):
            r_c = httpx.post(f"{cfg.node_map[nid].base_url}/rpc/txn/commit", json={"txn_id": tid_undecided}, timeout=5.0)
            assert r_c.status_code == 200
            coord.txn_log.mark_replica_confirmed(tb, nid, base_v + 1, "READY")

        # 4) Sync claiming COMMITTED with stale version (< base_v + 1) -> MUST fail 409!
        stale_sync = httpx.post(
            "http://127.0.0.1:19623/rpc/tablet/sync",
            params={
                "tablet_name": tb, "version": base_v, "primary_key": "order_id",
                "schema_json": schema_json, "storage_format": "v2",
                "resolved_txn_id": tid_undecided, "resolved_txn_state": "COMMITTED", "resolved_txn_version": base_v + 1,
            },
            content=exp.content,
            headers={"Content-Type": "application/vnd.apache.arrow.stream"},
            timeout=5.0,
        )
        assert stale_sync.status_code == 409
        assert "SYNC_MISSING_COMMITTED_TXN" in stale_sync.text
        assert httpx.get(f"http://127.0.0.1:19623/rpc/tablet/reservation/{tb}", timeout=5.0).json()["txn_id"] == tid_undecided

        # 5) Now FE catch-up pulls from be1 (at base_v + 1) -> succeeds, clears reservation, AND includes amount=99.0!
        coord.nodes["be3"].tablet_versions[tb] = base_v
        synced2 = coord._catch_up_node("be3")
        assert synced2 >= 1
        assert httpx.get(f"http://127.0.0.1:19623/rpc/tablet/reservation/{tb}", timeout=5.0).json()["txn_id"] is None
        chk1 = httpx.get(f"http://127.0.0.1:19621/rpc/tablet/checksum/{tb}", timeout=5.0).json()
        chk3 = httpx.get(f"http://127.0.0.1:19623/rpc/tablet/checksum/{tb}", timeout=5.0).json()
        assert chk1["checksum_sha256"] == chk3["checksum_sha256"]
    finally:
        if coord:
            coord.stop()
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
