"""Tests for Roaring delete vectors, interval metadata, OCC, idempotency, PK sort, and GC."""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from engine import (
    Catalog,
    ColumnarStorage,
    ConflictError,
    NovaLakeEngine,
    StorageConfig,
    VersionedStore,
    run_gc_for_table,
)
from engine.catalog import ColumnDef
from engine.sql_parser import Predicate


def _make_store(tmp_path: Path, cfg: StorageConfig | None = None) -> tuple[Catalog, ColumnarStorage, VersionedStore]:
    cat = Catalog(tmp_path / "catalog.db")
    st = ColumnarStorage(tmp_path)
    cat.create_table(
        "orders",
        [ColumnDef("order_id", "INT64"), ColumnDef("region", "STRING"), ColumnDef("amount", "DOUBLE")],
        primary_key="order_id",
    )
    store = VersionedStore(cat, st, config=cfg or StorageConfig(fsync_writes=False))
    return cat, st, store


def test_roaring_delvecs_immutable_and_compact(tmp_path: Path) -> None:
    cat, st, store = _make_store(tmp_path)
    rows = [{"order_id": i, "region": "us-east", "amount": float(i)} for i in range(500)]
    store.insert_rows("orders", rows)

    d1 = store.delete_where("orders", [Predicate("order_id", "<", 100)])
    assert d1["rows_deleted"] == 100
    dvs_v2 = list((tmp_path / "tables" / "orders").glob("*.roaring"))
    assert len(dvs_v2) == 1
    first_dv_bytes = dvs_v2[0].read_bytes()

    # Second delete must write a NEW immutable .roaring file (never overwrite the first).
    d2 = store.delete_where("orders", [Predicate("order_id", "<", 250)])
    assert d2["rows_deleted"] == 150
    dvs_v3 = list((tmp_path / "tables" / "orders").glob("*.roaring"))
    assert len(dvs_v3) == 2
    assert dvs_v2[0].read_bytes() == first_dv_bytes

    # Roaring bitmap should be much smaller than equivalent JSON array.
    json_size = len(json.dumps(list(range(250))).encode("utf-8"))
    newest_dv = max(dvs_v3, key=lambda p: p.stat().st_mtime)
    assert newest_dv.stat().st_size < json_size

    # Time travel to v1, v2, v3 returns exact row counts.
    _, t1 = store.read_table("orders", version=1)
    _, t2 = store.read_table("orders", version=2)
    _, t3 = store.read_table("orders", version=3)
    assert t1.num_rows == 500
    assert t2.num_rows == 400
    assert t3.num_rows == 250


def test_request_id_idempotency(tmp_path: Path) -> None:
    _, _, store = _make_store(tmp_path)
    r1 = store.insert_rows("orders", [{"order_id": 1, "region": "eu-west", "amount": 50.0}], request_id="req-ins-1")
    r2 = store.insert_rows("orders", [{"order_id": 1, "region": "eu-west", "amount": 50.0}], request_id="req-ins-1")
    assert r1["deduplicated"] is False
    assert r2["deduplicated"] is True
    assert r1["version"] == r2["version"]

    u1 = store.update_where("orders", {"amount": 75.0}, [Predicate("order_id", "=", 1)], request_id="req-upd-1")
    u2 = store.update_where("orders", {"amount": 999.0}, [Predicate("order_id", "=", 1)], request_id="req-upd-1")
    assert u1["deduplicated"] is False
    assert u2["deduplicated"] is True
    assert u1["version"] == u2["version"]

    _, tbl = store.read_table("orders")
    assert tbl.to_pylist() == [{"order_id": 1, "region": "eu-west", "amount": 75.0}]

    d1 = store.delete_where("orders", [Predicate("order_id", "=", 1)], request_id="req-del-1")
    d2 = store.delete_where("orders", [Predicate("order_id", "=", 1)], request_id="req-del-1")
    assert d1["deduplicated"] is False
    assert d2["deduplicated"] is True
    assert d1["version"] == d2["version"]


def test_randomized_differential_with_time_travel(tmp_path: Path) -> None:
    ref = NovaLakeEngine(tmp_path / "ref", auto_compact=False)
    ref.execute("CREATE TABLE orders (order_id INT64, region STRING, amount DOUBLE) PRIMARY KEY (order_id)")
    _, _, store = _make_store(tmp_path / "v2")

    rng = random.Random(42)
    regions = ["us-east", "eu-west", "ap-south"]
    ref_snaps: list[int] = []
    v2_vers: list[int] = []

    def _norm(rows: list[dict]) -> list[dict]:
        return sorted(rows, key=lambda r: r["order_id"])

    # Seed initial batch
    init_rows = [{"order_id": i, "region": rng.choice(regions), "amount": float(i * 10)} for i in range(40)]
    ref_res = ref.bulk_load_rows("orders", init_rows)
    v2_res = store.insert_rows("orders", init_rows)
    ref_snaps.append(ref_res["snapshot_id"])
    v2_vers.append(v2_res["version"])

    for step in range(45):
        op = rng.choice(["insert", "update", "delete", "compact"])
        if op == "insert":
            batch = [
                {"order_id": rng.randint(0, 60), "region": rng.choice(regions), "amount": float(step + rng.randint(1, 99))}
                for _ in range(rng.randint(1, 4))
            ]
            rr = ref.bulk_load_rows("orders", batch)
            vr = store.insert_rows("orders", batch)
            ref_snaps.append(rr["snapshot_id"])
            v2_vers.append(vr["version"])
        elif op == "update":
            target = rng.randint(0, 60)
            new_amt = float(step * 100 + 7)
            rr = ref.execute(f"UPDATE orders SET amount = {new_amt} WHERE order_id = {target}", use_cache=False)
            vr = store.update_where("orders", {"amount": new_amt}, [Predicate("order_id", "=", target)])
            if rr.row_count > 0:
                ref_snaps.append(rr.storage_stats["snapshot_id"])
                v2_vers.append(vr["version"])
        elif op == "delete":
            target = rng.randint(0, 60)
            rr = ref.execute(f"DELETE FROM orders WHERE order_id = {target}", use_cache=False)
            vr = store.delete_where("orders", [Predicate("order_id", "=", target)])
            if rr.row_count > 0:
                ref_snaps.append(rr.storage_stats["snapshot_id"])
                v2_vers.append(vr["version"])
        else:
            ref.compact_table("orders")
            store.compact("orders")

    # Compare latest state + every recorded historical snapshot!
    _, latest_v2 = store.read_table("orders")
    latest_ref = ref.execute("SELECT order_id, region, amount FROM orders", use_cache=False).rows
    assert _norm(latest_v2.to_pylist()) == _norm(latest_ref)

    for rs, vv in zip(ref_snaps, v2_vers):
        ref_hist = ref.execute(f"SELECT order_id, region, amount FROM orders VERSION AS OF {rs}", use_cache=False).rows
        _, v2_hist = store.read_table("orders", version=vv)
        assert _norm(v2_hist.to_pylist()) == _norm(ref_hist)


def test_occ_conflict_detection_and_concurrent_updates_with_compaction(tmp_path: Path) -> None:
    cat, _, store = _make_store(tmp_path, cfg=StorageConfig(fsync_writes=False, occ_max_retries=20))
    init = [{"order_id": i, "region": "us-east", "amount": 1.0} for i in range(100)]
    store.insert_rows("orders", init)

    # Direct OCC check: stale expected_dv_id must raise ConflictError.
    _, files = cat.get_live_files_at_version("orders")
    fid = files[0].file_id
    cat.commit_version(
        "orders",
        "DELETE",
        updated_dvs=[{"file_id": fid, "expected_dv_id": None, "path": "tables/orders/fake1.roaring", "deleted_count": 1}],
        expected_dv_ids={fid: None},
    )
    try:
        cat.commit_version(
            "orders",
            "DELETE",
            updated_dvs=[{"file_id": fid, "expected_dv_id": None, "path": "tables/orders/fake2.roaring", "deleted_count": 2}],
            expected_dv_ids={fid: None},
        )
        assert False, "Expected ConflictError on stale dv_id"
    except ConflictError:
        pass

    # Clean table for parallel update + compaction stress test.
    cat2, _, store2 = _make_store(tmp_path / "par", cfg=StorageConfig(fsync_writes=False, occ_max_retries=30))
    store2.insert_rows("orders", [{"order_id": i, "region": "us-east", "amount": 0.0} for i in range(40)])

    def _upd(i: int) -> None:
        store2.update_where("orders", {"amount": float(i * 10)}, [Predicate("order_id", "=", i)])

    def _comp(_: int) -> None:
        store2.compact("orders")

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_upd, i) for i in range(20)] + [pool.submit(_comp, k) for k in range(3)]
        for f in futs:
            f.result()

    _, final_tbl = store2.read_table("orders")
    rows = {r["order_id"]: r["amount"] for r in final_tbl.to_pylist()}
    assert len(rows) == 40
    for i in range(20):
        assert rows[i] == float(i * 10), f"Lost update on order_id={i}: got {rows[i]}"
    for i in range(20, 40):
        assert rows[i] == 0.0


def test_pk_sorted_compaction_and_gc_respects_pinned_reader(tmp_path: Path) -> None:
    cfg = StorageConfig(fsync_writes=False, snapshot_ttl_seconds=0.0, orphan_grace_seconds=10.0)
    cat, st, store = _make_store(tmp_path, cfg=cfg)

    # Insert unsorted rows across multiple deltas.
    store.insert_rows("orders", [{"order_id": 30, "region": "us-east", "amount": 1.0}, {"order_id": 10, "region": "eu-west", "amount": 2.0}])
    store.insert_rows("orders", [{"order_id": 20, "region": "ap-south", "amount": 3.0}, {"order_id": 5, "region": "us-east", "amount": 4.0}])
    store.delete_where("orders", [Predicate("order_id", "=", 10)])
    store.compact("orders")

    _, compacted = store.read_table("orders")
    assert compacted["order_id"].to_pylist() == [5, 20, 30]  # strictly sorted by PK, deleted row gone

    # Pin reader at version 1 -> GC must NOT expire or delete v1 files!
    cat.register_reader("r_pin", "orders", pinned_version=1)
    gc_blocked = run_gc_for_table(cat, st, "orders", config=cfg)
    assert gc_blocked["removed_data_files"] == 0
    _, v1_still_here = store.read_table("orders", version=1)
    assert v1_still_here.num_rows == 2

    # Release reader -> GC expires old versions and deletes unreferenced files.
    cat.release_reader("r_pin")
    time.sleep(0.01)
    gc_done = run_gc_for_table(cat, st, "orders", config=cfg)
    assert gc_done["expired_versions"] >= 1
    assert gc_done["removed_data_files"] >= 1

    # Orphan file check: fresh orphan stays, aged orphan gets removed.
    tdir = tmp_path / "tables" / "orders"
    fresh_orphan = tdir / "seg_fresh_orphan.parquet"
    old_orphan = tdir / "seg_old_orphan.parquet"
    fresh_orphan.write_bytes(b"fresh")
    old_orphan.write_bytes(b"old")
    old_ts = time.time() - 3600
    os.utime(old_orphan, (old_ts, old_ts))

    gc_orphan = run_gc_for_table(cat, st, "orders", config=cfg)
    assert gc_orphan["removed_orphan_files"] == 1
    assert fresh_orphan.exists()
    assert not old_orphan.exists()
