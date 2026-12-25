"""Deterministic OCC race tests for VersionedStore and Catalog."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from engine import Catalog, ColumnarStorage, StorageConfig, VersionedStore
from engine.catalog import ColumnDef
from engine.sql_parser import Predicate


def _make_store(tmp_path: Path, retries: int = 10) -> tuple[Catalog, ColumnarStorage, VersionedStore]:
    cat = Catalog(tmp_path / "catalog.db")
    st = ColumnarStorage(tmp_path)
    cat.create_table(
        "orders",
        [ColumnDef("order_id", "INT64"), ColumnDef("region", "STRING"), ColumnDef("amount", "DOUBLE")],
        primary_key="order_id",
    )
    store = VersionedStore(cat, st, config=StorageConfig(fsync_writes=False, occ_max_retries=retries))
    store.insert_rows("orders", [{"order_id": i, "region": "us-east", "amount": 1.0} for i in range(10)])
    return cat, st, store


def _assert_clean_table(store: VersionedStore, expected_map: dict[int, float]) -> None:
    _, tbl = store.read_table("orders")
    rows = tbl.to_pylist()
    ids = [r["order_id"] for r in rows]
    assert len(ids) == len(set(ids)), f"Duplicate keys found: {ids}"
    assert len(rows) == len(expected_map), f"Expected {len(expected_map)} rows, got {len(rows)}"
    actual = {r["order_id"]: r["amount"] for r in rows}
    assert actual == expected_map


def test_commit_version_requires_expected_dv_ids(tmp_path: Path) -> None:
    cat, _, _ = _make_store(tmp_path)
    _, files = cat.get_live_files_at_version("orders")
    fid = files[0].file_id
    with pytest.raises(ValueError, match="requires explicit expected_dv_ids"):
        cat.commit_version("orders", "COMPACT", removed_file_ids=[fid])


def test_deterministic_compact_vs_update(tmp_path: Path) -> None:
    _, _, store = _make_store(tmp_path)
    fired = False

    def hook(op: str, attempt: int, base_v: int) -> None:
        nonlocal fired
        if not fired and op == "compact" and attempt == 0:
            fired = True
            store.update_where("orders", {"amount": 999.0}, [Predicate("order_id", "=", 3)])

    res = store.compact("orders", after_read_hook=hook)
    assert res["skipped"] is False
    assert res["attempts"] >= 2
    expected = {i: (999.0 if i == 3 else 1.0) for i in range(10)}
    _assert_clean_table(store, expected)


def test_deterministic_update_vs_update_same_file(tmp_path: Path) -> None:
    _, _, store = _make_store(tmp_path)
    fired = False

    def hook(op: str, attempt: int, base_v: int) -> None:
        nonlocal fired
        if not fired and op == "update" and attempt == 0:
            fired = True
            store.update_where("orders", {"amount": 222.0}, [Predicate("order_id", "=", 2)])

    res = store.update_where("orders", {"amount": 111.0}, [Predicate("order_id", "=", 1)], after_read_hook=hook)
    assert res["attempts"] >= 2
    expected = {i: (111.0 if i == 1 else (222.0 if i == 2 else 1.0)) for i in range(10)}
    _assert_clean_table(store, expected)


def test_deterministic_delete_vs_compact(tmp_path: Path) -> None:
    _, _, store = _make_store(tmp_path)
    fired = False

    def hook(op: str, attempt: int, base_v: int) -> None:
        nonlocal fired
        if not fired and op == "compact" and attempt == 0:
            fired = True
            store.delete_where("orders", [Predicate("order_id", "=", 5)])

    res = store.compact("orders", after_read_hook=hook)
    assert res["skipped"] is False
    assert res["attempts"] >= 2
    expected = {i: 1.0 for i in range(10) if i != 5}
    _assert_clean_table(store, expected)


def test_concurrent_upsert_same_new_key_no_duplicates(tmp_path: Path) -> None:
    _, _, store = _make_store(tmp_path, retries=20)
    results: list[dict] = []
    barrier = threading.Barrier(2)

    def _ins(amt: float) -> None:
        barrier.wait()
        results.append(store.insert_rows("orders", [{"order_id": 999, "region": "eu-west", "amount": amt}]))

    t1 = threading.Thread(target=_ins, args=(100.0,))
    t2 = threading.Thread(target=_ins, args=(200.0,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    _, tbl = store.read_table("orders")
    rows = tbl.to_pylist()
    ids = [r["order_id"] for r in rows]
    assert len(ids) == len(set(ids)) == 11, f"Duplicate new key inserted: {ids.count(999)}"
    winner_val = [r["amount"] for r in rows if r["order_id"] == 999][0]
    assert winner_val in (100.0, 200.0)


def test_compact_gives_up_safely_when_retries_exhausted(tmp_path: Path) -> None:
    _, _, store = _make_store(tmp_path, retries=1)

    def hook(op: str, attempt: int, base_v: int) -> None:
        store.update_where("orders", {"amount": 777.0}, [Predicate("order_id", "=", 4)])

    res = store.compact("orders", after_read_hook=hook, allow_lock_fallback=False)
    assert res["skipped"] is True
    assert res["reason"] == "occ_retries_exhausted"
    expected = {i: (777.0 if i == 4 else 1.0) for i in range(10)}
    _assert_clean_table(store, expected)


def test_compact_fallback_lock_finishes_without_losing_updates(tmp_path: Path) -> None:
    _, _, store = _make_store(tmp_path, retries=1)

    def hook(op: str, attempt: int, base_v: int) -> None:
        store.update_where("orders", {"amount": 555.0}, [Predicate("order_id", "=", 7)])

    res = store.compact("orders", after_read_hook=hook, allow_lock_fallback=True)
    assert res["skipped"] is False
    assert res["used_lock_fallback"] is True
    expected = {i: (555.0 if i == 7 else 1.0) for i in range(10)}
    _assert_clean_table(store, expected)


def test_os_lock_rejects_second_process(tmp_path: Path) -> None:
    import subprocess, sys

    _, _, store = _make_store(tmp_path)
    try:
        probe = f"""
import sys
from pathlib import Path
from engine import Catalog, ColumnarStorage, VersionedStore
c = Catalog(Path({str(tmp_path / 'catalog.db')!r}))
s = ColumnarStorage(Path({str(tmp_path)!r}))
try:
    VersionedStore(c, s)
    print("UNLOCKED")
except RuntimeError as e:
    print("LOCKED:" + str(e))
"""
        cp = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
        assert "LOCKED:" in cp.stdout, cp.stdout + cp.stderr
    finally:
        store.close()
