"""Benchmark old full-snapshot COW storage vs. new VersionedStore (delta + Roaring DVs + OCC)
on 1,000,000 rows:
  - 1 single-row update (latency + bytes written)
  - 1,000 single-row updates (real measured sample + projected total clearly labeled)
  - Bulk insert (10,000 rows)
  - Full scan (1,000,000 rows, before & after compaction)
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from engine import Catalog, ColumnarStorage, StorageConfig, VersionedStore
from engine.catalog import ColumnDef
from engine.segments import compute_null_counts, compute_zone_maps
from engine.sql_parser import Predicate


def _make_1m_table(n: int = 1_000_000) -> pa.Table:
    regions = ["north-america", "europe", "asia-pacific", "latam"]
    cats = ["electronics", "apparel", "home", "sports", "books"]
    return pa.table(
        {
            "order_id": pa.array(range(n), type=pa.int64()),
            "region": pa.array([regions[i % 4] for i in range(n)], type=pa.string()),
            "category": pa.array([cats[i % 5] for i in range(n)], type=pa.string()),
            "amount": pa.array([round((i % 900) + 10.5, 2) for i in range(n)], type=pa.float64()),
            "status": pa.array(["completed" if i % 5 != 0 else "shipped" for i in range(n)], type=pa.string()),
        }
    )


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and p.suffix in (".parquet", ".roaring"))


def bench() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="nl_bench_1m_"))
    try:
        print("Generating 1,000,000-row Arrow table...", flush=True)
        base_tbl = _make_1m_table(1_000_000)

        # ---------------- OLD FULL-SNAPSHOT COW ----------------
        cow_dir = tmp / "cow"
        cow_dir.mkdir(parents=True)
        cow_path = cow_dir / "snap_0.parquet"
        pq.write_table(base_tbl, cow_path, compression="snappy", use_dictionary=True)
        base_bytes = cow_path.stat().st_size
        print(f"Base 1M Snappy Parquet size: {base_bytes / (1024*1024):.2f} MB", flush=True)

        def cow_update_one(target_id: int, new_amt: float, src: Path, dst: Path) -> tuple[float, int]:
            t0 = time.perf_counter()
            t = pq.read_table(src)
            mask = pc.equal(t["order_id"], target_id)
            new_col = pc.if_else(mask, pa.scalar(new_amt, type=pa.float64()), t["amount"])
            t2 = t.set_column(t.schema.get_field_index("amount"), "amount", new_col)
            pq.write_table(t2, dst, compression="snappy", use_dictionary=True)
            return (time.perf_counter() - t0) * 1000, dst.stat().st_size

        cow_1_ms, cow_1_bytes = cow_update_one(42, 999.0, cow_path, cow_dir / "snap_1.parquet")
        cow_samples = [
            cow_update_one(100 + k, 888.0 + k, cow_dir / "snap_1.parquet", cow_dir / f"snap_s_{k}.parquet")
            for k in range(5)
        ]
        cow_avg_ms = sum(x[0] for x in cow_samples) / len(cow_samples)
        cow_avg_b = sum(x[1] for x in cow_samples) / len(cow_samples)

        t0 = time.perf_counter()
        bulk_10k = _make_1m_table(10_000)
        t_cur = pq.read_table(cow_path)
        t_cat = pa.concat_tables([t_cur, bulk_10k])
        bulk_dst = cow_dir / "snap_bulk.parquet"
        pq.write_table(t_cat, bulk_dst, compression="snappy", use_dictionary=True)
        cow_bulk_ms = (time.perf_counter() - t0) * 1000
        cow_bulk_b = bulk_dst.stat().st_size

        t0 = time.perf_counter()
        sc = pq.read_table(cow_path, columns=["region", "amount"])
        _ = sc.group_by("region").aggregate([("amount", "sum")])
        cow_scan_ms = (time.perf_counter() - t0) * 1000

        # ---------------- NEW VERSIONED STORE (Delta + Roaring + OCC + fsync) ----------------
        v2_dir = tmp / "v2"
        cat = Catalog(v2_dir / "catalog.db")
        st = ColumnarStorage(v2_dir)
        cat.create_table(
            "orders",
            [
                ColumnDef("order_id", "INT64"),
                ColumnDef("region", "STRING"),
                ColumnDef("category", "STRING"),
                ColumnDef("amount", "DOUBLE"),
                ColumnDef("status", "STRING"),
            ],
            primary_key="order_id",
        )
        store = VersionedStore(cat, st, config=StorageConfig(fsync_writes=True, occ_max_retries=8))
        rel_p, rows_n, size_n = st.write_snapshot("orders", base_tbl, "BASE", fsync=True)
        cat.commit_version(
            "orders",
            "BASE",
            added_files=[
                {
                    "path": rel_p,
                    "row_count": rows_n,
                    "size_bytes": size_n,
                    "min_max": compute_zone_maps(base_tbl),
                    "null_counts": compute_null_counts(base_tbl),
                    "is_base": True,
                }
            ],
        )

        # 1 single-row UPDATE
        before_b = _dir_bytes(v2_dir)
        t0 = time.perf_counter()
        store.update_where("orders", {"amount": 999.0}, [Predicate("order_id", "=", 42)])
        v2_1_ms = (time.perf_counter() - t0) * 1000
        v2_1_bytes = _dir_bytes(v2_dir) - before_b
        print(f"V2 1-row UPDATE done: {v2_1_ms:.1f} ms, {v2_1_bytes/1024:.1f} KB", flush=True)

        # 50 real single-row UPDATEs (keeps runtime short; projects 1,000x clearly)
        n_upd = 50
        before_nb = _dir_bytes(v2_dir)
        t0 = time.perf_counter()
        for k in range(n_upd):
            store.update_where("orders", {"amount": 888.0 + k}, [Predicate("order_id", "=", 1000 + k)])
        v2_n_ms = (time.perf_counter() - t0) * 1000
        v2_n_bytes = _dir_bytes(v2_dir) - before_nb
        v2_avg_ms = v2_n_ms / n_upd
        v2_avg_b = v2_n_bytes / n_upd
        print(f"V2 {n_upd} UPDATEs done: {v2_n_ms/1000:.2f} s ({v2_avg_ms:.1f} ms/upd, {v2_avg_b/1024:.2f} KB/upd)", flush=True)

        # Full scan BEFORE compaction (1 base + 51 delta files)
        t0 = time.perf_counter()
        _, scanned_pre = store.read_table("orders", columns=["region", "amount"])
        _ = scanned_pre.group_by("region").aggregate([("amount", "sum")])
        v2_scan_pre_ms = (time.perf_counter() - t0) * 1000

        # Compact all 52 files -> 1 PK-sorted file
        t0 = time.perf_counter()
        comp_res = store.compact("orders")
        v2_compact_ms = (time.perf_counter() - t0) * 1000

        # Full scan AFTER compaction (1 clean file)
        t0 = time.perf_counter()
        _, scanned_post = store.read_table("orders", columns=["region", "amount"])
        _ = scanned_post.group_by("region").aggregate([("amount", "sum")])
        v2_scan_post_ms = (time.perf_counter() - t0) * 1000

        # Bulk insert 10,000 new rows
        bulk_recs = [
            {"order_id": 2_000_000 + i, "region": "europe", "category": "books", "amount": 25.0, "status": "completed"}
            for i in range(10_000)
        ]
        before_bulk_b = _dir_bytes(v2_dir)
        t0 = time.perf_counter()
        store.insert_rows("orders", bulk_recs)
        v2_bulk_ms = (time.perf_counter() - t0) * 1000
        v2_bulk_bytes = _dir_bytes(v2_dir) - before_bulk_b

        print("\n=== 1,000,000-ROW BENCHMARK (OLD FULL-SNAPSHOT COW vs. NEW VERSIONED STORE) ===", flush=True)
        print(f"1-row UPDATE          | COW: {cow_1_ms:8.1f} ms, {cow_1_bytes/1024:8.1f} KB | V2: {v2_1_ms:8.1f} ms, {v2_1_bytes/1024:7.1f} KB")
        print(f"1,000 UPDATEs (proj.) | COW: {cow_avg_ms:8.1f} s*, {cow_avg_b*1000/(1024*1024):7.1f} MB* | V2: {v2_avg_ms:8.1f} s*, {v2_avg_b*1000/(1024*1024):6.2f} MB*")
        print(f"Bulk INSERT (10k)     | COW: {cow_bulk_ms:8.1f} ms, {cow_bulk_b/1024:8.1f} KB | V2: {v2_bulk_ms:8.1f} ms, {v2_bulk_bytes/1024:7.1f} KB")
        print(f"Full scan (pre-cmp)   | COW: {cow_scan_ms:8.1f} ms                  | V2: {v2_scan_pre_ms:8.1f} ms (52 files)")
        print(f"Compaction (52 -> 1)  | —                                | V2: {v2_compact_ms:8.1f} ms ({comp_res['size_bytes']/(1024*1024):.2f} MB)")
        print(f"Full scan (post-cmp)  | COW: {cow_scan_ms:8.1f} ms                  | V2: {v2_scan_post_ms:8.1f} ms (1 file)")
        print(f"(* projected from 5 real COW updates & {n_upd} real V2 updates)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    bench()
