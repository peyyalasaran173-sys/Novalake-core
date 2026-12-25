# NovaLake Core

A standalone distributed columnar OLAP database engine, REST API, and interactive SQL Studio built from scratch on **Apache Arrow** and **Parquet** — zero external database or Docker dependencies required.

Runs either as a single node or as a **single-FE, 3-BE cluster (`1 FE + 3 BEs`) on one host (`127.0.0.1`)** with hash-sharded tablets (`6 buckets × replication_factor=3`, write quorum `2`), FE-authoritative 2PC writes (`data/fe/fe_meta.db`), strict confirmed-version read routing, binary Arrow IPC scatter-gather + 2-phase aggregation, delta segments + delete vectors, heartbeat failover, and a live Cluster View in the Studio UI.

> **Deployment note:** We currently run a **single FE** (`:8080`, no FE failover) and **all 4 processes share a single host (`127.0.0.1`)** using isolated directories (`data/fe`, `data/be1`, `data/be2`, `data/be3`).

## Architecture

| Component | NovaLake Core |
|---|---|
| Metadata & Catalog (FE) | **Single FE**: `data/fe/fe_meta.db` (SQLite WAL transaction log & confirmed replica versions) + `engine/catalog.py` |
| Distributed Topology | Single host (`127.0.0.1`): **`1 FE (:8080) + 3 BEs (:9101–9103)`** |
| Sharding & Replication | `cluster/placement.py` (CRC32 `6` buckets × `repl=3`, write quorum `2`; never commits with `1` ack) |
| Columnar Storage (BE) | `engine/segments.py` + `engine/storage.py` + `engine/v2_store.py` (immutable Parquet, `[min, max]`/`null_count`, immutable `.roaring` DVs, OCC, `fsync`, GC) |
| Write Path | FE `fe_meta.db` is the single commit decision (`PREPARING → COMMITTED → APPLIED` / `ABORTED`) with startup crash recovery & idempotent BE commits |
| Read Freshness | Reads at version `V` route only to `ALIVE`, `READY` replicas with `confirmed_version >= V` (rejoining BEs stay `CATCHING_UP` until synced; BE enforces HTTP `409` stale guard) |
| Joins | Broadcast joins against replicated dim tables; non-broadcast/non-colocated joins fail loudly with a clear error |
| Wire Format | `cluster/arrow_ipc.py` (binary Apache Arrow IPC over pooled HTTP keep-alive) |
| Execution Engine | Parallel scatter-gather, 2-phase local-global agg, broadcast join, PK bucket pruning |
| SQL Parsing & Optimizer | `engine/sql_parser.py` + rule-based `engine/planner.py` |
| Time Travel & Cache | Single-node `VERSION AS OF <snapshot_id>` + TTL LRU cache |
| Client & Studio | `api/` (FastAPI REST endpoints) + `frontend/` (6-view OLAP Studio) |

## What Libraries Handle vs. Our Own Code

| Layer | Third-Party Library | Our Own Code |
|---|---|---|
| **SQL Parsing** | Python `re` (regex lexer) | `engine/sql_parser.py` — complete lexer, recursive-descent parser & AST |
| **Planning & Pruning** | — | `engine/planner.py` (MV rewrite, column pruning, predicate pushdown, `EXPLAIN`), `engine/segments.py` (`[min, max]` / `null_count` zone maps), `cluster/placement.py` (CRC32 bucket pruning) |
| **Scanning & File Storage** | `pyarrow.parquet` (Snappy Parquet I/O) | `engine/storage.py` (immutable segment naming, temp-file + `fsync` + atomic rename), `engine/v2_store.py` (delta writes, compaction, PK index) |
| **Filtering & Vectorized Compute** | `pyarrow.compute` (filter masks, comparisons, casts, sort) | Predicate translation, delete-vector row masking before filter application, zone-map short-circuiting |
| **Aggregation & Joins** | `pyarrow.Table.group_by` & `Table.join` | 2-phase local-global agg splitting (`AVG` → `SUM`+`COUNT`), broadcast dim routing, non-broadcast join rejection |
| **Delete Vectors (Bitmaps)** | `pyroaring` (`BitMap` Roaring compression) | Immutable `.roaring` file lifecycle, merging, version intervals (`engine/v2_store.py`, `engine/storage.py`) |
| **Metadata & Transaction Log** | Python stdlib `sqlite3` (WAL mode) | `engine/catalog.py` (interval versions, OCC `expected_dv_id` checks, `request_id` idempotency), `cluster/fe_txn_log.py` (2PC `txns` / `batch_txns` / `replica_versions`), `engine/gc.py` |
| **Cluster Transport & API** | `fastapi`, `uvicorn`, `httpx`, `pyarrow.ipc` | `cluster/coordinator.py` (2PC, quorum=2, crash recovery, heartbeats, catch-up, read gating), `cluster/be_worker.py` (idempotent RPCs, `HTTP 409` stale guard), `cluster/repair.py` |

## Quick Start (1 FE + 3 BE Cluster)

```bash
cd novalake-core
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Start BE-1 (:9101), BE-2 (:9102), BE-3 (:9103), and FE (:8080) — default repl=3, quorum=2
./scripts/start_cluster.sh

# 2. In another shell: generate source dataset locally, then seed the cluster via 2PC
#    (100k orders + 12k returns hash-sharded + 5k customers broadcast dim)
.venv/bin/python scripts/seed_ecommerce.py
.venv/bin/python scripts/seed_cluster.py

# 3. Run full unit, API, and multi-process failover tests
.venv/bin/python -m pytest -v
```

For single-node mode only, use `./scripts/start.sh` and `.venv/bin/python scripts/seed_ecommerce.py`.

- **Studio UI (including Cluster View):** http://localhost:8080
- **OpenAPI Swagger Docs:** http://localhost:8080/docs

## Measured Benchmarks

Every number below is labeled **live cluster**, **isolated cluster**, or **standalone**. No projections.

### Live Cluster (`1 FE :8080 + 3 BEs :9101–9103`, `returns` on `v2`; `orders` and `customers` on `legacy`, `repl=3, quorum=2`)

| Workload / Metric | Measured Result |
|---|---|
| Live tables (`orders`, `returns`, `customers`) | `100,025` / `12,000` / `5,000` rows, `bucket_health=12/12` (`3/3`), `0` checksum mismatches across `39` checks |
| 2-phase `GROUP BY region` (3 BEs, Arrow IPC) | `5.7–6.3 ms` per BE, `2,784 B` IPC total (`12` partial rows vs `100,025` raw) |
| Broadcast join `orders ⋈ customers` (3 BEs) | `35–52 ms` per BE, `1,824 B` IPC total (`9` partial rows) |
| PK point lookup `WHERE order_id = 42` | `1/6` buckets scanned (`5/6` pruned), `5.4 ms` BE, `800 B` IPC |
| Live `BE-3` kill failover | `0` failed queries — `be1` serves buckets `[0, 2, 3, 5]`, `exact_match=True` |
| HTTP client reuse vs. fresh `httpx.Client()` (`127.0.0.1:9101`, 50 iters) | `GET` reused keep-alive **`3.825 ms`** vs. new TCP **`4.316 ms`** (`+0.49 ms`, raw TCP handshake **`0.224 ms`**) vs. fresh `httpx.Client(verify=True)` **`30.447 ms`** (`ssl.create_default_context()` = **`25.465 ms`**). **The historical `4.8×` speedup (`109.1 ms → 22.85 ms`) came mainly from reusing the HTTP client (avoiding per-call SSL CA-bundle loading), not from TCP setup or 3-BE scaling.** |

### Isolated Cluster (`1 FE + 3 BEs`, 1M realistic high-entropy rows, `6` buckets × `repl=3`, `quorum=2`, `fsync=True`)

| Workload | `legacy` (flag OFF) | `v2` (flag ON) |
|---|---|---|
| Seed disk size (FE + 3 BEs) | `100.55 MB` | `101.48 MB` |
| `200` single-row `UPDATE`s (latency) | `p50=133.47 ms`, `p95=648.32 ms` (`42.41s`) | **`p50=96.96 ms`, `p95=269.95 ms` (`22.88s`)** |
| `200` single-row `UPDATE`s (disk growth) | `181.04 MB` | **`15.39 MB`** (`11.8×` smaller) |
| `1,000` single-row `UPDATE`s (Phase B3, no forced `compact_all`) | — | **`p50=95.51 ms`, `p95=160.02 ms`, `max=1,128.13 ms` (`106.28s`), net disk `+24.54 MB`, `base_rewrites=0`, `pk_rebuilds=6` (startup only)** |
| `1,000`-row batch upsert | `528.58 ms` (`+0.13 MB`) | `501.56 ms` (`+0.13 MB`) |
| `10,000`-row bulk insert | `1,574.13 ms` (`+27.26 MB`) | **`698.04 ms` (`+0.79 MB`)** (`34.5×` smaller, `2.3×` faster) |
| Scan BEFORE updates (`GROUP BY region`) | `p50=32.41 ms`, `p95=56.43 ms` | `p50=32.67 ms`, `p95=50.62 ms` |
| Scan AFTER `200` updates | `p50=108.07 ms`, `p95=130.47 ms` | **`p50=64.25 ms`, `p95=75.66 ms`** |
| Scan AFTER explicit `compact_all` (`mode="all"`) | `p50=28.87 ms`, `p95=44.76 ms` (net `+381.41 MB`) | **`p50=25.85 ms`, `p95=27.67 ms`** (net `+116.26 MB`) |

### Standalone (`VersionedStore`, 1M realistic 6-col `32.07 MB` table, `fsync=True`)

| Workload | Measured Result |
|---|---|
| `1,000` real 1-row `UPDATE`s w/ concurrent bg minor compaction (Phase B3) | `wall=29.91s`, `p50=27.20 ms`, `p95=42.11 ms`, `max=150.98 ms`, `minor=110`, `major=0`, `base_rewrites=0`, `full_rebuilds=0`, `occ_retries=0` |
| `1,000` real 1-row `UPDATE`s w/ sync auto-compact | `wall=32.72s`, `p50=25.93 ms`, `p95=68.62 ms`, `max=141.84 ms`, `minor=111`, `base_rewrites=0`, `full_rebuilds=0` |
| 2-file scan w/ `1,000` deleted rows (warm cache, `p50` of 7) | **`55.63 ms`** vs. **`14.67 ms`** bare 1-file Parquet (`~3.8×`; `raw_base.filter()` copies 999k string rows = `15.55 ms`) |
| Compacted 1-file scan (same columns/data) | `15.52 ms` vs. `18.15 ms` bare Parquet |

### Test & Reliability Evidence

- Full suite (`pytest -v`): `45 passed, 0 failed` (`legacy` + `v2` parametrized).
- `20`-seed `v2` `1,050`-write fuzz test (mid-run BE-3 kill/restart, catch-up, compaction, dict-model parity, 6-bucket SHA-256 checks): **`20/20 passed, 0 failures`**.
- Rehearsed `returns` (`12,000` rows) migration `legacy → v2` + writes + lossless rollback `v2 → legacy` + BE kill during both migration and rollback on a restored copy of `data_backup_phaseC2_1798186019`.

## Known Limits

- **Single FE, single host:** One FE (`:8080`) with no FE HA/failover; all processes run on `127.0.0.1`.
- **Joins:** Broadcast joins against replicated dimension tables only; no shuffle joins (non-broadcast / non-colocated joins fail loudly).
- **Slower scans while delete vectors exist:** On a realistic 1M-row table with 1,000 deleted rows in a Roaring DV and a 1,000-row delta file (warm cache), `store.read_table + agg` measured **`55.63 ms`** vs. **`14.67 ms`** for a bare 1-file Parquet read (`~3.8×`). The main overhead is PyArrow's `raw_base.filter()` materializing a copy of 999k string rows (`15.55 ms`). Compacted 1-file `v2` scans match bare Parquet (`15.52 ms` vs. `18.15 ms`).
- **PK index memory:** `~163.5 MB` (~`164 MB`) **per BE** per 1M rows (all 6 buckets replicated `repl=3` on every BE hold Python dict entries for the full keyspace).
- **Low single-update throughput:** With full `fsync` durability and 3-replica 2PC (`quorum=2`), single-row `UPDATE`s measure `~95.5 ms` p50 (~10 updates/sec sequentially on one client). Batch writes are much more efficient (`1,000`-row upsert = `~502 ms`).
- **Cluster-wide `VERSION AS OF`:** Pre-migration legacy `VERSION AS OF <snapshot_id>` snapshots remain intact and readable on individual BEs via `NovaLakeEngine` (GC never deletes files referenced by legacy `segments`/`snapshots`). Cluster-wide queries (`execute_query()` and BE fragment RPC) explicitly fail with `"VERSION AS OF is not supported in cluster mode"`.
- **Power loss:** Tested with process kill/restart and `fsync`, **not** tested against hardware power-loss injection.

## Layout

```text
novalake-core/
├── engine/          # Catalog, delta segments, delvec, zone maps, SQL parser, planner, Arrow executor, cache
├── cluster/         # 1 FE + 3 BE topology: config, CRC32 placement, Arrow IPC, BE worker, FE coordinator
├── api/             # FastAPI routers (query, cluster, tables, snapshots, mvs, analytics) & SQLite history
├── frontend/        # 6-view OLAP Studio (Overview, Cluster, SQL Workbench, Tables, Snapshots/MVs, Benchmarks)
├── scripts/         # start_cluster.sh, seed_cluster.py, seed_ecommerce.py, start.sh
└── tests/           # pytest engine, API, and multi-process failover/catch-up tests
```
