"""Frontend (FE) Cluster Coordinator for NovaLake Core.

Responsibilities:
  - Polls BE `/rpc/heartbeat` every 2s to maintain live ALIVE/DEAD status and tablet versions.
  - Persists distributed table metadata & bucket replica placement in `data/fe/cluster_meta.json`.
  - Routes writes via 2-Phase Commit (PREPARE -> quorum ack -> COMMIT / ABORT).
  - Automatically catches up stale replicas from a surviving BE when a dead BE rejoins.
  - Plans & executes distributed SELECT queries with:
      * Hash-bucket pruning on `WHERE <pk> = <val>`
      * Parallel scatter-gather via ThreadPoolExecutor
      * Binary Apache Arrow IPC fragment transfers
      * Broadcast joins against locally replicated dimension tablets
      * 2-Phase local-global aggregation (exact AVG via SUM + COUNT)
      * Seamless replica failover when a primary BE is down
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.compute as pc

from engine.executor import EngineError, _item_output_name, _strip_alias
from engine.sql_parser import DeleteStmt, SelectStmt, UpdateStmt, parse_sql

from .arrow_ipc import ipc_bytes_to_table
from .config import BENodeConfig, ClusterConfig, load_cluster_config
from .fe_txn_log import FETxnLog
from .placement import (
    TabletPlacement,
    bucket_for_key,
    build_table_placement,
    dim_tablet_name,
)


@dataclass
class BEHealth:
    node_id: str
    host: str
    port: int
    status: str = "UNKNOWN"  # ALIVE | DEAD | UNKNOWN
    latency_ms: float = 0.0
    last_heartbeat: float = 0.0
    tablet_count: int = 0
    tablet_versions: dict[str, int] = field(default_factory=dict)
    storage_bytes: int = 0
    compaction_runs: int = 0
    active_queries: int = 0
    fragments_served: int = 0
    bytes_sent: int = 0
    uptime_seconds: float = 0.0
    last_error: str | None = None
    last_catchup_count: int = 0
    ready: bool = True
    pk_index_memory_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "host": self.host,
            "port": self.port,
            "status": self.status,
            "ready": self.ready,
            "pk_index_memory_bytes": self.pk_index_memory_bytes,
            "latency_ms": self.latency_ms,
            "last_heartbeat": self.last_heartbeat,
            "tablet_count": self.tablet_count,
            "tablet_versions": dict(self.tablet_versions),
            "storage_bytes": self.storage_bytes,
            "compaction_runs": self.compaction_runs,
            "active_queries": self.active_queries,
            "fragments_served": self.fragments_served,
            "bytes_sent": self.bytes_sent,
            "uptime_seconds": self.uptime_seconds,
            "last_error": self.last_error,
            "last_catchup_count": self.last_catchup_count,
        }


class ClusterCoordinator:
    def __init__(self, config: ClusterConfig | None = None, start_heartbeat: bool = True) -> None:
        self.config = config or load_cluster_config()
        self.meta_dir = self.config.data_root / "fe"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.meta_dir / "cluster_meta.json"
        self._meta_mtime = 0.0
        self._lock = threading.RLock()
        self.nodes: dict[str, BEHealth] = {
            n.node_id: BEHealth(node_id=n.node_id, host=n.host, port=n.port)
            for n in self.config.be_nodes
        }
        self._meta: dict[str, Any] = self._load_meta()
        self.txn_log = FETxnLog(self.meta_dir / "fe_meta.db")
        # Reuse persistent HTTP keep-alive connections across FE -> BE RPCs.
        limits = httpx.Limits(max_keepalive_connections=24, max_connections=48)
        self._http = httpx.Client(limits=limits, timeout=self.config.rpc_timeout_s)
        self.latest_trace: dict[str, Any] | None = None
        self.failover_events: list[dict[str, Any]] = []
        self.catchup_events: list[dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._seed_txn_log_from_meta()
        if start_heartbeat:
            self.start_heartbeat_loop()
            self.recover_pending_txns()

    def _seed_txn_log_from_meta(self) -> None:
        """Backfill fe_meta.db version rows for pre-existing cluster_meta.json tables."""
        with self._lock:
            for tinfo in self._meta.get("tables", {}).values():
                for p in tinfo.get("placements", []):
                    tb = p["tablet_name"]
                    v = int(tinfo.get("versions", {}).get(tb, 0))
                    if v > 0 and self.txn_log.committed_version(tb) == 0:
                        self.txn_log.set_committed_version(tb, v)
                        for r in p["replicas"]:
                            cv, _ = self.txn_log.get_replica_info(tb, r)
                            if cv == 0:
                                self.txn_log.mark_replica_confirmed(tb, r, v, "READY")
            for dinfo in self._meta.get("dim_tables", {}).values():
                tb = dinfo["tablet_name"]
                v = int(dinfo.get("version", 0))
                if v > 0 and self.txn_log.committed_version(tb) == 0:
                    self.txn_log.set_committed_version(tb, v)
                    for r in dinfo["replicas"]:
                        cv, _ = self.txn_log.get_replica_info(tb, r)
                        if cv == 0:
                            self.txn_log.mark_replica_confirmed(tb, r, v, "READY")

    # ---------------- Metadata Persistence ----------------

    def _load_meta(self) -> dict[str, Any]:
        if not self.meta_path.exists():
            return {"tables": {}, "dim_tables": {}}
        try:
            self._meta_mtime = self.meta_path.stat().st_mtime
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
            data.setdefault("tables", {})
            data.setdefault("dim_tables", {})
            return data
        except Exception:
            return {"tables": {}, "dim_tables": {}}

    def _reload_meta_if_changed(self) -> None:
        if not self.meta_path.exists():
            return
        try:
            mtime = self.meta_path.stat().st_mtime
            if mtime > self._meta_mtime:
                with self._lock:
                    self._meta = self._load_meta()
        except Exception:
            return

    def _save_meta(self) -> None:
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._meta, indent=2), encoding="utf-8")
        tmp.replace(self.meta_path)
        self._meta_mtime = self.meta_path.stat().st_mtime

    # ---------------- Heartbeat & Recovery ----------------

    def start_heartbeat_loop(self) -> None:
        if self._hb_thread and self._hb_thread.is_alive():
            return
        self._stop_event.clear()
        self.poll_heartbeats_once()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._http.close()
        except Exception:
            pass
        try:
            self.txn_log.close()
        except Exception:
            pass

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self.config.heartbeat_interval_s):
            self.poll_heartbeats_once()

    def poll_heartbeats_once(self) -> dict[str, BEHealth]:
        self._reload_meta_if_changed()
        recovered: list[str] = []
        for node in self.config.be_nodes:
            prev_status = self.nodes[node.node_id].status
            t0 = time.perf_counter()
            try:
                resp = self._http.get(
                    f"{node.base_url}/rpc/heartbeat",
                    timeout=self.config.heartbeat_timeout_s,
                )
                latency = round((time.perf_counter() - t0) * 1000, 2)
                if resp.status_code == 200:
                    payload = resp.json()
                    with self._lock:
                        h = self.nodes[node.node_id]
                        h.status = "ALIVE"
                        h.latency_ms = latency
                        h.last_heartbeat = time.time()
                        h.tablet_count = int(payload.get("tablet_count", 0))
                        h.tablet_versions = dict(payload.get("tablet_versions", {}))
                        h.storage_bytes = int(payload.get("storage_bytes", 0))
                        h.compaction_runs = int(payload.get("compaction_runs", 0))
                        h.active_queries = int(payload.get("active_queries", 0))
                        h.fragments_served = int(payload.get("fragments_served", 0))
                        h.bytes_sent = int(payload.get("bytes_sent", 0))
                        h.uptime_seconds = float(payload.get("uptime_seconds", 0.0))
                        h.ready = bool(payload.get("ready", True))
                        h.pk_index_memory_bytes = int(payload.get("pk_index_memory_bytes", 0))
                        h.last_error = None
                    if not h.ready:
                        self._mark_stale_tablets_catching_up(node.node_id, {})
                    elif prev_status in ("DEAD", "UNKNOWN"):
                        # Gate reads away from this rejoining BE until catch-up verifies every tablet.
                        self._mark_stale_tablets_catching_up(node.node_id, payload.get("tablet_versions", {}))
                        recovered.append(node.node_id)
                else:
                    self._mark_dead(node.node_id, f"HTTP {resp.status_code}")
            except Exception as exc:
                self._mark_dead(node.node_id, str(exc))

        for node_id in recovered:
            self._catch_up_node(node_id)
        return self.nodes

    def _mark_stale_tablets_catching_up(self, node_id: str, reported_versions: dict[str, int]) -> None:
        with self._lock:
            specs: list[str] = []
            for tinfo in self._meta.get("tables", {}).values():
                for p in tinfo.get("placements", []):
                    if node_id in p["replicas"]:
                        specs.append(p["tablet_name"])
            for dinfo in self._meta.get("dim_tables", {}).values():
                if node_id in dinfo["replicas"]:
                    specs.append(dinfo["tablet_name"])
        for tname in specs:
            expected_v = self.txn_log.committed_version(tname)
            local_v = int(reported_versions.get(tname, 0))
            if expected_v > 0 and local_v < expected_v:
                self.txn_log.mark_replica_confirmed(tname, node_id, local_v, "CATCHING_UP")
            elif expected_v > 0:
                self.txn_log.mark_replica_confirmed(tname, node_id, local_v, "READY")

    def recover_pending_txns(self) -> dict[str, Any]:
        """FE crash recovery: abort undecided PREPARING txns, finish decided COMMITTED txns."""
        self.poll_heartbeats_once()
        aborted = 0
        finished = 0
        for txn in self.txn_log.pending_txns():
            txn_id = txn["txn_id"]
            tname = txn["tablet_name"]
            replicas = txn["replicas"]
            target_v = txn["target_version"]
            if txn["state"] == "PREPARING":
                self.txn_log.decide_abort(txn_id)
                for nid in replicas:
                    cfg = self.config.node_map[nid]
                    try:
                        self._http.post(
                            f"{cfg.base_url}/rpc/txn/abort",
                            json={"txn_id": txn_id},
                            timeout=self.config.heartbeat_timeout_s,
                        )
                    except Exception:
                        pass
                aborted += 1
            elif txn["state"] == "COMMITTED":
                confirmed_all = True
                for nid in replicas:
                    cfg = self.config.node_map[nid]
                    cv, _ = self.txn_log.get_replica_info(tname, nid)
                    if cv >= target_v:
                        continue
                    try:
                        resp = self._http.post(
                            f"{cfg.base_url}/rpc/txn/commit",
                            json={"txn_id": txn_id},
                            timeout=max(self.config.rpc_timeout_s, 30.0),
                        )
                        if resp.status_code == 200:
                            be_v = int(resp.json().get("version", target_v))
                            self.txn_log.mark_replica_confirmed(tname, nid, be_v, "READY")
                        else:
                            # Replica may have missed PREPARE; gate reads until catch-up syncs it.
                            self.txn_log.set_replica_state(tname, nid, "CATCHING_UP")
                            confirmed_all = False
                    except Exception:
                        self.txn_log.set_replica_state(tname, nid, "CATCHING_UP")
                        confirmed_all = False
                if confirmed_all:
                    self.txn_log.mark_applied(txn_id)
                    finished += 1
                else:
                    # Try catching up any reachable replica that missed PREPARE from a confirmed donor.
                    for nid in replicas:
                        if self.nodes[nid].status == "ALIVE":
                            cv, st = self.txn_log.get_replica_info(tname, nid)
                            if cv < target_v or st != "READY":
                                self._catch_up_node(nid)
                    if all(self.txn_log.get_replica_info(tname, r)[0] >= target_v for r in replicas):
                        self.txn_log.mark_applied(txn_id)
                        self.txn_log.mark_applied_for_fully_confirmed(tname)
                        finished += 1
        # Mark any parent batch_txns whose child txns are all resolved as APPLIED/ABORTED.
        with self.txn_log._lock:
            brows = self.txn_log._conn.execute(
                "SELECT batch_id, child_txns_json, state FROM batch_txns WHERE state IN ('PREPARING', 'COMMITTED')"
            ).fetchall()
            for br in brows:
                import json as _json

                cids = _json.loads(br["child_txns_json"])
                states = []
                for cid in cids:
                    sr = self.txn_log._conn.execute("SELECT state FROM txns WHERE txn_id = ?", (cid,)).fetchone()
                    if sr:
                        states.append(str(sr["state"]))
                if states and all(s == "APPLIED" for s in states):
                    self.txn_log._conn.execute(
                        "UPDATE batch_txns SET state = 'APPLIED', updated_at = ? WHERE batch_id = ?",
                        (time.time(), br["batch_id"]),
                    )
                elif states and all(s == "ABORTED" for s in states):
                    self.txn_log._conn.execute(
                        "UPDATE batch_txns SET state = 'ABORTED', updated_at = ? WHERE batch_id = ?",
                        (time.time(), br["batch_id"]),
                    )
            self.txn_log._conn.commit()
        return {"aborted": aborted, "finished": finished}

    def _mark_dead(self, node_id: str, reason: str) -> None:
        with self._lock:
            h = self.nodes[node_id]
            was_alive = h.status == "ALIVE"
            h.status = "DEAD"
            h.last_error = reason
            if was_alive:
                self.failover_events.append(
                    {"ts": time.time(), "node_id": node_id, "event": "NODE_DEAD", "detail": reason}
                )
                self.failover_events = self.failover_events[-50:]

    def alive_nodes(self) -> list[str]:
        with self._lock:
            return [nid for nid, h in self.nodes.items() if h.status == "ALIVE"]

    def is_cluster_online(self) -> bool:
        return len(self.alive_nodes()) > 0

    def _build_sync_resolution_params(self, target_id: str, tname: str, donor_v: int) -> dict[str, Any] | None:
        """Ask target BE if a reservation is held; confirm its FE txn outcome before syncing.

        Returns extra query params dict when safe to sync, or None if the holding txn is
        still undecided (PREPARING) or the donor snapshot does not yet include the commit.
        """
        cfg = self.config.node_map[target_id]
        try:
            res = self._http.get(f"{cfg.base_url}/rpc/tablet/reservation/{tname}", timeout=self.config.heartbeat_timeout_s)
            if res.status_code != 200:
                return {}
            holder = res.json().get("txn_id")
        except Exception:
            return {}
        if not holder:
            return {}
        txn = self.txn_log.get_txn(str(holder))
        if not txn:
            return None
        state = str(txn["state"]).upper()
        if state == "PREPARING":
            # Never clear or overwrite a reservation whose FE decision is still undecided!
            return None
        if state == "ABORTED":
            return {"resolved_txn_id": holder, "resolved_txn_state": "ABORTED", "resolved_txn_version": 0}
        target_v = int(txn["target_version"])
        if donor_v < target_v:
            # Donor snapshot does not include this committed txn yet.
            return None
        return {"resolved_txn_id": holder, "resolved_txn_state": state, "resolved_txn_version": target_v}

    def _catch_up_node(self, target_node_id: str) -> int:
        """Pull stale or missing tablet snapshots from any ALIVE replica via Arrow IPC."""
        target_cfg = self.config.node_map[target_node_id]
        synced = 0
        with self._lock:
            target_versions = dict(self.nodes[target_node_id].tablet_versions)
            tablet_specs: list[tuple[str, list[str], int, str]] = []
            for tinfo in self._meta.get("tables", {}).values():
                tfmt = str(tinfo.get("storage_format", "legacy"))
                for p in tinfo.get("placements", []):
                    if target_node_id in p["replicas"]:
                        tname = p["tablet_name"]
                        expected_v = int(tinfo.get("versions", {}).get(tname, 0))
                        tablet_specs.append((tname, list(p["replicas"]), expected_v, tfmt))
            for dinfo in self._meta.get("dim_tables", {}).values():
                dname = dinfo["tablet_name"]
                expected_v = int(dinfo.get("version", 0))
                tablet_specs.append((dname, list(dinfo["replicas"]), expected_v, "legacy"))

        for tname, replicas, expected_v, expected_fmt in tablet_specs:
            expected_v = max(expected_v, self.txn_log.committed_version(tname))
            local_v = target_versions.get(tname, 0)
            # Ensure target BE's storage format converges to cluster_meta.json (handles BE restart after migration/rollback).
            fmt_mismatch = False
            try:
                f_resp = self._http.get(f"{target_cfg.base_url}/rpc/tablet/format/{tname}", timeout=self.config.heartbeat_timeout_s)
                if f_resp.status_code == 200 and f_resp.json().get("storage_format") != expected_fmt:
                    fmt_mismatch = True
            except Exception:
                pass
            if local_v >= expected_v and local_v > 0 and not fmt_mismatch:
                self.txn_log.mark_replica_confirmed(tname, target_node_id, local_v, "READY")
                continue
            if fmt_mismatch and local_v >= expected_v and local_v > 0:
                try:
                    conv = self._http.post(
                        f"{target_cfg.base_url}/rpc/tablet/format",
                        json={"tablet_name": tname, "target_format": expected_fmt},
                        timeout=max(self.config.rpc_timeout_s, 30.0),
                    )
                    if conv.status_code == 200:
                        self.txn_log.mark_replica_confirmed(tname, target_node_id, local_v, "READY")
                        synced += 1
                        continue
                except Exception:
                    pass
            self.txn_log.mark_replica_confirmed(tname, target_node_id, local_v, "CATCHING_UP")
            donor_id = next(
                (
                    r
                    for r in replicas
                    if r != target_node_id
                    and self.nodes[r].status == "ALIVE"
                    and self.txn_log.get_replica_info(tname, r)[1] == "READY"
                    and self.txn_log.get_replica_info(tname, r)[0] >= max(expected_v, 1)
                ),
                None,
            )
            if not donor_id:
                continue
            donor_cfg = self.config.node_map[donor_id]
            try:
                exp = self._http.get(
                    f"{donor_cfg.base_url}/rpc/tablet/export/{tname}",
                    timeout=self.config.rpc_timeout_s,
                )
                if exp.status_code != 200:
                    continue
                donor_v = int(exp.headers.get("X-Tablet-Version", expected_v))
                res_params = self._build_sync_resolution_params(target_node_id, tname, donor_v)
                if res_params is None:
                    continue
                schema_json = exp.headers.get("X-Tablet-Schema", "[]")
                pk = exp.headers.get("X-Primary-Key", "")
                sync_params = {
                    "tablet_name": tname,
                    "version": donor_v,
                    "primary_key": pk,
                    "schema_json": schema_json,
                    "storage_format": expected_fmt,
                }
                sync_params.update(res_params)
                sync_resp = self._http.post(
                    f"{target_cfg.base_url}/rpc/tablet/sync",
                    params=sync_params,
                    content=exp.content,
                    headers={"Content-Type": "application/vnd.apache.arrow.stream"},
                    timeout=self.config.rpc_timeout_s,
                )
                if sync_resp.status_code == 200:
                    synced += 1
                    self.txn_log.mark_replica_confirmed(tname, target_node_id, donor_v, "READY")
                    self.txn_log.mark_applied_for_fully_confirmed(tname)
                    with self._lock:
                        self.nodes[target_node_id].tablet_versions[tname] = donor_v
                        self.nodes[target_node_id].last_catchup_count += 1
                        self.catchup_events.append(
                            {
                                "ts": time.time(),
                                "node_id": target_node_id,
                                "donor": donor_id,
                                "tablet_name": tname,
                                "from_version": local_v,
                                "to_version": donor_v,
                            }
                        )
                        self.catchup_events = self.catchup_events[-50:]
            except Exception:
                continue
        return synced

    # ---------------- DDL & Placement ----------------

    def create_distributed_table(
        self,
        table_name: str,
        columns: list[dict[str, str]],
        primary_key: str,
        num_buckets: int | None = None,
        replication_factor: int | None = None,
        storage_format: str = "legacy",
    ) -> dict[str, Any]:
        tname = table_name.lower()
        fmt = "v2" if storage_format == "v2" else "legacy"
        nb = num_buckets or self.config.num_buckets
        rf = replication_factor or self.config.replication_factor
        placements = build_table_placement(tname, self.config.be_nodes, nb, rf)
        versions: dict[str, int] = {}

        for p in placements:
            for nid in p.replicas:
                cfg = self.config.node_map[nid]
                resp = httpx.post(
                    f"{cfg.base_url}/rpc/tablet/ensure",
                    json={
                        "tablet_name": p.tablet_name,
                        "columns": columns,
                        "primary_key": primary_key,
                        "storage_format": fmt,
                    },
                    timeout=self.config.rpc_timeout_s,
                )
                resp.raise_for_status()
                be_v = int(resp.json().get("version", 1))
                versions[p.tablet_name] = max(versions.get(p.tablet_name, 0), be_v)
                self.txn_log.set_committed_version(p.tablet_name, versions[p.tablet_name])
                self.txn_log.mark_replica_confirmed(p.tablet_name, nid, be_v, "READY")

        meta = {
            "table_name": tname,
            "columns": columns,
            "primary_key": primary_key.lower(),
            "num_buckets": nb,
            "replication_factor": rf,
            "storage_format": fmt,
            "placements": [p.to_dict() for p in placements],
            "versions": versions,
        }
        with self._lock:
            self._meta["tables"][tname] = meta
            self._save_meta()
        return meta

    def create_dim_table(
        self,
        table_name: str,
        columns: list[dict[str, str]],
        primary_key: str,
    ) -> dict[str, Any]:
        """Replicate a small dimension table to every BE for local broadcast joins."""
        tname = table_name.lower()
        dname = dim_tablet_name(tname)
        replicas = [n.node_id for n in self.config.be_nodes]
        version = 1
        for nid in replicas:
            cfg = self.config.node_map[nid]
            resp = httpx.post(
                f"{cfg.base_url}/rpc/tablet/ensure",
                json={
                    "tablet_name": dname,
                    "columns": columns,
                    "primary_key": primary_key,
                },
                timeout=self.config.rpc_timeout_s,
            )
            resp.raise_for_status()
            be_v = int(resp.json().get("version", 1))
            version = max(version, be_v)
            self.txn_log.set_committed_version(dname, version)
            self.txn_log.mark_replica_confirmed(dname, nid, be_v, "READY")

        meta = {
            "table_name": tname,
            "tablet_name": dname,
            "columns": columns,
            "primary_key": primary_key.lower(),
            "replicas": replicas,
            "version": version,
        }
        with self._lock:
            self._meta["dim_tables"][tname] = meta
            self._save_meta()
        return meta

    # ---------------- 2-Phase Commit (2PC) Writes ----------------

    def _two_phase_commit(
        self,
        tablet_name: str,
        replicas: list[str],
        operation: str,
        rows: list[dict[str, Any]] | None = None,
        sql: str | None = None,
        target_version: int | None = None,
        on_phase: Any = None,
    ) -> dict[str, Any]:
        """Crash-safe 2PC where FE SQLite WAL (`fe_meta.db`) is the ONLY commit decision.

        Write quorum is strictly majority (`(len(replicas) // 2) + 1`, never 1 on replicated
        tables — so repl=3 requires >= 2 ACKs, repl=2 requires 2 ACKs).
        """
        txn_id = f"txn_{uuid.uuid4().hex[:12]}"
        tv = max(int(target_version or 1), self.txn_log.next_version(tablet_name))
        self.txn_log.begin_preparing(
            txn_id=txn_id,
            tablet_name=tablet_name,
            replicas=replicas,
            operation=operation,
            target_version=tv,
            payload={"rows_count": len(rows or []), "sql": sql},
        )

        prepared: list[str] = []
        failed: list[str] = []
        fail_details: dict[str, str] = {}

        def _prep(nid: str) -> tuple[str, bool, str]:
            cfg = self.config.node_map[nid]
            try:
                resp = self._http.post(
                    f"{cfg.base_url}/rpc/txn/prepare",
                    json={
                        "txn_id": txn_id,
                        "tablet_name": tablet_name,
                        "operation": operation,
                        "rows": rows or [],
                        "sql": sql,
                        "target_version": tv,
                    },
                    timeout=self.config.rpc_timeout_s,
                )
                return nid, resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text[:200]}"
            except Exception as exc:
                return nid, False, str(exc)

        with ThreadPoolExecutor(max_workers=len(replicas)) as pool:
            for nid, ok, detail in pool.map(_prep, replicas):
                if ok:
                    prepared.append(nid)
                else:
                    failed.append(nid)
                    fail_details[nid] = detail

        self.txn_log.record_prepared(txn_id, prepared)
        if on_phase is not None:
            on_phase("after_prepare", txn_id)

        # Strict write quorum: never commit with 1 ack on a replicated tablet!
        quorum = 1 if len(replicas) == 1 else max(2, (len(replicas) // 2) + 1)
        if len(prepared) < quorum:
            self.txn_log.decide_abort(txn_id)
            for nid in prepared:
                try:
                    self._http.post(
                        f"{self.config.node_map[nid].base_url}/rpc/txn/abort",
                        json={"txn_id": txn_id},
                        timeout=self.config.heartbeat_timeout_s,
                    )
                except Exception:
                    pass
            raise EngineError(
                f"2PC aborted for {tablet_name}: only {len(prepared)}/{len(replicas)} replicas prepared (quorum={quorum}) details={fail_details}"
            )

        # THE SINGLE ATOMIC FE COMMIT DECISION (persisted in fe_meta.db WAL + synchronous=FULL).
        committed_v = self.txn_log.decide_commit(txn_id, prepared)
        if on_phase is not None:
            on_phase("after_commit_decision", txn_id)

        committed: list[str] = []
        rows_affected = 0

        def _commit(nid: str) -> tuple[str, dict[str, Any] | None]:
            cfg = self.config.node_map[nid]
            try:
                resp = self._http.post(
                    f"{cfg.base_url}/rpc/txn/commit",
                    json={"txn_id": txn_id},
                    timeout=max(self.config.rpc_timeout_s, 30.0),
                )
                if resp.status_code == 200:
                    return nid, resp.json()
                return nid, None
            except Exception:
                return nid, None

        with ThreadPoolExecutor(max_workers=len(prepared)) as pool:
            for nid, data in pool.map(_commit, prepared):
                if data is not None:
                    committed.append(nid)
                    be_v = int(data.get("version", committed_v))
                    self.txn_log.mark_replica_confirmed(tablet_name, nid, be_v, "READY")
                    rows_affected = max(rows_affected, int(data.get("rows_affected", 0)))
                else:
                    self.txn_log.set_replica_state(tablet_name, nid, "CATCHING_UP")
                    failed.append(nid)

        for nid in failed:
            if nid not in committed:
                self.txn_log.set_replica_state(tablet_name, nid, "CATCHING_UP")

        if len(committed) == len(replicas):
            self.txn_log.mark_applied(txn_id)
        self.txn_log.mark_applied_for_fully_confirmed(tablet_name)

        return {
            "txn_id": txn_id,
            "tablet_name": tablet_name,
            "prepared": prepared,
            "committed": committed,
            "stale_replicas": [r for r in replicas if r not in committed],
            "quorum": quorum,
            "version": committed_v,
            "rows_affected": rows_affected,
        }

    def ingest_rows(self, table_name: str, rows: list[dict[str, Any]], replace: bool = False) -> dict[str, Any]:
        """Shard rows via CRC32 hash bucket and commit across replicas using 2PC."""
        tname = table_name.lower()
        t0 = time.perf_counter()
        if tname in self._meta.get("dim_tables", {}):
            dinfo = self._meta["dim_tables"][tname]
            target_v = int(dinfo.get("version", 1)) + 1
            res = self._two_phase_commit(
                dinfo["tablet_name"],
                dinfo["replicas"],
                operation="REPLACE" if replace else "INSERT",
                rows=rows,
                target_version=target_v,
            )
            with self._lock:
                dinfo["version"] = res["version"]
                self._save_meta()
            return {"table": tname, "mode": "broadcast_dim_2pc", "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2), **res}

        if tname not in self._meta.get("tables", {}):
            raise EngineError(f"Distributed table '{tname}' not found")
        tinfo = self._meta["tables"][tname]
        pk = tinfo["primary_key"]
        nb = int(tinfo["num_buckets"])
        grouped: dict[int, list[dict[str, Any]]] = {b: [] for b in range(nb)}
        for row in rows:
            if pk not in row:
                raise EngineError(f"Missing primary key '{pk}' in row for '{tname}'")
            grouped[bucket_for_key(row[pk], nb)].append(row)

        txns = []
        placements = {int(p["bucket_id"]): p for p in tinfo["placements"]}
        for b, bucket_rows in grouped.items():
            if not bucket_rows and not replace:
                continue
            p = placements[b]
            target_v = int(tinfo["versions"].get(p["tablet_name"], 1)) + 1
            res = self._two_phase_commit(
                p["tablet_name"],
                p["replicas"],
                operation="REPLACE" if replace else "INSERT",
                rows=bucket_rows,
                target_version=target_v,
            )
            txns.append(res)
            with self._lock:
                tinfo["versions"][p["tablet_name"]] = res["version"]
        with self._lock:
            self._save_meta()
        return {
            "table": tname,
            "mode": "hash_sharded_2pc",
            "rows_submitted": len(rows),
            "buckets_written": len(txns),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "txns": txns,
        }

    def execute_dml(self, sql: str, on_phase: Any = None) -> dict[str, Any]:
        """Execute distributed UPDATE or DELETE atomically across ALL target buckets.

        Multi-bucket writes use a single parent batch decision in fe_meta.db:
          1. PREPARE every target bucket across its replicas.
          2. Abort ALL buckets if ANY bucket falls below quorum.
          3. Commit ALL buckets in ONE atomic SQLite BEGIN IMMEDIATE decision.
          4. Dispatch idempotent /rpc/txn/commit to every prepared replica.
        """
        self._reload_meta_if_changed()
        stmt = parse_sql(sql)
        if not isinstance(stmt, (UpdateStmt, DeleteStmt)):
            raise EngineError("execute_dml supports UPDATE and DELETE only")
        tname = stmt.table.lower()
        tinfo = self._meta.get("tables", {}).get(tname)
        if not tinfo:
            raise EngineError(f"Distributed table '{tname}' not found")
        pk = tinfo["primary_key"]
        nb = int(tinfo["num_buckets"])

        target_buckets = sorted(self._prune_buckets_for_where(stmt.where, pk, nb))
        placements = {int(p["bucket_id"]): p for p in tinfo["placements"]}
        op = "UPDATE" if isinstance(stmt, UpdateStmt) else "DELETE"

        import random as _rnd
        import re

        for attempt in range(8):
            batch_id = f"batch_{uuid.uuid4().hex[:12]}"
            bucket_plans: list[dict[str, Any]] = []
            child_ids: list[str] = []
            for b in target_buckets:
                p = placements[b]
                tb = p["tablet_name"]
                tid = f"txn_{uuid.uuid4().hex[:12]}"
                rewritten = re.sub(rf"\b{re.escape(tname)}\b", tb, sql, count=1, flags=re.IGNORECASE)
                tv = max(int(tinfo["versions"].get(tb, 1)) + 1, self.txn_log.next_version(tb))
                self.txn_log.begin_preparing(
                    txn_id=tid,
                    tablet_name=tb,
                    replicas=list(p["replicas"]),
                    operation=op,
                    target_version=tv,
                    payload={"batch_id": batch_id, "sql": rewritten},
                )
                child_ids.append(tid)
                bucket_plans.append({"bucket": b, "tablet_name": tb, "replicas": list(p["replicas"]), "txn_id": tid, "sql": rewritten, "target_version": tv})
            self.txn_log.create_batch(batch_id, tname, op, child_ids)

            # Phase 1: PREPARE every target bucket in fixed ascending order (deadlock-free).
            prepared_map: dict[str, list[str]] = {}
            failed_reason: str | None = None
            reserved_conflict = False
            for bp in bucket_plans:
                tid = bp["txn_id"]
                tb = bp["tablet_name"]
                reps = bp["replicas"]
                prep_ok: list[str] = []
                got_reserved = False
                fail_details: dict[str, str] = {}

                def _prep(nid: str, _bp: dict[str, Any] = bp) -> tuple[str, int, str]:
                    cfg = self.config.node_map[nid]
                    try:
                        resp = self._http.post(
                            f"{cfg.base_url}/rpc/txn/prepare",
                            json={
                                "txn_id": _bp["txn_id"],
                                "tablet_name": _bp["tablet_name"],
                                "operation": op,
                                "rows": [],
                                "sql": _bp["sql"],
                                "target_version": _bp["target_version"],
                            },
                            timeout=self.config.rpc_timeout_s,
                        )
                        return nid, resp.status_code, resp.text[:200]
                    except Exception as exc:
                        return nid, 0, str(exc)

                with ThreadPoolExecutor(max_workers=len(reps)) as pool:
                    for nid, code, detail in pool.map(_prep, reps):
                        if code == 200:
                            prep_ok.append(nid)
                        else:
                            fail_details[nid] = f"HTTP {code}: {detail}"
                            if code == 409:
                                got_reserved = True
                prepared_map[tid] = prep_ok
                self.txn_log.record_prepared(tid, prep_ok)
                quorum = 1 if len(reps) == 1 else max(2, (len(reps) // 2) + 1)
                if len(prep_ok) < quorum:
                    if got_reserved:
                        reserved_conflict = True
                    failed_reason = f"2PC aborted for {tb}: only {len(prep_ok)}/{len(reps)} replicas prepared (quorum={quorum}) details={fail_details}"
                    break

            if on_phase is not None and not reserved_conflict:
                on_phase("after_prepare", batch_id)

            if failed_reason is not None:
                self.txn_log.decide_batch_abort(batch_id)
                for bp in bucket_plans:
                    for nid in prepared_map.get(bp["txn_id"], []):
                        try:
                            self._http.post(
                                f"{self.config.node_map[nid].base_url}/rpc/txn/abort",
                                json={"txn_id": bp["txn_id"]},
                                timeout=self.config.heartbeat_timeout_s,
                            )
                        except Exception:
                            pass
                if reserved_conflict and attempt < 7:
                    time.sleep(_rnd.uniform(0.015, 0.05) * (attempt + 1))
                    continue
                raise EngineError(failed_reason)
            break

        # Phase 2A: SINGLE atomic FE commit decision covering ALL target buckets.
        committed_versions = self.txn_log.decide_batch_commit(batch_id, prepared_map)
        if on_phase is not None:
            on_phase("after_commit_decision", batch_id)

        # Phase 2B: Apply idempotent commits to every prepared replica.
        txns = []
        total_affected = 0
        all_applied = True
        for bp in bucket_plans:
            tid = bp["txn_id"]
            tb = bp["tablet_name"]
            reps = bp["replicas"]
            prep_ok = prepared_map[tid]
            cv = committed_versions[tb]
            quorum = 1 if len(reps) == 1 else max(2, (len(reps) // 2) + 1)
            committed_nodes: list[str] = []
            rows_aff = 0

            def _commit(nid: str, _tid: str = tid) -> tuple[str, dict[str, Any] | None]:
                cfg = self.config.node_map[nid]
                try:
                    resp = self._http.post(
                        f"{cfg.base_url}/rpc/txn/commit",
                        json={"txn_id": _tid},
                        timeout=max(self.config.rpc_timeout_s, 30.0),
                    )
                    if resp.status_code == 200:
                        return nid, resp.json()
                    return nid, None
                except Exception:
                    return nid, None

            with ThreadPoolExecutor(max_workers=len(prep_ok)) as pool:
                for nid, data in pool.map(_commit, prep_ok):
                    if data is not None:
                        committed_nodes.append(nid)
                        be_v = int(data.get("version", cv))
                        self.txn_log.mark_replica_confirmed(tb, nid, be_v, "READY")
                        rows_aff = max(rows_aff, int(data.get("rows_affected", 0)))
                    else:
                        self.txn_log.set_replica_state(tb, nid, "CATCHING_UP")
            for nid in reps:
                if nid not in committed_nodes:
                    self.txn_log.set_replica_state(tb, nid, "CATCHING_UP")
            if len(committed_nodes) == len(reps):
                self.txn_log.mark_applied(tid)
            else:
                all_applied = False
            self.txn_log.mark_applied_for_fully_confirmed(tb)
            total_affected += rows_aff
            txns.append(
                {
                    "batch_id": batch_id,
                    "txn_id": tid,
                    "tablet_name": tb,
                    "prepared": prep_ok,
                    "committed": committed_nodes,
                    "stale_replicas": [r for r in reps if r not in committed_nodes],
                    "quorum": quorum,
                    "version": cv,
                    "rows_affected": rows_aff,
                }
            )
            with self._lock:
                tinfo["versions"][tb] = cv
        if all_applied:
            self.txn_log.mark_batch_applied(batch_id)
        with self._lock:
            self._save_meta()
        return {
            "batch_id": batch_id,
            "table": tname,
            "operation": op,
            "buckets_targeted": len(target_buckets),
            "rows_affected": total_affected,
            "txns": txns,
        }

    # ---------------- Parallel Scatter-Gather Execution ----------------

    def _prune_buckets_for_where(self, preds: list[Any], pk: str, num_buckets: int) -> list[int]:
        for p in preds:
            col = _strip_alias(p.column)
            if col == pk and p.op == "=":
                return [bucket_for_key(p.value, num_buckets)]
            if col == pk and p.op == "IN" and isinstance(p.value, list):
                return sorted({bucket_for_key(v, num_buckets) for v in p.value})
        return list(range(num_buckets))

    def _choose_node_for_tablet(self, tablet_name: str, replicas: list[str], required_version: int) -> tuple[str, bool, str]:
        """Route reads at version V ONLY to ALIVE, READY replicas confirmed at >= V."""
        primary = replicas[0]
        p_cv, p_state = self.txn_log.get_replica_info(tablet_name, primary)
        if self.nodes[primary].status == "ALIVE" and p_state == "READY" and p_cv >= required_version:
            return primary, False, "primary"
        for backup in replicas[1:]:
            b_cv, b_state = self.txn_log.get_replica_info(tablet_name, backup)
            if self.nodes[backup].status == "ALIVE" and b_state == "READY" and b_cv >= required_version:
                return backup, True, f"replica-failover (primary {primary} unavailable or stale)"
        raise EngineError(
            f"No ALIVE, READY replica confirmed at version >= {required_version} for tablet '{tablet_name}'"
        )

    def _can_use_two_phase_agg(self, stmt: SelectStmt) -> bool:
        return any(i.kind == "agg" for i in stmt.items) or bool(stmt.group_by)

    def _merge_partial_agg(
        self,
        tables: list[pa.Table],
        stmt: SelectStmt,
        partial_specs: list[dict[str, str]],
    ) -> pa.Table:
        """Fragment 2 (FE): merge compact per-BE partial Arrow IPC batches globally."""
        combined = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
        group_cols = [_strip_alias(g) for g in stmt.group_by]

        if group_cols:
            grouped = combined.group_by(group_cols)
            arrow_aggs = []
            for spec in partial_specs:
                fn = spec["func"]
                if fn == "AVG":
                    arrow_aggs.append((spec["partial_sum"], "sum"))
                    arrow_aggs.append((spec["partial_cnt"], "sum"))
                elif fn in ("COUNT_ALL", "COUNT", "SUM"):
                    arrow_aggs.append((spec["partial"], "sum"))
                elif fn == "MIN":
                    arrow_aggs.append((spec["partial"], "min"))
                elif fn == "MAX":
                    arrow_aggs.append((spec["partial"], "max"))
            merged = grouped.aggregate(arrow_aggs)
            out_cols: dict[str, pa.Array] = {}
            for item in stmt.items:
                out_name = _item_output_name(item)
                if item.kind == "column":
                    out_cols[out_name] = merged[_strip_alias(item.column or "")]
                elif item.kind == "agg":
                    spec = next(s for s in partial_specs if s["out"] == out_name)
                    if spec["func"] == "AVG":
                        s_arr = merged[f"{spec['partial_sum']}_sum"].cast(pa.float64())
                        c_arr = merged[f"{spec['partial_cnt']}_sum"].cast(pa.float64())
                        avg_arr = pc.divide(s_arr, c_arr)
                        out_cols[out_name] = pc.round(avg_arr, ndigits=2)
                    elif spec["func"] == "MIN":
                        arr = merged[f"{spec['partial']}_min"]
                        out_cols[out_name] = pc.round(arr, ndigits=2) if pa.types.is_floating(arr.type) else arr
                    elif spec["func"] == "MAX":
                        arr = merged[f"{spec['partial']}_max"]
                        out_cols[out_name] = pc.round(arr, ndigits=2) if pa.types.is_floating(arr.type) else arr
                    else:
                        arr = merged[f"{spec['partial']}_sum"]
                        out_cols[out_name] = pc.round(arr, ndigits=2) if pa.types.is_floating(arr.type) else arr
            return pa.table(out_cols)

        out_cols = {}
        for item in stmt.items:
            out_name = _item_output_name(item)
            spec = next(s for s in partial_specs if s["out"] == out_name)
            if spec["func"] == "AVG":
                total_s = pc.sum(combined[spec["partial_sum"]]).as_py() or 0.0
                total_c = pc.sum(combined[spec["partial_cnt"]]).as_py() or 0
                out_cols[out_name] = pa.array([round(total_s / total_c, 2) if total_c else None])
            elif spec["func"] == "MIN":
                out_cols[out_name] = pa.array([pc.min(combined[spec["partial"]]).as_py()])
            elif spec["func"] == "MAX":
                out_cols[out_name] = pa.array([pc.max(combined[spec["partial"]]).as_py()])
            else:
                val = pc.sum(combined[spec["partial"]]).as_py()
                if isinstance(val, float):
                    val = round(val, 2)
                out_cols[out_name] = pa.array([val])
        return pa.table(out_cols)

    def execute_query(self, sql: str) -> dict[str, Any]:
        """Run a distributed SELECT query via parallel scatter-gather + Arrow IPC."""
        self._reload_meta_if_changed()
        t_start = time.perf_counter()
        stmt = parse_sql(sql)
        if not isinstance(stmt, SelectStmt):
            raise EngineError("Cluster query endpoint supports SELECT statements only")
        if stmt.version_as_of is not None:
            raise EngineError("VERSION AS OF is not supported in cluster mode")

        tname = stmt.table.lower()
        tinfo = self._meta.get("tables", {}).get(tname)
        if not tinfo:
            raise EngineError(f"Distributed table '{tname}' is not seeded yet. Run scripts/seed_cluster.py")

        pk = tinfo["primary_key"]
        nb = int(tinfo["num_buckets"])
        target_buckets = self._prune_buckets_for_where(stmt.where, pk, nb)
        bucket_pruned = nb - len(target_buckets)

        # Broadcast join resolution; fail explicitly for non-broadcast, non-colocated joins.
        broadcast_dim: str | None = None
        if stmt.join is not None:
            jname = stmt.join.table.lower()
            dinfo = self._meta.get("dim_tables", {}).get(jname)
            if not dinfo:
                raise EngineError(
                    f"Unsupported join: '{jname}' is neither a broadcast dimension table nor colocated "
                    f"with '{tname}'. Only broadcast joins against replicated dimension tables are supported."
                )
            broadcast_dim = dinfo["tablet_name"]

        partial_agg = self._can_use_two_phase_agg(stmt)

        # Group target tablets by chosen fresh BE node (each BE scans its buckets in one RPC).
        placements = {int(p["bucket_id"]): p for p in tinfo["placements"]}
        node_batches: dict[str, dict[str, Any]] = {}
        min_versions_all: dict[str, int] = {}
        for b in target_buckets:
            p = placements[b]
            tb = p["tablet_name"]
            required_v = max(self.txn_log.committed_version(tb), int(tinfo["versions"].get(tb, 1)))
            min_versions_all[tb] = required_v
            chosen, is_failover, reason = self._choose_node_for_tablet(tb, p["replicas"], required_v)
            entry = node_batches.setdefault(
                chosen,
                {"tablets": [], "buckets": [], "failover": False, "roles": [], "replicas_map": {}, "min_versions": {}},
            )
            entry["tablets"].append(tb)
            entry["buckets"].append(b)
            entry["failover"] = entry["failover"] or is_failover
            entry["roles"].append(reason)
            entry["replicas_map"][tb] = p["replicas"]
            entry["min_versions"][tb] = required_v
        if broadcast_dim:
            dim_req_v = self.txn_log.committed_version(broadcast_dim)
            if dim_req_v > 0:
                min_versions_all[broadcast_dim] = dim_req_v

        def _dispatch(nid: str, batch: dict[str, Any]) -> tuple[pa.Table, dict[str, Any], list[dict[str, str]]]:
            candidates = [nid]
            # Only add fallback replicas that are confirmed READY at >= required_version.
            for tb, t_reps in batch["replicas_map"].items():
                req_v = batch["min_versions"][tb]
                for r in t_reps:
                    if r != nid and r not in candidates:
                        cv, st = self.txn_log.get_replica_info(tb, r)
                        if self.nodes[r].status == "ALIVE" and st == "READY" and cv >= req_v:
                            candidates.append(r)
            last_err: Exception | None = None
            req_min_vs = dict(batch["min_versions"])
            if broadcast_dim and broadcast_dim in min_versions_all:
                req_min_vs[broadcast_dim] = min_versions_all[broadcast_dim]
            for idx, cand in enumerate(candidates):
                cfg = self.config.node_map[cand]
                t_rpc = time.perf_counter()
                try:
                    resp = self._http.post(
                        f"{cfg.base_url}/rpc/fragment/execute",
                        json={
                            "table_name": tname,
                            "tablets": batch["tablets"],
                            "sql": sql,
                            "partial_agg": partial_agg,
                            "broadcast_dim_tablet": broadcast_dim,
                            "min_versions": req_min_vs,
                        },
                        timeout=self.config.rpc_timeout_s,
                    )
                    rpc_ms = round((time.perf_counter() - t_rpc) * 1000, 2)
                    if resp.status_code != 200:
                        raise EngineError(f"BE {cand} HTTP {resp.status_code}: {resp.text}")
                    tbl = ipc_bytes_to_table(resp.content)
                    specs = json.loads(resp.headers.get("X-Partial-Specs", "[]"))
                    trace_entry = {
                        "node_id": cand,
                        "buckets": batch["buckets"],
                        "tablets": batch["tablets"],
                        "failover": batch["failover"] or idx > 0,
                        "role": "replica-failover" if (batch["failover"] or idx > 0) else "primary",
                        "rows_returned": int(resp.headers.get("X-Rows", tbl.num_rows)),
                        "ipc_bytes": int(resp.headers.get("X-Bytes", len(resp.content))),
                        "be_elapsed_ms": float(resp.headers.get("X-Elapsed-Ms", 0.0)),
                        "rpc_ms": rpc_ms,
                        "pruned_segments": int(resp.headers.get("X-Pruned-Segments", 0)),
                        "scanned_segments": int(resp.headers.get("X-Scanned-Segments", 0)),
                        "masked_deleted_rows": int(resp.headers.get("X-Masked-Rows", 0)),
                    }
                    return tbl, trace_entry, specs
                except Exception as exc:
                    last_err = exc
                    self._mark_dead(cand, str(exc))
                    continue
            raise EngineError(f"All replicas failed for tablets {batch['tablets']}: {last_err}")

        fragment_tables: list[pa.Table] = []
        fragment_trace: list[dict[str, Any]] = []
        partial_specs: list[dict[str, str]] = []

        t_scatter = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, len(node_batches))) as pool:
            futures = [pool.submit(_dispatch, nid, batch) for nid, batch in node_batches.items()]
            for fut in as_completed(futures):
                tbl, tr, specs = fut.result()
                fragment_tables.append(tbl)
                fragment_trace.append(tr)
                if specs and not partial_specs:
                    partial_specs = specs
        scatter_ms = round((time.perf_counter() - t_scatter) * 1000, 2)

        t_merge = time.perf_counter()
        if partial_agg:
            final_tbl = self._merge_partial_agg(fragment_tables, stmt, partial_specs)
        else:
            final_tbl = pa.concat_tables(fragment_tables) if len(fragment_tables) > 1 else fragment_tables[0]

        if stmt.order_by and final_tbl.num_rows > 0:
            sort_keys = [
                (_strip_alias(o.column), "descending" if o.direction == "DESC" else "ascending")
                for o in stmt.order_by
                if _strip_alias(o.column) in final_tbl.column_names
            ]
            if sort_keys:
                final_tbl = final_tbl.sort_by(sort_keys)
        if stmt.limit is not None:
            final_tbl = final_tbl.slice(0, stmt.limit)
        merge_ms = round((time.perf_counter() - t_merge) * 1000, 2)

        fragment_trace.sort(key=lambda x: x["node_id"])
        total_ipc = sum(t["ipc_bytes"] for t in fragment_trace)
        total_rows_shipped = sum(t["rows_returned"] for t in fragment_trace)
        failover_used = any(t["failover"] for t in fragment_trace)
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)

        result = {
            "sql": sql,
            "mode": "2-phase-agg" if partial_agg else "scatter-gather",
            "broadcast_join": broadcast_dim is not None,
            "columns": final_tbl.column_names,
            "rows": final_tbl.to_pylist(),
            "row_count": final_tbl.num_rows,
            "buckets_scanned": len(target_buckets),
            "buckets_total": nb,
            "buckets_pruned": bucket_pruned,
            "failover_used": failover_used,
            "wire_format": "Apache Arrow IPC (binary)",
            "total_ipc_bytes": total_ipc,
            "rows_shipped_from_bes": total_rows_shipped,
            "timings_ms": {
                "scatter_gather_ms": scatter_ms,
                "fe_merge_ms": merge_ms,
                "total_ms": total_ms,
            },
            "fragment_trace": fragment_trace,
        }
        self.latest_trace = result
        return result

    # ---------------- Cluster Status & Compaction ----------------

    def compact_all(self, table_name: str | None = None) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for nid in self.alive_nodes():
            cfg = self.config.node_map[nid]
            tablets: list[str] = []
            if table_name:
                tinfo = self._meta.get("tables", {}).get(table_name.lower())
                if tinfo:
                    tablets = [p["tablet_name"] for p in tinfo["placements"] if nid in p["replicas"]]
            try:
                resp = httpx.post(
                    f"{cfg.base_url}/rpc/tablet/compact",
                    json={"tablets": tablets},
                    timeout=30.0,
                )
                if resp.status_code == 200:
                    results.append(resp.json())
            except Exception as exc:
                results.append({"node_id": nid, "error": str(exc)})
        return {"compacted_nodes": results}

    def set_table_format(self, table_name: str, target_format: str) -> dict[str, Any]:
        """Switch a single distributed table between `legacy` and `v2` across its replicas.

        - Requires quorum (>= 2/3) replicas to convert every bucket; if ANY bucket falls
          below quorum, already-converted replicas are reverted to `prev_format` cleanly.
        - Any replica that is unreachable during conversion is marked CATCHING_UP so it
          serves NO reads until `_catch_up_node()` converges its format upon restart.
        - Persists `cluster_meta.json["tables"][tname]["storage_format"] = target_format`
          only after quorum succeeds for every bucket.
        """
        tname = table_name.lower()
        target = target_format.lower()
        if target not in ("legacy", "v2"):
            raise EngineError(f"Unsupported storage format '{target_format}'")
        self._reload_meta_if_changed()
        tinfo = self._meta.get("tables", {}).get(tname)
        if not tinfo:
            raise EngineError(f"Distributed table '{tname}' not found")
        prev_fmt = str(tinfo.get("storage_format", "legacy"))
        placements = list(tinfo["placements"])
        converted: list[tuple[str, str]] = []  # (node_id, tablet_name)
        pending_nodes: list[tuple[str, str]] = []

        for p in placements:
            tb = p["tablet_name"]
            reps = list(p["replicas"])
            quorum = 1 if len(reps) == 1 else max(2, (len(reps) // 2) + 1)
            ok_nodes: list[str] = []
            fail_nodes: list[tuple[str, str]] = []
            for nid in reps:
                cfg = self.config.node_map[nid]
                try:
                    resp = self._http.post(
                        f"{cfg.base_url}/rpc/tablet/format",
                        json={"tablet_name": tb, "target_format": target},
                        timeout=max(self.config.rpc_timeout_s, 30.0),
                    )
                    if resp.status_code == 200:
                        ok_nodes.append(nid)
                        converted.append((nid, tb))
                    else:
                        fail_nodes.append((nid, f"HTTP {resp.status_code}: {resp.text[:160]}"))
                except Exception as exc:
                    fail_nodes.append((nid, str(exc)))
            if len(ok_nodes) < quorum:
                # Below quorum: revert every tablet converted so far back to prev_fmt!
                for c_nid, c_tb in converted:
                    try:
                        self._http.post(
                            f"{self.config.node_map[c_nid].base_url}/rpc/tablet/format",
                            json={"tablet_name": c_tb, "target_format": prev_fmt},
                            timeout=max(self.config.rpc_timeout_s, 30.0),
                        )
                    except Exception:
                        pass
                raise EngineError(
                    f"Format switch {prev_fmt}->{target} aborted for {tname}/{tb}: "
                    f"only {len(ok_nodes)}/{len(reps)} replicas converted (quorum={quorum}) details={fail_nodes}"
                )
            for f_nid, _ in fail_nodes:
                self.txn_log.set_replica_state(tb, f_nid, "CATCHING_UP")
                pending_nodes.append((f_nid, tb))

        with self._lock:
            tinfo["storage_format"] = target
            self._save_meta()

        return {
            "table": tname,
            "from_format": prev_fmt,
            "storage_format": target,
            "buckets": len(placements),
            "converted_replicas": len(converted),
            "pending_catchup_replicas": [{"node_id": n, "tablet_name": tb} for n, tb in pending_nodes],
        }

    def repair_replicas(self, expand_to_replication_factor: int | None = None) -> dict[str, Any]:
        """Copy missing or stale replicas from a healthy READY donor, verify SHA-256, then mark READY.

        If `expand_to_replication_factor` is set (default: `self.config.replication_factor`),
        any under-replicated table placement (e.g. legacy repl=2 -> repl=3) is expanded cleanly
        by copying from an existing READY donor without dropping or rewriting healthy replicas.
        """
        self.poll_heartbeats_once()
        repaired: list[dict[str, Any]] = []
        verified_ok = 0
        errors: list[str] = []
        target_rf = max(
            1,
            min(
                int(expand_to_replication_factor or self.config.replication_factor),
                len(self.config.be_nodes),
            ),
        )
        all_node_ids = [n.node_id for n in self.config.be_nodes]
        meta_changed = False

        with self._lock:
            specs: list[tuple[str, list[str], int]] = []
            for tinfo in self._meta.get("tables", {}).values():
                for p in tinfo.get("placements", []):
                    tb = p["tablet_name"]
                    # Expand replica placement list up to target_rf without removing existing owners.
                    for nid in all_node_ids:
                        if len(p["replicas"]) >= target_rf:
                            break
                        if nid not in p["replicas"]:
                            p["replicas"].append(nid)
                            self.txn_log.mark_replica_confirmed(tb, nid, 0, "CATCHING_UP")
                            meta_changed = True
                    ev = max(self.txn_log.committed_version(tb), int(tinfo.get("versions", {}).get(tb, 1)))
                    specs.append((tb, list(p["replicas"]), ev))
                if int(tinfo.get("replication_factor", 1)) < target_rf:
                    tinfo["replication_factor"] = target_rf
                    meta_changed = True
            for dinfo in self._meta.get("dim_tables", {}).values():
                tb = dinfo["tablet_name"]
                ev = max(self.txn_log.committed_version(tb), int(dinfo.get("version", 1)))
                specs.append((tb, list(dinfo["replicas"]), ev))
            if meta_changed:
                self._save_meta()

        for tb, replicas, expected_v in specs:
            donor_id = next(
                (
                    r
                    for r in replicas
                    if self.nodes[r].status == "ALIVE"
                    and self.txn_log.get_replica_info(tb, r)[1] == "READY"
                    and self.txn_log.get_replica_info(tb, r)[0] >= expected_v
                ),
                None,
            )
            if not donor_id:
                errors.append(f"No healthy READY donor for {tb} (v{expected_v})")
                continue
            donor_cfg = self.config.node_map[donor_id]
            try:
                donor_chk = self._http.get(f"{donor_cfg.base_url}/rpc/tablet/checksum/{tb}", timeout=self.config.rpc_timeout_s).json()
            except Exception as exc:
                errors.append(f"Checksum failed on donor {donor_id} for {tb}: {exc}")
                continue

            for target_id in replicas:
                if target_id == donor_id or self.nodes[target_id].status != "ALIVE":
                    continue
                target_cfg = self.config.node_map[target_id]
                try:
                    tchk_resp = self._http.get(f"{target_cfg.base_url}/rpc/tablet/checksum/{tb}", timeout=self.config.rpc_timeout_s)
                    if tchk_resp.status_code == 200:
                        tchk = tchk_resp.json()
                        if tchk["checksum_sha256"] == donor_chk["checksum_sha256"] and tchk["row_count"] == donor_chk["row_count"] and tchk["version"] >= expected_v:
                            self.txn_log.mark_replica_confirmed(tb, target_id, tchk["version"], "READY")
                            self.txn_log.mark_applied_for_fully_confirmed(tb)
                            verified_ok += 1
                            continue
                except Exception:
                    pass

                # Gate reads away while repairing.
                self.txn_log.set_replica_state(tb, target_id, "CATCHING_UP")
                try:
                    exp = self._http.get(f"{donor_cfg.base_url}/rpc/tablet/export/{tb}", timeout=self.config.rpc_timeout_s)
                    exp.raise_for_status()
                    donor_v = int(exp.headers.get("X-Tablet-Version", expected_v))
                    res_params = self._build_sync_resolution_params(target_id, tb, donor_v)
                    if res_params is None:
                        errors.append(f"Skipped repair for {tb} on {target_id}: holding reservation is undecided or donor < committed txn")
                        continue
                    sync_params = {
                        "tablet_name": tb,
                        "version": donor_v,
                        "primary_key": exp.headers.get("X-Primary-Key", ""),
                        "schema_json": exp.headers.get("X-Tablet-Schema", "[]"),
                        "storage_format": exp.headers.get("X-Storage-Format", ""),
                    }
                    sync_params.update(res_params)
                    sync_resp = self._http.post(
                        f"{target_cfg.base_url}/rpc/tablet/sync",
                        params=sync_params,
                        content=exp.content,
                        headers={"Content-Type": "application/vnd.apache.arrow.stream"},
                        timeout=self.config.rpc_timeout_s,
                    )
                    sync_resp.raise_for_status()
                    after_chk = self._http.get(f"{target_cfg.base_url}/rpc/tablet/checksum/{tb}", timeout=self.config.rpc_timeout_s).json()
                    if after_chk["checksum_sha256"] != donor_chk["checksum_sha256"] or after_chk["row_count"] != donor_chk["row_count"]:
                        raise EngineError(
                            f"Checksum mismatch after repair of {tb} on {target_id}: "
                            f"donor={donor_chk['checksum_sha256'][:12]} target={after_chk['checksum_sha256'][:12]}"
                        )
                    self.txn_log.mark_replica_confirmed(tb, target_id, after_chk["version"], "READY")
                    self.txn_log.mark_applied_for_fully_confirmed(tb)
                    repaired.append(
                        {
                            "tablet_name": tb,
                            "target": target_id,
                            "donor": donor_id,
                            "version": after_chk["version"],
                            "row_count": after_chk["row_count"],
                            "checksum_sha256": after_chk["checksum_sha256"],
                        }
                    )
                except Exception as exc:
                    errors.append(f"Repair failed for {tb} on {target_id}: {exc}")

        return {"verified_ok": verified_ok, "repaired": repaired, "errors": errors}

    def status_snapshot(self) -> dict[str, Any]:
        self._reload_meta_if_changed()
        with self._lock:
            nodes_list = [self.nodes[n.node_id].to_dict() for n in self.config.be_nodes]
            alive_count = sum(1 for n in nodes_list if n["status"] == "ALIVE")
            total_buckets = 0
            healthy_buckets = 0
            under_replicated: list[dict[str, Any]] = []
            for tinfo in self._meta.get("tables", {}).values():
                for p in tinfo.get("placements", []):
                    total_buckets += 1
                    tb = p["tablet_name"]
                    ev = max(self.txn_log.committed_version(tb), int(tinfo.get("versions", {}).get(tb, 1)))
                    h_cnt = 0
                    for r in p["replicas"]:
                        cv, st = self.txn_log.get_replica_info(tb, r)
                        if self.nodes[r].status == "ALIVE" and st == "READY" and cv >= ev:
                            h_cnt += 1
                    if h_cnt == len(p["replicas"]):
                        healthy_buckets += 1
                    else:
                        under_replicated.append({"tablet_name": tb, "health": f"{h_cnt}/{len(p['replicas'])}"})
            return {
                "mode": "distributed" if alive_count > 0 else "offline",
                "fe": {
                    "host": self.config.fe_host,
                    "port": self.config.fe_port,
                    "status": "ALIVE",
                    "num_buckets": self.config.num_buckets,
                    "replication_factor": self.config.replication_factor,
                    "heartbeat_interval_s": self.config.heartbeat_interval_s,
                },
                "alive_bes": alive_count,
                "total_bes": len(nodes_list),
                "bucket_health": f"{healthy_buckets}/{total_buckets}",
                "under_replicated_buckets": under_replicated,
                "nodes": nodes_list,
                "table_count": len(self._meta.get("tables", {})),
                "dim_table_count": len(self._meta.get("dim_tables", {})),
                "recent_failovers": list(reversed(self.failover_events[-10:])),
                "recent_catchups": list(reversed(self.catchup_events[-10:])),
            }

    def tablet_matrix(self) -> dict[str, Any]:
        """Return full replica placement matrix + live per-node segment/version stats."""
        self._reload_meta_if_changed()
        per_node_tablets: dict[str, dict[str, dict[str, Any]]] = {}
        for nid in self.alive_nodes():
            cfg = self.config.node_map[nid]
            try:
                resp = self._http.get(f"{cfg.base_url}/rpc/stats", timeout=self.config.heartbeat_timeout_s)
                if resp.status_code == 200:
                    per_node_tablets[nid] = {
                        t["tablet_name"]: t for t in resp.json().get("tablets", [])
                    }
            except Exception:
                continue

        with self._lock:
            tables_out = []
            for tname, tinfo in self._meta.get("tables", {}).items():
                buckets = []
                for p in tinfo["placements"]:
                    tb = p["tablet_name"]
                    expected_v = max(self.txn_log.committed_version(tb), int(tinfo["versions"].get(tb, 1)))
                    replica_states = []
                    healthy_cnt = 0
                    for idx, r in enumerate(p["replicas"]):
                        node_alive = self.nodes[r].status == "ALIVE"
                        live_info = per_node_tablets.get(r, {}).get(tb, {})
                        cv, rep_state = self.txn_log.get_replica_info(tb, r)
                        is_healthy = node_alive and rep_state == "READY" and cv >= expected_v
                        if is_healthy:
                            healthy_cnt += 1
                        replica_states.append(
                            {
                                "node_id": r,
                                "role": "primary" if idx == 0 else "replica",
                                "node_status": self.nodes[r].status,
                                "replica_state": rep_state,
                                "confirmed_version": cv,
                                "version": live_info.get("version", self.nodes[r].tablet_versions.get(tb, 0)),
                                "row_count": live_info.get("row_count") if node_alive else None,
                                "segment_count": live_info.get("segment_count") if node_alive else None,
                                "delete_ratio": live_info.get("delete_ratio") if node_alive else None,
                                "size_bytes": live_info.get("size_bytes") if node_alive else None,
                                "in_sync": is_healthy,
                            }
                        )
                    buckets.append(
                        {
                            "bucket_id": p["bucket_id"],
                            "tablet_name": tb,
                            "expected_version": expected_v,
                            "healthy_replicas": healthy_cnt,
                            "total_replicas": len(p["replicas"]),
                            "replica_health": f"{healthy_cnt}/{len(p['replicas'])}",
                            "replicas": replica_states,
                        }
                    )
                tables_out.append(
                    {
                        "table_name": tname,
                        "primary_key": tinfo["primary_key"],
                        "num_buckets": tinfo["num_buckets"],
                        "replication_factor": tinfo["replication_factor"],
                        "buckets": buckets,
                    }
                )

            dims_out = []
            for dname, dinfo in self._meta.get("dim_tables", {}).items():
                tb = dinfo["tablet_name"]
                dims_out.append(
                    {
                        "table_name": dname,
                        "tablet_name": tb,
                        "primary_key": dinfo["primary_key"],
                        "expected_version": dinfo["version"],
                        "replicas": [
                            {
                                "node_id": r,
                                "node_status": self.nodes[r].status,
                                "version": per_node_tablets.get(r, {}).get(tb, {}).get("version", 0),
                                "row_count": per_node_tablets.get(r, {}).get(tb, {}).get("row_count"),
                            }
                            for r in dinfo["replicas"]
                        ],
                    }
                )
        return {"tables": tables_out, "dim_tables": dims_out}
