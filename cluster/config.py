"""Cluster topology and replication configuration for NovaLake Core."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BENodeConfig:
    node_id: str
    host: str
    port: int

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


@dataclass(frozen=True)
class ClusterConfig:
    fe_host: str
    fe_port: int
    be_nodes: tuple[BENodeConfig, ...]
    num_buckets: int
    replication_factor: int
    heartbeat_interval_s: float
    heartbeat_timeout_s: float
    rpc_timeout_s: float
    data_root: Path

    @property
    def node_map(self) -> dict[str, BENodeConfig]:
        return {n.node_id: n for n in self.be_nodes}


BE_NODES: tuple[BENodeConfig, ...] = (
    BENodeConfig("be1", "127.0.0.1", int(os.environ.get("NOVALAKE_BE1_PORT", "9101"))),
    BENodeConfig("be2", "127.0.0.1", int(os.environ.get("NOVALAKE_BE2_PORT", "9102"))),
    BENodeConfig("be3", "127.0.0.1", int(os.environ.get("NOVALAKE_BE3_PORT", "9103"))),
)


def load_cluster_config() -> ClusterConfig:
    project_root = Path(__file__).resolve().parent.parent
    data_root = Path(os.environ.get("NOVALAKE_DATA_DIR", str(project_root / "data")))
    num_buckets = max(1, int(os.environ.get("NOVALAKE_NUM_BUCKETS", "6")))
    raw_repl = int(os.environ.get("NOVALAKE_REPLICATION_FACTOR", "3"))
    repl = max(1, min(raw_repl, len(BE_NODES)))
    return ClusterConfig(
        fe_host=os.environ.get("NOVALAKE_CORE_HOST", "127.0.0.1"),
        fe_port=int(os.environ.get("NOVALAKE_CORE_PORT", "8080")),
        be_nodes=BE_NODES,
        num_buckets=num_buckets,
        replication_factor=repl,
        heartbeat_interval_s=float(os.environ.get("NOVALAKE_HEARTBEAT_INTERVAL", "2.0")),
        heartbeat_timeout_s=float(os.environ.get("NOVALAKE_HEARTBEAT_TIMEOUT", "1.5")),
        rpc_timeout_s=float(os.environ.get("NOVALAKE_RPC_TIMEOUT", "15.0")),
        data_root=data_root,
    )
