"""Deterministic hash-bucket routing and replica placement across BE workers."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any

from .config import BENodeConfig


@dataclass(frozen=True)
class TabletPlacement:
    table_name: str
    bucket_id: int
    tablet_name: str
    replicas: tuple[str, ...]  # replicas[0] is primary; remaining are backups

    @property
    def primary(self) -> str:
        return self.replicas[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_name": self.table_name,
            "bucket_id": self.bucket_id,
            "tablet_name": self.tablet_name,
            "primary": self.primary,
            "replicas": list(self.replicas),
        }


def bucket_for_key(key_value: Any, num_buckets: int) -> int:
    """Stable CRC32 hash routing so FE and all BEs agree regardless of PYTHONHASHSEED."""
    raw = str(key_value).encode("utf-8")
    return zlib.crc32(raw) % num_buckets


def tablet_name_for(table_name: str, bucket_id: int) -> str:
    return f"{table_name.lower()}__b{bucket_id}"


def dim_tablet_name(table_name: str) -> str:
    return f"{table_name.lower()}__dim"


def build_table_placement(
    table_name: str,
    nodes: tuple[BENodeConfig, ...],
    num_buckets: int,
    replication_factor: int,
) -> list[TabletPlacement]:
    """Assign each hash bucket a primary and backup replicas on distinct BE nodes."""
    n_nodes = len(nodes)
    repl = max(1, min(replication_factor, n_nodes))
    placements: list[TabletPlacement] = []
    for bucket in range(num_buckets):
        assigned = tuple(nodes[(bucket + offset) % n_nodes].node_id for offset in range(repl))
        placements.append(
            TabletPlacement(
                table_name=table_name.lower(),
                bucket_id=bucket,
                tablet_name=tablet_name_for(table_name, bucket),
                replicas=assigned,
            )
        )
    return placements
