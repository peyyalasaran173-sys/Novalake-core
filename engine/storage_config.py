"""Configurable storage, compaction, OCC, and garbage-collection thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class StorageConfig:
    compact_min_segments: int = 10
    compact_delete_ratio: float = 0.20
    compact_delta_to_base_ratio: float = 0.20
    target_file_bytes: int = 128 * 1024 * 1024  # 128 MB
    snapshot_ttl_seconds: float = 7 * 24 * 3600  # 7 days
    orphan_grace_seconds: float = 24 * 3600  # 24 hours
    reader_lease_seconds: float = 300.0  # 5 minutes
    occ_max_retries: int = 8
    fsync_writes: bool = True


def load_storage_config() -> StorageConfig:
    return StorageConfig(
        compact_min_segments=int(os.environ.get("NOVALAKE_COMPACT_MIN_SEGMENTS", "10")),
        compact_delete_ratio=float(os.environ.get("NOVALAKE_COMPACT_DELETE_RATIO", "0.20")),
        compact_delta_to_base_ratio=float(os.environ.get("NOVALAKE_COMPACT_DELTA_TO_BASE_RATIO", "0.20")),
        target_file_bytes=int(os.environ.get("NOVALAKE_TARGET_FILE_BYTES", str(128 * 1024 * 1024))),
        snapshot_ttl_seconds=float(os.environ.get("NOVALAKE_SNAPSHOT_TTL_SECONDS", str(7 * 24 * 3600))),
        orphan_grace_seconds=float(os.environ.get("NOVALAKE_ORPHAN_GRACE_SECONDS", str(24 * 3600))),
        reader_lease_seconds=float(os.environ.get("NOVALAKE_READER_LEASE_SECONDS", "300.0")),
        occ_max_retries=int(os.environ.get("NOVALAKE_OCC_MAX_RETRIES", "8")),
        fsync_writes=os.environ.get("NOVALAKE_FSYNC_WRITES", "1") != "0",
    )
