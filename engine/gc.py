"""Snapshot expiry and orphan file garbage collection for interval-versioned tables."""

from __future__ import annotations

import time
from typing import Any

from .catalog import Catalog
from .storage import ColumnarStorage
from .storage_config import StorageConfig, load_storage_config


def run_gc_for_table(
    catalog: Catalog,
    storage: ColumnarStorage,
    table_name: str,
    config: StorageConfig | None = None,
    now_ts: float | None = None,
    protected_paths: set[str] | None = None,
    min_protected_version: int | None = None,
) -> dict[str, Any]:
    """Expire old versions (respecting latest + active readers + pending txns + exports)
    and remove unreferenced orphans past the orphan grace period.
    """
    cfg = config or load_storage_config()
    now = time.time() if now_ts is None else now_ts

    exp = catalog.expire_old_versions(
        table_name,
        ttl_seconds=cfg.snapshot_ttl_seconds,
        lease_seconds=cfg.reader_lease_seconds,
        min_protected_version=min_protected_version,
    )
    extra_protected = set(protected_paths or ())
    # Never delete any file still referenced by legacy snapshots/segments or v2 metadata.
    referenced = catalog.all_referenced_paths(table_name) | extra_protected
    removed_data = 0
    for p in exp.get("deleted_file_paths", []):
        if p in referenced:
            continue
        if storage.delete_rel_file(p):
            removed_data += 1
    removed_dvs = 0
    for p in exp.get("deleted_dv_paths", []):
        if p in referenced:
            continue
        if storage.delete_rel_file(p):
            removed_dvs += 1

    # Remove orphan files on disk only when unreferenced, unprotected, AND past orphan grace period.
    orphan_cutoff = now - cfg.orphan_grace_seconds
    removed_orphans = 0
    for rel_path, mtime in storage.list_table_files(table_name):
        if rel_path in referenced:
            continue
        if mtime <= orphan_cutoff:
            if storage.delete_rel_file(rel_path):
                removed_orphans += 1

    return {
        "table": table_name.lower(),
        "expired_versions": exp.get("expired_versions", 0),
        "oldest_retained_version": exp.get("oldest_retained_version"),
        "removed_data_files": removed_data,
        "removed_dv_files": removed_dvs,
        "removed_orphan_files": removed_orphans,
        "protected_paths_count": len(extra_protected),
        "min_protected_version": min_protected_version,
    }
