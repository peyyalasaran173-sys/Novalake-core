"""Standalone CLI command to repair missing or stale replicas with SHA-256 verification.

Does NOT touch source `data/tables/` and does NOT drop healthy donor replicas.
Run a backup of `data/` before repairing live replicas:
  python3 -m cluster.repair
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from cluster.coordinator import ClusterCoordinator


def main() -> None:
    coord = ClusterCoordinator(start_heartbeat=False)
    try:
        report = coord.repair_replicas()
        print(json.dumps(report, indent=2))
        if report.get("errors"):
            sys.exit(1)
    finally:
        coord.stop()


if __name__ == "__main__":
    main()
