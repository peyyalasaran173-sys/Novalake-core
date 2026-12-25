"""Shared runtime singletons for NovaLake Core API routers."""

from __future__ import annotations

import os
from pathlib import Path

from engine import NovaLakeEngine
from .history import HistoryStore

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR = Path(os.environ.get("NOVALAKE_DATA_DIR", str(DEFAULT_DATA_DIR)))

engine = NovaLakeEngine(DATA_DIR)
history = HistoryStore(DATA_DIR / "history.db")
