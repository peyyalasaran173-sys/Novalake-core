#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
HOST="${NOVALAKE_CORE_HOST:-127.0.0.1}"
PORT="${NOVALAKE_CORE_PORT:-8080}"

cd "$PROJECT_DIR"
exec "$PROJECT_DIR/.venv/bin/uvicorn" api.main:app --host "$HOST" --port "$PORT"
