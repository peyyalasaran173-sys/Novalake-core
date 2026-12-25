#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PYTHON="$PROJECT_DIR/.venv/bin/python"
DATA_ROOT="${NOVALAKE_DATA_DIR:-$PROJECT_DIR/data}"
FE_HOST="${NOVALAKE_CORE_HOST:-127.0.0.1}"
FE_PORT="${NOVALAKE_CORE_PORT:-8080}"
BE1_PORT="${NOVALAKE_BE1_PORT:-9101}"
BE2_PORT="${NOVALAKE_BE2_PORT:-9102}"
BE3_PORT="${NOVALAKE_BE3_PORT:-9103}"
REPL="${NOVALAKE_REPLICATION_FACTOR:-3}"

export NOVALAKE_DATA_DIR="$DATA_ROOT"
export NOVALAKE_BE1_PORT="$BE1_PORT"
export NOVALAKE_BE2_PORT="$BE2_PORT"
export NOVALAKE_BE3_PORT="$BE3_PORT"
export NOVALAKE_REPLICATION_FACTOR="$REPL"

mkdir -p "$DATA_ROOT/be1" "$DATA_ROOT/be2" "$DATA_ROOT/be3" "$DATA_ROOT/fe" "$DATA_ROOT/pids"

cd "$PROJECT_DIR"

PIDS=()
cleanup() {
  echo "Stopping NovaLake Core cluster..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  rm -f "$DATA_ROOT/pids/"*.pid
  echo "Cluster stopped cleanly."
}
trap cleanup EXIT INT TERM

echo "Starting BE-1 on :$BE1_PORT ($DATA_ROOT/be1)..."
"$PYTHON" -m cluster.be_worker --node-id be1 --port "$BE1_PORT" --data-dir "$DATA_ROOT/be1" &
BE1_PID=$!; PIDS+=("$BE1_PID"); echo "$BE1_PID" > "$DATA_ROOT/pids/be1.pid"

echo "Starting BE-2 on :$BE2_PORT ($DATA_ROOT/be2)..."
"$PYTHON" -m cluster.be_worker --node-id be2 --port "$BE2_PORT" --data-dir "$DATA_ROOT/be2" &
BE2_PID=$!; PIDS+=("$BE2_PID"); echo "$BE2_PID" > "$DATA_ROOT/pids/be2.pid"

echo "Starting BE-3 on :$BE3_PORT ($DATA_ROOT/be3)..."
"$PYTHON" -m cluster.be_worker --node-id be3 --port "$BE3_PORT" --data-dir "$DATA_ROOT/be3" &
BE3_PID=$!; PIDS+=("$BE3_PID"); echo "$BE3_PID" > "$DATA_ROOT/pids/be3.pid"

# Wait briefly for all 3 BEs to bind before starting FE heartbeat loop.
sleep 1.5

echo "Starting FE Coordinator + Studio UI on http://$FE_HOST:$FE_PORT (repl=$REPL, buckets=${NOVALAKE_NUM_BUCKETS:-6})..."
"$PROJECT_DIR/.venv/bin/uvicorn" api.main:app --host "$FE_HOST" --port "$FE_PORT" &
FE_PID=$!; PIDS+=("$FE_PID"); echo "$FE_PID" > "$DATA_ROOT/pids/fe.pid"

wait "$FE_PID"
