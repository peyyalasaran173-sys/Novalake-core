"""Binary Apache Arrow IPC serialization for fast FE <-> BE fragment exchange."""

from __future__ import annotations

import io

import pyarrow as pa
import pyarrow.ipc as pa_ipc

ARROW_IPC_MEDIA_TYPE = "application/vnd.apache.arrow.stream"


def table_to_ipc_bytes(table: pa.Table) -> bytes:
    """Serialize an Arrow Table into a compact IPC stream buffer (no JSON overhead)."""
    sink = io.BytesIO()
    with pa_ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue()


def ipc_bytes_to_table(payload: bytes) -> pa.Table:
    """Deserialize an Arrow IPC stream buffer back into a zero-copy-ready Arrow Table."""
    reader = pa_ipc.open_stream(io.BytesIO(payload))
    return reader.read_all()
