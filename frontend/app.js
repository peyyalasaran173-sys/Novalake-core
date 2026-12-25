/* NovaLake Core Studio UI Controller */

let lastResult = null;
let selectedTable = "orders";

const fmtNum = (n) => Number(n || 0).toLocaleString();
const fmtMoney = (n) => "$" + Number(n || 0).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const fmtBytes = (b) => {
  const n = Number(b || 0);
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
};
const fmtTime = (ts) => new Date(ts * 1000).toLocaleString();
const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return res.json();
}

function renderTable(columns, rows, onRowClick = null) {
  if (!columns.length) return `<p class="muted small">Statement completed (no tabular output).</p>`;
  if (!rows.length) return `<p class="muted small">0 rows returned.</p>`;
  const head = columns.map((c) => `<th>${esc(c)}</th>`).join("");
  const body = rows.map((r, i) => {
    const cls = onRowClick ? ' class="clickable" data-idx="' + i + '"' : "";
    const cells = columns.map((c) => `<td class="mono">${esc(r[c] ?? "NULL")}</td>`).join("");
    return `<tr${cls}>${cells}</tr>`;
  }).join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

// ---------------- Navigation ----------------
let clusterPollTimer = null;

function switchView(name) {
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (clusterPollTimer) { clearInterval(clusterPollTimer); clusterPollTimer = null; }
  if (name === "overview") loadOverview();
  if (name === "cluster") {
    loadClusterView();
    clusterPollTimer = setInterval(loadClusterStatusOnly, 3000);
  }
  if (name === "workbench") loadHistory();
  if (name === "tables") loadTablesView();
  if (name === "timetravel") loadSnapshotsAndMvs();
  if (name === "benchmarks") loadLatestBenchmark();
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

// ---------------- Health & Overview ----------------
async function loadHealth() {
  const dot = document.getElementById("healthDot");
  const text = document.getElementById("healthText");
  try {
    const data = await api("/api/health");
    dot.className = "dot up";
    text.textContent = `Healthy · ${fmtNum(data.total_rows)} rows`;
  } catch {
    dot.className = "dot down";
    text.textContent = "Offline";
  }
}

async function loadOverview() {
  await loadHealth();
  const data = await api("/api/overview");
  const st = data.stats;
  document.getElementById("ovRows").textContent = fmtNum(st.total_rows);
  document.getElementById("ovTablesSub").textContent = `${st.table_count} tables`;
  document.getElementById("ovRevenue").textContent = fmtMoney(data.total_revenue);
  document.getElementById("ovOrdersSub").textContent = `${fmtNum(data.total_orders)} orders`;
  document.getElementById("ovStorage").textContent = fmtBytes(st.storage_bytes);
  document.getElementById("ovMvsSub").textContent = `${st.mv_count} materialized views`;
  document.getElementById("ovCacheRate").textContent = `${(st.cache.hit_rate * 100).toFixed(1)}%`;
  document.getElementById("ovQueriesSub").textContent = `${fmtNum(st.total_queries)} queries run`;

  const regBars = document.getElementById("ovRegionBars");
  if (!data.revenue_by_region.length) {
    regBars.innerHTML = `<p class="muted small">No order data loaded yet.</p>`;
  } else {
    const maxR = Math.max(...data.revenue_by_region.map((r) => Number(r.revenue || 0)), 1);
    regBars.innerHTML = data.revenue_by_region.map((r) => `
      <div>
        <div class="bar-meta">
          <span><strong>${esc(r.region)}</strong> <span class="muted">(${fmtNum(r.orders)} orders)</span></span>
          <span class="mono">${fmtMoney(r.revenue)}</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round((r.revenue / maxR) * 100)}%"></div></div>
      </div>`).join("");
  }

  const statBars = document.getElementById("ovStatusBars");
  if (!data.status_breakdown.length) {
    statBars.innerHTML = `<p class="muted small">No status data loaded yet.</p>`;
  } else {
    const maxO = Math.max(...data.status_breakdown.map((r) => Number(r.orders || 0)), 1);
    statBars.innerHTML = data.status_breakdown.map((r) => `
      <div>
        <div class="bar-meta">
          <span><strong>${esc(r.status)}</strong></span>
          <span class="mono">${fmtNum(r.orders)} orders · ${fmtMoney(r.revenue)}</span>
        </div>
        <div class="bar-track"><div class="bar-fill green" style="width:${Math.round((r.orders / maxO) * 100)}%"></div></div>
      </div>`).join("");
  }
}

document.getElementById("refreshOverviewBtn").addEventListener("click", loadOverview);

// ---------------- SQL Workbench ----------------
function showSqlError(msg) {
  const el = document.getElementById("sqlError");
  if (!msg) { el.style.display = "none"; el.textContent = ""; return; }
  el.style.display = "block";
  el.textContent = msg;
}

async function runSql(endpoint) {
  showSqlError("");
  const sql = document.getElementById("sqlInput").value.trim();
  const use_cache = document.getElementById("useCacheChk").checked;
  if (!sql) return;
  try {
    const data = await api(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sql, use_cache }),
    });
    lastResult = data;
    const t = data.timings_ms || {};
    document.getElementById("timingStrip").innerHTML = Object.entries(t)
      .map(([k, v]) => `<span class="pill">${esc(k.replace("_ms", ""))}: ${v}ms</span>`).join("");

    const badges = [];
    if (data.cache_hit) badges.push(`<span class="pill blue">CACHE HIT</span>`);
    if (data.mv_used) badges.push(`<span class="pill green">MV: ${esc(data.mv_used)}</span>`);
    document.getElementById("planBadges").innerHTML = badges.join("");
    document.getElementById("explainBox").textContent = data.explain_text || (data.message || "No plan generated.");
    document.getElementById("sqlMeta").textContent = data.message || `${fmtNum(data.row_count)} rows · ${data.statement_type}`;
    document.getElementById("sqlResultsWrap").innerHTML = renderTable(data.columns, data.rows);
    if (endpoint === "/api/query") loadHistory();
  } catch (err) {
    showSqlError(err.message);
  }
}

async function loadHistory() {
  const data = await api("/api/history?limit=20");
  const wrap = document.getElementById("historyWrap");
  if (!data.items.length) {
    wrap.innerHTML = `<p class="muted small">No queries recorded yet.</p>`;
    return;
  }
  const rows = data.items.map((h) => ({
    status: h.status,
    type: h.statement_type,
    rows: h.row_count,
    ms: h.elapsed_ms,
    flags: [h.cache_hit ? "CACHE" : "", h.mv_used ? `MV:${h.mv_used}` : ""].filter(Boolean).join(" ") || "—",
    sql: h.sql.slice(0, 100),
  }));
  wrap.innerHTML = renderTable(["status", "type", "rows", "ms", "flags", "sql"], rows, true);
  wrap.querySelectorAll("tr.clickable").forEach((tr) => {
    tr.addEventListener("click", () => {
      const idx = Number(tr.dataset.idx);
      document.getElementById("sqlInput").value = data.items[idx].sql;
    });
  });
}

document.getElementById("runSqlBtn").addEventListener("click", () => runSql("/api/query"));
document.getElementById("explainSqlBtn").addEventListener("click", () => runSql("/api/explain"));
document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
  await api("/api/history", { method: "DELETE" });
  loadHistory();
});
document.getElementById("exportCsvBtn").addEventListener("click", () => {
  if (!lastResult || !lastResult.columns.length || !lastResult.rows.length) return;
  const cols = lastResult.columns;
  const lines = [cols.join(",")];
  for (const r of lastResult.rows) {
    lines.push(cols.map((c) => JSON.stringify(r[c] ?? "")).join(","));
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "novalake_result.csv";
  a.click();
});
document.querySelectorAll(".preset-bar .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.getElementById("sqlInput").value = chip.dataset.sql;
    runSql("/api/query");
  });
});

// ---------------- Tables & Ingestion ----------------
async function loadTablesView() {
  const data = await api("/api/tables");
  const list = document.getElementById("tablesList");
  const sel = document.getElementById("csvTableSelect");
  if (!data.tables.length) {
    list.innerHTML = `<p class="muted small">No tables yet.</p>`;
    sel.innerHTML = "";
    return;
  }
  if (!data.tables.some((t) => t.name === selectedTable)) {
    selectedTable = data.tables[0].name;
  }
  sel.innerHTML = data.tables.map((t) => `<option value="${esc(t.name)}">${esc(t.name)}</option>`).join("");
  sel.value = selectedTable;

  list.innerHTML = data.tables.map((t) => `
    <div class="item-row clickable ${t.name === selectedTable ? "selected" : ""}" data-tbl="${esc(t.name)}">
      <div>
        <div><strong class="mono">${esc(t.name)}</strong> ${t.primary_key ? `<span class="pill blue">PK: ${esc(t.primary_key)}</span>` : ""}</div>
        <div class="muted small">${fmtNum(t.row_count)} rows · ${fmtBytes(t.size_bytes)} · snapshot #${t.current_snapshot_id}</div>
      </div>
      <span class="pill">${t.column_count} cols</span>
    </div>`).join("");

  list.querySelectorAll(".item-row").forEach((row) => {
    row.addEventListener("click", () => {
      selectedTable = row.dataset.tbl;
      loadTablesView();
    });
  });

  const detail = await api(`/api/tables/${encodeURIComponent(selectedTable)}`);
  document.getElementById("schemaTitle").textContent = `Schema: ${detail.name}`;
  const pq = detail.parquet ? `<p class="muted small" style="margin-top:8px;">Parquet row groups: <strong>${detail.parquet.num_row_groups}</strong> · File size: <strong>${fmtBytes(detail.parquet.file_size_bytes)}</strong> · Snappy</p>` : "";
  document.getElementById("schemaPanel").innerHTML = renderTable(
    ["name", "type", "is_primary_key", "is_partition"],
    detail.columns,
  ) + pq;

  try {
    const segs = await api(`/api/tables/${encodeURIComponent(selectedTable)}/segments`);
    const pct = (segs.delete_ratio * 100).toFixed(1);
    document.getElementById("segmentsPanel").innerHTML =
      `<div class="muted small" style="margin-bottom:6px;">Active delta segments: <strong>${segs.segment_count}</strong> · Deleted ratio: <strong>${pct}%</strong></div>` +
      renderTable(["segment_id", "is_base", "row_count", "deleted_count", "live_rows", "size_bytes"], segs.segments);
  } catch {
    document.getElementById("segmentsPanel").innerHTML = "";
  }

  const preview = await api(`/api/tables/${encodeURIComponent(selectedTable)}/preview?limit=25`);
  document.getElementById("previewTitle").textContent = `Row Preview: ${selectedTable}`;
  document.getElementById("previewWrap").innerHTML = renderTable(preview.columns, preview.rows);
}

document.getElementById("compactTableBtn").addEventListener("click", async () => {
  const btn = document.getElementById("compactTableBtn");
  btn.disabled = true;
  btn.textContent = "Compacting…";
  try {
    await api(`/api/tables/${encodeURIComponent(selectedTable)}/compact`, { method: "POST" });
    await loadTablesView();
  } finally {
    btn.disabled = false;
    btn.textContent = "Compact Segments";
  }
});

document.getElementById("refreshTablesBtn").addEventListener("click", loadTablesView);
document.getElementById("csvForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const tbl = document.getElementById("csvTableSelect").value;
  const file = document.getElementById("csvFile").files[0];
  if (!tbl || !file) return;
  const form = new FormData();
  form.append("file", file);
  const out = document.getElementById("csvResult");
  try {
    const res = await api(`/api/tables/${encodeURIComponent(tbl)}/csv`, { method: "POST", body: form });
    out.textContent = `Loaded ${res.rows_written} rows -> snapshot #${res.snapshot_id} (${res.total_rows} total rows).`;
    loadTablesView();
  } catch (err) {
    out.textContent = `Error: ${err.message}`;
  }
});

document.getElementById("createTableForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = document.getElementById("newTableName").value.trim();
  const rawCols = document.getElementById("newTableCols").value.trim();
  const pk = document.getElementById("newTablePk").value.trim() || null;
  const out = document.getElementById("createTableResult");
  try {
    const columns = rawCols.split(",").map((part) => {
      const [colName, colType] = part.trim().split(/\s+/);
      return { name: colName, type: colType || "STRING" };
    });
    const res = await api("/api/tables", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, columns, primary_key: pk }),
    });
    out.textContent = res.message || `Created ${name}.`;
    selectedTable = name.toLowerCase();
    loadTablesView();
  } catch (err) {
    out.textContent = `Error: ${err.message}`;
  }
});

// ---------------- Snapshots & Materialized Views ----------------
async function loadSnapshotsAndMvs() {
  const tdata = await api("/api/tables");
  const sel = document.getElementById("snapTableSelect");
  const prev = sel.value;
  sel.innerHTML = tdata.tables.map((t) => `<option value="${esc(t.name)}">${esc(t.name)}</option>`).join("");
  if (prev && tdata.tables.some((t) => t.name === prev)) sel.value = prev;
  else if (tdata.tables.length) sel.value = tdata.tables[0].name;

  await Promise.all([loadSnapshots(sel.value), loadMvs()]);
}

async function loadSnapshots(tableName) {
  const wrap = document.getElementById("snapListWrap");
  document.getElementById("snapPreviewWrap").innerHTML = "";
  if (!tableName) { wrap.innerHTML = `<p class="muted small">No tables available.</p>`; return; }
  const data = await api(`/api/tables/${encodeURIComponent(tableName)}/snapshots`);
  const rows = data.snapshots.map((s) => ({
    snapshot_id: s.snapshot_id,
    operation: s.operation,
    rows: fmtNum(s.row_count),
    size: fmtBytes(s.size_bytes),
    created: fmtTime(s.created_at),
    current: s.snapshot_id === data.current_snapshot_id ? "LATEST" : "HISTORICAL",
  }));
  wrap.innerHTML = renderTable(["snapshot_id", "operation", "rows", "size", "created", "current"], rows, true);
  wrap.querySelectorAll("tr.clickable").forEach((tr) => {
    tr.addEventListener("click", async () => {
      const snap = data.snapshots[Number(tr.dataset.idx)];
      const p = await api(`/api/tables/${encodeURIComponent(tableName)}/snapshots/${snap.snapshot_id}/preview?limit=15`);
      document.getElementById("snapPreviewWrap").innerHTML =
        `<div class="card-head"><h3>Time Travel: ${esc(tableName)} @ Snapshot #${snap.snapshot_id} (${esc(snap.operation)})</h3></div>` +
        renderTable(p.columns, p.rows);
    });
  });
}

async function loadMvs() {
  const data = await api("/api/mvs");
  const wrap = document.getElementById("mvsWrap");
  if (!data.materialized_views.length) {
    wrap.innerHTML = `<p class="muted small">No materialized views defined yet.</p>`;
    return;
  }
  wrap.innerHTML = data.materialized_views.map((m) => `
    <div class="item-row">
      <div style="min-width:0;">
        <div><strong class="mono">${esc(m.name)}</strong> <span class="pill green">${m.row_count} rows</span> <span class="pill">refreshed ${m.refresh_count}x</span></div>
        <div class="muted small mono">${esc(m.query_sql)}</div>
      </div>
      <div style="display:flex; gap:6px;">
        <button class="btn btn-sm" data-refresh-mv="${esc(m.name)}">Refresh</button>
        <button class="btn btn-sm btn-danger" data-drop-mv="${esc(m.name)}">Drop</button>
      </div>
    </div>`).join("");

  wrap.querySelectorAll("[data-refresh-mv]").forEach((b) => {
    b.addEventListener("click", async () => {
      await api(`/api/mvs/${encodeURIComponent(b.dataset.refreshMv)}/refresh`, { method: "POST" });
      loadMvs();
    });
  });
  wrap.querySelectorAll("[data-drop-mv]").forEach((b) => {
    b.addEventListener("click", async () => {
      await api(`/api/mvs/${encodeURIComponent(b.dataset.dropMv)}`, { method: "DELETE" });
      loadMvs();
    });
  });
}

document.getElementById("snapTableSelect").addEventListener("change", (e) => loadSnapshots(e.target.value));
document.getElementById("refreshMvsBtn").addEventListener("click", loadMvs);
document.getElementById("createMvForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = document.getElementById("mvNameInput").value.trim();
  const sql = document.getElementById("mvSqlInput").value.trim();
  const out = document.getElementById("mvResult");
  try {
    const res = await api("/api/mvs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, sql }),
    });
    out.textContent = `${res.message} (${res.elapsed_ms} ms)`;
    loadMvs();
  } catch (err) {
    out.textContent = `Error: ${err.message}`;
  }
});

// ---------------- Benchmarks ----------------
function renderBenchmarks(data) {
  const wrap = document.getElementById("benchWrap");
  const meta = document.getElementById("benchMeta");
  if (!data.benchmarks || !data.benchmarks.length) {
    wrap.innerHTML = `<p class="muted small">Click "Run Benchmark Suite" to measure live latencies.</p>`;
    meta.textContent = "No run yet";
    return;
  }
  meta.textContent = `${fmtNum(data.row_count)} orders${data.recorded_at ? " · " + fmtTime(data.recorded_at) : ""}`;
  const maxMs = Math.max(...data.benchmarks.map((b) => b.uncached?.p50_ms || 0), 1);
  wrap.innerHTML = data.benchmarks.map((b) => {
    if (b.error) return `<div class="bench-row"><strong>${esc(b.label)}</strong><p class="muted small">${esc(b.error)}</p></div>`;
    const mvBadge = b.uncached.mv_used ? `<span class="pill green">MV: ${esc(b.uncached.mv_used)}</span>` : "";
    return `
      <div class="bench-row">
        <div class="bench-top">
          <strong>${esc(b.label)}</strong>
          <div class="badge-row">${mvBadge}<span class="pill">p50 uncached: ${b.uncached.p50_ms} ms</span><span class="pill blue">p50 cached: ${b.cached.p50_ms} ms</span></div>
        </div>
        <div class="bench-sql">${esc(b.sql)}</div>
        <div class="bar-meta small"><span>Uncached (vectorized Parquet / MV)</span><span class="mono">${b.uncached.p50_ms} ms</span></div>
        <div class="bar-track" style="margin-bottom:6px;"><div class="bar-fill amber" style="width:${Math.max(Math.round((b.uncached.p50_ms / maxMs) * 100), 2)}%"></div></div>
        <div class="bar-meta small"><span>Cached (TTL result cache)</span><span class="mono">${b.cached.p50_ms} ms</span></div>
        <div class="bar-track"><div class="bar-fill green" style="width:${Math.max(Math.round((b.cached.p50_ms / maxMs) * 100), 1)}%"></div></div>
      </div>`;
  }).join("");
}

async function loadLatestBenchmark() {
  renderBenchmarks(await api("/api/benchmarks/latest"));
}

document.getElementById("runBenchBtn").addEventListener("click", async () => {
  const btn = document.getElementById("runBenchBtn");
  btn.disabled = true;
  btn.textContent = "Running…";
  try {
    const res = await api("/api/benchmarks/run", { method: "POST" });
    renderBenchmarks(res);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Benchmark Suite";
  }
});

// ---------------- Distributed Cluster View ----------------
function renderClusterNodes(status) {
  const grid = document.getElementById("clusterNodesGrid");
  const fe = status.fe || {};
  const feCard = `
    <div class="card kpi node-card fe">
      <div class="node-head">
        <span class="label">Frontend (FE)</span>
        <span class="pill blue">COORDINATOR</span>
      </div>
      <strong>:${esc(fe.port)}</strong>
      <span class="sub">${esc(fe.num_buckets)} buckets · repl=${esc(fe.replication_factor)} · hb ${esc(fe.heartbeat_interval_s)}s</span>
    </div>`;

  const beCards = (status.nodes || []).map((n) => {
    const alive = n.status === "ALIVE";
    const cls = alive ? "alive" : "dead";
    const badge = alive ? `<span class="pill green">ALIVE</span>` : `<span class="pill red">${esc(n.status)}</span>`;
    return `
      <div class="card kpi node-card ${cls}">
        <div class="node-head">
          <span class="label">${esc(n.node_id.toUpperCase())} (:${esc(n.port)})</span>
          ${badge}
        </div>
        <strong>${alive ? `${n.latency_ms} ms` : "DOWN"}</strong>
        <span class="sub">${n.tablet_count} tablets · ${fmtBytes(n.storage_bytes)} · compact=${n.compaction_runs}</span>
      </div>`;
  }).join("");
  grid.innerHTML = feCard + beCards;

  const foWrap = document.getElementById("failoverEventsWrap");
  foWrap.innerHTML = (status.recent_failovers || []).length
    ? status.recent_failovers.map((e) => `<div class="item-row"><span class="mono"><strong>${esc(e.node_id)}</strong> ${esc(e.event)}</span><span class="muted small">${fmtTime(e.ts)}</span></div>`).join("")
    : `<p class="muted small">No failover events.</p>`;

  const cuWrap = document.getElementById("catchupEventsWrap");
  cuWrap.innerHTML = (status.recent_catchups || []).length
    ? status.recent_catchups.map((e) => `<div class="item-row"><span class="mono"><strong>${esc(e.node_id)}</strong> ← ${esc(e.donor)} (${esc(e.tablet_name)} v${e.from_version}→v${e.to_version})</span><span class="muted small">${fmtTime(e.ts)}</span></div>`).join("")
    : `<p class="muted small">No catch-up events.</p>`;
}

function renderTabletMatrix(data) {
  const wrap = document.getElementById("tabletMatrixWrap");
  const tables = data.tables || [];
  const dims = data.dim_tables || [];
  document.getElementById("matrixMeta").textContent = `${tables.length} sharded · ${dims.length} broadcast dim`;
  if (!tables.length && !dims.length) {
    wrap.innerHTML = `<p class="muted small">No distributed tables seeded yet. Run <code>scripts/seed_cluster.py</code>.</p>`;
    return;
  }

  let html = tables.map((t) => `
    <div class="matrix-table">
      <div class="card-head" style="margin-bottom:8px;">
        <h3 class="mono">${esc(t.table_name)} <span class="pill blue">PK: ${esc(t.primary_key)}</span> <span class="pill">${t.num_buckets} buckets × repl=${t.replication_factor}</span></h3>
      </div>
      <div class="matrix-grid">
        ${t.buckets.map((b) => `
          <div class="bucket-card">
            <div class="bucket-title">
              <span class="mono">Bucket ${b.bucket_id}</span>
              <span class="pill ${b.healthy_replicas === b.total_replicas ? "green" : "amber"}">${esc(b.replica_health || `${b.healthy_replicas}/${b.total_replicas}`)} · v${b.expected_version}</span>
            </div>
            ${b.replicas.map((r) => {
              const badgeCls = r.node_status === "ALIVE" ? (r.in_sync ? "green" : "amber") : "red";
              const roleTag = r.role === "primary" ? "P" : "R";
              const info = r.node_status === "ALIVE" ? `${fmtNum(r.row_count)}r · v${r.version} (${esc(r.replica_state || "READY")})` : "DEAD";
              return `<div class="replica-line"><span>${roleTag}: <strong>${esc(r.node_id)}</strong></span><span class="pill ${badgeCls}">${info}</span></div>`;
            }).join("")}
          </div>`).join("")}
      </div>
    </div>`).join("");

  if (dims.length) {
    html += dims.map((d) => `
      <div class="matrix-table">
        <div class="card-head" style="margin-bottom:8px;">
          <h3 class="mono">${esc(d.table_name)} <span class="pill green">BROADCAST DIM</span></h3>
        </div>
        <div class="bucket-card">
          ${d.replicas.map((r) => `<div class="replica-line"><span><strong>${esc(r.node_id)}</strong></span><span class="pill ${r.node_status === "ALIVE" ? "green" : "red"}">${r.node_status === "ALIVE" ? `${fmtNum(r.row_count)}r · v${r.version}` : "DEAD"}</span></div>`).join("")}
        </div>
      </div>`).join("");
  }
  wrap.innerHTML = html;
}

function renderClusterTrace(res) {
  if (!res || !res.fragment_trace || !res.fragment_trace.length) return;
  const badges = [
    `<span class="pill blue">${esc(res.mode)}</span>`,
    `<span class="pill">buckets: ${res.buckets_scanned}/${res.buckets_total} (pruned ${res.buckets_pruned})</span>`,
    `<span class="pill">IPC: ${fmtBytes(res.total_ipc_bytes)}</span>`,
    `<span class="pill">total: ${res.timings_ms?.total_ms ?? "—"} ms</span>`,
  ];
  if (res.broadcast_join) badges.push(`<span class="pill green">BROADCAST JOIN</span>`);
  if (res.failover_used) badges.push(`<span class="pill amber">REPLICA FAILOVER USED</span>`);
  document.getElementById("clusterTraceBadges").innerHTML = badges.join("");

  const traceRows = res.fragment_trace.map((t) => ({
    node: t.node_id,
    role: t.role,
    buckets: `[${(t.buckets || []).join(",")}]`,
    rows: t.rows_returned,
    ipc: fmtBytes(t.ipc_bytes),
    be_ms: t.be_elapsed_ms,
    pruned: t.pruned_segments,
  }));
  document.getElementById("clusterTraceWrap").innerHTML = renderTable(
    ["node", "role", "buckets", "rows", "ipc", "be_ms", "pruned"],
    traceRows,
  );
  if (res.columns && res.rows) {
    document.getElementById("clusterResultWrap").innerHTML = renderTable(res.columns, res.rows);
  }
}

async function loadClusterStatusOnly() {
  try {
    const status = await api("/api/cluster/status");
    renderClusterNodes(status);
  } catch {
    // ignore transient poll failures
  }
}

async function loadClusterView() {
  const [status, matrix, trace] = await Promise.all([
    api("/api/cluster/status"),
    api("/api/cluster/tablets"),
    api("/api/cluster/trace/latest"),
  ]);
  renderClusterNodes(status);
  renderTabletMatrix(matrix);
  renderClusterTrace(trace);
}

async function runClusterQuery() {
  const errEl = document.getElementById("clusterError");
  errEl.style.display = "none";
  const sql = document.getElementById("clusterSqlInput").value.trim();
  if (!sql) return;
  try {
    const res = await api("/api/cluster/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sql }),
    });
    renderClusterTrace(res);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.style.display = "block";
  }
}

document.getElementById("pollHeartbeatBtn").addEventListener("click", async () => {
  const status = await api("/api/cluster/heartbeat", { method: "POST" });
  renderClusterNodes(status);
  renderTabletMatrix(await api("/api/cluster/tablets"));
});
document.getElementById("compactClusterBtn").addEventListener("click", async () => {
  const btn = document.getElementById("compactClusterBtn");
  btn.disabled = true;
  btn.textContent = "Compacting…";
  try {
    await api("/api/cluster/compact", { method: "POST" });
    await loadClusterView();
  } finally {
    btn.disabled = false;
    btn.textContent = "Compact All BEs";
  }
});
document.getElementById("runClusterSqlBtn").addEventListener("click", runClusterQuery);
document.querySelectorAll(".cluster-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    document.getElementById("clusterSqlInput").value = chip.dataset.sql;
    runClusterQuery();
  });
});

// Boot
loadOverview();
