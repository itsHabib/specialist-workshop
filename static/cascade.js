"use strict";

const $ = (id) => document.getElementById(id);

const NUMERIC_FIELDS = [
  "via_budget",
  "clearance_north",
  "clearance_south",
  "clearance_east",
  "clearance_west",
  "crosstalk_index",
  "congestion_ratio",
  "thermal_load",
];

let catalog = null;
let currentPreset = null;
let currentPatch = [];
let currentState = {};
let patchEdited = false;
let lastExport = null;

async function api(url, body) {
  const options =
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        };
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) {
    const detail =
      typeof payload.detail === "string"
        ? payload.detail
        : JSON.stringify(payload.detail || payload);
    throw new Error(detail);
  }
  return payload;
}

function heatClass(val) {
  const clamped = Math.max(0, Math.min(1, Number(val) || 0));
  const bucket = Math.min(9, Math.floor(clamped * 10));
  return `heat-${bucket}`;
}

function clonePatch(patch) {
  return patch.map((row) => row.map((v) => Number(v)));
}

function computePatchCorridors(patch) {
  const n = patch.length || 16;
  const band = Math.floor(n / 4);
  let north = 0;
  let south = 0;
  let west = 0;
  let east = 0;
  let center = 0;
  const bandCnt = band * n;
  const centerCnt = 2 * band * (2 * band);

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const v = Number(patch[r][c]) || 0;
      if (r < band) north += v;
      if (r >= n - band) south += v;
      if (c < band) west += v;
      if (c >= n - band) east += v;
      if (r >= band && r < n - band && c >= band && c < n - band) center += v;
    }
  }
  return {
    N: north / bandCnt,
    S: south / bandCnt,
    E: east / bandCnt,
    W: west / bandCnt,
    C: center / centerCnt,
  };
}

function renderPatchSummary() {
  const stats = computePatchCorridors(currentPatch);
  const items = [
    ["N", stats.N],
    ["S", stats.S],
    ["E", stats.E],
    ["W", stats.W],
    ["Center", stats.C],
  ];
  $("patch-summary").replaceChildren(
    ...items.map(([label, val]) => {
      const span = document.createElement("span");
      span.textContent = `${label} ${val.toFixed(2)}`;
      return span;
    })
  );
}

function renderPatchGrid() {
  const grid = $("patch-grid");
  const cells = [];
  for (let r = 0; r < currentPatch.length; r++) {
    for (let c = 0; c < currentPatch[r].length; c++) {
      const val = currentPatch[r][c];
      const cell = document.createElement("button");
      cell.type = "button";
      cell.className = `patch-cell ${heatClass(val)}`;
      cell.title = `Row ${r}, Col ${c}: ${val.toFixed(2)}`;
      cell.setAttribute("aria-label", `Cell ${r},${c} load ${val.toFixed(2)}`);
      cell.dataset.row = String(r);
      cell.dataset.col = String(c);
      cells.push(cell);
    }
  }
  grid.replaceChildren(...cells);
  renderPatchSummary();
}

function syncFieldsFromState(state) {
  $("signal_class").value = state.signal_class || "clock_diff";
  for (const key of NUMERIC_FIELDS) {
    if (state[key] !== undefined && $(key)) {
      $(key).value = String(state[key]);
    }
  }
}

function readStateFromFields() {
  const next = { ...currentState };
  next.signal_class = $("signal_class").value;
  for (const key of NUMERIC_FIELDS) {
    const raw = Number($(key).value);
    if (Number.isFinite(raw)) {
      next[key] = key === "via_budget" ? Math.round(raw) : raw;
    }
  }
  return next;
}

function loadPresetById(presetId) {
  if (!catalog || !catalog.presets.length) return;
  const found =
    catalog.presets.find((p) => p.id === presetId) || catalog.presets[0];
  currentPreset = found;
  currentState = { ...found.state };
  currentPatch = clonePatch(found.patch);
  patchEdited = false;
  syncFieldsFromState(currentState);
  renderPatchGrid();
}

function setNodeState(nodeId, detailId, stateClass, detailText) {
  const node = $(nodeId);
  node.classList.remove("active", "abstained", "skipped");
  if (stateClass) node.classList.add(stateClass);
  $(detailId).textContent = detailText;
}

function renderSimulation(res) {
  $("latency-badge").textContent = `${Number(res.latency_ms).toFixed(3)} ms`;

  const vBadge = $("verifier-badge");
  vBadge.classList.remove("neutral", "ok", "warn", "err");
  if (res.guard_verified) {
    vBadge.classList.add("ok");
    vBadge.textContent = "Verified · 0 violations";
  } else {
    vBadge.classList.add("err");
    vBadge.textContent = "Constraint violation";
  }

  $("chosen-action").textContent = res.action || "abstain_no_legal_action";

  const tierLabels = {
    guard: "Guard · Safe Abstain",
    tier0: "Tier 0 · Lookup / Gini Tree",
    tier1: res.repaired ? "Tier 1 · Repaired" : "Tier 1 · Verifier Specialist",
    tier2: "Tier 2 · Teacher Oracle",
  };
  $("tier-pill").textContent = tierLabels[res.tier_used] || res.tier_used;

  const rPill = $("repair-pill");
  rPill.classList.remove("neutral", "ok", "warn", "err");
  if (res.repaired) {
    rPill.classList.add("warn");
    rPill.textContent = "1-step diagnostic repair";
  } else if (!res.guard_enabled) {
    rPill.classList.add("warn");
    rPill.textContent = "Guard bypassed";
  } else {
    rPill.classList.add("neutral");
    rPill.textContent = "First-pass clean";
  }

  $("metric-confidence").textContent = `${(Number(res.confidence) * 100).toFixed(1)}%`;
  $("metric-margin").textContent = Number(res.margin).toFixed(3);
  $("metric-attempts").textContent = String(res.attempt_count);
  $("metric-expected").textContent =
    (currentPreset && currentPreset.expected_action) || "—";

  // 1. Pre-Guard Admissibility Mask
  const legal = res.legal_actions || [];
  const masked = res.masked_actions || [];
  $("mask-summary").textContent = res.guard_enabled
    ? `${legal.length} admissible corridors · ${masked.length} masked before scoring`
    : `Constraint Guard disabled (${res.would_mask_actions.length} routes would be masked)`;

  $("legal-chips").replaceChildren(
    ...(legal.length
      ? legal.map((act) => {
          const span = document.createElement("span");
          span.className =
            act === res.action ? "route-chip chosen" : "route-chip legal";
          span.textContent = act;
          return span;
        })
      : [
          (() => {
            const empty = document.createElement("span");
            empty.className = "route-chip";
            empty.textContent = "None (safe abstain)";
            return empty;
          })(),
        ])
  );

  $("masked-chips").replaceChildren(
    ...(masked.length
      ? masked.map((act) => {
          const span = document.createElement("span");
          span.className = "route-chip masked";
          span.textContent = act;
          return span;
        })
      : [
          (() => {
            const none = document.createElement("span");
            none.className = "route-chip";
            none.textContent = "None";
            return none;
          })(),
        ])
  );

  const rules = res.triggered_rules || [];
  $("triggered-rules").replaceChildren(
    ...rules.map((rule) => {
      const tag = document.createElement("span");
      tag.className = "rule-tag";
      tag.textContent = `Rule: ${rule}`;
      return tag;
    })
  );

  // 2. Cascade Routing Path
  const t0Probe = (res.diagnostics && res.diagnostics.tier0_probe) || {};
  if (res.tier_used === "guard") {
    setNodeState("node-tier0", "tier0-detail", "skipped", "Bypassed (no legal route)");
    setNodeState("node-tier1", "tier1-detail", "skipped", "Bypassed (no legal route)");
    setNodeState("node-tier2", "tier2-detail", "skipped", "Bypassed (no legal route)");
  } else if (res.tier_used === "tier0") {
    const src = (res.diagnostics && res.diagnostics.tier0_source) || "tree";
    setNodeState("node-tier0", "tier0-detail", "active", `Resolved via ${src}`);
    setNodeState("node-tier1", "tier1-detail", "skipped", "Not needed");
    setNodeState("node-tier2", "tier2-detail", "skipped", "Not needed ($0)");
  } else if (res.tier_used === "tier1") {
    const t0Why = (res.diagnostics && res.diagnostics.tier0_reason) || t0Probe.reason || "abstained";
    setNodeState("node-tier0", "tier0-detail", "abstained", `Abstained (${t0Why})`);
    setNodeState(
      "node-tier1",
      "tier1-detail",
      "active",
      res.repaired ? "Repaired via diagnostic code" : "Confident GRPO/RWR match"
    );
    setNodeState("node-tier2", "tier2-detail", "skipped", "Not needed ($0)");
  } else {
    const t0Why = (res.diagnostics && res.diagnostics.tier0_reason) || "abstained";
    const t1Why = (res.diagnostics && res.diagnostics.tier1_reason) || "abstained";
    setNodeState("node-tier0", "tier0-detail", "abstained", `Abstained (${t0Why})`);
    setNodeState("node-tier1", "tier1-detail", "abstained", `Escalated (${t1Why})`);
    setNodeState("node-tier2", "tier2-detail", "active", "Solved & logged counterfactual");
  }

  const repairBox = $("repair-callout");
  if (res.repaired && res.diagnostics) {
    repairBox.classList.remove("hidden");
    repairBox.textContent = `Diagnostic repair: ${res.diagnostics.failed_action} failed ${res.diagnostics.violation_code} → repaired to ${res.action}.`;
  } else {
    repairBox.classList.add("hidden");
    repairBox.textContent = "";
  }

  // 3. Candidate Action Probabilities & Post-Verifier
  const probs = res.candidate_probabilities || {};
  const actions = (catalog && catalog.actions) || Object.keys(probs);
  const maskedSet = new Set(masked);
  const rows = actions.map((act) => {
    const p = Number(probs[act] || 0);
    const row = document.createElement("div");
    row.className = "prob-row";

    const name = document.createElement("span");
    name.className = "prob-name";
    if (maskedSet.has(act)) name.classList.add("is-masked");
    if (act === res.action) name.classList.add("is-chosen");
    name.textContent = act;

    const meter = document.createElement("progress");
    meter.className = "prob-meter";
    if (maskedSet.has(act)) meter.classList.add("is-masked");
    meter.max = 1;
    meter.value = p;

    const val = document.createElement("span");
    val.className = "prob-val";
    val.textContent = maskedSet.has(act) ? "masked" : `${(p * 100).toFixed(1)}%`;

    row.append(name, meter, val);
    return row;
  });
  $("prob-bars").replaceChildren(...rows);

  const post = res.post_verifier || {};
  const vBox = $("verifier-detail");
  vBox.classList.remove("failed");
  if (post.passed) {
    vBox.textContent =
      post.message ||
      `Post-verifier passed: ${res.action} satisfies all clearance, crosstalk, congestion, via, and thermal invariants.`;
  } else {
    vBox.classList.add("failed");
    vBox.textContent = `Post-verifier caught ${post.code || "ERR_CONSTRAINT"}: ${post.message || "Constraint violation"}`;
  }

  $("raw-diagnostics").textContent = JSON.stringify(
    {
      decision: {
        action: res.action,
        tier_used: res.tier_used,
        repaired: res.repaired,
        guard_enabled: res.guard_enabled,
        guard_verified: res.guard_verified,
      },
      diagnostics: res.diagnostics,
      post_verifier: res.post_verifier,
      guard_rules: (catalog && catalog.rules) || [],
    },
    null,
    2
  );
}

async function runSimulation() {
  const btn = $("run-decision");
  btn.disabled = true;
  try {
    const state = readStateFromFields();
    const res = await api("/api/cascade/simulate", {
      state,
      patch: currentPatch,
      recompute_patch_descriptors: patchEdited,
      tier0_min_margin: Number($("tier0_min_margin").value),
      tier1_min_confidence: Number($("tier1_min_confidence").value),
      guard_enabled: $("guard_enabled").checked,
    });
    renderSimulation(res);
  } catch (error) {
    const vBox = $("verifier-detail");
    vBox.classList.add("failed");
    vBox.textContent = `Simulation error: ${error.message}`;
  } finally {
    btn.disabled = false;
  }
}

function makeMixSvg(t0Rate, t1Rate, t2Rate) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 100 10");
  svg.setAttribute("class", "mix-svg");
  svg.setAttribute("aria-label", "Tier 0, Tier 1, Tier 2 share bar");

  const w0 = Math.max(0, Math.round(t0Rate * 100));
  const w1 = Math.max(0, Math.round(t1Rate * 100));
  const w2 = Math.max(0, 100 - w0 - w1);

  const segments = [
    ["mix-t0", 0, w0],
    ["mix-t1", w0, w1],
    ["mix-t2", w0 + w1, w2],
  ];
  for (const [cls, x, w] of segments) {
    if (w <= 0) continue;
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("class", cls);
    rect.setAttribute("x", String(x));
    rect.setAttribute("y", "0");
    rect.setAttribute("width", String(w));
    rect.setAttribute("height", "10");
    svg.appendChild(rect);
  }
  return svg;
}

async function runBenchmark() {
  const btn = $("run-benchmark");
  btn.disabled = true;
  btn.textContent = "Running benchmark…";
  try {
    const data = await api("/api/cascade/benchmark", { seed: 29 });
    const b = data.benchmark;
    const d = data.distillation;

    const pct = (v) => `${(Number(v) * 100).toFixed(1)}%`;
    $("kpi-naive").textContent = `${pct(b.naive_attempt1_pass_rate)} → ${pct(b.naive_attempt3_pass_rate)}`;
    $("kpi-naive-note").textContent = `Stalled on retries · ${b.naive_violations} violations`;

    $("kpi-specialist").textContent = `${pct(b.specialist_attempt1_pass_rate)} → ${pct(b.specialist_attempt3_pass_rate)}`;
    $("kpi-specialist-note").textContent = `${b.specialist_violations} violations · exact ${pct(b.specialist_attempt3_exact_rate)}`;

    $("kpi-rescue").textContent = `+${pct(b.diagnostic_rescue_lift)}`;
    $("kpi-rescue-note").textContent = `${pct(b.diagnostic_rescue_attempt1_pass_rate)} → ${pct(b.diagnostic_rescue_attempt3_pass_rate)} (${b.diagnostic_rescue_violations} violations)`;

    $("kpi-shrink").textContent = `${pct(d.round0_tier2_rate)} → ${pct(d.final_tier2_rate)}`;
    $("kpi-shrink-note").textContent = `Monotonic: ${d.monotonic_tier2_shrinkage ? "yes" : "no"} · ${d.total_violations} violations`;

    const body = $("rounds-body");
    body.replaceChildren(
      ...data.rounds.map((r) => {
        const tr = document.createElement("tr");
        const cells = [
          `Round ${r.round}`,
          String(r.distilled_cases),
          `${pct(r.tier0_rate)} (${r.tier0_count})`,
          `${pct(r.tier1_rate)} (${r.tier1_count})`,
          `${pct(r.tier2_rate)} (${r.tier2_count})`,
          null,
          pct(r.accuracy),
          String(r.violations),
        ];
        cells.forEach((text, idx) => {
          const td = document.createElement("td");
          if (idx === 5) {
            td.appendChild(makeMixSvg(r.tier0_rate, r.tier1_rate, r.tier2_rate));
          } else {
            td.textContent = text;
          }
          tr.appendChild(td);
        });
        return tr;
      })
    );
  } catch (error) {
    $("kpi-shrink-note").textContent = `Benchmark error: ${error.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Round 0→3 Distillation & Retry Benchmark";
  }
}

async function compileEdge() {
  const btn = $("compile-edge");
  btn.disabled = true;
  try {
    const res = await api("/api/cascade/export", {
      target: $("export-target").value,
      include_patch_extractor: $("include-patch-extractor").checked,
    });
    lastExport = res;
    const badge = $("edge-size-badge");
    badge.classList.remove("neutral", "ok", "err");
    badge.classList.add(res.within_budget ? "ok" : "err");
    badge.textContent = `${res.bytes.toLocaleString()} / ${res.max_bytes.toLocaleString()} B`;

    $("edge-meta").textContent = `${res.filename} · ${res.bytes.toLocaleString()} bytes (${res.within_budget ? "within 50 KB budget" : "over budget"})`;
    $("edge-code").textContent = res.code;
    $("download-edge").disabled = false;
  } catch (error) {
    $("edge-meta").textContent = `Compile error: ${error.message}`;
  } finally {
    btn.disabled = false;
  }
}

function downloadEdge() {
  if (!lastExport) return;
  const blob = new Blob([lastExport.code], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = lastExport.filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function bindEvents() {
  $("preset").addEventListener("change", () => {
    loadPresetById($("preset").value);
    runSimulation();
  });

  $("reset-board").addEventListener("click", () => {
    if (currentPreset) {
      loadPresetById(currentPreset.id);
      runSimulation();
    }
  });

  $("patch-grid").addEventListener("click", (event) => {
    const cell = event.target.closest(".patch-cell");
    if (!cell) return;
    const r = Number(cell.dataset.row);
    const c = Number(cell.dataset.col);
    const cur = Number(currentPatch[r][c]) || 0;
    const next = cur < 0.35 ? 0.55 : cur < 0.75 ? 0.92 : 0.12;
    currentPatch[r][c] = next;
    patchEdited = true;
    cell.className = `patch-cell ${heatClass(next)}`;
    cell.title = `Row ${r}, Col ${c}: ${next.toFixed(2)}`;
    cell.setAttribute("aria-label", `Cell ${r},${c} load ${next.toFixed(2)}`);
    renderPatchSummary();
  });

  $("tier0_min_margin").addEventListener("input", () => {
    $("tier0_margin_val").textContent = Number($("tier0_min_margin").value).toFixed(2);
  });

  $("tier1_min_confidence").addEventListener("input", () => {
    $("tier1_conf_val").textContent = Number($("tier1_min_confidence").value).toFixed(2);
  });

  $("run-decision").addEventListener("click", runSimulation);
  $("run-benchmark").addEventListener("click", runBenchmark);
  $("compile-edge").addEventListener("click", compileEdge);
  $("download-edge").addEventListener("click", downloadEdge);
}

async function init() {
  bindEvents();
  try {
    catalog = await api("/api/cascade/presets");
    $("preset").replaceChildren(
      ...catalog.presets.map((p) => new Option(p.label, p.id))
    );
    if (catalog.default_settings) {
      $("tier0_min_margin").value = String(catalog.default_settings.tier0_min_margin);
      $("tier0_margin_val").textContent = Number(catalog.default_settings.tier0_min_margin).toFixed(2);
      $("tier1_min_confidence").value = String(catalog.default_settings.tier1_min_confidence);
      $("tier1_conf_val").textContent = Number(catalog.default_settings.tier1_min_confidence).toFixed(2);
      $("guard_enabled").checked = Boolean(catalog.default_settings.guard_enabled);
    }
    loadPresetById(catalog.presets[0].id);
    await runSimulation();
  } catch (error) {
    const vBox = $("verifier-detail");
    vBox.classList.add("failed");
    vBox.textContent = `Failed to load presets: ${error.message}`;
  }
}

init();
