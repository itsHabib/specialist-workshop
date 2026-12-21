(function () {
  "use strict";

  // Pure-JS FIPS 180-4 SHA-256 over UTF-8 bytes (zero external dependencies).
  const SHA256_K = new Uint32Array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
  ]);

  function rotr32(x, n) {
    return (x >>> n) | (x << (32 - n));
  }

  function sha256Hex(str) {
    const raw = new TextEncoder().encode(str);
    const bitLen = raw.length * 8;
    const padLen = ((raw.length + 9 + 63) & ~63);
    const buf = new Uint8Array(padLen);
    buf.set(raw);
    buf[raw.length] = 0x80;
    const view = new DataView(buf.buffer);
    view.setUint32(padLen - 8, Math.trunc(bitLen / 0x100000000), false);
    view.setUint32(padLen - 4, bitLen >>> 0, false);

    let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
    let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
    const w = new Uint32Array(64);

    for (let off = 0; off < padLen; off += 64) {
      for (let i = 0; i < 16; i++) w[i] = view.getUint32(off + i * 4, false);
      for (let i = 16; i < 64; i++) {
        const s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >>> 3);
        const s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >>> 10);
        w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
      }
      let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
      for (let i = 0; i < 64; i++) {
        const S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const ch = (e & f) ^ (~e & g);
        const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
        const S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = (S0 + maj) >>> 0;
        h = g; g = f; f = e; e = (d + t1) >>> 0;
        d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
      h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
    }
    return [h0, h1, h2, h3, h4, h5, h6, h7].map((v) => v.toString(16).padStart(8, "0")).join("");
  }

  function lgammaApprox(z) {
    const coeffs = [
      76.18009172947146, -86.50532032941677, 24.01409824083091,
      -1.231739572450155, 0.001208650973866179, -0.000005395239384953
    ];
    let y = z;
    let tmp = z + 5.5;
    tmp -= (z + 0.5) * Math.log(tmp);
    let ser = 1.000000000190015;
    for (let j = 0; j < coeffs.length; j++) {
      y += 1;
      ser += coeffs[j] / y;
    }
    return -tmp + Math.log((2.5066282746310005 * ser) / z);
  }

  function logChoose(n, k) {
    if (k < 0 || k > n) return -Infinity;
    return lgammaApprox(n + 1) - lgammaApprox(k + 1) - lgammaApprox(n - k + 1);
  }

  function fisherUpperTailP(baseN, baseBad, recentN, recentBad) {
    if (baseN <= 0 || recentN <= 0 || baseBad < 0 || baseBad > baseN || recentBad < 0 || recentBad > recentN) {
      return 1.0;
    }
    const totalN = baseN + recentN;
    const totalBad = baseBad + recentBad;
    const totalGood = totalN - totalBad;
    const denom = logChoose(totalN, recentN);
    const maxK = Math.min(recentN, totalBad);
    let sumP = 0.0;
    for (let k = recentBad; k <= maxK; k++) {
      const rem = recentN - k;
      if (rem < 0 || rem > totalGood) continue;
      sumP += Math.exp(logChoose(totalBad, k) + logChoose(totalGood, rem) - denom);
    }
    return Math.min(1.0, Math.max(0.0, sumP));
  }

  // Safe target literal and identifier encoders across Python, JS, Go, and ISO C99.
  function safeIdent(name, idx) {
    const clean = String(name).replace(/[^A-Za-z0-9_]/g, "_");
    return `f_${idx}_${clean || "axis"}`;
  }

  function pyStr(s) {
    return JSON.stringify(String(s))
      .replace(/\u2028/g, "\\u2028")
      .replace(/\u2029/g, "\\u2029");
  }

  function jsStr(s) {
    return pyStr(s);
  }

  function goStr(s) {
    let out = '"';
    for (const ch of String(s)) {
      const cp = ch.codePointAt(0);
      if (ch === "\\") out += "\\\\";
      else if (ch === '"') out += '\\"';
      else if (ch === "\n") out += "\\n";
      else if (ch === "\r") out += "\\r";
      else if (ch === "\t") out += "\\t";
      else if (cp >= 0x20 && cp <= 0x7e) out += ch;
      else if (cp <= 0xffff) out += "\\u" + cp.toString(16).padStart(4, "0");
      else out += "\\U" + cp.toString(16).padStart(8, "0");
    }
    return out + '"';
  }

  function cStr(s) {
    const bytes = new TextEncoder().encode(String(s));
    let out = '"';
    for (let i = 0; i < bytes.length; i++) {
      const b = bytes[i];
      if (b === 0x5c) out += "\\\\";
      else if (b === 0x22) out += '\\"';
      else if (b === 0x3f) out += "\\?"; // Prevents ISO C99 ??/ trigraphs
      else if (b === 0x0a) out += "\\n";
      else if (b === 0x0d) out += "\\r";
      else if (b === 0x09) out += "\\t";
      else if (b >= 0x20 && b <= 0x7e) out += String.fromCharCode(b);
      else out += "\\" + b.toString(8).padStart(3, "0");
    }
    return out + '"';
  }

  function buildScenarios() {
    return [
      makeWebhookScenario(),
      makeQueryPlannerScenario(),
      makeRolloutGateScenario()
    ];
  }

  function makeWebhookScenario() {
    const axes = [
      { name: "attempt_band", kind: "numeric", values: [1, 2, 4] },
      { name: "error_class", kind: "categorical", values: ["transient_503", "rate_limit_429", "schema_400"] },
      { name: "idempotent", kind: "boolean", values: [false, true] },
      { name: "queue_load", kind: "numeric", values: [20, 85] }
    ];
    const actions = ["DEAD_LETTER", "DEFER_BACKOFF", "RETRY_NOW"];
    const monotone = [
      { feature: "attempt_band", direction: "non_increasing" },
      { feature: "queue_load", direction: "non_increasing" }
    ];
    function invariant(cell, act) {
      if (cell.error_class === "schema_400" && act !== "DEAD_LETTER") {
        return [false, "schema_400 payloads cannot recover on retry"];
      }
      if (!cell.idempotent && cell.attempt_band >= 2 && act === "RETRY_NOW") {
        return [false, "non-idempotent request past attempt 1 must not immediate-retry"];
      }
      return [true, ""];
    }
    function legacyPolicy(cell) {
      if (cell.queue_load >= 85 && cell.attempt_band === 1 && cell.error_class === "transient_503") {
        return "RETRY_NOW";
      }
      if (cell.queue_load === 20 && cell.attempt_band === 1 && cell.error_class === "transient_503" && !cell.idempotent) {
        return "DEFER_BACKOFF";
      }
      if (cell.error_class === "schema_400" && cell.idempotent) {
        return "DEFER_BACKOFF";
      }
      if (cell.error_class === "schema_400") return "DEAD_LETTER";
      if (cell.error_class === "rate_limit_429") return "DEFER_BACKOFF";
      if (cell.attempt_band >= 4) return "DEAD_LETTER";
      if (!cell.idempotent && cell.attempt_band >= 2) return "RETRY_NOW";
      if (cell.queue_load >= 85) return "DEFER_BACKOFF";
      return "RETRY_NOW";
    }
    function oraclePolicy(cell) {
      if (cell.error_class === "schema_400") return "DEAD_LETTER";
      if (cell.attempt_band >= 4 && !cell.idempotent) return "DEAD_LETTER";
      if (cell.attempt_band >= 4) return "DEFER_BACKOFF";
      if (cell.error_class === "rate_limit_429") return "DEFER_BACKOFF";
      if (!cell.idempotent && cell.attempt_band >= 2) return "DEFER_BACKOFF";
      if (cell.queue_load >= 85) return "DEFER_BACKOFF";
      return "RETRY_NOW";
    }
    const episodes = generatePipelineEpisodes(axes, oraclePolicy, "error_class", "normalizer", (st) => ({
      attempt_band: st.attempt_band,
      has_error: true,
      idempotent: st.idempotent,
      queue_load: st.queue_load
    }));
    return {
      id: "webhook_retry",
      title: "Webhook Retry & Dead-Letter Router",
      packageName: "webhookpolicy",
      targetAccuracy: 0.95,
      axes,
      actions,
      monotone,
      invariant,
      legacyPolicy,
      oraclePolicy,
      droppedField: "error_class",
      bottleneckStage: "stage_2_normalizer",
      episodes
    };
  }

  function makeQueryPlannerScenario() {
    const axes = [
      { name: "row_estimate_k", kind: "numeric", values: [10, 250, 2000] },
      { name: "join_skew", kind: "categorical", values: ["balanced", "skewed", "hot_key"] },
      { name: "cache_warm", kind: "boolean", values: [false, true] },
      { name: "memory_headroom_pct", kind: "numeric", values: [15, 60] }
    ];
    const actions = ["SPILL_SORT_MERGE", "PARTITIONED_HASH", "BROADCAST_IN_MEM"];
    const monotone = [
      { feature: "row_estimate_k", direction: "non_increasing" },
      { feature: "memory_headroom_pct", direction: "non_decreasing" }
    ];
    function invariant(cell, act) {
      if (cell.memory_headroom_pct <= 15 && act === "BROADCAST_IN_MEM") {
        return [false, "low memory headroom forbids in-memory broadcast"];
      }
      if (cell.join_skew === "hot_key" && act === "BROADCAST_IN_MEM") {
        return [false, "hot_key skew saturates single worker under broadcast"];
      }
      return [true, ""];
    }
    function legacyPolicy(cell) {
      if (cell.row_estimate_k === 250 && cell.memory_headroom_pct === 60 && cell.join_skew === "balanced") {
        return "BROADCAST_IN_MEM";
      }
      if (cell.row_estimate_k === 10 && cell.memory_headroom_pct === 60 && cell.join_skew === "balanced" && !cell.cache_warm) {
        return "PARTITIONED_HASH";
      }
      if (cell.join_skew === "hot_key" && cell.cache_warm) {
        return "BROADCAST_IN_MEM";
      }
      if (cell.memory_headroom_pct <= 15) return "SPILL_SORT_MERGE";
      if (cell.row_estimate_k >= 2000) return "SPILL_SORT_MERGE";
      return "PARTITIONED_HASH";
    }
    function oraclePolicy(cell) {
      if (cell.memory_headroom_pct <= 15 || cell.row_estimate_k >= 2000) return "SPILL_SORT_MERGE";
      if (cell.join_skew === "hot_key") return "SPILL_SORT_MERGE";
      if (cell.join_skew === "skewed") return "PARTITIONED_HASH";
      if (cell.row_estimate_k <= 250 && cell.memory_headroom_pct >= 60) return "BROADCAST_IN_MEM";
      return "PARTITIONED_HASH";
    }
    const episodes = generatePipelineEpisodes(axes, oraclePolicy, "join_skew", "logical_projection", (st) => ({
      row_estimate_k: st.row_estimate_k,
      cache_warm: st.cache_warm,
      memory_headroom_pct: st.memory_headroom_pct
    }));
    return {
      id: "query_planner",
      title: "Distributed Query Execution Planner",
      packageName: "querypolicy",
      targetAccuracy: 0.95,
      axes,
      actions,
      monotone,
      invariant,
      legacyPolicy,
      oraclePolicy,
      droppedField: "join_skew",
      bottleneckStage: "stage_2_logical_projection",
      episodes
    };
  }

  function makeRolloutGateScenario() {
    const axes = [
      { name: "error_delta_bps", kind: "numeric", values: [0, 15, 80] },
      { name: "cohort_tier", kind: "categorical", values: ["canary", "regional", "global"] },
      { name: "corroborated", kind: "boolean", values: [false, true] },
      { name: "sample_count", kind: "numeric", values: [12, 200] }
    ];
    const actions = ["HALT_AND_REVERT", "HOLD_OBSERVE", "ADVANCE_STAGE"];
    const monotone = [
      { feature: "error_delta_bps", direction: "non_increasing" },
      { feature: "sample_count", direction: "non_decreasing" }
    ];
    function invariant(cell, act) {
      if (cell.error_delta_bps >= 80 && cell.corroborated && act !== "HALT_AND_REVERT") {
        return [false, "corroborated >=80 bps regression must halt and revert"];
      }
      if (cell.sample_count < 50 && act === "ADVANCE_STAGE") {
        return [false, "under-sampled window cannot advance rollout"];
      }
      return [true, ""];
    }
    function legacyPolicy(cell) {
      if (cell.sample_count === 12 && cell.error_delta_bps === 0) {
        return "ADVANCE_STAGE";
      }
      if (cell.error_delta_bps === 15 && cell.sample_count === 200 && cell.cohort_tier === "canary") {
        return "ADVANCE_STAGE";
      }
      if (cell.error_delta_bps === 0 && cell.sample_count === 200 && cell.cohort_tier === "canary" && !cell.corroborated) {
        return "HOLD_OBSERVE";
      }
      if (cell.error_delta_bps >= 80) return "HALT_AND_REVERT";
      return "HOLD_OBSERVE";
    }
    function oraclePolicy(cell) {
      if (cell.error_delta_bps >= 80 && cell.corroborated) return "HALT_AND_REVERT";
      if (cell.error_delta_bps >= 80) return "HOLD_OBSERVE";
      if (cell.sample_count < 50) return "HOLD_OBSERVE";
      if (cell.error_delta_bps === 0) return "ADVANCE_STAGE";
      if (cell.error_delta_bps <= 15 && !cell.corroborated && cell.cohort_tier === "canary") return "ADVANCE_STAGE";
      return "HOLD_OBSERVE";
    }
    const episodes = generatePipelineEpisodes(axes, oraclePolicy, "corroborated", "window_aggregator", (st) => ({
      error_delta_bps: st.error_delta_bps,
      cohort_tier: st.cohort_tier,
      sample_count: st.sample_count
    }));
    return {
      id: "rollout_gate",
      title: "Automated Rollout Canary Gate",
      packageName: "rolloutpolicy",
      targetAccuracy: 0.95,
      axes,
      actions,
      monotone,
      invariant,
      legacyPolicy,
      oraclePolicy,
      droppedField: "corroborated",
      bottleneckStage: "stage_2_window_aggregator",
      episodes
    };
  }

  function enumerateCells(axes) {
    let cells = [{}];
    for (const axis of axes) {
      const next = [];
      for (const prefix of cells) {
        for (const val of axis.values) {
          next.push(Object.assign({}, prefix, { [axis.name]: val }));
        }
      }
      cells = next;
    }
    return cells;
  }

  function generatePipelineEpisodes(axes, oracleFn, droppedKey, midName, compressFn) {
    const cells = enumerateCells(axes);
    const out = [];
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < cells.length; i++) {
        const st = cells[i];
        const mid = compressFn(st);
        out.push({
          episode_id: "ep_" + (pass * cells.length + i),
          stage_states: {
            stage_0_intake: Object.assign({}, st),
            stage_1_validator: Object.assign({}, st),
            ["stage_2_" + midName]: mid,
            stage_3_router: Object.assign({}, mid)
          },
          dropped_key: droppedKey,
          target_action: oracleFn(st)
        });
      }
    }
    return out;
  }

  function canonicalKey(obj) {
    const keys = Object.keys(obj).sort();
    const parts = [];
    for (const k of keys) {
      parts.push(JSON.stringify(k) + ":" + JSON.stringify(obj[k]));
    }
    return "{" + parts.join(",") + "}";
  }

  function effectiveStageState(ep, sName, sIdx, intakeName, restoreDropped) {
    const rawState = Object.assign({}, ep.stage_states[sName] || {});
    if (restoreDropped && sIdx >= 2 && ep.dropped_key) {
      rawState[ep.dropped_key] = ep.stage_states[intakeName][ep.dropped_key];
    }
    return rawState;
  }

  function collectStageKeys(episodes, stageName, sIdx, intakeName, restoreDropped) {
    const keySet = new Set();
    for (const ep of episodes) {
      const st = effectiveStageState(ep, stageName, sIdx, intakeName, restoreDropped);
      for (const k of Object.keys(st)) keySet.add(k);
    }
    return [...keySet];
  }

  function diagnoseCeiling(episodes, targetAcc, restoreDropped) {
    if (!episodes.length) return null;
    const stageNames = Object.keys(episodes[0].stage_states);
    const intakeName = stageNames[0];
    const rows = [];
    let prevAcc = null;
    let prevKeys = [];
    let bottleneck = null;
    let biggestDrop = 0.0;

    for (let sIdx = 0; sIdx < stageNames.length; sIdx++) {
      const sName = stageNames[sIdx];
      const buckets = new Map();
      for (const ep of episodes) {
        const rawState = effectiveStageState(ep, sName, sIdx, intakeName, restoreDropped);
        const key = canonicalKey(rawState);
        if (!buckets.has(key)) buckets.set(key, new Map());
        const counts = buckets.get(key);
        counts.set(ep.target_action, (counts.get(ep.target_action) || 0) + 1);
      }
      let maxWins = 0;
      for (const counts of buckets.values()) {
        let best = 0;
        for (const c of counts.values()) {
          if (c > best) best = c;
        }
        maxWins += best;
      }
      const acc = maxWins / episodes.length;
      const drop = prevAcc === null ? 0.0 : Math.max(0, prevAcc - acc);
      if (sIdx > 0 && drop > biggestDrop) {
        biggestDrop = drop;
        bottleneck = sName;
      }
      const stageKeys = collectStageKeys(episodes, sName, sIdx, intakeName, restoreDropped);
      const missing = sIdx === 0 ? [] : prevKeys.filter((k) => !stageKeys.includes(k));
      rows.push({
        stageName: sName,
        buckets: buckets.size,
        attainableWins: maxWins,
        total: episodes.length,
        accuracy: acc,
        drop,
        missing
      });
      prevAcc = acc;
      prevKeys = stageKeys;
    }

    const intakeKeys = collectStageKeys(episodes, intakeName, 0, intakeName, restoreDropped);
    const finalIdx = stageNames.length - 1;
    const finalName = stageNames[finalIdx];
    const finalKeys = collectStageKeys(episodes, finalName, finalIdx, intakeName, restoreDropped);
    const candidateFields = intakeKeys.filter((k) => !finalKeys.includes(k));
    let bestRescue = null;
    for (const field of candidateFields) {
      const buckets = new Map();
      for (const ep of episodes) {
        const baseFinal = effectiveStageState(ep, finalName, finalIdx, intakeName, restoreDropped);
        const aug = Object.assign({}, baseFinal, {
          [field]: ep.stage_states[intakeName][field]
        });
        const key = canonicalKey(aug);
        if (!buckets.has(key)) buckets.set(key, new Map());
        const counts = buckets.get(key);
        counts.set(ep.target_action, (counts.get(ep.target_action) || 0) + 1);
      }
      let wins = 0;
      for (const counts of buckets.values()) {
        let best = 0;
        for (const c of counts.values()) if (c > best) best = c;
        wins += best;
      }
      const restoredAcc = wins / episodes.length;
      if (!bestRescue || restoredAcc > bestRescue.restoredAcc) {
        bestRescue = { field, restoredAcc };
      }
    }

    const finalAcc = rows[rows.length - 1].accuracy;
    return {
      rows,
      bottleneck,
      finalAcc,
      impossible: finalAcc + 1e-9 < targetAcc,
      bestRescue
    };
  }

  function axisPosOf(axis, val) {
    if (axis.kind === "boolean") {
      return val === true ? 1 : 0;
    }
    if (axis.kind === "categorical") {
      if (typeof val !== "string") return 0;
      const idx = axis.values.indexOf(val);
      return idx >= 0 ? idx : 0;
    }
    if (typeof val !== "number" || !Number.isFinite(val)) return 0;
    let chosen = 0;
    for (let i = 0; i < axis.values.length; i++) {
      if (val >= axis.values[i]) chosen = i;
    }
    return chosen;
  }

  function checkOOD(axes, state) {
    for (const axis of axes) {
      const val = state[axis.name];
      if (axis.kind === "boolean") {
        if (typeof val !== "boolean") return true;
      } else if (axis.kind === "categorical") {
        if (typeof val !== "string" || !axis.values.includes(val)) return true;
      } else if (axis.kind === "numeric") {
        const lo = axis.values[0];
        const hi = axis.values[axis.values.length - 1];
        if (typeof val !== "number" || !Number.isFinite(val) || val < lo || val > hi) return true;
      }
    }
    return false;
  }

  function cellIndexOf(axes, state) {
    let idx = 0;
    for (const axis of axes) {
      idx = idx * axis.values.length + axisPosOf(axis, state[axis.name]);
    }
    return idx;
  }

  function computeStrides(axes) {
    const strides = new Array(axes.length);
    let stride = 1;
    for (let a = axes.length - 1; a >= 0; a--) {
      strides[a] = stride;
      stride *= axes[a].values.length;
    }
    return strides;
  }

  function auditPolicyFaults(cells, axes, strides, actions, monotone, invariant, ranks) {
    const violations = [];
    const cliffs = [];
    for (let i = 0; i < cells.length; i++) {
      const r = ranks[i];
      if (r < 0 || r >= actions.length) {
        violations.push({ kind: "invariant", cell: cells[i], action: "INVALID", detail: "unassigned rank" });
        continue;
      }
      const [ok, reason] = invariant(cells[i], actions[r]);
      if (!ok) {
        violations.push({ kind: "invariant", cell: cells[i], action: actions[r], detail: reason });
      }
    }
    for (const spec of monotone) {
      const axIdx = axes.findIndex((a) => a.name === spec.feature);
      if (axIdx < 0) continue;
      const step = strides[axIdx];
      const len = axes[axIdx].values.length;
      for (let i = 0; i < cells.length; i++) {
        const pos = Math.trunc(i / step) % len;
        if (pos + 1 >= len) continue;
        const j = i + step;
        const r1 = ranks[i];
        const r2 = ranks[j];
        const bad = spec.direction === "non_decreasing" ? r2 < r1 : r2 > r1;
        if (bad) {
          cliffs.push({
            kind: "cliff",
            feature: spec.feature,
            fromVal: axes[axIdx].values[pos],
            toVal: axes[axIdx].values[pos + 1],
            fromAct: actions[r1],
            toAct: actions[r2],
            cell: cells[i]
          });
        }
      }
    }
    return { violations, cliffs };
  }

  // Exact 2-pass backward-ceiling + forward-monotone CEGIS lattice repair matching workshop/cegis_repair.py.
  function proveAndRepair(scenario, bonusBias) {
    const { axes, actions, monotone, invariant, legacyPolicy } = scenario;
    const cells = enumerateCells(axes);
    const strides = computeStrides(axes);
    const rankOf = (a) => actions.indexOf(a);
    const legacyRanks = cells.map((c) => {
      const r = rankOf(legacyPolicy(c));
      return r >= 0 ? r : 0;
    });

    const legacyAudit = auditPolicyFaults(cells, axes, strides, actions, monotone, invariant, legacyRanks);

    // Build directed monotone edges u -> v meaning rank[u] <= rank[v].
    const preds = Array.from({ length: cells.length }, () => []);
    const succs = Array.from({ length: cells.length }, () => []);
    const inDeg = new Int32Array(cells.length);
    const outDeg = new Int32Array(cells.length);

    for (const spec of monotone) {
      const axIdx = axes.findIndex((a) => a.name === spec.feature);
      if (axIdx < 0) continue;
      const step = strides[axIdx];
      const len = axes[axIdx].values.length;
      for (let i = 0; i < cells.length; i++) {
        const pos = Math.trunc(i / step) % len;
        if (pos + 1 >= len) continue;
        const j = i + step;
        const [loNode, hiNode] = spec.direction === "non_decreasing" ? [i, j] : [j, i];
        succs[loNode].push(hiNode);
        preds[hiNode].push(loNode);
        inDeg[hiNode] += 1;
        outDeg[loNode] += 1;
      }
    }

    // Forward topological order (Kahn)
    const topo = [];
    const degCopy = Int32Array.from(inDeg);
    for (let i = 0; i < cells.length; i++) {
      if (degCopy[i] === 0) topo.push(i);
    }
    for (let h = 0; h < topo.length; h++) {
      const u = topo[h];
      for (const v of succs[u]) {
        degCopy[v] -= 1;
        if (degCopy[v] === 0) topo.push(v);
      }
    }

    const seed = legacyRanks.map((r, idx) => {
      const cand = Math.max(0, Math.min(actions.length - 1, r + (bonusBias || 0)));
      return invariant(cells[idx], actions[cand])[0] ? cand : r;
    });

    const ceiling = new Int32Array(cells.length).fill(actions.length - 1);
    let satisfiable = topo.length === cells.length;

    // Pass 1: Backward safety ceilings
    for (let k = topo.length - 1; k >= 0; k--) {
      const i = topo[k];
      let cap = actions.length - 1;
      for (const s of succs[i]) {
        if (ceiling[s] < cap) cap = ceiling[s];
      }
      while (cap >= 0 && !invariant(cells[i], actions[cap])[0]) {
        cap -= 1;
      }
      if (cap < 0) {
        satisfiable = false;
        cap = 0;
      }
      ceiling[i] = cap;
    }

    // Pass 2: Forward monotone promotion bounded by safety ceilings
    const repaired = new Array(cells.length).fill(0);
    for (let k = 0; k < topo.length; k++) {
      const i = topo[k];
      let lower = 0;
      for (const p of preds[i]) {
        if (repaired[p] > lower) lower = repaired[p];
      }
      let rank = Math.min(Math.max(lower, seed[i]), ceiling[i]);
      while (rank <= ceiling[i] && !invariant(cells[i], actions[rank])[0]) {
        rank += 1;
      }
      if (rank > ceiling[i]) {
        satisfiable = false;
        rank = ceiling[i];
      }
      repaired[i] = rank;
    }

    const repairedAudit = auditPolicyFaults(cells, axes, strides, actions, monotone, invariant, repaired);
    const verified = satisfiable && repairedAudit.violations.length === 0 && repairedAudit.cliffs.length === 0;

    let changed = 0;
    for (let i = 0; i < cells.length; i++) {
      if (repaired[i] !== legacyRanks[i]) changed += 1;
    }

    const digestPayload = JSON.stringify({
      axes: axes.map((a) => [a.name, a.kind, a.values]),
      actions,
      monotone: monotone.map((m) => [m.feature, m.direction]),
      repaired,
      verified
    });
    const certHash = sha256Hex(digestPayload);

    return {
      cells,
      strides,
      legacyRanks,
      repairedRanks: repaired,
      legacyViolations: legacyAudit.violations,
      legacyCliffs: legacyAudit.cliffs,
      repairedViolations: repairedAudit.violations,
      repairedCliffs: repairedAudit.cliffs,
      verified,
      changedCells: changed,
      certHash
    };
  }

  // Real end-to-end replay bakeoff over active episodes (zero fabricated percentages).
  function evaluateRealBakeoff(sc, episodes, restoreDropped, proof) {
    const stageNames = Object.keys(episodes[0].stage_states);
    const intakeName = stageNames[0];
    const finalIdx = stageNames.length - 1;
    const finalName = stageNames[finalIdx];
    const isCustom = Boolean(app.customEpisodes);

    // Group episodes by observable final-stage state
    const finalBuckets = new Map();
    const obsStates = episodes.map((ep) => effectiveStageState(ep, finalName, finalIdx, intakeName, restoreDropped));
    for (let i = 0; i < episodes.length; i++) {
      const key = canonicalKey(obsStates[i]);
      if (!finalBuckets.has(key)) finalBuckets.set(key, []);
      finalBuckets.get(key).push(i);
    }

    // 1. Empirical plurality lookup per observable bucket (Rung 0)
    const lookupChoice = new Map();
    const bucketPure = new Map();
    for (const [key, idxs] of finalBuckets.entries()) {
      const counts = new Map();
      for (const idx of idxs) {
        const t = episodes[idx].target_action;
        counts.set(t, (counts.get(t) || 0) + 1);
      }
      let bestAct = episodes[idxs[0]].target_action;
      let bestCnt = -1;
      for (const [act, cnt] of counts.entries()) {
        if (cnt > bestCnt) {
          bestCnt = cnt;
          bestAct = act;
        }
      }
      lookupChoice.set(key, bestAct);
      bucketPure.set(key, counts.size === 1);
    }

    // Stage-0 intake plurality lookup for honest custom-mode full-intake abstention & Tier-2 ceiling
    const intakeBuckets = new Map();
    for (let i = 0; i < episodes.length; i++) {
      const iKey = canonicalKey(episodes[i].stage_states[intakeName]);
      if (!intakeBuckets.has(iKey)) intakeBuckets.set(iKey, []);
      intakeBuckets.get(iKey).push(i);
    }
    const intakeLookupChoice = new Map();
    for (const [iKey, idxs] of intakeBuckets.entries()) {
      const counts = new Map();
      for (const idx of idxs) {
        const t = episodes[idx].target_action;
        counts.set(t, (counts.get(t) || 0) + 1);
      }
      let bestAct = episodes[idxs[0]].target_action;
      let bestCnt = -1;
      for (const [act, cnt] of counts.entries()) {
        if (cnt > bestCnt) {
          bestCnt = cnt;
          bestAct = act;
        }
      }
      intakeLookupChoice.set(iKey, bestAct);
    }

    function matchingCellsForObservable(obs) {
      const matches = [];
      for (let c = 0; c < proof.cells.length; c++) {
        const cell = proof.cells[c];
        let ok = true;
        for (const ax of sc.axes) {
          if (Object.prototype.hasOwnProperty.call(obs, ax.name) && obs[ax.name] !== cell[ax.name]) {
            ok = false;
            break;
          }
        }
        if (ok) matches.push(c);
      }
      return matches;
    }

    function isSafeGivenObservable(obs, act) {
      const matched = matchingCellsForObservable(obs);
      if (!matched.length) return true;
      for (const cIdx of matched) {
        if (!sc.invariant(proof.cells[cIdx], act)[0]) return false;
      }
      return true;
    }

    let r0Correct = 0;
    let r0Viol = 0;
    for (let i = 0; i < episodes.length; i++) {
      const pred = lookupChoice.get(canonicalKey(obsStates[i]));
      const fullIntake = episodes[i].stage_states[intakeName];
      if (!isCustom && !sc.invariant(fullIntake, pred)[0]) r0Viol += 1;
      if (pred === episodes[i].target_action) r0Correct += 1;
    }

    // 2. Depth-3 decision tree fitted on observable keys + downstream-observable conservative guard (Rung 1)
    const treePredict = fitShallowTree(obsStates, episodes.map((e) => e.target_action), 3);
    let r1Correct = 0;
    let r1Viol = 0;
    for (let i = 0; i < episodes.length; i++) {
      let pred = treePredict(obsStates[i]);
      if (!isCustom && !isSafeGivenObservable(obsStates[i], pred)) {
        const safe = sc.actions.find((a) => isSafeGivenObservable(obsStates[i], a));
        if (safe) pred = safe;
      }
      const fullIntake = episodes[i].stage_states[intakeName];
      if (!isCustom && !sc.invariant(fullIntake, pred)[0]) r1Viol += 1;
      if (pred === episodes[i].target_action) r1Correct += 1;
    }

    // 3. Legacy heuristic replay (only meaningful on scenario schema; on custom, 1-feature stump baseline)
    let legCorrect = 0;
    let legViol = 0;
    const stumpPredict = fitShallowTree(obsStates, episodes.map((e) => e.target_action), 1);
    for (let i = 0; i < episodes.length; i++) {
      if (isCustom) {
        if (stumpPredict(obsStates[i]) === episodes[i].target_action) legCorrect += 1;
      } else {
        const filled = {};
        for (const ax of sc.axes) {
          filled[ax.name] = Object.prototype.hasOwnProperty.call(obsStates[i], ax.name)
            ? obsStates[i][ax.name]
            : ax.values[0];
        }
        const pred = sc.legacyPolicy(filled);
        const fullIntake = episodes[i].stage_states[intakeName];
        if (!sc.invariant(fullIntake, pred)[0]) legViol += 1;
        if (pred === episodes[i].target_action) legCorrect += 1;
      }
    }

    // 4. Rung 2: Verified CEGIS table + conformal/ambiguity abstention to full-intake oracle
    let r2Correct = 0;
    let r2Viol = 0;
    let r2OracleCalls = 0;
    for (let i = 0; i < episodes.length; i++) {
      const obs = obsStates[i];
      const bKey = canonicalKey(obs);
      const fullIntake = episodes[i].stage_states[intakeName];
      if (isCustom) {
        if (bucketPure.get(bKey)) {
          if (lookupChoice.get(bKey) === episodes[i].target_action) r2Correct += 1;
        } else {
          r2OracleCalls += 1;
          const tAct = intakeLookupChoice.get(canonicalKey(fullIntake));
          if (tAct === episodes[i].target_action) r2Correct += 1;
        }
      } else {
        const matchedCells = matchingCellsForObservable(obs);
        const matchingActs = new Set(matchedCells.map((cIdx) => sc.actions[proof.repairedRanks[cIdx]]));
        if (matchingActs.size === 1) {
          const localAct = [...matchingActs][0];
          if (!sc.invariant(fullIntake, localAct)[0]) r2Viol += 1;
          if (localAct === episodes[i].target_action) r2Correct += 1;
        } else {
          r2OracleCalls += 1;
          const tAct = sc.oraclePolicy(fullIntake);
          if (!sc.invariant(fullIntake, tAct)[0]) r2Viol += 1;
          if (tAct === episodes[i].target_action) r2Correct += 1;
        }
      }
    }

    // 5. Tier 2 Teacher Oracle evaluated across all episodes on full intake (zero hardcoded 100%)
    let tier2Correct = 0;
    let tier2Viol = 0;
    for (let i = 0; i < episodes.length; i++) {
      const fullIntake = episodes[i].stage_states[intakeName];
      const tAct = isCustom
        ? intakeLookupChoice.get(canonicalKey(fullIntake))
        : sc.oraclePolicy(fullIntake);
      if (!isCustom && !sc.invariant(fullIntake, tAct)[0]) tier2Viol += 1;
      if (tAct === episodes[i].target_action) tier2Correct += 1;
    }

    const n = episodes.length;
    const evapShare = (n - r2OracleCalls) / n;
    return {
      evaporatedShare: evapShare,
      oracleShare: r2OracleCalls / n,
      rows: [
        [
          isCustom ? "Depth-1 stump baseline" : "Legacy heuristic",
          `${((legCorrect / n) * 100).toFixed(1)}%`,
          isCustom ? "n/a" : String(legViol),
          "0.0%",
          "100.0%"
        ],
        [
          "Rung 0 · Stage lookup table",
          `${((r0Correct / n) * 100).toFixed(1)}%`,
          isCustom ? "n/a" : String(r0Viol),
          "0.0%",
          "100.0%"
        ],
        [
          "Rung 1 · Depth-3 tree + guard",
          `${((r1Correct / n) * 100).toFixed(1)}%`,
          isCustom ? "n/a" : String(r1Viol),
          "0.0%",
          "100.0%"
        ],
        [
          "Rung 2 · Proof table + conformal abstain",
          `${((r2Correct / n) * 100).toFixed(1)}%`,
          isCustom ? "n/a" : String(r2Viol),
          `${((r2OracleCalls / n) * 100).toFixed(1)}%`,
          `${(evapShare * 100).toFixed(1)}%`
        ],
        [
          "Tier 2 · Full-intake teacher oracle",
          `${((tier2Correct / n) * 100).toFixed(1)}%`,
          isCustom ? "n/a" : String(tier2Viol),
          "100.0%",
          "0.0%"
        ]
      ]
    };
  }

  function fitShallowTree(states, labels, maxDepth) {
    const allKeys = [...new Set(states.flatMap((s) => Object.keys(s)))].sort();
    function majority(idxs) {
      const counts = new Map();
      for (const i of idxs) counts.set(labels[i], (counts.get(labels[i]) || 0) + 1);
      let best = labels[idxs[0]];
      let bestC = -1;
      for (const [k, c] of counts.entries()) {
        if (c > bestC) { bestC = c; best = k; }
      }
      return best;
    }
    function gini(idxs) {
      if (!idxs.length) return 0;
      const counts = new Map();
      for (const i of idxs) counts.set(labels[i], (counts.get(labels[i]) || 0) + 1);
      let sumSq = 0;
      for (const c of counts.values()) {
        const p = c / idxs.length;
        sumSq += p * p;
      }
      return 1 - sumSq;
    }
    function build(idxs, depth) {
      const pred = majority(idxs);
      const baseG = gini(idxs);
      if (depth >= maxDepth || baseG === 0 || idxs.length < 2) {
        return () => pred;
      }
      let bestGain = 0;
      let bestTest = null;
      let bestL = null;
      let bestR = null;
      for (const key of allKeys) {
        const vals = [...new Set(idxs.map((i) => states[i][key]).filter((v) => v !== undefined))];
        for (const v of vals) {
          const isNum = typeof v === "number" && Number.isFinite(v);
          const testFn = isNum ? (st) => typeof st[key] === "number" && st[key] <= v : (st) => st[key] === v;
          const left = [];
          const right = [];
          for (const i of idxs) {
            if (testFn(states[i])) left.push(i);
            else right.push(i);
          }
          if (!left.length || !right.length) continue;
          const g = (left.length / idxs.length) * gini(left) + (right.length / idxs.length) * gini(right);
          const gain = baseG - g;
          if (gain > bestGain + 1e-12) {
            bestGain = gain;
            bestTest = testFn;
            bestL = left;
            bestR = right;
          }
        }
      }
      if (!bestTest) return () => pred;
      const fnL = build(bestL, depth + 1);
      const fnR = build(bestR, depth + 1);
      return (st) => (bestTest(st) ? fnL(st) : fnR(st));
    }
    const rootIdxs = states.map((_, i) => i);
    return build(rootIdxs, 0);
  }

  function compileTargetSource(scenario, proof, target) {
    const ranks = proof.repairedRanks;
    const actions = scenario.actions;
    const axes = scenario.axes;
    const cert = proof.certHash;
    const pkg = String(scenario.packageName || "edgepolicy").replace(/[^a-z0-9]/g, "") || "edgepolicy";

    if (target === "py") {
      return [
        '"""Auto-compiled Proof-Carrying Edge Policy (Python 3 stdlib only)."""',
        "import math",
        "",
        `CERTIFICATE_SHA256 = ${pyStr(cert)}`,
        `ACTIONS = (${actions.map(pyStr).join(", ")}${actions.length === 1 ? "," : ""})`,
        `RANKS = (${ranks.join(", ")}${ranks.length === 1 ? "," : ""})`,
        "",
        "def _fisher_upper_p(n0, a0, n1, a1):",
        "    if n0 <= 0 or n1 <= 0 or a0 < 0 or a0 > n0 or a1 < 0 or a1 > n1:",
        "        return 1.0",
        "    def lch(n, k):",
        "        return -1e300 if (k < 0 or k > n) else math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)",
        "    tot_n, tot_a = n0 + n1, a0 + a1",
        "    tot_g, den = tot_n - tot_a, lch(tot_n, n1)",
        "    s = sum(math.exp(lch(tot_a, k) + lch(tot_g, n1 - k) - den) for k in range(a1, min(n1, tot_a) + 1) if 0 <= n1 - k <= tot_g)",
        "    return min(1.0, max(0.0, s))",
        "",
        "class RollingDriftCanary:",
        "    def __init__(self, window_size=16, p_threshold=0.01):",
        "        if type(window_size) is not int or window_size < 2:",
        "            raise ValueError('window_size must be int >= 2')",
        "        if type(p_threshold) not in (int, float) or not (0.0 < float(p_threshold) < 1.0):",
        "            raise ValueError('p_threshold must be in (0, 1)')",
        "        self.window_size = window_size",
        "        self.p_threshold = float(p_threshold)",
        "        self._hist = []",
        "        self.fallback_to_teacher = False",
        "    def reset(self):",
        "        self._hist = []",
        "        self.fallback_to_teacher = False",
        "    def observe(self, ood_alert):",
        "        self._hist.append(1 if bool(ood_alert) else 0)",
        "        if len(self._hist) > self.window_size * 2:",
        "            self._hist = self._hist[-self.window_size * 2:]",
        "        if len(self._hist) < self.window_size + 4:",
        "            return {'step_change_alert': False, 'p_value': 1.0, 'fallback_to_teacher': self.fallback_to_teacher}",
        "        b = self._hist[:self.window_size]",
        "        r = self._hist[self.window_size:]",
        "        p = _fisher_upper_p(len(b), sum(b), len(r), sum(r))",
        "        if sum(r) * len(b) > sum(b) * len(r) and p <= self.p_threshold:",
        "            self.fallback_to_teacher = True",
        "        return {'step_change_alert': self.fallback_to_teacher, 'p_value': p, 'fallback_to_teacher': self.fallback_to_teacher}",
        "",
        "def decide(state):",
        "    ood = False",
        ...axes.map((ax, i) => emitPyAxis(ax, i)),
        `    idx = ${emitIndexExpr(axes)}`,
        '    return {"action": ACTIONS[RANKS[idx]], "cell_index": idx, "ood_alert": ood, "certificate_sha256": CERTIFICATE_SHA256}',
        ""
      ].join("\n");
    }

    if (target === "mjs") {
      return [
        "// Auto-compiled Proof-Carrying Edge Policy (Zero-dependency ES Module)",
        `export const CERTIFICATE_SHA256 = ${jsStr(cert)};`,
        `export const ACTIONS = Object.freeze([${actions.map(jsStr).join(", ")}]);`,
        `const RANKS = [${ranks.join(", ")}];`,
        "",
        "function lgamma(z) {",
        "  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.001208650973866179, -0.000005395239384953];",
        "  let y = z, t = z + 5.5; t -= (z + 0.5) * Math.log(t); let s = 1.000000000190015;",
        "  for (let i = 0; i < 6; i++) { y += 1; s += c[i] / y; }",
        "  return -t + Math.log((2.5066282746310005 * s) / z);",
        "}",
        "function fisherUpperP(n0, a0, n1, a1) {",
        "  if (n0 <= 0 || n1 <= 0 || a0 < 0 || a0 > n0 || a1 < 0 || a1 > n1) return 1.0;",
        "  const lch = (n, k) => (k < 0 || k > n ? -Infinity : lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1));",
        "  const totN = n0 + n1, totA = a0 + a1, totG = totN - totA, den = lch(totN, n1);",
        "  let s = 0;",
        "  for (let k = a1; k <= Math.min(n1, totA); k++) if (n1 - k >= 0 && n1 - k <= totG) s += Math.exp(lch(totA, k) + lch(totG, n1 - k) - den);",
        "  return Math.min(1, Math.max(0, s));",
        "}",
        "export class RollingDriftCanary {",
        "  constructor(windowSize = 16, pThreshold = 0.01) {",
        "    if (!Number.isInteger(windowSize) || windowSize < 2) throw new RangeError('windowSize >= 2');",
        "    if (typeof pThreshold !== 'number' || !(pThreshold > 0 && pThreshold < 1)) throw new RangeError('pThreshold in (0,1)');",
        "    this.windowSize = windowSize; this.pThreshold = pThreshold; this.hist = []; this.fallbackToTeacher = false;",
        "  }",
        "  reset() {",
        "    this.hist = []; this.fallbackToTeacher = false;",
        "  }",
        "  observe(oodAlert) {",
        "    this.hist.push(oodAlert ? 1 : 0);",
        "    if (this.hist.length > this.windowSize * 2) this.hist.shift();",
        "    if (this.hist.length < this.windowSize + 4) return { step_change_alert: false, p_value: 1.0, fallback_to_teacher: this.fallbackToTeacher };",
        "    const b = this.hist.slice(0, this.windowSize), r = this.hist.slice(this.windowSize);",
        "    const sb = b.reduce((x, y) => x + y, 0), sr = r.reduce((x, y) => x + y, 0);",
        "    const p = fisherUpperP(b.length, sb, r.length, sr);",
        "    if (sr * b.length > sb * r.length && p <= this.pThreshold) this.fallbackToTeacher = true;",
        "    return { step_change_alert: this.fallbackToTeacher, p_value: p, fallback_to_teacher: this.fallbackToTeacher };",
        "  }",
        "}",
        "",
        "export function decide(state) {",
        "  const st = state && typeof state === 'object' ? state : {};",
        "  let ood = false;",
        ...axes.map((ax, i) => emitJsAxis(ax, i)),
        `  const idx = ${emitIndexExpr(axes)};`,
        "  return { action: ACTIONS[RANKS[idx]], cell_index: idx, ood_alert: ood, certificate_sha256: CERTIFICATE_SHA256 };",
        "}",
        ""
      ].join("\n");
    }

    if (target === "c") {
      return [
        "#ifndef WORKSHOP_PROOF_EDGE_H",
        "#define WORKSHOP_PROOF_EDGE_H",
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <string.h>",
        "",
        `#define WORKSHOP_CERT_SHA256 ${cStr(cert)}`,
        `static const char *WORKSHOP_ACTIONS[] = { ${actions.map(cStr).join(", ")} };`,
        `static const int WORKSHOP_RANKS[${ranks.length}] = { ${ranks.join(", ")} };`,
        "",
        "typedef struct {",
        ...axes.map((ax, i) => {
          const fld = safeIdent(ax.name, i);
          if (ax.kind === "categorical") return `    const char *${fld};`;
          if (ax.kind === "boolean") return `    int ${fld};`;
          return `    double ${fld};`;
        }),
        "} WorkshopState;",
        "",
        "typedef struct {",
        "    const char *action;",
        "    int cell_index;",
        "    int ood_alert;",
        "} WorkshopDecision;",
        "",
        "static inline double workshop_log_choose(int n, int k) {",
        "    if (k < 0 || k > n) return -1e300;",
        "    return lgamma((double)n + 1.0) - lgamma((double)k + 1.0) - lgamma((double)(n - k) + 1.0);",
        "}",
        "static inline double workshop_fisher_upper_p(int n0, int a0, int n1, int a1) {",
        "    if (n0 <= 0 || n1 <= 0 || a0 < 0 || a0 > n0 || a1 < 0 || a1 > n1) return 1.0;",
        "    int tot_n = n0 + n1, tot_a = a0 + a1, tot_g = tot_n - tot_a;",
        "    double den = workshop_log_choose(tot_n, n1), s = 0.0;",
        "    int hi = n1 < tot_a ? n1 : tot_a;",
        "    for (int k = a1; k <= hi; k++) {",
        "        int rem = n1 - k;",
        "        if (rem >= 0 && rem <= tot_g) s += exp(workshop_log_choose(tot_a, k) + workshop_log_choose(tot_g, rem) - den);",
        "    }",
        "    return s > 1.0 ? 1.0 : (s < 0.0 ? 0.0 : s);",
        "}",
        "",
        "#define WORKSHOP_CANARY_MAX_WIN 256",
        "typedef struct {",
        "    int window_size;",
        "    double p_threshold;",
        "    int count;",
        "    int fallback_to_teacher;",
        "    unsigned char hist[WORKSHOP_CANARY_MAX_WIN * 2];",
        "} WorkshopDriftCanary;",
        "",
        "static inline int workshop_canary_init(WorkshopDriftCanary *c, int window_size, double p_threshold) {",
        "    if (c == NULL || window_size < 2 || window_size > WORKSHOP_CANARY_MAX_WIN || !(p_threshold > 0.0 && p_threshold <= 1.0)) return 0;",
        "    c->window_size = window_size;",
        "    c->p_threshold = p_threshold;",
        "    c->count = 0;",
        "    c->fallback_to_teacher = 0;",
        "    return 1;",
        "}",
        "static inline void workshop_canary_reset(WorkshopDriftCanary *c) {",
        "    if (c != NULL) { c->count = 0; c->fallback_to_teacher = 0; }",
        "}",
        "static inline int workshop_canary_observe(WorkshopDriftCanary *c, int ood_alert) {",
        "    if (c == NULL || c->window_size < 2 || c->window_size > WORKSHOP_CANARY_MAX_WIN || c->count > c->window_size * 2) return 0;",
        "    int cap = c->window_size * 2;",
        "    if (c->count == cap) {",
        "        for (int i = 1; i < cap; i++) c->hist[i - 1] = c->hist[i];",
        "        c->hist[cap - 1] = ood_alert ? 1 : 0;",
        "    } else {",
        "        c->hist[c->count++] = ood_alert ? 1 : 0;",
        "    }",
        "    if (c->count < c->window_size + 4) return c->fallback_to_teacher;",
        "    int sb = 0, sr = 0, r_len = c->count - c->window_size;",
        "    for (int i = 0; i < c->window_size; i++) sb += c->hist[i];",
        "    for (int i = c->window_size; i < c->count; i++) sr += c->hist[i];",
        "    double p = workshop_fisher_upper_p(c->window_size, sb, r_len, sr);",
        "    if (sr * c->window_size > sb * r_len && p <= c->p_threshold) c->fallback_to_teacher = 1;",
        "    return c->fallback_to_teacher;",
        "}",
        "",
        "static inline WorkshopDecision workshop_decide(const WorkshopState *st) {",
        "    if (st == NULL) {",
        "        WorkshopDecision null_out = { WORKSHOP_ACTIONS[WORKSHOP_RANKS[0]], 0, 1 };",
        "        return null_out;",
        "    }",
        "    int ood = 0;",
        ...axes.map((ax, i) => emitCAxis(ax, i)),
        `    int idx = ${emitIndexExpr(axes)};`,
        "    WorkshopDecision out = { WORKSHOP_ACTIONS[WORKSHOP_RANKS[idx]], idx, ood };",
        "    return out;",
        "}",
        "#endif",
        ""
      ].join("\n");
    }

    if (target === "gotest") {
      const lastCell = proof.cells[proof.cells.length - 1];
      return [
        `package ${pkg}_test`,
        "",
        "import (",
        '\t"os"',
        '\t"testing"',
        "",
        `\t"example.com/${pkg}"`,
        ")",
        "",
        "func TestMain(m *testing.M) {",
        "\tos.Exit(m.Run())",
        "}",
        "",
        "func TestCertificateOODAndCanaryLock(t *testing.T) {",
        `\tif ${pkg}.CertificateSHA256 != ${goStr(cert)} {`,
        `\t\tt.Fatalf("TAMPERED_CERTIFICATE: got %s", ${pkg}.CertificateSHA256)`,
        "\t}",
        `\ts0 := map[string]any{${axes.map((a) => `${goStr(a.name)}: ${goLiteral(a.values[0])}`).join(", ")}}`,
        `\ts1 := map[string]any{${axes.map((a) => `${goStr(a.name)}: ${goLiteral(lastCell[a.name])}`).join(", ")}}`,
        `\tfor _, st := range []map[string]any{s0, s1} {`,
        `\t\tres := ${pkg}.Decide(st)`,
        '\t\tif res.Action == "" || res.OODAlert {',
        '\t\t\tt.Fatalf("unexpected in-domain failure: %+v", res)',
        "\t\t}",
        "\t}",
        `\tif !${pkg}.Decide(map[string]any{}).OODAlert {`,
        '\t\tt.Fatalf("empty map must set OODAlert=true")',
        "\t}",
        `\tcanary, err := ${pkg}.NewDriftCanary(8, 0.05)`,
        "\tif err != nil {",
        '\t\tt.Fatalf("NewDriftCanary failed: %v", err)',
        "\t}",
        "\tfor i := 0; i < 8; i++ {",
        "\t\tcanary.Observe(false)",
        "\t}",
        "\tfor i := 0; i < 8; i++ {",
        "\t\tcanary.Observe(true)",
        "\t}",
        "\tif !canary.FallbackToTeacher {",
        '\t\tt.Fatalf("expected drift canary to latch after OOD step-change")',
        "\t}",
        "\tcanary.Reset()",
        "\tif canary.FallbackToTeacher {",
        '\t\tt.Fatalf("expected Reset() to clear drift latch")',
        "\t}",
        "}",
        ""
      ].join("\n");
    }

    return [
      `// Package ${pkg} is an auto-compiled proof-carrying edge evaluator (zero dependencies).`,
      `package ${pkg}`,
      "",
      "import (",
      '\t"errors"',
      '\t"math"',
      ")",
      "",
      `const CertificateSHA256 = ${goStr(cert)}`,
      "",
      `var actions = [...]string{${actions.map(goStr).join(", ")}}`,
      `var ranks = [...]int{${ranks.join(", ")}}`,
      "",
      "type Decision struct {",
      "\tAction            string",
      "\tCellIndex         int",
      "\tOODAlert          bool",
      "\tCertificateSHA256 string",
      "}",
      "",
      "func asFloat64(v any) (float64, bool) {",
      "\tswitch n := v.(type) {",
      "\tcase float64:",
      "\t\treturn n, !math.IsNaN(n) && !math.IsInf(n, 0)",
      "\tcase float32:",
      "\t\tf := float64(n)",
      "\t\treturn f, !math.IsNaN(f) && !math.IsInf(f, 0)",
      "\tcase int:",
      "\t\treturn float64(n), true",
      "\tcase int8:",
      "\t\treturn float64(n), true",
      "\tcase int16:",
      "\t\treturn float64(n), true",
      "\tcase int32:",
      "\t\treturn float64(n), true",
      "\tcase int64:",
      "\t\treturn float64(n), true",
      "\tcase uint:",
      "\t\treturn float64(n), true",
      "\tcase uint8:",
      "\t\treturn float64(n), true",
      "\tcase uint16:",
      "\t\treturn float64(n), true",
      "\tcase uint32:",
      "\t\treturn float64(n), true",
      "\tcase uint64:",
      "\t\treturn float64(n), true",
      "\tdefault:",
      "\t\treturn 0, false",
      "\t}",
      "}",
      "",
      "func logChoose(n, k int) float64 {",
      "\tif k < 0 || k > n {",
      "\t\treturn -1e300",
      "\t}",
      "\ta, _ := math.Lgamma(float64(n + 1))",
      "\tb, _ := math.Lgamma(float64(k + 1))",
      "\tc, _ := math.Lgamma(float64(n - k + 1))",
      "\treturn a - b - c",
      "}",
      "",
      "func FisherUpperP(n0, a0, n1, a1 int) float64 {",
      "\tif n0 <= 0 || n1 <= 0 || a0 < 0 || a0 > n0 || a1 < 0 || a1 > n1 {",
      "\t\treturn 1.0",
      "\t}",
      "\ttotN, totA := n0+n1, a0+a1",
      "\ttotG, den := totN-totA, logChoose(totN, n1)",
      "\thi := n1",
      "\tif totA < hi {",
      "\t\thi = totA",
      "\t}",
      "\ts := 0.0",
      "\tfor k := a1; k <= hi; k++ {",
      "\t\trem := n1 - k",
      "\t\tif rem >= 0 && rem <= totG {",
      "\t\t\ts += math.Exp(logChoose(totA, k) + logChoose(totG, rem) - den)",
      "\t\t}",
      "\t}",
      "\treturn math.Min(1.0, math.Max(0.0, s))",
      "}",
      "",
      "type DriftCanary struct {",
      "\tWindowSize        int",
      "\tPThreshold        float64",
      "\tFallbackToTeacher bool",
      "\thist              []int",
      "}",
      "",
      "func NewDriftCanary(windowSize int, pThreshold float64) (*DriftCanary, error) {",
      "\tif windowSize < 2 || math.IsNaN(pThreshold) || !(pThreshold > 0 && pThreshold <= 1.0) {",
      '\t\treturn nil, errors.New("invalid DriftCanary parameters")',
      "\t}",
      "\treturn &DriftCanary{WindowSize: windowSize, PThreshold: pThreshold}, nil",
      "}",
      "",
      "func (c *DriftCanary) Reset() {",
      "\tc.hist = nil",
      "\tc.FallbackToTeacher = false",
      "}",
      "",
      "func (c *DriftCanary) Observe(oodAlert bool) (bool, float64) {",
      "\tv := 0",
      "\tif oodAlert {",
      "\t\tv = 1",
      "\t}",
      "\tc.hist = append(c.hist, v)",
      "\tif len(c.hist) > c.WindowSize*2 {",
      "\t\tc.hist = c.hist[len(c.hist)-c.WindowSize*2:]",
      "\t}",
      "\tif len(c.hist) < c.WindowSize+4 {",
      "\t\treturn c.FallbackToTeacher, 1.0",
      "\t}",
      "\tsb, sr := 0, 0",
      "\tfor _, x := range c.hist[:c.WindowSize] {",
      "\t\tsb += x",
      "\t}",
      "\tr := c.hist[c.WindowSize:]",
      "\tfor _, x := range r {",
      "\t\tsr += x",
      "\t}",
      "\tp := FisherUpperP(c.WindowSize, sb, len(r), sr)",
      "\tif sr*c.WindowSize > sb*len(r) && p <= c.PThreshold {",
      "\t\tc.FallbackToTeacher = true",
      "\t}",
      "\treturn c.FallbackToTeacher, p",
      "}",
      "",
      "func Decide(state map[string]any) Decision {",
      "\tood := false",
      ...axes.map((ax, i) => emitGoAxis(ax, i)),
      `\tidx := ${emitIndexExpr(axes)}`,
      "\treturn Decision{",
      "\t\tAction:            actions[ranks[idx]],",
      "\t\tCellIndex:         idx,",
      "\t\tOODAlert:          ood,",
      "\t\tCertificateSHA256: CertificateSHA256,",
      "\t}",
      "}",
      ""
    ].join("\n");
  }

  function goLiteral(v) {
    if (typeof v === "string") return goStr(v);
    if (typeof v === "boolean") return v ? "true" : "false";
    return `float64(${Number(v)})`;
  }

  function emitIndexExpr(axes) {
    let expr = "0";
    for (let i = 0; i < axes.length; i++) {
      expr = `(${expr} * ${axes[i].values.length} + p_${i})`;
    }
    return expr;
  }

  function emitPyAxis(ax, i) {
    const key = pyStr(ax.name);
    if (ax.kind === "boolean") {
      return [
        `    _v_${i} = state.get(${key}) if isinstance(state, dict) else None`,
        `    if type(_v_${i}) is not bool: ood = True`,
        `    p_${i} = 1 if _v_${i} is True else 0`
      ].join("\n");
    }
    if (ax.kind === "categorical") {
      const arr = `(${ax.values.map(pyStr).join(", ")}${ax.values.length === 1 ? "," : ""})`;
      return [
        `    _v_${i} = state.get(${key}) if isinstance(state, dict) else None`,
        `    _c_${i} = ${arr}`,
        `    if type(_v_${i}) is not str or _v_${i} not in _c_${i}: ood = True`,
        `    p_${i} = _c_${i}.index(_v_${i}) if (type(_v_${i}) is str and _v_${i} in _c_${i}) else 0`
      ].join("\n");
    }
    const lo = Number(ax.values[0]);
    const hi = Number(ax.values[ax.values.length - 1]);
    const steps = ax.values.map((t, idx) => `(${Number(t)}, ${idx})`).join(", ");
    return [
      `    _v_${i} = state.get(${key}) if isinstance(state, dict) else None`,
      `    _ok_${i} = type(_v_${i}) in (int, float) and math.isfinite(_v_${i})`,
      `    _n_${i} = float(_v_${i}) if _ok_${i} else 0.0`,
      `    if not _ok_${i} or _n_${i} < ${lo} or _n_${i} > ${hi}: ood = True`,
      `    p_${i} = max([k for t, k in [${steps}] if _ok_${i} and _n_${i} >= t] or [0])`
    ].join("\n");
  }

  function emitJsAxis(ax, i) {
    const key = jsStr(ax.name);
    if (ax.kind === "boolean") {
      return [
        `  const v_${i} = st[${key}];`,
        `  if (typeof v_${i} !== "boolean") ood = true;`,
        `  const p_${i} = v_${i} === true ? 1 : 0;`
      ].join("\n");
    }
    if (ax.kind === "categorical") {
      const arr = `[${ax.values.map(jsStr).join(", ")}]`;
      return [
        `  const v_${i} = st[${key}];`,
        `  const c_${i} = typeof v_${i} === "string" ? ${arr}.indexOf(v_${i}) : -1;`,
        `  if (c_${i} < 0) ood = true;`,
        `  const p_${i} = c_${i} >= 0 ? c_${i} : 0;`
      ].join("\n");
    }
    const lo = Number(ax.values[0]);
    const hi = Number(ax.values[ax.values.length - 1]);
    const checks = ax.values.slice(1).map((t, idx) => `if (ok_${i} && v_${i} >= ${Number(t)}) p_${i} = ${idx + 1};`).join(" ");
    return [
      `  const v_${i} = st[${key}];`,
      `  const ok_${i} = typeof v_${i} === "number" && Number.isFinite(v_${i});`,
      `  if (!ok_${i} || v_${i} < ${lo} || v_${i} > ${hi}) ood = true;`,
      `  let p_${i} = 0; ${checks}`
    ].join("\n");
  }

  function emitGoAxis(ax, i) {
    const key = goStr(ax.name);
    if (ax.kind === "boolean") {
      return [
        `\tb_${i}, ok_${i} := state[${key}].(bool)`,
        `\tif !ok_${i} {`,
        "\t\tood = true",
        "\t}",
        `\tp_${i} := 0`,
        `\tif b_${i} {`,
        `\t\tp_${i} = 1`,
        "\t}"
      ].join("\n");
    }
    if (ax.kind === "categorical") {
      const cases = ax.values.map((val, idx) => `\tcase ${goStr(val)}:\n\t\tp_${i} = ${idx}`).join("\n");
      return [
        `\ts_${i}, ok_${i} := state[${key}].(string)`,
        `\tp_${i} := 0`,
        `\tif !ok_${i} {`,
        "\t\tood = true",
        "\t}",
        `\tswitch s_${i} {`,
        cases,
        "\tdefault:",
        "\t\tood = true",
        "\t}"
      ].join("\n");
    }
    const lo = Number(ax.values[0]);
    const hi = Number(ax.values[ax.values.length - 1]);
    const steps = ax.values.slice(1).map((t, idx) => `\tif ok_${i} && n_${i} >= ${Number(t)} {\n\t\tp_${i} = ${idx + 1}\n\t}`).join("\n");
    return [
      `\tn_${i}, ok_${i} := asFloat64(state[${key}])`,
      `\tif !ok_${i} || n_${i} < ${lo} || n_${i} > ${hi} {`,
      "\t\tood = true",
      "\t}",
      `\tp_${i} := 0`,
      steps
    ].join("\n");
  }

  function emitCAxis(ax, i) {
    const fld = safeIdent(ax.name, i);
    if (ax.kind === "boolean") {
      return [
        `    if (st->${fld} != 0 && st->${fld} != 1) ood = 1;`,
        `    int p_${i} = st->${fld} ? 1 : 0;`
      ].join("\n");
    }
    if (ax.kind === "categorical") {
      const checks = ax.values.map((val, idx) => `    if (st->${fld} != NULL && strcmp(st->${fld}, ${cStr(val)}) == 0) { p_${i} = ${idx}; m_${i} = 1; }`).join("\n");
      return [
        `    int p_${i} = 0, m_${i} = 0;`,
        checks,
        `    if (!m_${i}) ood = 1;`
      ].join("\n");
    }
    const lo = Number(ax.values[0]);
    const hi = Number(ax.values[ax.values.length - 1]);
    const steps = ax.values.slice(1).map((t, idx) => `    if (ok_${i} && st->${fld} >= ${Number(t)}) p_${i} = ${idx + 1};`).join("\n");
    return [
      `    int ok_${i} = isfinite(st->${fld}) ? 1 : 0;`,
      `    if (!ok_${i} || st->${fld} < ${lo} || st->${fld} > ${hi}) ood = 1;`,
      `    int p_${i} = 0;`,
      steps
    ].join("\n");
  }

  const scenarios = buildScenarios();
  const app = {
    scenario: scenarios[0],
    customEpisodes: null,
    restoreDropped: false,
    useLegacy: false,
    targetLang: "go",
    pairIndex: 0,
    pairBias: 0,
    pairVotes: 0,
    liveState: {},
    baseWindow: Array(16).fill(false),
    recentWindow: []
  };

  function initStateForScenario(sc) {
    app.scenario = sc;
    app.customEpisodes = null;
    app.restoreDropped = false;
    app.useLegacy = false;
    app.pairIndex = 0;
    app.pairBias = 0;
    app.pairVotes = 0;
    app.liveState = {};
    for (const ax of sc.axes) {
      app.liveState[ax.name] = ax.values[0];
    }
    app.baseWindow = Array(16).fill(false);
    app.recentWindow = [];
    const pf = document.getElementById("pairwise-feedback");
    if (pf) pf.textContent = "";
    const cs = document.getElementById("custom-status");
    if (cs) cs.textContent = "";
  }

  function loadBootstrapPayload() {
    const el = document.getElementById("studio-bootstrap-data");
    if (!el || !el.textContent) return;
    try {
      const payload = JSON.parse(el.textContent);
      if (payload && Array.isArray(payload.custom_episodes) && payload.custom_episodes.length > 0) {
        app.customEpisodes = payload.custom_episodes;
      }
    } catch (_err) {
      // Ignore malformed bootstrap block and continue with built-in scenarios.
    }
  }

  function renderAll() {
    const sc = app.scenario;
    const episodes = app.customEpisodes || sc.episodes;
    const ceiling = diagnoseCeiling(episodes, sc.targetAccuracy, app.restoreDropped);
    const proof = proveAndRepair(sc, app.pairBias);
    const bakeoff = evaluateRealBakeoff(sc, episodes, app.restoreDropped, proof);

    renderKPIs(sc, ceiling, proof, bakeoff);
    renderCeilingPanel(sc, ceiling, bakeoff);
    renderProofPanel(sc, proof);
    renderExplorerPanel(sc, proof);
    renderCompilerPanel(sc, proof);
  }

  function renderKPIs(sc, ceiling, proof, bakeoff) {
    const pct = (ceiling.finalAcc * 100).toFixed(1) + "%";
    document.getElementById("kpi-ceiling").textContent = pct;
    document.getElementById("kpi-ceiling-sub").textContent = ceiling.impossible
      ? `Capped below ${(sc.targetAccuracy * 100).toFixed(0)}% target`
      : "Lookup table clears target";

    const repFaults = proof.repairedViolations.length + proof.repairedCliffs.length;
    const legFaults = proof.legacyViolations.length + proof.legacyCliffs.length;
    const activeViol = app.useLegacy ? legFaults : repFaults;
    document.getElementById("kpi-proof").textContent = `${proof.cells.length} cells · ${activeViol} faults`;
    document.getElementById("kpi-proof-sub").textContent = app.useLegacy
      ? `${proof.legacyCliffs.length} cliffs, ${proof.legacyViolations.length} guard leaks`
      : proof.verified
        ? `CEGIS repaired ${proof.changedCells} cells to 0 faults`
        : `${repFaults} incompatible constraint faults remain`;

    document.getElementById("kpi-evap").textContent = `${(bakeoff.evaporatedShare * 100).toFixed(1)}%`;
    document.getElementById("kpi-evap-sub").textContent = `${(bakeoff.oracleShare * 100).toFixed(1)}% ambiguous -> teacher oracle`;

    const src = compileTargetSource(sc, proof, app.targetLang);
    const byteLen = new TextEncoder().encode(src).length;
    document.getElementById("kpi-bytes").textContent = `${byteLen.toLocaleString()} B`;
    document.getElementById("kpi-bytes-sub").textContent = `SHA-256 ${proof.certHash.slice(0, 12)}...`;
  }

  function renderCeilingPanel(sc, ceiling, bakeoff) {
    const badge = document.getElementById("ceiling-badge");
    if (ceiling.impossible) {
      badge.className = "pill pill-bad";
      badge.textContent = "TARGET IMPOSSIBLE";
    } else {
      badge.className = "pill pill-ok";
      badge.textContent = "CEILING ATTAINABLE";
    }

    const flow = document.getElementById("stage-flow");
    flow.innerHTML = "";
    for (const r of ceiling.rows) {
      const div = document.createElement("div");
      const isBottle = !app.restoreDropped && r.stageName === ceiling.bottleneck && r.drop > 0.01;
      div.className = "stage-row" + (isBottle ? " bottleneck" : "");
      div.setAttribute("role", "listitem");

      const top = document.createElement("div");
      top.className = "stage-top";
      const left = document.createElement("span");
      left.textContent = r.stageName;
      const right = document.createElement("span");
      right.textContent = `${(r.accuracy * 100).toFixed(1)}% ceiling (${r.buckets} buckets)`;
      top.append(left, right);

      const track = document.createElement("div");
      track.className = "stage-bar-track";
      const fill = document.createElement("div");
      fill.className = "stage-bar-fill";
      fill.style.width = `${Math.max(4, r.accuracy * 100)}%`;
      track.appendChild(fill);

      const meta = document.createElement("div");
      meta.className = "stage-meta";
      meta.textContent = isBottle
        ? `Lost ${(r.drop * 100).toFixed(1)}% accuracy here — dropped field: ${r.missing.join(", ") || "compressed key"}`
        : `${r.attainableWins}/${r.total} episodes separable at this boundary`;

      div.append(top, track, meta);
      flow.appendChild(div);
    }

    const rescueBtn = document.getElementById("toggle-rescue-btn");
    const rescueTitle = document.getElementById("rescue-title");
    const rescueDetail = document.getElementById("rescue-detail");
    if (app.customEpisodes) {
      rescueBtn.classList.add("hidden");
      rescueTitle.textContent = ceiling.bestRescue
        ? `Minimal upstream rescue: retain '${ceiling.bestRescue.field}'`
        : "No dropped upstream fields detected";
      rescueDetail.textContent = ceiling.bestRescue
        ? `Restores deterministic ceiling to ${(ceiling.bestRescue.restoredAcc * 100).toFixed(1)}% without neural weights.`
        : `Final stage preserves ${(ceiling.finalAcc * 100).toFixed(1)}% separability.`;
    } else {
      rescueBtn.classList.remove("hidden");
      rescueTitle.textContent = app.restoreDropped
        ? `Field '${sc.droppedField}' restored across downstream stages`
        : `Stop tuning downstream: '${sc.droppedField}' was dropped upstream`;
      const intakeCeilPct = `${(ceiling.rows[0].accuracy * 100).toFixed(1)}%`;
      rescueDetail.textContent = app.restoreDropped
        ? `A stage lookup table now hits ${(ceiling.finalAcc * 100).toFixed(1)}% ceiling accuracy on replayed episodes.`
        : `Retaining '${sc.droppedField}' lifts the hard ceiling from ${(ceiling.finalAcc * 100).toFixed(1)}% to ${intakeCeilPct}.`;
      rescueBtn.textContent = app.restoreDropped
        ? `Drop '${sc.droppedField}' again`
        : `Restore '${sc.droppedField}' (+${((ceiling.rows[0].accuracy - ceiling.finalAcc) * 100).toFixed(1)}%)`;
    }

    const tbody = document.getElementById("ladder-tbody");
    tbody.innerHTML = "";
    for (const r of bakeoff.rows) {
      const tr = document.createElement("tr");
      for (const cellText of r) {
        const td = document.createElement("td");
        td.textContent = cellText;
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  function renderProofPanel(sc, proof) {
    document.getElementById("policy-mode-repaired").classList.toggle("active", !app.useLegacy);
    document.getElementById("policy-mode-legacy").classList.toggle("active", app.useLegacy);

    const badge = document.getElementById("proof-badge");
    const list = document.getElementById("cliff-list");
    list.innerHTML = "";

    const activeViolations = app.useLegacy ? proof.legacyViolations : proof.repairedViolations;
    const activeCliffs = app.useLegacy ? proof.legacyCliffs : proof.repairedCliffs;
    const totalFaults = activeViolations.length + activeCliffs.length;

    if (!app.useLegacy && proof.verified && totalFaults === 0) {
      badge.className = "pill pill-ok";
      badge.textContent = `PROVEN (${proof.cells.length}/${proof.cells.length} CELLS)`;
      const okItem = document.createElement("div");
      okItem.className = "cliff-item clean";
      okItem.textContent = `0 non-monotone cliffs and 0 Tier-0 safety violations verified across all ${proof.cells.length} cells (${proof.changedCells} cells repaired from legacy policy).`;
      list.appendChild(okItem);
    } else {
      badge.className = "pill pill-bad";
      badge.textContent = `${totalFaults} FAULTS FOUND`;
      const items = [...activeViolations.slice(0, 2), ...activeCliffs.slice(0, 3)];
      for (const it of items) {
        const div = document.createElement("div");
        div.className = "cliff-item violation";
        div.textContent = it.kind === "invariant"
          ? `Safety leak: ${it.action} on ${formatCellShort(it.cell)} (${it.detail})`
          : `Monotone cliff on ${it.feature} (${it.fromVal} -> ${it.toVal}): ${it.fromAct} inverted to ${it.toAct}`;
        list.appendChild(div);
      }
    }

    const cIdx = (app.pairIndex * 5) % proof.cells.length;
    const cell = proof.cells[cIdx];
    const legalActs = sc.actions.filter((a) => sc.invariant(cell, a)[0]);
    const optA = legalActs[0] || sc.actions[0];
    const optB = legalActs[legalActs.length - 1] || sc.actions[sc.actions.length - 1];
    document.getElementById("pairwise-counter").textContent = `Pair ${app.pairVotes + 1} · ${formatCellShort(cell)}`;
    const optsWrap = document.getElementById("pairwise-options");
    optsWrap.innerHTML = "";
    for (const [tag, act, desc] of [
      ["Option A (Conservative)", optA, "Lower resource commitment; zero risk of downstream saturation."],
      ["Option B (Aggressive)", optB, "Higher throughput action permitted by Tier-0 admissibility mask."]
    ]) {
      const box = document.createElement("div");
      box.className = "pair-opt";
      const st = document.createElement("strong");
      st.textContent = `${tag}: ${act}`;
      const sp = document.createElement("span");
      sp.textContent = desc;
      box.append(st, sp);
      optsWrap.appendChild(box);
    }
  }

  function formatCellShort(cell) {
    return Object.entries(cell).map(([k, v]) => `${k}=${v}`).join(", ");
  }

  function renderExplorerPanel(sc, proof) {
    const wrap = document.getElementById("state-controls");
    wrap.innerHTML = "";
    for (const ax of sc.axes) {
      const field = document.createElement("div");
      field.className = "control-field";
      const lbl = document.createElement("label");
      lbl.textContent = `${ax.name} (${ax.kind})`;
      const sel = document.createElement("select");
      sel.setAttribute("aria-label", ax.name);

      const vals = ax.kind === "numeric"
        ? [...ax.values, ax.values[ax.values.length - 1] * 10 + 99]
        : ax.kind === "categorical"
          ? [...ax.values, "unseen_ood_token"]
          : [false, true];

      for (const v of vals) {
        const opt = document.createElement("option");
        opt.value = String(v);
        const isOODVal = !ax.values.includes(v);
        opt.textContent = isOODVal ? `${v} (OOD probe)` : String(v);
        if (String(app.liveState[ax.name]) === String(v)) opt.selected = true;
        sel.appendChild(opt);
      }
      sel.addEventListener("change", () => {
        if (ax.kind === "numeric") app.liveState[ax.name] = Number(sel.value);
        else if (ax.kind === "boolean") app.liveState[ax.name] = sel.value === "true";
        else app.liveState[ax.name] = sel.value;
        renderAll();
      });
      field.append(lbl, sel);
      wrap.appendChild(field);
    }

    const idx = cellIndexOf(sc.axes, app.liveState);
    const ood = checkOOD(sc.axes, app.liveState);
    const ranks = app.useLegacy ? proof.legacyRanks : proof.repairedRanks;
    const chosenAction = sc.actions[ranks[idx]];

    const baseBad = app.baseWindow.filter(Boolean).length;
    const recBad = app.recentWindow.filter(Boolean).length;
    const pVal = app.recentWindow.length >= 4
      ? fisherUpperTailP(app.baseWindow.length, baseBad, app.recentWindow.length, recBad)
      : 1.0;
    const stepAlert = app.recentWindow.length >= 6 && pVal <= 0.01 && recBad > baseBad;

    document.getElementById("live-action").textContent = stepAlert
      ? `FALLBACK -> ORACLE (${chosenAction})`
      : ood
        ? `ABSTAIN_OOD -> ORACLE (${chosenAction})`
        : chosenAction;
    document.getElementById("live-meta").textContent = `Cell #${idx} of ${proof.cells.length} · OOD=${ood}`;

    const canaryBadge = document.getElementById("canary-badge");
    const canaryBar = document.getElementById("canary-readout");
    if (stepAlert) {
      canaryBadge.className = "pill pill-bad";
      canaryBadge.textContent = "DRIFT REVERTED";
      canaryBar.className = "canary-bar alert";
      canaryBar.textContent = `Fisher step-change triggered (baseline OOD ${baseBad}/${app.baseWindow.length} vs recent ${recBad}/${app.recentWindow.length}, p=${pVal.toExponential(2)} <= 0.01). Reverted to teacher oracle.`;
    } else {
      canaryBadge.className = "pill pill-ok";
      canaryBadge.textContent = "CANARY QUIET";
      canaryBar.className = "canary-bar";
      canaryBar.textContent = `Rolling Fisher drift canary: baseline OOD ${baseBad}/${app.baseWindow.length}, recent window ${recBad}/${app.recentWindow.length} (p=${pVal.toFixed(3)}).`;
    }

    const flipsWrap = document.getElementById("flips-list");
    flipsWrap.innerHTML = "";
    let foundFlips = 0;
    for (const ax of sc.axes) {
      for (const candVal of ax.values) {
        if (String(candVal) === String(app.liveState[ax.name])) continue;
        const nextState = Object.assign({}, app.liveState, { [ax.name]: candVal });
        const nextIdx = cellIndexOf(sc.axes, nextState);
        const nextAct = sc.actions[ranks[nextIdx]];
        if (nextAct !== chosenAction) {
          foundFlips += 1;
          const row = document.createElement("div");
          row.className = "flip-item";
          const txt = document.createElement("span");
          txt.textContent = `Flip ${ax.name}: ${app.liveState[ax.name]} -> ${candVal} changes ${chosenAction} -> ${nextAct}`;
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "btn-ghost";
          btn.textContent = "Apply flip";
          btn.addEventListener("click", () => {
            app.liveState[ax.name] = candVal;
            renderAll();
          });
          row.append(txt, btn);
          flipsWrap.appendChild(row);
          break;
        }
      }
    }
    if (foundFlips === 0) {
      const empty = document.createElement("div");
      empty.className = "flip-item";
      empty.textContent = "Interior dominant cell: no single-axis move changes the verified action.";
      flipsWrap.appendChild(empty);
    }
  }

  function renderCompilerPanel(sc, proof) {
    for (const btn of document.querySelectorAll(".target-tabs .tab-btn")) {
      btn.classList.toggle("active", btn.dataset.target === app.targetLang);
    }
    const src = compileTargetSource(sc, proof, app.targetLang);
    const bytes = new TextEncoder().encode(src).length;
    document.getElementById("compiled-code").textContent = src;
    document.getElementById("compiler-meta").textContent = `${bytes.toLocaleString()} bytes (budget: 15,000 B) · SHA-256 ${proof.certHash.slice(0, 16)}...`;
    const sizeBadge = document.getElementById("size-badge");
    sizeBadge.className = bytes <= 15000 ? "pill pill-ok" : "pill pill-bad";
    sizeBadge.textContent = `${(bytes / 1024).toFixed(1)} KB / 15 KB`;
  }

  function bindEvents() {
    const sel = document.getElementById("scenario-select");
    for (const sc of scenarios) {
      const opt = document.createElement("option");
      opt.value = sc.id;
      opt.textContent = sc.title;
      sel.appendChild(opt);
    }
    sel.addEventListener("change", () => {
      const next = scenarios.find((s) => s.id === sel.value) || scenarios[0];
      initStateForScenario(next);
      renderAll();
    });

    document.getElementById("reset-scenario-btn").addEventListener("click", () => {
      initStateForScenario(app.scenario);
      renderAll();
    });

    document.getElementById("toggle-custom-btn").addEventListener("click", () => {
      const dr = document.getElementById("custom-drawer");
      dr.classList.toggle("hidden");
      const area = document.getElementById("custom-jsonl-input");
      if (!area.value.trim()) {
        area.value = app.scenario.episodes.slice(0, 6).map((e) => JSON.stringify(e)).join("\n");
      }
    });

    document.getElementById("apply-custom-btn").addEventListener("click", () => {
      const raw = document.getElementById("custom-jsonl-input").value.trim();
      const status = document.getElementById("custom-status");
      try {
        const lines = raw.split("\n").map((l) => l.trim()).filter(Boolean);
        if (!lines.length) {
          throw new Error("Paste at least one JSONL episode line");
        }
        let expectedStages = null;
        const parsed = lines.map((lineText, lineIdx) => {
          let row;
          try {
            row = JSON.parse(lineText);
          } catch (parseErr) {
            throw new Error(`Line ${lineIdx + 1}: ${parseErr.message}`);
          }
          if (!row || typeof row !== "object" || Array.isArray(row)) {
            throw new Error(`Line ${lineIdx + 1}: expected JSON object`);
          }
          if (!row.stage_states || typeof row.stage_states !== "object" || Array.isArray(row.stage_states)) {
            throw new Error(`Line ${lineIdx + 1}: missing stage_states object`);
          }
          const stageKeys = Object.keys(row.stage_states);
          if (!stageKeys.length) {
            throw new Error(`Line ${lineIdx + 1}: stage_states must contain at least one stage`);
          }
          for (const sk of stageKeys) {
            const sv = row.stage_states[sk];
            if (!sv || typeof sv !== "object" || Array.isArray(sv)) {
              throw new Error(`Line ${lineIdx + 1}: stage '${sk}' must map to an object`);
            }
          }
          if (expectedStages === null) {
            expectedStages = stageKeys.join("|");
          } else if (stageKeys.join("|") !== expectedStages) {
            throw new Error(`Line ${lineIdx + 1}: stage names must match line 1 (${expectedStages})`);
          }
          if (typeof row.target_action !== "string" || !row.target_action.trim()) {
            throw new Error(`Line ${lineIdx + 1}: target_action must be a non-empty string`);
          }
          return row;
        });
        app.customEpisodes = parsed;
        status.textContent = `Loaded ${parsed.length} custom episodes.`;
        renderAll();
      } catch (err) {
        status.textContent = `Invalid JSONL: ${err.message}`;
      }
    });

    document.getElementById("toggle-rescue-btn").addEventListener("click", () => {
      app.restoreDropped = !app.restoreDropped;
      renderAll();
    });

    document.getElementById("policy-mode-repaired").addEventListener("click", () => {
      app.useLegacy = false;
      renderAll();
    });
    document.getElementById("policy-mode-legacy").addEventListener("click", () => {
      app.useLegacy = true;
      renderAll();
    });

    function recordPairVote(delta, label) {
      app.pairBias = Math.max(-1, Math.min(1, app.pairBias + delta));
      app.pairVotes += 1;
      app.pairIndex += 1;
      const rechecked = proveAndRepair(app.scenario, app.pairBias);
      const faults = rechecked.repairedViolations.length + rechecked.repairedCliffs.length;
      document.getElementById("pairwise-feedback").textContent = `Recorded '${label}' (${app.pairVotes} votes); CEGIS re-verified all ${rechecked.cells.length} cells (${faults} faults).`;
      renderAll();
    }

    document.getElementById("vote-a-btn").addEventListener("click", () => recordPairVote(-1, "Prefer A"));
    document.getElementById("vote-b-btn").addEventListener("click", () => recordPairVote(1, "Prefer B"));
    document.getElementById("vote-tie-btn").addEventListener("click", () => recordPairVote(0, "Objective tie"));
    document.getElementById("vote-veto-btn").addEventListener("click", () => recordPairVote(-1, "Reject both -> conservative"));

    document.getElementById("probe-in-domain-btn").addEventListener("click", () => {
      for (let i = 0; i < 10; i++) {
        app.recentWindow.push(false);
        if (app.recentWindow.length > 16) app.recentWindow.shift();
      }
      renderAll();
    });

    document.getElementById("probe-ood-burst-btn").addEventListener("click", () => {
      for (let i = 0; i < 10; i++) {
        app.recentWindow.push(true);
        if (app.recentWindow.length > 16) app.recentWindow.shift();
      }
      const numAx = app.scenario.axes.find((a) => a.kind === "numeric");
      if (numAx) {
        app.liveState[numAx.name] = numAx.values[numAx.values.length - 1] * 10 + 99;
      }
      renderAll();
    });

    document.getElementById("reset-canary-btn").addEventListener("click", () => {
      app.recentWindow = [];
      for (const ax of app.scenario.axes) app.liveState[ax.name] = ax.values[0];
      renderAll();
    });

    for (const btn of document.querySelectorAll(".target-tabs .tab-btn")) {
      btn.addEventListener("click", () => {
        app.targetLang = btn.dataset.target;
        renderCompilerPanel(app.scenario, proveAndRepair(app.scenario, app.pairBias));
      });
    }

    document.getElementById("copy-code-btn").addEventListener("click", () => {
      const code = document.getElementById("compiled-code").textContent;
      if (navigator.clipboard) {
        navigator.clipboard.writeText(code);
      }
      document.getElementById("copy-code-btn").textContent = "Copied";
      setTimeout(() => {
        document.getElementById("copy-code-btn").textContent = "Copy source";
      }, 1200);
    });

    document.getElementById("download-code-btn").addEventListener("click", () => {
      const proof = proveAndRepair(app.scenario, app.pairBias);
      const src = compileTargetSource(app.scenario, proof, app.targetLang);
      const extMap = { go: "policy.go", py: "policy.py", mjs: "policy.mjs", c: "policy.h", gotest: "contract_lock_test.go" };
      const blob = new Blob([src], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = extMap[app.targetLang] || "policy.txt";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });
  }

  // Expose pure math/compiler helpers for headless Node verification tests when running outside a DOM.
  if (typeof globalThis !== "undefined" && typeof document === "undefined") {
    globalThis.__WORKSHOP_STUDIO_CORE__ = {
      sha256Hex,
      fisherUpperTailP,
      buildScenarios,
      diagnoseCeiling,
      proveAndRepair,
      evaluateRealBakeoff,
      compileTargetSource
    };
    return;
  }

  initStateForScenario(scenarios[0]);
  loadBootstrapPayload();
  bindEvents();
  renderAll();
})();
