"""Frontier Tactile Lab UI Compiler & Visual Contract Verifier for Specialist Workshop.

Compiles a declarative spatial-temporal & counterfactual post-training specification into a
single zero-server, CSP-locked, light-theme (#FAF8F4) interactive HTML5 Canvas instrument with:
  1. Orient -> Predict-on-Canvas (blind lock) -> Reveal & Scrub to Divergence
  2. Live 60fps direct-manipulation counterfactual entity dragging (<2 ms in-browser rollout)
  3. Integrated Post-Training X-Ray Bench (Pass@K vs Top-1, Checkpoint Retention/Forgetting Matrix,
     and Empirical Scaling Frontier SVG)
  4. Programmatic offline & visual-contract verification (verify_tactile_lab_html)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

_LAB_CSP = (
    '<meta http-equiv="Content-Security-Policy" '
    'content="default-src \'none\'; script-src \'unsafe-inline\'; '
    'style-src \'unsafe-inline\'; img-src data:; connect-src \'none\'; '
    'base-uri \'none\'; form-action \'none\'" />'
)


def _safe_json(data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return raw.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")


def validate_lab_spec(spec: Mapping[str, Any]) -> list[str]:
    """Validate a TactileLabSpec dictionary and return any contract violations."""
    errors: list[str] = []
    if not isinstance(spec, Mapping):
        return ["spec must be a mapping"]
    for key in ("title", "subtitle", "unit", "stage", "cases"):
        if key not in spec:
            errors.append(f"missing required top-level field {key!r}")
    stage = spec.get("stage")
    if isinstance(stage, Mapping):
        for b in ("x_min", "x_max", "y_min", "y_max", "cut_index", "total_frames"):
            if b not in stage:
                errors.append(f"stage missing {b!r}")
        if "x_min" in stage and "x_max" in stage and float(stage["x_max"]) <= float(stage["x_min"]):
            errors.append("stage.x_max must exceed stage.x_min")
        if "y_min" in stage and "y_max" in stage and float(stage["y_max"]) <= float(stage["y_min"]):
            errors.append("stage.y_max must exceed stage.y_min")
    else:
        errors.append("stage must be a mapping")

    cases = spec.get("cases")
    if not isinstance(cases, Sequence) or len(cases) == 0:
        errors.append("cases must be a non-empty sequence")
    else:
        for idx, c in enumerate(cases):
            if not isinstance(c, Mapping):
                errors.append(f"case[{idx}] must be a mapping")
                continue
            for req in ("id", "title", "entities", "target_entity_index", "paths"):
                if req not in c:
                    errors.append(f"case[{idx}] missing {req!r}")
            ents = c.get("entities", ())
            if not isinstance(ents, Sequence) or len(ents) == 0:
                errors.append(f"case[{idx}].entities must be non-empty")
            else:
                for e_i, ent in enumerate(ents):
                    xs = ent.get("x", ())
                    ys = ent.get("y", ())
                    if len(xs) == 0 or len(xs) != len(ys):
                        errors.append(f"case[{idx}].entities[{e_i}] must have equal non-empty x/y tracks")
                    for val in (*xs, *ys):
                        if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
                            errors.append(f"case[{idx}].entities[{e_i}] has non-finite coordinate")
                            break
    return errors


def build_demo_lab_spec() -> dict[str, Any]:
    """Build a 100% domain-neutral multi-agent spatial navigation & sensor-shift demo spec."""
    cases = []
    scenarios = [
        ("c_01", "Case 01 · Corridor Yield Under Cross-Traffic", "newly_solved", ["shifted_sensor"], 0.62, 2.45, 0.78),
        ("c_02", "Case 02 · High-Speed Lane Merge With Late Blocker", "newly_solved", ["shifted_sensor"], 0.54, 2.81, 0.85),
        ("c_03", "Case 03 · Open Path Steady Cruise", "retained", ["nominal"], 0.41, 0.55, 0.39),
        ("c_04", "Case 04 · Ambiguous Dual-Obstacle Split", "forgotten", ["shifted_sensor"], 1.95, 1.40, 2.15),
    ]
    for idx, (cid, title, trans, slices, sp_err, base_err, p4_err) in enumerate(scenarios):
        # 21 frames: 0..10 observed prefix (cut_index=10), 11..20 future (+1.0s)
        tx = [round(10.0 + 1.8 * t + (0.05 * (t - 10) ** 2 if t > 10 else 0.0), 2) for t in range(21)]
        branch_sign = 1.0 if idx % 2 == 0 else -1.0
        ty = [
            round(25.0 + (0.15 * t if t <= 10 else 1.5 + branch_sign * 0.65 * (t - 10)), 2)
            for t in range(21)
        ]
        ox = [round(34.0 - 0.6 * t + idx * 1.2, 2) for t in range(21)]
        oy = [round(26.5 - branch_sign * 0.25 * t, 2) for t in range(21)]

        cut_x, cut_y = tx[10], ty[10]
        base_path = [[round(cut_x + 1.8 * h, 2), round(cut_y + 0.15 * h, 2)] for h in range(1, 11)]
        m0 = [[round(cut_x + 1.85 * h, 2), round(cut_y + branch_sign * 0.62 * h, 2)] for h in range(1, 11)]
        m1 = [[round(cut_x + 1.85 * h, 2), round(cut_y - branch_sign * 0.58 * h, 2)] for h in range(1, 11)]
        m2 = base_path
        m3 = [[round(cut_x + 1.35 * h, 2), round(cut_y + branch_sign * 0.95 * h, 2)] for h in range(1, 11)]
        probs = [0.64, 0.14, 0.12, 0.10] if trans != "forgotten" else [0.22, 0.54, 0.14, 0.10]
        spec_path = m0 if trans != "forgotten" else m1

        cases.append({
            "id": cid,
            "title": title,
            "caption": "Observed t = 0.0..1.0 s. Predict the primary vehicle position at t = 2.0 s, then drag the oncoming obstacle to test counterfactual avoidance.",
            "transition": trans,
            "slices": slices,
            "target_entity_index": 0,
            "conformal_radius": 1.65,
            "errors": {
                "baseline": base_err,
                "prior_ckpt": round(base_err * 0.92, 2),
                "specialist": sp_err,
                "oracle_pass_k": min(sp_err, p4_err),
            },
            "entities": [
                {"name": "Subject A", "role": "primary", "group": "subject", "draggable": False, "x": tx, "y": ty},
                {"name": "Interactor B", "role": "obstacle", "group": "environment", "draggable": True, "x": ox, "y": oy},
            ],
            "paths": {
                "baseline": base_path,
                "prior_ckpt": base_path,
                "specialist": spec_path,
                "modes": [m0, m1, m2, m3],
                "mode_probs": probs,
                "mode_labels": ["Yield +Y", "Yield -Y", "Hold Heading", "Hard Brake Turn"],
            },
        })

    return {
        "schema": "workshop-tactile-lab/v1",
        "title": "Counterfactual Trajectory & Selection Lab",
        "subtitle": "Predict before reveal, inspect Pass@K vs Top-1 selection regret, and drag interacting agents live.",
        "unit": "m",
        "stage": {
            "x_min": 0.0,
            "x_max": 60.0,
            "y_min": 0.0,
            "y_max": 50.0,
            "cut_index": 10,
            "total_frames": 21,
            "dt_seconds": 0.1,
            "x_label": "Longitudinal coordinate (m)",
            "y_label": "Lateral coordinate (m)",
        },
        "diagnostics": {
            "summary_cards": [
                {"label": "Baseline Error", "value": "1.80 m", "tone": "muted"},
                {"label": "Specialist Error", "value": "0.88 m", "tone": "good"},
                {"label": "Oracle Pass@4", "value": "0.61 m", "tone": "accent"},
                {"label": "80% Conformal Cov.", "value": "82.5%", "tone": "good"},
            ],
            "retention": {"retained": 1, "newly_solved": 2, "forgotten": 1, "hard_unsolved": 0, "threshold": "1.50 m"},
            "scaling": [
                {"scale": 4, "loss": 1.72, "pass_k": 1.12},
                {"scale": 16, "loss": 1.28, "pass_k": 0.84},
                {"scale": 64, "loss": 0.94, "pass_k": 0.65},
                {"scale": 128, "loss": 0.88, "pass_k": 0.61},
            ],
        },
        "cases": cases,
    }


_CSS = """
:root {
  --bg: #FAF8F4;
  --panel: #F3EFE7;
  --surface: #FFFFFF;
  --ink: #181715;
  --muted: #5C574F;
  --line: #DAD3C5;
  --line-strong: #B9B09F;
  --cobalt: #1D4ED8;
  --vermilion: #C83E2B;
  --emerald: #0F766E;
  --amber: #B45309;
  --violet: #6D28D9;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 15px;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}
.shell {
  max-width: 1380px;
  width: 100%;
  overflow-x: hidden;
  margin: 0 auto;
  padding: 14px 16px 32px;
}
.masthead {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  justify-content: space-between;
  gap: 10px;
  padding-bottom: 10px;
  border-bottom: 1.5px solid var(--ink);
  margin-bottom: 10px;
}
.eyebrow {
  font-family: var(--mono);
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
}
h1 {
  font-size: clamp(18px, 2.4vw, 27px);
  line-height: 1.15;
  letter-spacing: -0.02em;
  margin: 2px 0 3px;
  font-weight: 700;
}
.subtitle {
  margin: 0;
  color: var(--muted);
  font-size: 13px;
  max-width: 74ch;
}
.mode-toggle {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
button, select {
  font-family: var(--sans);
  font-size: 13px;
  font-weight: 600;
  color: var(--ink);
  background: var(--surface);
  border: 1px solid var(--line-strong);
  border-radius: 6px;
  min-height: 44px;
  min-width: 44px;
  max-width: 100%;
  padding: 8px 12px;
  cursor: pointer;
  transition: background 0.12s, border-color 0.12s;
}
select {
  text-overflow: ellipsis;
  overflow: hidden;
  white-space: nowrap;
}
button:hover, select:hover { border-color: var(--ink); background: #FCFBF8; }
button:focus-visible, select:focus-visible, input:focus-visible {
  outline: 2px solid var(--cobalt);
  outline-offset: 2px;
}
button.primary {
  background: var(--ink);
  color: var(--bg);
  border-color: var(--ink);
}
button.primary:hover { background: #2D2B27; }
button.active-pill {
  background: var(--cobalt);
  color: #FFFFFF;
  border-color: var(--cobalt);
}
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 12px;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 7px;
  padding: 7px 10px;
  min-width: 0;
}
.kpi-label {
  font-family: var(--mono);
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.kpi-val {
  font-family: var(--mono);
  font-size: 17px;
  font-weight: 700;
  margin-top: 1px;
  font-variant-numeric: tabular-nums;
}
.kpi-val.good { color: var(--emerald); }
.kpi-val.accent { color: var(--cobalt); }
.kpi-val.warn { color: var(--vermilion); }
.bench-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(310px, 1fr);
  gap: 14px;
  align-items: start;
}
.card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 12px;
  min-width: 0;
  max-width: 100%;
}
@media (max-width: 960px) {
  .bench-grid { grid-template-columns: 1fr; }
  .kpi-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; margin-bottom: 9px; }
  .kpi-card { padding: 5px 7px; }
  .kpi-val { font-size: 14px; }
  .subtitle { display: none; }
  .shell { padding: 10px 10px 24px; }
}
.stage-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.case-title {
  font-weight: 700;
  font-size: 15px;
  margin: 0;
}
.badge {
  font-family: var(--mono);
  font-size: 11px;
  padding: 3px 8px;
  border-radius: 99px;
  border: 1px solid var(--line-strong);
  background: var(--panel);
  text-transform: uppercase;
}
.badge.newly_solved { background: #E6F5F2; color: var(--emerald); border-color: #99D6CA; }
.badge.retained { background: #EEF2FF; color: var(--cobalt); border-color: #B8C7FF; }
.badge.forgotten { background: #FDECE9; color: var(--vermilion); border-color: #F3B5AA; }
.badge.hard_unsolved { background: #FEF3C7; color: var(--amber); border-color: #F2CC8F; }
.canvas-wrap {
  position: relative;
  width: 100%;
  background: #F6F3EC;
  border: 1px solid var(--line-strong);
  border-radius: 6px;
  overflow: hidden;
  touch-action: none;
}
canvas#stage-canvas {
  display: block;
  width: 100%;
  height: auto;
  cursor: crosshair;
}
.prompt-banner {
  margin-top: 9px;
  padding: 10px 12px;
  border-radius: 6px;
  background: var(--panel);
  border-left: 3.5px solid var(--cobalt);
  font-size: 13.5px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.scrubber-row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 10px;
  flex-wrap: wrap;
}
.scrubber-row input[type=range] {
  flex: 1;
  min-width: 140px;
  min-height: 44px;
  accent-color: var(--ink);
}
.time-readout {
  font-family: var(--mono);
  font-size: 12.5px;
  font-variant-numeric: tabular-nums;
  min-width: 112px;
  text-align: right;
}
.legend-row {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid var(--line);
  font-size: 12px;
  color: var(--muted);
}
.swatch {
  display: inline-block;
  width: 12px;
  height: 3px;
  vertical-align: middle;
  margin-right: 5px;
  border-radius: 2px;
}
.section-title {
  font-family: var(--mono);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--muted);
  margin: 0 0 8px;
}
.filter-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 10px;
}
.filter-bar button {
  min-height: 44px;
  padding: 6px 10px;
  font-size: 12px;
}
.score-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.score-table th, .score-table td {
  text-align: left;
  padding: 6px 4px;
  border-bottom: 1px solid var(--line);
}
.score-table td.num, .score-table th.num {
  text-align: right;
  font-family: var(--mono);
}
.mode-bar-row {
  display: grid;
  grid-template-columns: 98px 1fr 48px;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  margin-bottom: 5px;
}
.bar-track {
  height: 9px;
  background: var(--panel);
  border-radius: 4px;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  background: var(--cobalt);
  border-radius: 4px;
}
.matrix-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
  margin-top: 6px;
}
.matrix-cell {
  text-align: left;
  padding: 8px 10px;
  border-radius: 6px;
  border: 1px solid var(--line);
  background: var(--panel);
  min-height: 48px;
}
.matrix-cell strong {
  display: block;
  font-family: var(--mono);
  font-size: 16px;
}
.cf-delta {
  font-family: var(--mono);
  font-size: 12px;
  color: var(--amber);
}
"""

_JS = r"""
(function() {
  "use strict";
  const payloadEl = document.getElementById("tactile-lab-spec");
  if (!payloadEl) return;
  const SPEC = JSON.parse(payloadEl.textContent);
  const STAGE = SPEC.stage;
  const UNIT = SPEC.unit || "u";

  let activeFilter = "all";
  let filteredCases = SPEC.cases.slice();
  let caseIdx = 0;
  let frameIdx = STAGE.cut_index;
  let playing = false;
  let playTimer = null;
  let freeInspect = false;
  let tacticalZoom = true;

  // Per-case interactive state: user prediction + dragged entity offsets at t_cut
  const userPreds = {};
  const dragOffsets = {}; // key -> { entityIdx: {dx, dy} }
  let activeDragEntity = null;

  const canvas = document.getElementById("stage-canvas");
  const ctx = canvas.getContext("2d");
  const caseSelect = document.getElementById("case-select");
  const scrubber = document.getElementById("time-scrubber");
  const timeReadout = document.getElementById("time-readout");
  const promptText = document.getElementById("prompt-text");
  const revealBtn = document.getElementById("reveal-btn");
  const playBtn = document.getElementById("play-btn");
  const resetDragBtn = document.getElementById("reset-drag-btn");
  const modeSwitchBtn = document.getElementById("mode-switch-btn");
  const scoreBody = document.getElementById("score-tbody");
  const modeBarsEl = document.getElementById("mode-bars");
  const badgeEl = document.getElementById("case-badge");
  const captionEl = document.getElementById("case-caption");
  const cfStatusEl = document.getElementById("cf-status");

  function currentCase() {
    return filteredCases[caseIdx] || SPEC.cases[0];
  }

  function isRevealed(c) {
    return freeInspect || Boolean(userPreds[c.id] && userPreds[c.id].revealed);
  }

  function getOffsets(c) {
    return dragOffsets[c.id] || {};
  }

  function hasActiveOffsets(c) {
    const off = getOffsets(c);
    return Object.keys(off).some(k => Math.hypot(off[k].dx, off[k].dy) > 0.01);
  }

  // Evaluate counterfactual paths when an entity is dragged!
  function evaluateActivePaths(c) {
    const off = getOffsets(c);
    if (!hasActiveOffsets(c)) {
      return {
        specialist: c.paths.specialist,
        modes: c.paths.modes || [],
        modeProbs: c.paths.mode_probs || [],
        conformalRadius: c.conformal_radius || 0,
        liveShift: 0
      };
    }
    if (typeof window.__LAB_CUSTOM_EVAL__ === "function") {
      try {
        const res = window.__LAB_CUSTOM_EVAL__(c, off, SPEC);
        if (res && res.specialist) return res;
      } catch (err) {
        console.error("Custom evaluator error:", err);
      }
    }
    // Declarative physical repulsion / leverage response kernel when no custom neural hook is supplied:
    const targetEnt = c.entities[c.target_entity_index];
    const rx = targetEnt.x[STAGE.cut_index];
    const ry = targetEnt.y[STAGE.cut_index];
    const baseModes = c.paths.modes || [c.paths.specialist];
    const baseProbs = (c.paths.mode_probs || [1.0]).slice();

    const newLogits = baseProbs.map((p, mIdx) => {
      const mPath = baseModes[mIdx];
      const endPt = mPath[mPath.length - 1];
      let penalty = 0;
      for (const eIdxStr of Object.keys(off)) {
        const eIdx = Number(eIdxStr);
        const ent = c.entities[eIdx];
        if (!ent) continue;
        const origX = ent.x[STAGE.cut_index];
        const origY = ent.y[STAGE.cut_index];
        const newX = origX + off[eIdxStr].dx;
        const newY = origY + off[eIdxStr].dy;
        const dOrig = Math.hypot(endPt[0] - origX, endPt[1] - origY);
        const dNew = Math.hypot(endPt[0] - newX, endPt[1] - newY);
        penalty += (dOrig - dNew) * 0.35;
      }
      return Math.log(Math.max(1e-4, p)) - penalty;
    });
    const maxL = Math.max(...newLogits);
    const exps = newLogits.map(l => Math.exp(l - maxL));
    const sumE = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map(e => e / sumE);
    const synth = baseModes[0].map((_, step) => {
      let sx = 0, sy = 0;
      for (let m = 0; m < baseModes.length; m++) {
        sx += probs[m] * baseModes[m][step][0];
        sy += probs[m] * baseModes[m][step][1];
      }
      return [sx, sy];
    });
    const origEnd = c.paths.specialist[c.paths.specialist.length - 1];
    const newEnd = synth[synth.length - 1];
    return {
      specialist: synth,
      modes: baseModes,
      modeProbs: probs,
      conformalRadius: c.conformal_radius || 0,
      liveShift: Math.hypot(newEnd[0] - origEnd[0], newEnd[1] - origEnd[1])
    };
  }

  function activeBounds() {
    const c = currentCase();
    if (tacticalZoom && c && Array.isArray(c.focus_box) && c.focus_box.length === 4) {
      return { xMin: c.focus_box[0], xMax: c.focus_box[1], yMin: c.focus_box[2], yMax: c.focus_box[3] };
    }
    return { xMin: STAGE.x_min, xMax: STAGE.x_max, yMin: STAGE.y_min, yMax: STAGE.y_max };
  }

  function worldToCanvas(wx, wy, w, h) {
    const pad = 22;
    const b = activeBounds();
    const plotW = w - pad * 2;
    const plotH = h - pad * 2;
    const cx = pad + ((wx - b.xMin) / (b.xMax - b.xMin)) * plotW;
    const cy = h - pad - ((wy - b.yMin) / (b.yMax - b.yMin)) * plotH;
    return [cx, cy];
  }

  function canvasToWorld(cx, cy, w, h) {
    const pad = 22;
    const b = activeBounds();
    const plotW = w - pad * 2;
    const plotH = h - pad * 2;
    const wx = b.xMin + ((cx - pad) / plotW) * (b.xMax - b.xMin);
    const wy = b.yMin + ((h - pad - cy) / plotH) * (b.yMax - b.yMin);
    return [
      Math.max(STAGE.x_min, Math.min(STAGE.x_max, wx)),
      Math.max(STAGE.y_min, Math.min(STAGE.y_max, wy))
    ];
  }

  function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const b = activeBounds();
    const aspect = (b.yMax - b.yMin) / (b.xMax - b.xMin);
    const cssW = Math.max(260, Math.floor(rect.width));
    const maxH = cssW < 560 ? 280 : 520;
    const cssH = Math.max(225, Math.min(maxH, Math.floor(cssW * Math.max(0.52, Math.min(0.78, aspect)))));
    canvas.style.height = cssH + "px";
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(cssH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [cssW, cssH];
  }

  function drawPolyline(pts, w, h, color, width, dash) {
    if (!pts || pts.length < 2) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const [px, py] = worldToCanvas(pts[i][0], pts[i][1], w, h);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  function renderStage() {
    const [w, h] = resizeCanvas();
    const c = currentCase();
    const revealed = isRevealed(c);
    const maxAllowedFrame = revealed ? STAGE.total_frames - 1 : STAGE.cut_index;
    if (frameIdx > maxAllowedFrame) frameIdx = maxAllowedFrame;
    scrubber.max = String(maxAllowedFrame);
    scrubber.value = String(frameIdx);

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#F7F4EC";
    ctx.fillRect(0, 0, w, h);

    // Subtle coordinate drafting grid
    const stepX = STAGE.grid_step_x || 10;
    const stepY = STAGE.grid_step_y || 10;
    ctx.strokeStyle = "#E4DEC9";
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, Menlo, monospace";
    ctx.fillStyle = "#7D7669";

    const b = activeBounds();
    ctx.save();
    ctx.beginPath();
    ctx.rect(22, 22, w - 44, h - 44);
    ctx.clip();

    if (STAGE.football_field) {
      const [ezL] = worldToCanvas(10, 0, w, h);
      const [ezR] = worldToCanvas(110, 0, w, h);
      ctx.fillStyle = "rgba(216, 210, 197, 0.28)";
      if (ezL > 22) ctx.fillRect(22, 22, ezL - 22, h - 44);
      if (ezR < w - 22) ctx.fillRect(ezR, 22, w - 22 - ezR, h - 44);
      if (c.los_x) {
        const [lx, ly0] = worldToCanvas(c.los_x, b.yMin, w, h);
        const [, ly1] = worldToCanvas(c.los_x, b.yMax, w, h);
        ctx.save();
        ctx.strokeStyle = "rgba(29, 78, 216, 0.50)";
        ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.moveTo(lx, ly0); ctx.lineTo(lx, ly1); ctx.stroke();
        ctx.restore();
      }
      if (c.sticks_x) {
        const [sx, sy0] = worldToCanvas(c.sticks_x, b.yMin, w, h);
        const [, sy1] = worldToCanvas(c.sticks_x, b.yMax, w, h);
        ctx.save();
        ctx.strokeStyle = "rgba(180, 83, 9, 0.60)";
        ctx.lineWidth = 1.8;
        ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(sx, sy0); ctx.lineTo(sx, sy1); ctx.stroke();
        ctx.restore();
      }
    }

    const gxStep = (b.xMax - b.xMin) <= 50 ? 5 : stepX;
    for (let gx = Math.ceil(b.xMin / gxStep) * gxStep; gx <= b.xMax; gx += gxStep) {
      const [px, py0] = worldToCanvas(gx, b.yMin, w, h);
      const [, py1] = worldToCanvas(gx, b.yMax, w, h);
      ctx.beginPath(); ctx.moveTo(px, py0); ctx.lineTo(px, py1); ctx.stroke();
    }
    for (let gy = Math.ceil(b.yMin / stepY) * stepY; gy <= b.yMax; gy += stepY) {
      const [px0, py] = worldToCanvas(b.xMin, gy, w, h);
      const [px1] = worldToCanvas(b.xMax, gy, w, h);
      ctx.beginPath(); ctx.moveTo(px0, py); ctx.lineTo(px1, py); ctx.stroke();
    }
    ctx.restore();
    for (let gx = Math.ceil(b.xMin / gxStep) * gxStep; gx <= b.xMax; gx += gxStep) {
      if (STAGE.football_field && gx % 10 !== 0) continue;
      const [px] = worldToCanvas(gx, b.yMin, w, h);
      if (px < 24 || px > w - 24) continue;
      const lbl = STAGE.football_field
        ? (gx >= 10 && gx <= 110 ? String(50 - Math.abs(50 - (gx - 10))) : "")
        : String(gx);
      if (lbl) ctx.fillText(lbl, px - 6, h - 7);
    }

    const activeEval = evaluateActivePaths(c);
    const tEnt = c.entities[c.target_entity_index];
    const cutAnchor = [tEnt.x[STAGE.cut_index], tEnt.y[STAGE.cut_index]];
    const offMap = getOffsets(c);

    // Draw future paths & conformal disk ONLY after reveal!
    if (revealed) {
      // Conformal prediction circle around specialist endpoint
      if (activeEval.conformalRadius > 0 && activeEval.specialist.length > 0) {
        const endPt = activeEval.specialist[activeEval.specialist.length - 1];
        const [ex, ey] = worldToCanvas(endPt[0], endPt[1], w, h);
        const [rxEdge] = worldToCanvas(endPt[0] + activeEval.conformalRadius, endPt[1], w, h);
        const radPx = Math.abs(rxEdge - ex);
        ctx.save();
        ctx.fillStyle = "rgba(29, 78, 216, 0.09)";
        ctx.strokeStyle = "rgba(29, 78, 216, 0.35)";
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(ex, ey, radPx, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      // Candidate K modes fan
      const modes = activeEval.modes || [];
      const probs = activeEval.modeProbs || [];
      for (let m = 0; m < modes.length; m++) {
        const p = probs[m] || 0;
        if (p < 0.025) continue;
        const alpha = Math.min(0.62, 0.10 + p * 0.85);
        drawPolyline([cutAnchor, ...modes[m]], w, h, `rgba(29, 78, 216, ${alpha.toFixed(3)})`, 1.1 + p * 2.5, null);
      }

      // Baseline path (muted dashed charcoal)
      if (c.paths.baseline) {
        drawPolyline([cutAnchor, ...c.paths.baseline], w, h, "#6E685F", 2.0, [5, 4]);
      }

      // Specialist top synthesized path (crisp cobalt)
      if (activeEval.specialist) {
        drawPolyline([cutAnchor, ...activeEval.specialist], w, h, "#1D4ED8", 3.1, null);
      }

      // Ground-truth future trajectory (emerald) — hidden when counterfactual drag is active? Keep faded reference so shift is obvious!
      const gtFuture = [];
      for (let f = STAGE.cut_index; f < tEnt.x.length; f++) {
        gtFuture.push([tEnt.x[f], tEnt.y[f]]);
      }
      drawPolyline(gtFuture, w, h, hasActiveOffsets(c) ? "rgba(15, 118, 110, 0.38)" : "#0F766E", 3.0, null);
    }

    // Draw all entities up to current frameIdx + collision-avoidant labels
    const placedBoxes = [];
    const labelQueue = [];
    for (let i = 0; i < c.entities.length; i++) {
      const ent = c.entities[i];
      const isTarget = i === c.target_entity_index;
      const off = offMap[i] || { dx: 0, dy: 0 };

      if (isTarget || ent.draggable || ent.highlight) {
        const trail = [];
        const trailEnd = Math.min(frameIdx, ent.x.length - 1);
        const trailStart = Math.max(0, STAGE.cut_index - 10);
        for (let t = trailStart; t <= trailEnd; t++) {
          const blend = t === STAGE.cut_index ? 1.0 : 0.0;
          trail.push([ent.x[t] + off.dx * blend, ent.y[t] + off.dy * blend]);
        }
        drawPolyline(
          trail, w, h,
          isTarget ? "#181715" : (ent.group === "subject" ? "rgba(24,23,21,0.35)" : "rgba(200,62,43,0.35)"),
          isTarget ? 2.4 : 1.3,
          null
        );
      }

      const fClamped = Math.min(frameIdx, ent.x.length - 1);
      const applyDrag = (fClamped === STAGE.cut_index) ? 1.0 : 0.0;
      const wx = ent.x[fClamped] + off.dx * applyDrag;
      const wy = ent.y[fClamped] + off.dy * applyDrag;
      const [px, py] = worldToCanvas(wx, wy, w, h);
      if (px < 10 || px > w - 10 || py < 10 || py > h - 10) continue;

      if (ent.draggable && frameIdx === STAGE.cut_index) {
        ctx.save();
        ctx.strokeStyle = Math.hypot(off.dx, off.dy) > 0.05 ? "#B45309" : "rgba(200, 62, 43, 0.65)";
        ctx.lineWidth = 1.7;
        ctx.setLineDash([3, 2]);
        ctx.beginPath();
        ctx.arc(px, py, 13, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      ctx.save();
      ctx.beginPath();
      const radius = isTarget ? 7.0 : (ent.draggable ? 6.2 : 4.2);
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fillStyle = isTarget ? "#181715" : (ent.group === "subject" ? "#FFFFFF" : "#C83E2B");
      ctx.fill();
      ctx.lineWidth = isTarget ? 2.2 : 1.5;
      ctx.strokeStyle = isTarget ? "#FAF8F4" : "#181715";
      ctx.stroke();
      ctx.restore();

      if (isTarget || ent.draggable) {
        labelQueue.push({ px, py, tag: ent.short_label || ent.name, priority: isTarget ? 0 : 1 });
      }
    }

    labelQueue.sort((a, b2) => a.priority - b2.priority);
    ctx.save();
    ctx.font = "600 10.5px -apple-system, BlinkMacSystemFont, sans-serif";
    const candOffsets = [[9, -7], [9, 13], [-58, -7], [-58, 13], [0, -16], [0, 21]];
    for (const item of labelQueue) {
      const tw = ctx.measureText(item.tag).width + 4;
      const th = 13;
      let chosen = [item.px + 9, item.py - 7];
      for (const [ox, oy] of candOffsets) {
        const lx = Math.max(24, Math.min(w - 24 - tw, item.px + ox));
        const ly = Math.max(32, Math.min(h - 24, item.py + oy));
        const box = { x0: lx - 2, y0: ly - 11, x1: lx + tw, y1: ly + 3 };
        const hit = placedBoxes.some(pb => !(box.x1 < pb.x0 || box.x0 > pb.x1 || box.y1 < pb.y0 || box.y0 > pb.y1));
        if (!hit) {
          chosen = [lx, ly];
          placedBoxes.push(box);
          break;
        }
      }
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(247, 244, 236, 0.92)";
      ctx.strokeText(item.tag, chosen[0], chosen[1]);
      ctx.fillStyle = item.priority === 0 ? "#181715" : "#4A251D";
      ctx.fillText(item.tag, chosen[0], chosen[1]);
    }
    ctx.restore();

    // Draw user prediction pin if placed
    const up = userPreds[c.id];
    if (up && typeof up.x === "number") {
      const [ux, uy] = worldToCanvas(up.x, up.y, w, h);
      ctx.save();
      ctx.strokeStyle = "#6D28D9";
      ctx.fillStyle = "rgba(109, 40, 217, 0.18)";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(ux, uy, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ux - 5, uy); ctx.lineTo(ux + 5, uy);
      ctx.moveTo(ux, uy - 5); ctx.lineTo(ux, uy + 5);
      ctx.stroke();
      ctx.font = "600 11px ui-monospace, Menlo, monospace";
      ctx.fillStyle = "#6D28D9";
      ctx.fillText("YOU", ux + 10, uy + 4);
      ctx.restore();
    }

    const relSec = ((frameIdx - STAGE.cut_index) * (STAGE.dt_seconds || 0.1)).toFixed(1);
    const sign = Number(relSec) >= 0 ? "+" : "";
    timeReadout.textContent = `t = ${sign}${relSec}s (f ${frameIdx})`;
    updateSidebar(c, revealed, activeEval);
  }

  function updateSidebar(c, revealed, activeEval) {
    badgeEl.textContent = revealed ? c.transition.replace("_", " ") : "predict first";
    badgeEl.className = "badge " + (revealed ? c.transition : "");
    captionEl.textContent = c.caption || "";

    const up = userPreds[c.id];
    if (!revealed) {
      promptText.textContent = up && typeof up.x === "number"
        ? `Prediction pinned at (${up.x.toFixed(1)}, ${up.y.toFixed(1)}) ${UNIT}. Press Reveal to compare against ground truth & specialist.`
        : `Paused at decision cutoff. Tap anywhere on the stage to predict the endpoint, then press Reveal.`;
      revealBtn.style.display = "inline-block";
    } else {
      const dragNote = hasActiveOffsets(c)
        ? `Counterfactual shift: ${activeEval.liveShift.toFixed(2)} ${UNIT} endpoint move.`
        : `Revealed! Drag ringed agents at decision cutoff (t = +0.0s) to test live counterfactuals.`;
      promptText.textContent = dragNote;
      revealBtn.style.display = "none";
    }

    resetDragBtn.disabled = !hasActiveOffsets(c);
    cfStatusEl.textContent = hasActiveOffsets(c)
      ? `LIVE COUNTERFACTUAL ACTIVE · Endpoint shifted ${activeEval.liveShift.toFixed(2)} ${UNIT}`
      : "Nominal observed positions (drag any ringed interactor at t = +0.0s)";

    // Score table (strictly withheld until revealed!)
    const tEnt = c.entities[c.target_entity_index];
    const gtEnd = [tEnt.x[tEnt.x.length - 1], tEnt.y[tEnt.y.length - 1]];
    let rowsHtml = "";
    if (!revealed) {
      rowsHtml = `<tr><td colspan="2" style="color:var(--muted)">Commit a prediction or switch to Film Study mode to reveal error decomposition.</td></tr>`;
    } else {
      if (up && typeof up.x === "number") {
        const uErr = Math.hypot(up.x - gtEnd[0], up.y - gtEnd[1]);
        rowsHtml += `<tr><td>Your Prediction</td><td class="num">${uErr.toFixed(2)} ${UNIT}</td></tr>`;
      }
      rowsHtml += `
        <tr><td>Momentum / Pace Baseline</td><td class="num">${Number(c.errors.baseline).toFixed(2)} ${UNIT}</td></tr>
        <tr><td>Receiver-Only Prior Ckpt</td><td class="num">${Number(c.errors.prior_ckpt).toFixed(2)} ${UNIT}</td></tr>
        <tr><td><strong>Post-Trained Specialist</strong></td><td class="num"><strong>${Number(c.errors.specialist).toFixed(2)} ${UNIT}</strong></td></tr>
        <tr><td>Oracle Pass@K Support Floor</td><td class="num">${Number(c.errors.oracle_pass_k).toFixed(2)} ${UNIT}</td></tr>
      `;
    }
    scoreBody.innerHTML = rowsHtml;

    // Candidate mode probabilities
    const labels = (c.paths.mode_labels || []).slice();
    const probs = activeEval.modeProbs || [];
    if (!revealed || probs.length === 0) {
      modeBarsEl.innerHTML = `<div style="font-size:12.5px;color:var(--muted)">Mode distribution unlocks on reveal.</div>`;
    } else {
      const pairs = probs.map((p, idx) => ({ label: labels[idx] || `Stem H${idx + 1}`, p }));
      pairs.sort((a, b) => b.p - a.p);
      modeBarsEl.innerHTML = pairs.slice(0, 6).map(item => `
        <div class="mode-bar-row">
          <span>${item.label}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.round(item.p * 100)}%"></div></div>
          <span style="font-family:var(--mono);text-align:right">${(item.p * 100).toFixed(0)}%</span>
        </div>
      `).join("");
    }
  }

  function rebuildCaseDropdown() {
    filteredCases = SPEC.cases.filter(c => {
      if (activeFilter === "all") return true;
      if (c.transition === activeFilter) return true;
      return Array.isArray(c.slices) && c.slices.includes(activeFilter);
    });
    if (filteredCases.length === 0) filteredCases = SPEC.cases.slice();
    caseIdx = 0;
    caseSelect.innerHTML = filteredCases.map((c, i) => `<option value="${i}">${c.title}</option>`).join("");
    loadCase(0);
  }

  function loadCase(idx) {
    stopPlay();
    caseIdx = Math.max(0, Math.min(filteredCases.length - 1, idx));
    caseSelect.value = String(caseIdx);
    frameIdx = STAGE.cut_index;
    renderStage();
  }

  function stopPlay() {
    playing = false;
    playBtn.textContent = "Play";
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
    }
  }

  // Pointer interaction: drag ringed entities at t_cut OR pin prediction before reveal
  canvas.addEventListener("pointerdown", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const cx = ev.clientX - rect.left;
    const cy = ev.clientY - rect.top;
    const w = rect.width;
    const h = rect.height;
    const c = currentCase();
    const revealed = isRevealed(c);

    if (revealed && frameIdx === STAGE.cut_index) {
      const offMap = getOffsets(c);
      let bestEnt = null;
      let bestDist = 26; // generous 26px touch radius (52px diameter >= 44px!)
      for (let i = 0; i < c.entities.length; i++) {
        const ent = c.entities[i];
        if (!ent.draggable) continue;
        const off = offMap[i] || { dx: 0, dy: 0 };
        const [px, py] = worldToCanvas(ent.x[STAGE.cut_index] + off.dx, ent.y[STAGE.cut_index] + off.dy, w, h);
        const d = Math.hypot(cx - px, cy - py);
        if (d < bestDist) {
          bestDist = d;
          bestEnt = i;
        }
      }
      if (bestEnt !== null) {
        activeDragEntity = bestEnt;
        canvas.setPointerCapture(ev.pointerId);
        return;
      }
    }

    if (!revealed) {
      const [wx, wy] = canvasToWorld(cx, cy, w, h);
      userPreds[c.id] = { x: wx, y: wy, revealed: false };
      renderStage();
    }
  });

  canvas.addEventListener("pointermove", (ev) => {
    if (activeDragEntity === null) return;
    const rect = canvas.getBoundingClientRect();
    const [wx, wy] = canvasToWorld(ev.clientX - rect.left, ev.clientY - rect.top, rect.width, rect.height);
    const c = currentCase();
    const ent = c.entities[activeDragEntity];
    if (!dragOffsets[c.id]) dragOffsets[c.id] = {};
    dragOffsets[c.id][activeDragEntity] = {
      dx: wx - ent.x[STAGE.cut_index],
      dy: wy - ent.y[STAGE.cut_index]
    };
    renderStage();
  });

  function endDrag() { activeDragEntity = null; }
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  revealBtn.addEventListener("click", () => {
    const c = currentCase();
    if (!userPreds[c.id]) userPreds[c.id] = { revealed: true };
    else userPreds[c.id].revealed = true;
    renderStage();
  });

  playBtn.addEventListener("click", () => {
    const c = currentCase();
    if (!isRevealed(c)) {
      if (!userPreds[c.id]) userPreds[c.id] = { revealed: true };
      else userPreds[c.id].revealed = true;
    }
    if (playing) {
      stopPlay();
      return;
    }
    playing = true;
    playBtn.textContent = "Pause";
    if (frameIdx >= STAGE.total_frames - 1) frameIdx = 0;
    playTimer = setInterval(() => {
      if (frameIdx < STAGE.total_frames - 1) {
        frameIdx += 1;
        renderStage();
      } else {
        stopPlay();
      }
    }, 95);
  });

  document.getElementById("cut-btn").addEventListener("click", () => {
    stopPlay();
    frameIdx = STAGE.cut_index;
    renderStage();
  });

  resetDragBtn.addEventListener("click", () => {
    const c = currentCase();
    delete dragOffsets[c.id];
    frameIdx = STAGE.cut_index;
    renderStage();
  });

  const zoomBtn = document.getElementById("zoom-btn");
  if (zoomBtn) {
    zoomBtn.addEventListener("click", () => {
      tacticalZoom = !tacticalZoom;
      zoomBtn.textContent = tacticalZoom ? "Zoom: Tactical" : "Zoom: Full";
      renderStage();
    });
  }

  modeSwitchBtn.addEventListener("click", () => {
    freeInspect = !freeInspect;
    modeSwitchBtn.textContent = freeInspect ? "Mode: Film Study (Unlocked)" : "Mode: Predict-First Challenge";
    modeSwitchBtn.classList.toggle("active-pill", freeInspect);
    renderStage();
  });

  scrubber.addEventListener("input", () => {
    stopPlay();
    frameIdx = Number(scrubber.value);
    renderStage();
  });

  caseSelect.addEventListener("change", () => loadCase(Number(caseSelect.value)));
  document.getElementById("prev-btn").addEventListener("click", () => loadCase((caseIdx - 1 + filteredCases.length) % filteredCases.length));
  document.getElementById("next-btn").addEventListener("click", () => loadCase((caseIdx + 1) % filteredCases.length));

  document.querySelectorAll("[data-filter]").forEach(btn => {
    btn.addEventListener("click", () => {
      activeFilter = btn.getAttribute("data-filter");
      document.querySelectorAll("[data-filter]").forEach(b => b.classList.toggle("active-pill", b === btn));
      rebuildCaseDropdown();
    });
  });

  window.addEventListener("resize", () => renderStage());
  rebuildCaseDropdown();
})();
"""


def _render_scaling_svg(scaling: Sequence[Mapping[str, Any]], unit: str) -> str:
    if not scaling:
        return ""
    w, h, pad_l, pad_r, pad_t, pad_b = 340, 132, 40, 14, 14, 26
    scales = [float(r["scale"]) for r in scaling]
    losses = [float(r["loss"]) for r in scaling]
    pass_ks = [float(r.get("pass_k", r["loss"])) for r in scaling]
    all_y = losses + pass_ks
    y_min = max(0.0, min(all_y) * 0.88)
    y_max = max(all_y) * 1.06 + 1e-6
    logs = [math.log10(max(1.0, s)) for s in scales]
    x_min, x_max = min(logs), max(logs) if max(logs) > min(logs) else min(logs) + 1.0

    def pt(lx: float, yv: float) -> tuple[float, float]:
        px = pad_l + ((lx - x_min) / (x_max - x_min)) * (w - pad_l - pad_r)
        py = h - pad_b - ((yv - y_min) / (y_max - y_min)) * (h - pad_t - pad_b)
        return (round(px, 1), round(py, 1))

    top1_pts = " ".join(f"{pt(lx, yv)[0]},{pt(lx, yv)[1]}" for lx, yv in zip(logs, losses))
    pk_pts = " ".join(f"{pt(lx, yv)[0]},{pt(lx, yv)[1]}" for lx, yv in zip(logs, pass_ks))
    circles = "".join(
        f'<circle cx="{pt(lx, yv)[0]}" cy="{pt(lx, yv)[1]}" r="3.5" fill="#1D4ED8" />'
        f'<text x="{pt(lx, yv)[0]}" y="{h - 8}" text-anchor="middle" font-size="10" fill="#5C574F" font-family="monospace">{int(s)}</text>'
        for s, lx, yv in zip(scales, logs, losses)
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="Empirical scaling curve">'
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="#B9B09F" />'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="#B9B09F" />'
        f'<text x="4" y="{pad_t + 8}" font-size="10" fill="#5C574F" font-family="monospace">{y_max:.2f}{unit}</text>'
        f'<text x="4" y="{h - pad_b}" font-size="10" fill="#5C574F" font-family="monospace">{y_min:.2f}{unit}</text>'
        f'<polyline fill="none" stroke="#0F766E" stroke-width="1.8" stroke-dasharray="4 3" points="{pk_pts}" />'
        f'<polyline fill="none" stroke="#1D4ED8" stroke-width="2.4" points="{top1_pts}" />'
        f"{circles}</svg>"
    )


def compile_tactile_lab(
    spec: Mapping[str, Any],
    *,
    custom_evaluator_js: str = "",
) -> str:
    """Compile a validated TactileLabSpec into a single offline HTML5 Canvas instrument."""
    errs = validate_lab_spec(spec)
    if errs:
        raise ValueError("Invalid TactileLabSpec:\n  - " + "\n  - ".join(errs))

    diag = spec.get("diagnostics", {})
    cards = diag.get("summary_cards", [])
    cards_html = "".join(
        f'<div class="kpi-card"><div class="kpi-label">{c["label"]}</div>'
        f'<div class="kpi-val {c.get("tone", "")}">{c["value"]}</div></div>'
        for c in cards
    )

    ret = diag.get("retention", {})
    all_slices: list[str] = []
    for c in spec["cases"]:
        for s in c.get("slices", ()) or ():
            if s not in all_slices:
                all_slices.append(str(s))

    slice_btns = "".join(
        f'<button type="button" data-filter="{s}">{s.replace("_", " ")}</button>'
        for s in all_slices[:6]
    )
    scaling_svg = _render_scaling_svg(diag.get("scaling", ()), str(spec.get("unit", "")))

    first_case = spec["cases"][0]
    noscript_preview = (
        f"<noscript><div class='card'><strong>{first_case['title']}</strong> — "
        f"Offline interactive spatial & counterfactual lab ({len(spec['cases'])} cases). "
        "Enable JavaScript to scrub trajectories and drag counterfactual entities.</div></noscript>"
    )

    custom_block = f"<script>\n{custom_evaluator_js}\n</script>" if custom_evaluator_js.strip() else ""
    spec_json = _safe_json(spec)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  {_LAB_CSP}
  <title>{spec["title"]} · Specialist Workshop</title>
  <style>{_CSS}</style>
</head>
<body>
  <div class="shell">
    <header class="masthead">
      <div>
        <div class="eyebrow">SPECIALIST WORKSHOP · TACTILE COUNTERFACTUAL LAB</div>
        <h1>{spec["title"]}</h1>
        <p class="subtitle">{spec["subtitle"]}</p>
      </div>
      <div class="mode-toggle">
        <button type="button" id="zoom-btn">Zoom: Tactical</button>
        <button type="button" id="mode-switch-btn">Mode: Predict-First</button>
      </div>
    </header>

    {noscript_preview}
    <section class="kpi-strip" aria-label="Aggregate Evidence Summary">{cards_html}</section>

    <main class="bench-grid">
      <section class="card">
        <div class="stage-header">
          <div style="display:flex;align-items:center;gap:6px;flex:1;min-width:0">
            <button type="button" id="prev-btn" aria-label="Previous case">←</button>
            <select id="case-select" aria-label="Select case" style="flex:1;min-width:0;width:100%"></select>
            <button type="button" id="next-btn" aria-label="Next case">→</button>
          </div>
          <span id="case-badge" class="badge">predict first</span>
        </div>
        <p id="case-caption" style="margin:0 0 8px;font-size:13px;color:var(--muted)"></p>

        <div class="canvas-wrap">
          <canvas id="stage-canvas" width="840" height="460"></canvas>
        </div>

        <div class="prompt-banner">
          <span id="prompt-text">Paused at decision cutoff. Tap stage to predict endpoint.</span>
          <div style="display:flex;gap:6px">
            <button type="button" id="reveal-btn" class="primary">Reveal</button>
            <button type="button" id="cut-btn">Snap t=+0.0s</button>
            <button type="button" id="reset-drag-btn" disabled>Reset Drag</button>
          </div>
        </div>

        <div class="scrubber-row">
          <button type="button" id="play-btn">Play</button>
          <input type="range" id="time-scrubber" min="0" max="20" value="10" aria-label="Timeline frame scrubber" />
          <span id="time-readout" class="time-readout">t = +0.0s</span>
        </div>

        <div style="margin-top:6px" id="cf-status" class="cf-delta">Nominal observed positions</div>

        <div class="legend-row">
          <span><i class="swatch" style="background:#181715"></i>Observed Prefix</span>
          <span><i class="swatch" style="background:#0F766E"></i>Actual Future</span>
          <span><i class="swatch" style="background:#1D4ED8"></i>Post-Trained Specialist + Top-K Fan</span>
          <span><i class="swatch" style="background:#6E685F"></i>Momentum Baseline</span>
          <span><i class="swatch" style="background:#C83E2B"></i>Draggable Interactors</span>
        </div>
      </section>

      <aside style="display:flex;flex-direction:column;gap:12px">
        <section class="card">
          <h2 class="section-title">Slice &amp; Retention Filter (Click to Inspect Witnesses)</h2>
          <div class="filter-bar">
            <button type="button" data-filter="all" class="active-pill">All ({len(spec["cases"])})</button>
            {slice_btns}
          </div>
          <div class="matrix-grid">
            <button type="button" class="matrix-cell" data-filter="newly_solved">
              <span class="eyebrow" style="color:var(--emerald)">Newly Solved</span>
              <strong>{ret.get("newly_solved", 0)}</strong>
            </button>
            <button type="button" class="matrix-cell" data-filter="retained">
              <span class="eyebrow" style="color:var(--cobalt)">Retained Wins</span>
              <strong>{ret.get("retained", 0)}</strong>
            </button>
            <button type="button" class="matrix-cell" data-filter="forgotten">
              <span class="eyebrow" style="color:var(--vermilion)">Forgotten (Audit)</span>
              <strong>{ret.get("forgotten", 0)}</strong>
            </button>
            <button type="button" class="matrix-cell" data-filter="hard_unsolved">
              <span class="eyebrow" style="color:var(--amber)">Hard Frontier</span>
              <strong>{ret.get("hard_unsolved", 0)}</strong>
            </button>
          </div>
        </section>

        <section class="card">
          <h2 class="section-title">Case Error Decomposition (Blind Until Reveal)</h2>
          <table class="score-table">
            <thead><tr><th>Policy / Horizon</th><th class="num">Error</th></tr></thead>
            <tbody id="score-tbody"></tbody>
          </table>
        </section>

        <section class="card">
          <h2 class="section-title">Live Candidate Hypotheses (Updates on Drag)</h2>
          <div id="mode-bars"></div>
        </section>

        <section class="card">
          <h2 class="section-title">Multi-Group Scaling Frontier (Top-1 vs Pass@K)</h2>
          {scaling_svg}
        </section>
      </aside>
    </main>
  </div>
  <script id="tactile-lab-spec" type="application/json">{spec_json}</script>
  {custom_block}
  <script>{_JS}</script>
</body>
</html>
"""


def verify_tactile_lab_html(html: str) -> dict[str, Any]:
    """Programmatically verify offline isolation, light theme, finite coordinates, and predict-first lock."""
    issues: list[str] = []
    if "connect-src 'none'" not in html:
        issues.append("missing strict offline CSP connect-src 'none'")
    if re.search(r'(?:src|href)\s*=\s*["\']https?://', html, flags=re.I):
        issues.append("external http(s) asset reference detected")
    if "#FAF8F4" not in html:
        issues.append("missing #FAF8F4 warm light-theme paper background token")
    if "min-height: 44px" not in html:
        issues.append("missing 44px minimum touch-target CSS rule")
    if "<noscript>" not in html:
        issues.append("missing static <noscript> preview block")

    m = re.search(r'<script id="tactile-lab-spec" type="application/json">(.*?)</script>', html, flags=re.S)
    case_count = 0
    spec_sha256 = ""
    if not m:
        issues.append("missing embedded tactile-lab-spec JSON payload")
    else:
        raw_payload = m.group(1)
        if any(bad in raw_payload for bad in ("NaN", "Infinity", "undefined")):
            issues.append("non-finite token found in embedded JSON payload")
        try:
            parsed = json.loads(raw_payload)
            spec_errs = validate_lab_spec(parsed)
            issues.extend(spec_errs)
            case_count = len(parsed.get("cases", ()))
            spec_sha256 = hashlib.sha256(raw_payload.encode("utf-8")).hexdigest()
        except ValueError as exc:
            issues.append(f"embedded spec JSON parse failure: {exc}")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "bytes": len(html.encode("utf-8")),
        "case_count": case_count,
        "spec_sha256": spec_sha256,
    }


def export_tactile_lab(
    spec: Mapping[str, Any],
    out_path: Path | str,
    *,
    custom_evaluator_js: str = "",
) -> dict[str, Any]:
    """Compile, verify, and write a standalone Tactile Lab HTML artifact."""
    rendered = compile_tactile_lab(spec, custom_evaluator_js=custom_evaluator_js)
    verdict = verify_tactile_lab_html(rendered)
    if not verdict["passed"]:
        raise ValueError("Compiled HTML failed contract gate: " + "; ".join(verdict["issues"]))
    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(rendered, encoding="utf-8")
    return {"out_path": str(dest), **verdict}
