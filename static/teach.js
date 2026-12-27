"use strict";
const el = (id) => document.getElementById(id);
const say = (k, value) => (el(k).textContent = value);
const make = (tag, str = "") => {
  const node = document.createElement(tag);
  node.textContent = str;
  return node;
};
const pct = (x) => (x * 100).toFixed(1) + "%";
const score = (x) => x.toFixed(4);
const glyph = (x) => (x > 0 ? "↑ Up" : "↓ Down");
const money = (x) => (Math.abs(x) < 0.00005 ? "<0.0001" : score(Math.abs(x)));
const label = {
  start: "Before practice",
  hard: "Landings only",
  soft: "With hints",
  rotated: "Mixed-up hints",
  late: "Waiting teacher",
};
let share = 100,
  passes = 12,
  world = "stable",
  report,
  group = 0,
  dot = 0,
  working = false;
const panel = () => report.panels[world];
const match = (k) => el(k).value;
function buttons(name, values, get, set, unit = "") {
  const host = el(name);
  for (const n of values) {
    const b = make("button", n + unit);
    b.type = "button";
    b.setAttribute("aria-pressed", String(get() === n));
    b.onclick = () => {
      set(n);
      for (const q of host.children)
        q.setAttribute("aria-pressed", String(q === b));
    };
    host.append(b);
  }
}
buttons(
  "mix",
  [0, 25, 50, 75, 100],
  () => share,
  (n) => (share = n),
  "%",
);
buttons(
  "epochs",
  [1, 4, 12, 32],
  () => passes,
  (n) => (passes = n),
);
function focusTitle(target) {
  const title = el(target);
  title.setAttribute("tabindex", "-1");
  title.focus({ preventScroll: true });
  if (target === "inspectTitle") title.scrollIntoView({ block: "center" });
  else window.scrollTo(0, 0);
}
function settings() {
  el("results").hidden = true;
  el("setup").hidden = false;
  el("method").open = false;
  focusTitle("question");
}
const nextSeed = () =>
  (el("seed").value = String((Number(match("seed")) + 1) % 1000000));
el("another").onclick = nextSeed;
el("newSeed").onclick = () => {
  if (working) return;
  nextSeed();
  settings();
  el("settings").requestSubmit();
};
el("back").onclick = el("again").onclick = settings;
el("settings").onsubmit = async (e) => {
  e.preventDefault();
  if (working) return;
  const seed = el("seed").valueAsNumber;
  if (!Number.isInteger(seed) || seed < 0 || seed > 999999) {
    el("seed").focus();
    return;
  }
  working = true;
  el("settings")
    .querySelectorAll("button,input")
    .forEach((b) => (b.disabled = true));
  el("error").hidden = true;
  say("train", "Training three models…");
  const controller = new AbortController(),
    timer = setTimeout(() => controller.abort(), 12000);
  try {
    const response = await fetch("/api/forecast/teach", {
      method: "POST",
      credentials: "omit",
      cache: "no-store",
      signal: controller.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passes, seed, share }),
    });
    if (!response.ok) throw Error("Local request failed.");
    const data = await response.json(),
      cfg = data.config;
    if (
      cfg?.schema !== "teach-early/v1" ||
      cfg.seed !== seed ||
      cfg.passes !== passes ||
      cfg.share !== share ||
      !data.checkpoint ||
      !data.panels.stable?.decision?.range ||
      !data.panels.reversed?.decision?.range
    )
      throw Error("Incompatible report.");
    report = data;
    world = "stable";
    el("against").value = "hard";
    el("proof").open = false;
    el("between").open = false;
    const p = panel();
    // Show a concrete case with the biggest change in penalty. Keep it fixed when reversing the signal.
    let peak = -1;
    p.samples.forEach((rows, g) =>
      rows.forEach((row, i) => {
        const change = Math.abs(
          (row.actual - row.estimates.soft) ** 2 -
            (row.actual - row.estimates.hard) ** 2,
        );
        if (change > peak) {
          peak = change;
          group = g;
          dot = i;
        }
      }),
    );
    render();
    el("setup").hidden = true;
    el("results").hidden = false;
    focusTitle("answer");
  } catch {
    el("results").hidden = true;
    el("setup").hidden = false;
    el("error").hidden = false;
    say(
      "error",
      "Training didn’t finish. Check the local Workshop server, then try again. No score was recorded.",
    );
  } finally {
    clearTimeout(timer);
    working = false;
    el("settings")
      .querySelectorAll("button,input")
      .forEach((b) => (b.disabled = false));
    el("train").replaceChildren("Train all three ", make("span", "→"));
  }
};
function rect(svg, x, w, fill) {
  const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  bar.setAttribute("x", x);
  bar.setAttribute("width", w);
  bar.setAttribute("height", 10);
  bar.setAttribute("y", 1);
  bar.setAttribute("fill", fill);
  bar.setAttribute("rx", 1.5);
  svg.append(bar);
}
function row(name, value, penalty) {
  const line = make("div"),
    isCase = penalty !== undefined;
  line.className = "row" + (name === "soft" ? " ours" : "");
  line.append(make("strong", label[name]));
  if (isCase) line.append(make("em", pct(value)));
  line.append(make("b", score(isCase ? penalty : value)));
  const chart = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  chart.setAttribute("viewBox", "0 0 300 12");
  chart.setAttribute("preserveAspectRatio", "none");
  chart.setAttribute("aria-hidden", "true");
  rect(chart, 0, 300, "#dbe5de");
  rect(
    chart,
    0,
    300 * value,
    name === "soft" ? "#0c7a6b" : name === "late" ? "#be5a29" : "#67858c",
  );
  if (isCase) rect(chart, 149, 2, "#0c3130");
  line.append(chart);
  return line;
}
const saved = (g) =>
  panel().by_group[match("against")][g] - panel().by_group.soft[g];
function inspect() {
  const p = panel(),
    sample = p.samples[group][dot],
    v = sample.estimates;
  say("index", "Group " + (group + 1) + " · Dot " + (dot + 1) + " of 16");
  say("first", glyph(sample.cue));
  say("second", glyph(sample.later));
  say("truth", glyph(sample.actual));
  el("forecasts").replaceChildren(
    ...["hard", "soft", "rotated", "late"].map((k) =>
      row(k, v[k], (sample.actual - v[k]) ** 2),
    ),
  );
  const before = (v.hard - sample.actual) ** 2,
    after = (v.soft - sample.actual) ** 2;
  let note =
    sample.change === "same"
      ? v.hard >= 0.5 === (sample.actual === 1)
        ? "Both called it correctly."
        : "Both missed the direction."
      : sample.change === "improved"
        ? "Hints fixed a miss."
        : "Hints spoiled a correct call.";
  if (after !== before)
    note +=
      " The hints " +
      (after < before ? "lowered" : "raised") +
      " the penalty by " +
      money(after - before) +
      ".";
  else note += " The penalty stayed the same.";
  say("case", note);
  say(
    "math",
    "An upward landing scores 1 and a downward landing scores 0. A forecast of 50% or higher calls up. Square the gap between the predicted chance of up and the landing. Here the taught model scored (" +
      score(v.soft) +
      " − " +
      sample.actual +
      ")² ≈ " +
      score(after) +
      ". The mean across dots is called the Brier score.",
  );
  const diff = saved(group);
  say(
    "groupText",
    "Group " +
      (group + 1) +
      " · " +
      (diff === 0
        ? "Tied"
        : (diff > 0 ? "Hints saved " : "Hints cost ") + money(diff)) +
      " vs " +
      label[match("against")].toLowerCase(),
  );
  for (const b of el("plot").children)
    b.setAttribute("aria-pressed", String(Number(b.dataset.group) === group));
}
function plot() {
  const names = match("against"),
    p = panel(),
    criteria = p.checks[names];
  const count = p.samples.length;
  const trend =
    criteria.saved === 0
      ? "No difference in mean penalty."
      : (criteria.saved > 0
          ? "Mean penalty fell by "
          : "Mean penalty rose by ") +
        money(criteria.saved) +
        ".";
  const blurb =
    "Hints won " + criteria.wins + " of " + count + " groups. " + trend;
  say(
    "groupsBrief",
    blurb +
      " Choose a group below. A plus means hints helped, a minus means they hurt.",
  );
  const cells = [];
  for (let g = 0; g < count; g++) {
    const d = saved(g),
      sign = d === 0 ? "=" : d > 0 ? "+" : "−";
    const b = make("button");
    b.dataset.group = g;
    b.className = d === 0 ? "tie" : d > 0 ? "up" : "down";
    b.setAttribute(
      "aria-label",
      "Group " +
        (g + 1) +
        (d === 0 ? ", tied" : d > 0 ? ", hints helped" : ", hints hurt"),
    );
    b.append(make("span", String(g + 1)), make("b", sign));
    b.onclick = () => {
      group = g;
      dot = 0;
      inspect();
    };
    cells.push(b);
  }
  el("plot").replaceChildren(...cells);
  inspect();
}
function jump(by) {
  const i = (group * 16 + dot + by + 384) % 384;
  group = Math.floor(i / 16);
  dot = i % 16;
  inspect();
}
function where(kind) {
  for (let i = 1; i <= 384; i++) {
    const q = (group * 16 + dot + i) % 384;
    if (panel().samples[Math.floor(q / 16)][q % 16].change === kind) {
      jump(i);
      return;
    }
  }
}
const costs = ["expensiveBelow", "equalCost", "expensiveAbove"];
// Each segment belongs to one exact set of calls. The analytic range
// and the counterexample come from the same run as the downloadable data.
function costCurve() {
  const range = panel().decision.range;
  const span = Math.max(
    0.001,
    ...range.segments.flatMap((a) => [Math.abs(a[1]), Math.abs(a[3])]),
    ...panel().decision.points.map((p) => Math.abs(p.gain)),
  );
  const x = (t) => ((t - 0.25) * 1000).toFixed(4),
    y = (v) => (85 - (81 * v) / span).toFixed(4);
  const area = [[], []],
    trace = [];
  let last;
  for (const [a, b, c, d] of range.segments) {
    const left = x(a),
      right = x(c);
    area[b + d < 0 ? 1 : 0].push(
      "M" + left + " 85V" + y(b) + "L" + right + " " + y(d) + "V85Z",
    );
    trace.push(
      (last === undefined ? "M" : "L") +
        left +
        " " +
        y(b) +
        "L" +
        right +
        " " +
        y(d),
    );
    last = d;
  }
  el("helpArea").setAttribute("d", area[0].join(""));
  el("hurtArea").setAttribute("d", area[1].join(""));
  el("cutTrace").setAttribute("d", trace.join(""));
  say("cutLimit", "+" + (span * 100).toFixed(2));
  say("cutLimitDown", "−" + (span * 100).toFixed(2));
  const loss = range.example;
  el("findLoss").hidden = !loss;
  say(
    "cutNote",
    loss
      ? "The lab checked every cutoff from 25% through 75%, including where a call changes. “Show a loss” jumps to a real example. Extra decimals keep the same calls. Costs are rounded."
      : "The lab found no increase in cost anywhere from 25% through 75% on this sample.",
  );
  showCut(0.5);
}
function showCut(t, example = null) {
  let fixed = 0,
    broken = 0,
    gain = 0;
  const p = panel();
  if (example) {
    ({ fixed, broken, gain } = example);
  } else {
    for (const group of p.samples)
      for (const row of group) {
        const old = row.estimates.hard >= t,
          hinted = row.estimates.soft >= t;
        if (old === hinted) continue;
        if (hinted === Boolean(row.actual)) fixed++;
        else broken++;
        gain += (Number(old) - Number(hinted)) * (t - row.actual);
      }
    gain /= p.decision.n;
  }
  const points =
    Math.abs(gain) < 0.00005 ? "<0.01" : (Math.abs(gain) * 100).toFixed(2);
  const control = el("cutSlider"),
    x = (t - 0.25) * 1000;
  const percent =
    (example ? example.percent : (t * 100).toFixed(1).replace(/\.0$/, "")) +
    "%";
  control.value = String(Math.round(t * 1000));
  control.setAttribute("aria-valuetext", percent);
  el("cutPin").setAttribute("d", "M" + x + " 0V170");
  say("cutLabel", percent);
  say(
    "cutOutcome",
    !example && Math.abs(gain) < 1e-12
      ? "The two costs tie."
      : "Hints " +
          (gain < 0 ? "cost " + points + " extra" : "save " + points) +
          " points per 100 calls.",
  );
  say(
    "cutCount",
    fixed + broken
      ? fixed + " fixed · " + broken + " broken."
      : "The students made the same calls.",
  );
}
el("cutSlider").oninput = (e) => showCut(Number(e.target.value) / 1000);
el("findLoss").onclick = () => {
  const sample = panel().decision.range.example;
  if (sample) showCut(sample.threshold, sample);
};
function decisions(n) {
  costs.forEach((k, i) => el(k).setAttribute("aria-pressed", String(i === n)));
  const plan = panel().decision,
    point = plan.points[n],
    penalty = n === 1 ? 2 : 4;
  const base = Math.round(point.baseline_cost * plan.n * penalty),
    hints = Math.round(point.candidate_cost * plan.n * penalty);
  const line = [
    "Calling below when the dot lands above costs 3 points. The other mistake costs 1.",
    "Each wrong call costs 1 point.",
    "Calling above when the dot lands below costs 3 points. The other mistake costs 1.",
  ][n];
  say(
    "decisionRule",
    line +
      " Call above at " +
      Math.round(100 * point.threshold) +
      "% or higher.",
  );
  showCut(point.threshold);
  say("directCost", base + " lost");
  say("hintCost", hints + " lost");
  say(
    "decisionResult",
    (!point.fixed && !point.broken
      ? "The two students made identical calls."
      : "Hints fixed " +
        point.fixed +
        " calls and broke " +
        point.broken +
        ".") +
      (hints === base
        ? " Total cost tied."
        : hints > base
          ? " Hints cost " + (hints - base) + " extra points."
          : " Hints saved " + (base - hints) + " points."),
  );
  say(
    "totalCost",
    "Across all possible cutoffs, the squared penalty " +
      (Math.abs(plan.integrated_gain) < 1e-14
        ? "tied"
        : (plan.integrated_gain > 0 ? "fell" : "rose") +
          " by " +
          money(plan.integrated_gain)) +
      ". These three settings show how the same model can help, hurt or tie under specific rules. The training check at the top stays fixed.",
  );
}
costs.forEach((k, i) => (el(k).onclick = () => decisions(i)));
function render() {
  const { config, cost, checkpoint, thresholds } = report,
    p = panel();
  const h = p.checks.hard,
    r = p.checks.rotated,
    isTrap = world === "reversed";
  const up = h.saved > 0;
  say(
    "stamp",
    "Seed " +
      config.seed +
      " · " +
      config.passes +
      " " +
      (config.passes === 1 ? "pass" : "passes") +
      " · " +
      config.share +
      "% hints",
  );
  say(
    "answer",
    !config.share
      ? "No hints, identical students"
      : p.transfer
        ? "Hints passed both checks"
        : h.passed && !r.passed
          ? "Mixed-up hints are a challenge"
          : h.wins < thresholds.group_wins && up
            ? "A smaller penalty, too few wins"
            : up
              ? "Hints fell short of the target"
              : "The hints didn’t improve the score",
  );
  const changed = p.changes.improved + p.changes.harmed;
  const varied = changed
    ? "At the 50% cutoff, hints fixed " +
      p.changes.improved +
      " calls and broke " +
      p.changes.harmed +
      "."
    : "Learning from hints or from landings gave identical up or down calls.";
  const result = !config.share
    ? "All three learned from the same landings."
    : !changed && h.saved !== 0
      ? "Hints " +
        (up ? "lowered" : "raised") +
        " the average penalty by " +
        money(h.saved) +
        "."
      : h.saved === 0
        ? "Average penalty tied."
        : "Hints " +
          (up ? "reduced" : "increased") +
          " the average penalty by " +
          money(h.saved) +
          " against landings alone.";
  say("why", result + " " + varied);
  el("stable").setAttribute("aria-pressed", String(!isTrap));
  el("reversed").setAttribute("aria-pressed", String(isTrap));
  say(
    "treatment",
    isTrap
      ? "Only the launch direction is flipped. Same students, same later readings, same landings."
      : "The launch signal behaves as it did during practice. Reverse it to test the same models when the signal points the wrong way.",
  );
  el("means").replaceChildren(
    ...["start", "hard", "soft", "rotated", "late"].map((k) =>
      row(k, p.brier[k]),
    ),
  );
  let status = p.transfer ? "Try fresh groups." : "Hold this change.";
  el("verdict").replaceChildren(
    make("strong", status),
    " Hints need a " +
      thresholds.gain +
      " saving and " +
      thresholds.group_wins +
      " group wins against each control. They won " +
      h.wins +
      " of 24 against landings alone and " +
      r.wins +
      " against hints from another group.",
  );
  say("fix", "Show a fix (" + p.changes.improved + ")");
  say("break", "Show a new miss (" + p.changes.harmed + ")");
  el("fix").disabled = !p.changes.improved;
  el("break").disabled = !p.changes.harmed;
  say(
    "effort",
    cost.start_updates +
      " shared updates, then " +
      cost.updates_per_student.toLocaleString("en-US") +
      " updates per copy. " +
      cost.changed.soft +
      " of " +
      cost.parameters +
      " weights changed for the taught model. The teacher counted " +
      cost.teacher_observations +
      " dots, then supplied " +
      cost.teacher_lookups +
      " hints. Reusing this sample does not create independent evidence.",
  );
  say("hash", "Fit fingerprint · " + checkpoint);
  say(
    "repeat",
    "python -B -m experiments.forecast_lab.teach --seed " +
      config.seed +
      " --passes " +
      config.passes +
      " --share " +
      config.share +
      " --out run-" +
      config.seed +
      ".json",
  );
  costCurve();
  decisions(1);
  plot();
}
for (const k of ["stable", "reversed"])
  el(k).onclick = () => {
    world = k;
    render();
  };
el("prev").onclick = () => jump(-1);
el("next").onclick = () => jump(1);
el("fix").onclick = () => where("improved");
el("break").onclick = () => where("harmed");
el("see").onclick = () => focusTitle("inspectTitle");
el("against").onchange = plot;
el("save").onclick = () => {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(report) + "\n"], { type: "application/json" }),
  );
  const a = make("a");
  a.href = url;
  a.download =
    "early-model-" +
    report.config.seed +
    "-" +
    report.config.passes +
    "-" +
    report.config.share +
    ".json";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1200);
};
