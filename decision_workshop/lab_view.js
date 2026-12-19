"use strict";
const $ = id => document.getElementById(id);
const lab = JSON.parse($("observations").textContent);
const total = lab.cases.length;
const series = lab.series;
let strategy = 0;
let index = 0;
let other = series.findIndex((s,i) => i > 0 && s.rows.some(r => r.current !== r.action));
if (other < 1) other = 1;
const pad = i => String(i + 1).padStart(2, "0");
const fmt = n => n === null ? "Unmeasured" : n.toLocaleString("en-US", {maximumSignificantDigits: 16});
const signed = n => n > 0 ? "+" + fmt(n) : fmt(n);
const brief = n => Math.abs(n) > 99999 || (n && Math.abs(n) < .01) ? n.toExponential(1) : String(+n.toPrecision(4));
const text = v => typeof v === "number" ? fmt(v) : String(v);
function node(tag, cls = "", content = "") {
  const el = document.createElement(tag);
  el.className = cls;
  el.textContent = content;
  return el;
}
function pair(parent, name, value) {
  parent.append(node("dt", "", name), node("dd", "", text(value)));
}
const label = key => key.replaceAll("_", " ");
const tone = n => n === null ? "unknown" : n > 0 ? "win" : n < 0 ? "loss" : "tie";
function focusCase(rule) {
  // Surface a miss first, then a missing measurement, then the largest gain.
  const values = rule.rows.map(r => r.delta);
  if (rule.losses) return values.indexOf(Math.min(...values.filter(v => v !== null)));
  if (rule.unknown) return values.indexOf(null);
  return values.indexOf(Math.max(...values));
}

let low = 0, high = 0;
for (const s of series) {
  for (const r of s.rows) {
    if (r.delta === null) continue;
    low = Math.min(low, r.delta);
    high = Math.max(high, r.delta);
  }
}
const extent = Math.max(high, -low) || 1;
const topValue = Math.max(high, extent * .16);
const bottomValue = Math.min(low, -extent * .16);
const height = v => 100 * (v - bottomValue) / (topValue - bottomValue);
const zero = height(0);
const plot = $("plot");
const marks = node("div", "marks");
const axis = node("div", "grid");
const ruler = node("div", "ruler");
const readout = node("div", "point");
plot.append(axis, marks, ruler, readout);
plot.setAttribute("aria-valuemax", total);

function drawPlot() {
  // Limit visible columns on long runs. Navigation still visits every observation.
  const count = Math.min(total, plot.clientWidth < 460 ? 32 : 48);
  const start = Math.floor(index / count) * count;
  const end = Math.min(total, start + count);
  axis.replaceChildren();
  const ticks = [0];
  if (high >= extent * .16) ticks.push(high);
  if (low <= -extent * .16) ticks.push(low);
  if (high > extent * .55) ticks.push(high / 2);
  if (-low > extent * .55) ticks.push(low / 2);
  for (const v of ticks) {
    const tick = node("div", v ? "gridline" : "gridline base");
    tick.style.bottom = height(v) + "%";
    tick.append(node("span", "", brief(v)));
    axis.append(tick);
  }
  marks.replaceChildren();
  ruler.replaceChildren();
  const rule = series[strategy];
  for (let i = start; i < end; i++) {
    const row = rule.rows[i];
    const col = node("div", "column " + row.status + (index === i ? " current" : ""));
    const bar = node("div", "bar");
    const y = height(row.delta ?? 0);
    bar.style.bottom = Math.min(zero, y) + "%";
    bar.style.height = row.delta ? "max(3px," + Math.abs(y - zero) + "%)" : "4px";
    if (!row.delta) bar.style.transform = "translateY(50%)";
    col.append(bar);
    marks.append(col);
    const pos = 100 * (i - start + .5) / (end - start);
    const showTick = i === start || i === end - 1 ||
      ((i + 1) % 5 === 0 && i - start >= 4 && end - i >= 4);
    if (showTick) {
      const tick = node("span", "", pad(i));
      tick.style.left = pos + "%";
      ruler.append(tick);
    }
  }
  const selected = rule.rows[index];
  const value = signed(selected.delta);
  readout.textContent = pad(index) + " · " + value;
  readout.style.left = "clamp(0px, " + (marks.offsetLeft +
    marks.clientWidth * (index - start + .5) / (end - start)) + "px - " +
    readout.offsetWidth / 2 + "px, 100% - " + readout.offsetWidth + "px)";
  plot.setAttribute("aria-valuenow", index + 1);
  plot.setAttribute("aria-valuetext", "Case " + (index + 1) + " of " + total + ", " + selected.status + ", " + value + " " + lab.unit);
  $("hint").textContent = (count < total ? "Cases " + (start + 1) + "–" + end + " of " + total + ". " : "") +
    "Select a mark or use ← → to inspect a case.";
}

function drawCase() {
  const c = lab.cases[index];
  const row = series[strategy].rows[index];
  $("position").textContent = "Case " + pad(index) + " / " + total;
  $("back").disabled = index === 0;
  $("forward").disabled = index === total - 1;
  $("effect").textContent = row.status === "fallback" ? "Kept original" :
    row.delta === 0 ? "No change" : row.delta === null ? "No measurement" :
      signed(row.delta) + " " + lab.unit;
  $("effect").className = row.status;
  const why = row.reasons.map(label).join(", ");
  const choice = row.current === row.action ? "Kept “" + row.action + "”" :
    "Switched from “" + row.current + "” to “" + row.action + "”";
  $("reason").textContent = choice + (why ? " (" + why + ")" : "") +
    (row.delta === null ? ". The chosen outcome is unknown." : ".");
  if (lab.messages) {
    $("message").hidden = false;
    $("message").textContent = lab.messages[index];
    $("reason").textContent = choice + (why ? " (" + why + ")" : "") + ". " + fmt(c.state.bytes) + " → " +
      fmt(c.state.bytes - row.delta) + " bytes.";
  }
  $("options").replaceChildren(node("h3", "", "Measured outcomes · " + lab.unit));
  const pairs = c.candidates.map(k => [k, c.values[k]]);
  const floor = Math.min(0, ...pairs.map(([,v]) => v ?? 0));
  const ceil = Math.max(0, ...pairs.map(([,v]) => v ?? 0));
  const span = (ceil - floor) || 1;
  for (const [name, val] of pairs) {
    const part = node("div", "option");
    const line = node("div", "optline");
    line.append(node("strong", "", name));
    if (row.action === name) line.append(node("small", "chosen", "Selected"));
    line.append(node("b", "", fmt(val)));
    part.append(line);
    if (val !== null) {
      const track = node("div", "track");
      const ink = node("div", tone(val));
      ink.style.width = Math.abs(val) / span * 100 + "%";
      ink.style.left = (Math.min(val, 0) - floor) / span * 100 + "%";
      track.style.setProperty("--base", -floor / span * 100 + "%");
      track.append(ink);
      part.append(track);
    }
    $("options").append(part);
  }
  const trace = $("trace");
  trace.replaceChildren();
  const path = lab.paths[index];
  if (strategy === 0 && path.length) {
    trace.append(node("h3", "", "How the rule decided"));
    for (const [key, op, value, left] of path) {
      const operator = op === "<=" ? (left ? " ≤ " : " > ") : (left ? " = " : " ≠ ");
      const line = node("div", "branch");
      line.append(node("span", "", label(key)), node("b", "", text(c.state[key]) + operator + text(value)));
      trace.append(line);
    }
  } else if (Object.hasOwn(lab.descriptions, row.action)) {
    trace.append(node("p", "desc", lab.descriptions[row.action]));
  }
  $("state").replaceChildren();
  pair($("state"), "ID", c.id);
  pair($("state"), "Group", c.group);
  for (const [k,v] of Object.entries(c.state)) pair($("state"), k, v);
}

function selectCase(i) {
  index = Math.max(0, Math.min(i, total - 1));
  drawPlot();
  drawCase();
}
function selectStrategy(i) {
  strategy = i;
  if (i) other = i;
  $("strategy").selectedIndex = i;
  const rule = series[i];
  $("coverage").textContent = rule.scored + " of " + total + " measured";
  $("score").replaceChildren(node("strong", tone(rule.net), signed(rule.net)), node("span", "", lab.unit));
  const baseline = lab.cases[0].incumbent;
  const fixed = lab.cases.every(c => c.incumbent === baseline);
  $("summary").textContent = fixed ? "Compared with using “" + baseline + "” on every case." :
    "Compared with the original choice recorded for each case.";
  if (lab.messages) {
    const size = lab.cases.reduce((n,c) => n + c.state.bytes, 0);
    $("summary").textContent = fmt(size) + " bytes stored plain → " + fmt(size - rule.net) +
      " bytes with this strategy. Processing time is excluded.";
  }
  const jump = $("jump");
  jump.textContent = rule.losses ? "Largest loss" : rule.unknown ? "First gap" : rule.wins ? "Largest gain" : "First case";
  jump.onclick = () => selectCase(focusCase(rule));
  $("legend").replaceChildren();
  for (const [key, count, name] of [
    ["win",rule.wins,"Better"], ["loss",rule.losses,"Worse"], ["tie",rule.ties,"Same"],
    ["fallback",rule.fallbacks,"Fallback"], ["unknown",rule.unknown,"Missing"]
  ]) {
    if (!count && (key === "unknown" || key === "fallback")) continue;
    const item = node("span", "marker " + key, name + " ");
    item.append(node("b", "", count));
    $("legend").append(item);
  }
  for (const [j, btn] of [...$("menu").children].entries()) btn.setAttribute("aria-pressed", i === j);
  const pair = series[other].paired;
  $("difference").textContent = pair.net === null ? "No shared measurements." :
    series[0].name + " vs. " + series[other].name + " on " + pair.scored +
    " shared " + (pair.scored === 1 ? "case" : "cases") + ".";
  if (pair.net !== null) $("difference").append(node("strong", tone(pair.net), signed(pair.net) + " " + lab.unit));
  const target = i ? 0 : other;
  $("swap").textContent = "Show " + series[target].name + " →";
  $("swap").onclick = () => selectStrategy(target);
  selectCase(index);
}

function boot() {
  $("question").textContent = document.title = lab.question;
  const names = lab.cases[0].candidates;
  const samePair = names.length === 2 && lab.cases.every(c => c.candidates.length === 2 && names.every(n=>c.candidates.includes(n)));
  $("intro").textContent = samePair
    ? "Compare “" + names[0] + "” and “" + names[1] + "” on " + total + " fresh cases. Switch strategies to see what changes."
    : "Compare the available choices on " + total + " fresh cases. Switch strategies to see what changes.";
  if (lab.messages) $("intro").textContent =
    "Compression can make short messages bigger. When does gzip beat storing the original? Try it on 32 new messages.";
  $("method").textContent = "Workshop compared " + lab.trials + " options using training data. It froze “" +
    lab.choice + "” before checking " + total + " cases across " + lab.groups + " groups. These cases did not train the rule.";
  pair($("ids"), "Frozen version", lab.version);
  pair($("ids"), "Check", lab.check);
  $("warning").hidden = series.every(s => s.unknown === 0);
  for (const [i, s] of series.entries()) {
    $("strategy").add(new Option(s.name, i));
    const btn = node("button", "row");
    const name = node("span", "seriesName", s.name);
    const n = node("span", "seriesCount", s.scored + " / " + total + " measured");
    const change = node("b", tone(s.net), signed(s.net));
    const trail = node("span", "trail");
    trail.setAttribute("aria-hidden", "true");
    for (const row of s.rows) trail.append(node("span", row.status));
    btn.append(name, trail, n, change);
    btn.onclick = () => {
      selectStrategy(i);
      $("strategy").focus({preventScroll:true});
      $("strategy").scrollIntoView({block:"nearest"});
    };
    $("menu").append(btn);
  }
  $("strategy").onchange = e => selectStrategy(e.target.selectedIndex);
  $("back").onclick = () => selectCase(index - 1);
  $("forward").onclick = () => selectCase(index + 1);
  $("teach").onclick = e => e.currentTarget.setAttribute("aria-pressed", document.body.classList.toggle("notes"));
  $("about").onclick = () => $("proof").showModal();
  plot.onkeydown = e => {
    const where = {Home:0, End:total-1, ArrowRight:index+1, ArrowUp:index+1, ArrowLeft:index-1, ArrowDown:index-1};
    if (!Object.hasOwn(where,e.key)) return;
    e.preventDefault();
    selectCase(where[e.key]);
  };
  function pick(e) {
    const {left,width} = marks.getBoundingClientRect();
    const count = marks.childElementCount;
    const start = index - [...marks.children].findIndex(el=>el.classList.contains("current"));
    const offset = Math.min(count-1,Math.max(0, Math.floor((e.clientX-left)/width*count)));
    if (index !== start + offset) selectCase(start + offset);
  }
  plot.onpointerdown = e => {
    if (e.button !== 0) return;
    plot.setPointerCapture(e.pointerId);
    pick(e);
  };
  plot.onpointermove = e => { if (plot.hasPointerCapture(e.pointerId)) pick(e); };
  index = focusCase(series[0]);
  selectStrategy(0);
  new ResizeObserver(drawPlot).observe(plot);
}
boot();

// A prediction changes only this dialog. It never becomes a training observation.
function tryCase(i) {
  const c = lab.cases[i];
  $("tryIndex").textContent = "Case " + pad(i) + " / " + total;
  $("tryTitle").textContent = lab.question;
  $("tryGoal").textContent = "Which choice would give the highest score? Compare " + lab.unit +
    ". Pick one to see the recorded results.";
  if (lab.messages) {
    $("example").textContent = lab.messages[i];
    $("example").hidden = false;
    $("tryGoal").textContent = "Which option will take less space? Pick one to see the measured sizes.";
  }
  $("tryInputs").replaceChildren();
  for (const [k, v] of Object.entries(c.state)) pair($("tryInputs"), label(k), v);
  $("feedback").replaceChildren();
  $("answers").replaceChildren();
  $("after").hidden = true;
  for (const name of c.candidates) {
    const button = node("button", "", name);
    if (Object.hasOwn(lab.descriptions, name)) button.append(node("span", "", lab.descriptions[name]));
    button.onclick = () => {
      for (const option of $("answers").children) option.setAttribute("aria-pressed", option === button);
      revealCase(i, name);
    };
    $("answers").append(button);
  }
  $("follow").onclick = () => {
    $("trial").close();
    selectCase(i);
    plot.focus();
  };
  $("nextGuess").hidden = total < 2;
  $("nextGuess").onclick = () => tryCase((i + 1) % total);
  if (!$("trial").open) $("trial").showModal();
  $("answers").firstChild.focus({preventScroll:true});
  $("trial").scrollTop = 0;
}

function revealCase(i, selected) {
  const c = lab.cases[i], score = c.values[selected];
  const known = c.candidates.filter(name => c.values[name] !== null);
  const best = Math.max(...known.map(name => c.values[name]));
  const leaders = known.filter(name => c.values[name] === best);
  const incomplete = known.length !== c.candidates.length;
  const rule = series[strategy].rows[i];
  const feedback = $("feedback");
  const verdict = score === null ? "That outcome was never measured." :
    score < best ? "Another option scored higher." :
    incomplete ? "Best measured score so far." :
    leaders.length > 1 ? "Tied for best." : "Best measured choice.";
  feedback.replaceChildren(node("strong", "", verdict));
  const table = node("dl");
  for (const k of c.candidates) {
    const value = lab.messages ? fmt(c.state.bytes - c.values[k]) + " bytes" : fmt(c.values[k]);
    pair(table, k, value);
  }
  feedback.append(table, node("p", "", series[strategy].name + " used “" + rule.action +
    "”" + (rule.status === "fallback" ? " as a fallback." : ".")));
  if (incomplete) feedback.append(node("p", "", "Missing measurements prevent a full comparison."));
  $("after").hidden = false;
  $("after").scrollIntoView({block:"nearest"});
}
$("guess").onclick = () => tryCase((index + 1) % total);
