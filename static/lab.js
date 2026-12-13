"use strict";

const $ = id => document.getElementById(id);
const names = {current: "Original choices", simple: "Simple tree", deep: "Deeper tree"};
const reasons = {
  unseen_category: "A category was missing from training.",
  preferred_action_missing: "The preferred action wasn’t available.",
  tied_preferences: "Two or more actions tied for first place.",
  unobserved_value: "The proposed outcome wasn’t recorded. This case is excluded from the total.",
};
let data, expected, rows, visible, selected;
let preview = false;
const dirty = () => preview || (data && $("choice").value !== data.choice);
const changed = () => dirty() || !data.revision;
const canReplace = () => !dirty() || confirm("Discard the unsaved changes and open a different comparison?");

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function readable(key) {
  return key[0].toUpperCase() + key.slice(1).replaceAll("_", " ");
}

function number(value, signed = false) {
  if (value === null) return "Unknown";
  const short = Number(value.toPrecision(6));
  return (short !== value ? "≈" : "") + (signed && value > 0 ? "+" : "") + String(short).replace(/^-/, "−");
}

function modal(title, ...children) {
  $("title").textContent = title;
  $("problem").textContent = "";
  $("content").replaceChildren(...children);
  $("modal").showModal();
  $("modal").scrollTop = 0;
}
$("close").onclick = () => $("modal").close();

// Keep the original bytes of imported JSON inside its envelope so the server
// can check duplicate fields and numeric limits before accepting the project.
async function request(path, body) {
  const response = await fetch("/api/lab" + path, body ? {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: typeof body === "string" ? body : JSON.stringify(body),
  } : {cache: "no-store"});
  const result = await response.json().catch(() => null);
  if (response.status === 409 && result?.detail?.includes("newer version")) {
    throw new Error("A newer version was saved in another tab. Your changes are still here. Reload before saving again.");
  }
  if (!response.ok || !result) {
    throw new Error(result?.detail || "Couldn’t load this comparison. Check the local server and try again.");
  }
  return result;
}

// Only case rows contain numeric inputs. Preserve server-supplied number types
// when sending the same evidence back for prediction, training, or saving.
function projectBody(fields, extraCase) {
  const {task, unit, cases} = data.project;
  const rows = cases.map((row, i) => data.exact_rows[i] ?? JSON.stringify(row));
  if (extraCase) rows.push(JSON.stringify(extraCase));
  const project = '{"task":' + JSON.stringify(task) + ',"unit":' + JSON.stringify(unit) +
    ',"cases":[' + rows.join(",") + ']}';
  const rest = fields ? "," + JSON.stringify(fields).slice(1) : "}";
  return '{"project":' + project + rest;
}

async function run(action) {
  if (document.body.hasAttribute("aria-busy")) return;
  document.body.setAttribute("aria-busy", "true");
  $("problem").textContent = "";
  if (data && $("message").classList.contains("error")) $("message").textContent = "";
  try {
    await action();
  } catch (error) {
    const notice = $($("modal").open ? "problem" : "message");
    notice.textContent = error.message === "Failed to fetch" ? "Couldn’t reach the local server. Check the connection and retry." : error.message;
    notice.className = "error";
    notice.scrollIntoView({block: "nearest"});
  } finally {
    document.body.removeAttribute("aria-busy");
  }
}

function openProject(result, {draft = false, extending = false, notice = "", inspect = ""} = {}) {
  // Comparing another training case must never grant permission to overwrite a newer save.
  if (!extending) expected = result.revision;
  preview = draft;
  data = result;
  const {project, training, reports} = data;
  const {task} = project;
  const cases = new Map(project.cases.map(item => [item.id, item]));
  const byId = reports.map(report => new Map(report.cases.map(item => [item.id, item])));
  rows = reports[0].cases.map(({id}) => ({
    item: cases.get(id), results: byId.map(index => index.get(id)),
  }));
  const worst = row => Math.min(0, ...row.results.map(result => result.delta ?? 0));
  rows.sort((a, b) => worst(a) - worst(b));
  $("modal").close();
  $("lab").hidden = false;
  $("message").className = "";
  $("message").textContent = notice;
  $("source").textContent = [
    data.example ? "Synthetic example" : data.includes_example ? "Includes synthetic cases" : task.name === task.question ? "Local project" : task.name,
    training.used + " training " + (training.used === 1 ? "case" : "cases"),
    ...(training.skipped ? [training.skipped + " incomplete skipped"] : []),
  ].join("   ·   ");
  $("question").textContent = task.question || readable(task.name);
  $("context").textContent = data.includes_example
    ? "Testing only changed files saves time, but a missed failure costs a rerun. Compare two decision trees with running every test on " + rows.length + " runs kept out of training."
    : "Compare two decision trees against the original choices on " + rows.length + " held-out " +
      (rows.length === 1 ? "case" : "cases") + ". Higher values are better.";
  if (rows.some(row => (row.results[0].delta === null) !== (row.results[1].delta === null))) {
    $("context").textContent += " These totals cover different cases. Inspect unknown outcomes before comparing.";
  }
  const disagreement = rows.find(row => new Set(row.results.map(c => c.proposed ?? c.current)).size > 1);
  const focus = disagreement || rows.find(row => worst(row) < 0);
  const link = $("investigate");
  link.hidden = !focus || !Object.keys(task.features).length;
  if (focus) {
    link.textContent = data.example ? "Why the 10-minute gap? →" : "Explore " + focus.item.id + " →";
    link.onclick = () => {
      $("filter").value = "all";
      filterCases(focus.item.id);
      trial(focus.item, focus.results);
    };
  }
  $("reports").replaceChildren(...reports.map(score));
  if (!extending) $("choice").value = result.choice;
  updateChoice();
  const labels = {all: "All outcomes", loss: "Losses", win: "Wins", unknown: "Unknown", fallback: "Fallbacks", tie: "Ties"};
  $("filter").replaceChildren(...Object.entries(labels).map(([key, label]) => {
    const count = matches(key).length;
    const option = new Option(label + " (" + count + ")", key);
    option.disabled = !count;
    return option;
  }));
  filterCases(inspect);
}

function score(report, index) {
  const card = el("article");
  const heading = el("div", "line");
  heading.append(el("h2", "", report.name), el("span", "", (rows.length - report.unknown) + " of " + rows.length + " scored"));
  const total = el("div", "total");
  const value = report.unknown === rows.length ? "—" : number(report.net, true);
  total.append(el("strong", report.net < 0 ? "loss" : report.net > 0 ? "win" : "", value), el("span", "", data.project.unit));
  if (rows.length <= 36) total.append(chart(index));
  const stats = el("div", "stats");
  for (const [status, count, word] of [
    ["win", report.wins, report.wins === 1 ? "win" : "wins"],
    ["loss", report.losses, report.losses === 1 ? "loss" : "losses"],
    ["tie", report.ties, report.ties === 1 ? "tie" : "ties"],
    ["fallback", report.fallbacks, report.fallbacks === 1 ? "fallback" : "fallbacks"],
    ["unknown", report.unknown, "unknown"],
  ]) {
    if (count || status === "win" || status === "loss") stats.append(el("span", status, count + " " + word));
  }
  card.append(heading, total, stats);
  return card;
}

// Each bar is one reviewed case. Both trees use the same order and zero line.
function chart(index) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("viewBox", "0 0 160 64");
  const max = Math.max(...rows.flatMap(row => row.results.map(r => Math.abs(r.delta ?? 0)))) || 1;
  const width = 160 / rows.length;
  rows.forEach(({item, results}, i) => {
    const {status, delta} = results[index];
    const height = delta === null ? 6 : delta ? Math.max(2, Math.abs(delta) / max * 30) : 2;
    const bar = document.createElementNS(svg.namespaceURI, "rect");
    const title = document.createElementNS(svg.namespaceURI, "title");
    title.textContent = item.id + " · " + status + (delta === null ? "" : " " + number(delta, true));
    bar.append(title);
    bar.setAttribute("class", status);
    bar.setAttribute("x", (i + 0.12) * width);
    bar.setAttribute("y", delta === null ? 29 : delta > 0 ? 31 - height : delta < 0 ? 33 : 31);
    bar.setAttribute("width", width * 0.76);
    bar.setAttribute("height", height);
    bar.setAttribute("rx", "1.5");
    svg.append(bar);
  });
  return svg;
}

function matches(key) {
  return rows.filter(row => key === "all" || row.results.some(result => result.status === key));
}

function filterCases(inspect) {
  visible = matches($("filter").value);
  $("list").replaceChildren(...visible.map(({item, results}, i) => {
    const button = el("button", "columns");
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-controls", "detail");
    button.append(el("span", "", item.id));
    for (const result of results) {
      button.append(el("span", result.status, result.status === "fallback" ? "Fallback" : number(result.delta, true)));
    }
    button.setAttribute("aria-label", item.id + ". " + results.map((r, j) =>
      data.reports[j].name + " " + r.status + (r.delta === null ? "" : " " + number(r.delta, true))).join(". "));
    button.onclick = () => {
      showCase(i);
      if (matchMedia("(max-width: 740px)").matches) $("selected").scrollIntoView({block: "start"});
    };
    return button;
  }));
  selected = -1;
  showCase(Math.max(0, visible.findIndex(({item}) => item.id === inspect)));
}

function showCase(index) {
  const list = $("list");
  list.children[selected]?.setAttribute("aria-pressed", "false");
  selected = index;
  const button = list.children[index];
  button.setAttribute("aria-pressed", "true");
  if (button.offsetTop < list.scrollTop || button.offsetTop + button.offsetHeight > list.scrollTop + list.clientHeight) {
    list.scrollTop = button.offsetTop;
  }
  const {item, results} = visible[index];
  $("selected").textContent = item.id;
  $("previous").disabled = index === 0;
  $("next").disabled = index === visible.length - 1;
  const features = el("div", "features");
  for (const [key, value] of Object.entries(item.state)) {
    const pair = el("span", "", readable(key) + " ");
    pair.append(el("b", "", typeof value === "boolean" ? (value ? "Yes" : "No") : value));
    features.append(pair);
  }
  const table = el("table");
  const heading = table.createTHead().insertRow();
  for (const label of ["Policy", "Choice", readable(data.project.unit), "Change"]) heading.append(el("th", "", label));
  const body = table.createTBody();
  const notes = [];
  function addRow(policy, action, delta, status) {
    const row = body.insertRow();
    const choice = el("td", "", readable(action));
    const description = data.project.task.descriptions?.[action];
    if (description) choice.append(el("small", "", description));
    row.append(el("th", "", policy), choice, el("td", "", number(item.values[action])), el("td", status, delta));
  }
  addRow("Original", item.incumbent, "—", "");
  results.forEach(({proposed, delta, status, reasons: codes}, i) => {
    const label = data.reports[i].name;
    addRow(label, proposed ?? item.incumbent, status === "fallback" ? "Fallback" : number(delta, true), status);
    if (codes.length) {
      const why = codes.map(code => reasons[code] || readable(code)).join(" ");
      notes.push(el("p", "note", label + (status === "fallback" ? " kept the original. " : " · ") + why));
    }
  });
  const explore = el("button", "outline explore", "Try different inputs");
  explore.onclick = () => trial(item, results);
  explore.hidden = !Object.keys(item.state).length;
  $("detail").replaceChildren(features, table, ...notes, explore);
}
$("filter").onchange = () => filterCases();
$("previous").onclick = () => showCase(selected - 1);
$("next").onclick = () => showCase(selected + 1);

$("guide").onclick = () => {
  const {used, skipped} = data.training;
  const warnings = new Set(data.reports.flatMap(report => report.model.tree_diagnostics?.warnings ?? []));
  modal("How scoring works",
    el("p", "", "Both decision trees learned from " + used + " complete training cases. " +
      (skipped ? skipped + " incomplete cases were skipped. " : "") +
      "The simple tree can ask one question per decision. The deeper tree can ask up to five."),
    el("p", "", "Each tree then chose an action for the same separate set of cases. Change is the proposed value minus the original. Positive is a win, negative is a loss and zero is a tie."),
    el("p", "", "A fallback keeps the original choice for zero change. Unknown outcomes are excluded from that tree’s total. Check the number scored before comparing totals."),
    el("p", "", (rows.length <= 36 ? "Bars show change by case in list order. A hollow mark means unknown. " : "") +
      "Cases with the biggest losses appear first. Saving only records your choice on this computer."),
    ...[...warnings].map(text => el("p", "note", text)));
};

function updateChoice() {
  $("state").textContent = changed() ? (dirty() ? "Unsaved changes" : "Unsaved preview") : "Saved locally";
  $("save").hidden = !changed();
  $("export").hidden = changed();
  $("improve-link").hidden = changed();
  if (!changed()) $("export").href = exportUrl(data.revision);
}
const exportUrl = revision => "/api/lab/export/" + encodeURIComponent(revision);
$("choice").onchange = updateChoice;
window.addEventListener("beforeunload", event => {
  if (dirty()) {
    event.preventDefault();
    event.returnValue = true;
  }
});

$("save").onclick = () => run(async () => {
  const result = await request("/save", projectBody({choice: $("choice").value, expected}));
  openProject(result, {inspect: visible[selected].item.id});
});
$("example").onclick = () => run(async () => {
  if (canReplace()) openProject(await request("/example"), {draft: true});
});
$("import").onclick = () => {
  const upload = el("button", "outline", "Open project or saved bundle (.json)");
  upload.onclick = () => $("file").click();

  const form = el("form", "paste");
  const heading = el("h3", "", "Or paste a spreadsheet");
  const fields = el("div", "fields");
  const name = field(fields, "Decision name");
  name.placeholder = "Which format fits?";
  const unit = field(fields, "Unit · higher wins");
  unit.placeholder = "points";
  const sheet = el("textarea");
  sheet.setAttribute("aria-label", "Spreadsheet rows");
  sheet.required = true;
  sheet.wrap = "off";
  sheet.spellcheck = false;
  sheet.placeholder = "Paste rows with headers here";
  const hint = el("p", "", "Use tabs or commas. Put related cases in the same group. Use train to teach or dev to compare. Leave an unmeasured alternative blank.");
  const template = el("button", "outline", "Try sample rows");
  template.type = "button";
  template.onclick = () => {
    name.value = "Which format fits? (synthetic)";
    unit.value = "points";
    sheet.value = [
      "id,group,split,current,number:words,value:short,value:long",
      "a,one,train,long,30,5,2", "b,two,train,long,60,4,1",
      "c,three,train,long,180,2,5", "d,four,train,long,240,2,4",
      "e,five,dev,long,45,5,2", "f,six,dev,long,170,2,4",
    ].join("\n");
    template.hidden = true;
  };
  form.oninput = () => { template.hidden = Boolean(sheet.value || name.value || unit.value); };
  const schema = el("small", "", "Start with id, group, split, current. Then add inputs like number:words and at least two outcomes like value:short and value:long.");
  const submit = el("button", "primary", "Preview comparison");
  form.append(heading, hint, template, fields, sheet, schema, submit);
  form.onsubmit = event => {
    event.preventDefault();
    run(async () => {
      const result = await request("/table", {name: name.value.trim(), unit: unit.value.trim(), text: sheet.value});
      if (canReplace()) openProject(result, {draft: true, notice: "Opened your rows. Save locally to keep this comparison."});
    });
  };
  modal("Import a decision", upload, form);
};
$("file").onchange = () => run(async () => {
  const file = $("file").files[0];
  $("file").value = "";
  if (!file) return;
  if (file.size > 4000000) throw new Error("Choose a JSON file smaller than 4 MB.");
  let text, parsed;
  try {
    text = new TextDecoder("utf-8", {fatal: true}).decode(await file.arrayBuffer());
    parsed = JSON.parse(text);
  } catch {
    throw new Error("Choose a valid JSON project or an exported Decision lab file.");
  }
  const bundle = parsed && Object.hasOwn(parsed, "format");
  const result = await request(bundle ? "/import" : "/compare", (bundle ? '{"bundle":' : '{"project":') + text + "}");
  if (canReplace()) openProject(result, {draft: true, notice: "Opened " + file.name + " for comparison. Save locally to keep it."});
});

$("history").onclick = () => {
  const versions = data?.history || [];
  const entries = versions.map(entry => {
    const current = entry.revision === data.revision;
    const row = el("div", "version");
    const meta = el("div");
    meta.append(el("b", "", entry.name + " · " + names[entry.choice]),
      el("small", "", new Date(entry.created_at).toLocaleString() + (current ? " · Latest" : "")));
    const link = el("a", "", "Export");
    link.href = exportUrl(entry.revision);
    link.download = "";
    row.append(meta, link);
    if (!current || dirty()) {
      const restore = el("button", "outline", current ? "Reopen" : "Restore");
      restore.onclick = () => run(async () => {
        if (!canReplace()) return;
        const result = current ? await request("") : await request("/restore", {revision: entry.revision, expected});
        openProject(result, {notice: current ? "Reopened your last save." : "Restored as a new local version."});
      });
      row.append(restore);
    }
    return row;
  });
  modal("Local history", el("p", "", versions.length ? "Restoring an earlier version keeps every save in this list." : "Save a choice to start your local history."), ...entries);
};

function field(parent, title, type = "text", value = "") {
  const label = el("label", "", title);
  const input = el(Array.isArray(type) ? "select" : "input");
  if (Array.isArray(type)) {
    type.forEach(([key, text]) => input.add(new Option(text, key)));
  } else {
    input.type = type;
    if (type === "number") input.step = "any";
  }
  input.required = true;
  input.value = value;
  label.append(input);
  parent.append(label);
  return input;
}

// Follow only the branches actually taken by the server, including on a fallback.
function explain(model, result) {
  let node = model.tree;
  const trail = [];
  for (const branch of result.path) {
    const left = branch === "left";
    let value = node.value;
    let op = node.op === "<=" ? (left ? " ≤ " : " > ") : (left ? " = " : " ≠ ");
    if (typeof value === "boolean") {
      value = (left === value) ? "Yes" : "No";
      op = " = ";
    }
    trail.push(readable(node.feature) + op + value);
    node = node[branch];
  }
  const votes = Object.entries(node.counts).map(([label, n]) => readable(label) + " " + n);
  return [trail.join(" → ") || "All training cases", "Training labels here · " + votes.join(" / ")];
}

function trial(item, results) {
  const {project, reports} = data;
  const form = el("form");
  const context = el("div", "fields");
  const features = featureFields(context, project);
  for (const [key, , input] of features) input.value = String(item.state[key]);
  const submit = el("button", "primary", "Compare choices");
  const output = el("div", "trial-results");
  output.setAttribute("aria-live", "polite");
  const show = answers => {
    output.replaceChildren();
    for (const [i, answer] of answers.entries()) {
      const {model, name} = reports[i];
      if (answer.model_sha256 && answer.model_sha256 !== model.sha256) {
        throw new Error("The trained tree changed. Reopen the comparison to try again.");
      }
      const choice = answer.proposed ?? item.incumbent;
      const line = el("div");
      line.append(el("b", "", name + " → " + readable(choice)));
      for (const text of explain(model, answer)) line.append(el("small", "", text));
      if (answer.proposed === null) {
        line.append(el("small", "", "Kept original. " + answer.reasons.map(code => reasons[code] || readable(code)).join(" ")));
      }
      output.append(line);
    }
  };
  const intro = data.example && item.id === "retry"
    ? "On “retry” the short check cost 10 minutes. Only the deeper tree checked for a recent failure. Change Recent failure to No and compare again."
    : "Start with “" + item.id + "”. Change a fact to see what each tree would choose.";
  form.append(el("p", "", intro), context, submit, output,
    el("small", "", "This changes no records. New choices have no measured outcome."));
  show(results);
  form.oninput = () => output.replaceChildren();
  form.onsubmit = event => {
    event.preventDefault();
    run(async () => {
      const state = inputState(features);
      const answers = await request("/try", projectBody({id: item.id, state}));
      if (JSON.stringify(state) === JSON.stringify(inputState(features))) show(answers);
    });
  };
  modal("Try different inputs", form);
}

function changeSummary(next) {
  const affected = new Set();
  let coverageChanged = false;
  const summaries = next.reports.map((report, i) => {
    const prior = data.reports[i];
    const old = new Map(prior.cases.map(c => [c.id, c]));
    for (const c of report.cases) {
      const previous = old.get(c.id);
      if ((c.proposed ?? c.current) !== (previous.proposed ?? previous.current)) affected.add(c.id);
      if ((c.delta === null) !== (previous.delta === null)) coverageChanged = true;
    }
    const total = r => r.unknown === r.cases.length ? "unknown" : number(r.net, true);
    return report.name + " " + total(prior) + " → " + total(report);
  });
  const count = affected.size;
  const inspect = affected.values().next().value;
  const intro = count === 1 ? "The choice changed on “" + inspect + "”." : count ?
    "Choices changed on " + count + " held-out cases." : "Both trees kept their previous choices.";
  const effect = coverageChanged ? "The scored cases changed. Check unknown outcomes before comparing totals."
    : summaries.join(" · ") + " " + next.project.unit + ".";
  return {notice: intro + " " + effect, inspect};
}

function featureFields(context, {task, cases}) {
  return Object.entries(task.features).map(([key, kind], i) => {
    const type = kind === "boolean" ? [["false", "No"], ["true", "Yes"]] : kind === "number" ? "number" : "text";
    const input = field(context, readable(key), type);
    if (kind === "category") {
      const options = el("datalist");
      options.id = "category-" + i;
      for (const value of new Set(cases.filter(row => row.split === "train").map(row => row.state[key]))) {
        options.append(new Option(value, value));
      }
      input.setAttribute("list", options.id);
      input.after(options);
    }
    return [key, kind, input];
  });
}

function inputState(features) {
  return Object.fromEntries(features.map(([key, kind, input]) => [key,
        kind === "boolean" ? input.value === "true" : kind === "number" ? input.valueAsNumber : input.value]));
}

$("add").onclick = () => {
  const {task, unit, cases} = data.project;
  const form = el("form");
  const ids = el("div", "fields");
  let n = 1;
  while (cases.some(row => row.id === "case-" + n || row.group === "group-" + n)) n++;
  const id = field(ids, "Case ID", "text", "case-" + n);
  const group = field(ids, "Group", "text", "group-" + n);
  const context = el("div", "fields");
  const features = featureFields(context, data.project);
  const actions = el("div", "fields");
  const incumbent = field(actions, "Original choice", task.labels.map(key => [key, readable(key)]));
  const outcomes = el("div", "fields");
  const values = task.labels.map(key => [key, field(outcomes, readable(key), "number")]);
  const submit = el("button", "primary", "Add and compare");
  form.append(el("p", "", "Both trees will retrain. Held-out cases stay separate and your last save stays intact."));
  if (data.example) {
    const fill = el("button", "outline", "Try a theme change");
    fill.type = "button";
    fill.onclick = () => {
      const example = {change: "theme", files: 1, recent_failure: false};
      for (const [key, , input] of features) input.value = String(example[key]);
      for (const [key, input] of values) input.value = key === "focused" ? "4" : "0";
      incumbent.value = "full";
      fill.textContent = "Example filled in · Edit any value";
    };
    form.append(fill);
  }
  form.append(ids, el("small", "", "Use the same group for related training cases."), el("h3", "", "Before the decision"),
    context, actions, el("h3", "", readable(unit) + " · higher is better"), outcomes, submit);
  form.onsubmit = event => {
    event.preventDefault();
    run(async () => {
      const state = inputState(features);
      const item = {
        id: id.value.trim(), group: group.value.trim(), split: "train", state,
        candidates: task.labels, incumbent: incumbent.value,
        values: Object.fromEntries(values.map(([key, input]) => [key, input.valueAsNumber])),
      };
      const result = await request("/compare", projectBody(null, item));
      const summary = changeSummary(result);
      openProject(result, {draft: true, extending: true, ...summary});
      $("message").scrollIntoView({block: "nearest"});
    });
  };
  modal("Add training case", form);
};
run(async () => openProject(await request("")));
