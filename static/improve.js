"use strict";

const $ = id => document.getElementById(id);
const view = $("view");
let input, project, extra = Object.create(null), recent = [], plan, frozen, budget = 6;
let dirty = false, busy = false, previousKey = null;
let returned = null, limitRange = false, resumed = false, resumeChoice = null;

function el(tag, cls, ...parts) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.append(...parts.filter(p => p !== undefined && p !== null));
  return node;
}
const div = (cls, ...parts) => el("div", cls, ...parts);
const note = text => el("p", "note", text);
const bold = text => el("strong", "", text);
const label = value => String(value).replaceAll("_", " ");
const n = (v, plus = false) => {
  if (v === null) return "Unknown";
  const text = v.toLocaleString("en-US", {maximumSignificantDigits: 6});
  return (Number(text.replaceAll(",", "")) === v ? "" : "≈") + (plus && v > 0 ? "+" : "") + text.replace(/^-/, "−");
};
const color = value => value > 0 ? "win" : value < 0 ? "loss" : "";
const score = value => el("strong", color(value), n(value, true));
const changes = () => Object.keys(extra).length;
const count = (num, singular, plural=singular+"s") => n(num) + " " + (num === 1 ? singular : plural);
function button(title, action, cls = "outline") {
  const node = el("button", cls, title);
  node.type = "button";
  node.onclick = () => run(action);
  return node;
}
function link(title, href, cls = "outline") {
  const a = el("a", cls, title);
  a.href = href;
  a.download = "";
  return a;
}
function fold(title, ...parts) {
  return el("details", "", el("summary", "", title), ...parts);
}
function pop(title, ...parts) {
  $("dialog-name").textContent = title;
  $("problem").textContent = "";
  $("content").replaceChildren(...parts);
  $("modal").showModal();
  $("modal").scrollTop = 0;
}
$("close").onclick = () => $("modal").close();
function numbers(values, selected, name) {
  const select = el("select");
  for (const value of values) select.add(new Option(value, value));
  select.value = selected;
  select.setAttribute("aria-label", name);
  return select;
}
function field(title, type = "text") {
  const control = type === "textarea" ? el("textarea") : el("input");
  if (type !== "textarea") control.type = type;
  if (type === "number") control.step = "any";
  control.required = true;
  return [el("label", "field", title, control), control];
}

async function request(path, body) {
  const r = await fetch("/api/improve/" + path, body === undefined ? {cache: "no-store"} : {
    method: "POST", headers: {"Content-Type":"application/json"},
    body: typeof body === "string" ? body : JSON.stringify(body),
  });
  const result = await r.json().catch(() => null);
  if (!r.ok || !result) throw new Error(result?.detail || "Couldn’t load the local experiment.");
  return result;
}
// Preserve the exact numeric representation used to train the tree.
function withProject(fields) {
  return '{"project":' + input.source + ',' + JSON.stringify(fields).slice(1);
}
async function run(action) {
  if (busy) return;
  busy = true;
  document.body.setAttribute("aria-busy", "true");
  $("error").textContent = "";
  $("problem").textContent = "";
  try {
    await action();
  } catch (error) {
    const warning = $($("modal").open ? "problem" : "error");
    warning.textContent = error.message;
    warning.scrollIntoView({block:"nearest"});
  } finally {
    busy = false;
    document.body.removeAttribute("aria-busy");
  }
}
const mayLeave = () => !dirty || confirm("Leave these unsaved measurements? You can download the input data first.");
window.addEventListener("beforeunload", e => {
  if (dirty) {e.preventDefault(); e.returnValue = true;}
});

function page(step, title, text) {
  $("modal").close();
  $("copy").hidden = false;
  for (const [i, item] of [...$("steps").children].entries()) {
    item.classList.toggle("past", i < step);
    if (i === step) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  }
  view.replaceChildren();
  $("title").textContent = input.sample ? "Generated messages · Real gzip sizes" : project.task.name;
  $("heading").textContent = title;
  $("lead").textContent = text;
  $("heading").focus({preventScroll:true});
  window.scrollTo({top:0, behavior:"instant"});
}

function openStudy(result, updates = false, prior = null, pending = null) {
  if (!updates && !mayLeave()) return;
  if (!updates) {
    extra = Object.create(null);
    recent = [];
    dirty = false;
    resumed = !!pending;
    resumeChoice = pending?.choice_id || null;
    previousKey = pending?.parent || prior;
    limitRange = pending?.limit_range ?? (prior ? frozen.limit_range : false);
    budget = pending?.budget || (prior ? frozen.budget : 6);
    if (pending) Object.assign(extra, pending.added);
    returned = result.summary || null;
    if (returned) dirty = true;
  }
  for (const row of result.observed) {
    extra[row.id] = [...(Object.hasOwn(extra, row.id) ? extra[row.id] : []), ...Object.keys(row.values)];
    recent.unshift(row);
    resumeChoice = null;
    dirty = true;
  }
  frozen = plan = null;
  input = result;
  project = JSON.parse(input.source);
  history.replaceState(null, "", "/improve");
  measurePage();
}

function downloadJson(data, filename) {
  const url = URL.createObjectURL(new Blob([data], {type:"application/json"}));
  const anchor = link("Input data", url);
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
$("copy").onclick = () => downloadJson(input.source,"training-inputs.json");
$("demo").onclick = () => run(async () => openStudy(await request("example")));

function submit(form, title, action) {
  const confirm = el("button", "primary", title);
  confirm.type = "submit";
  form.append(confirm);
  form.onsubmit = e => { e.preventDefault(); run(action); };
}

async function loadLab() {
  const result = await fetch("/api/lab", {cache:"no-store"}).then(r => r.json());
  if (!result.project) throw new Error(result.detail || "Couldn’t load Decision lab.");
  const {task, unit, cases} = result.project;
  const rows = cases.map((c,i) => result.exact_rows[i] || JSON.stringify(c));
  const raw = '{"task":' + JSON.stringify(task) + ',"unit":' + JSON.stringify(unit) +
    ',"cases":[' + rows.join(",") + ']}';
  openStudy(await request("open", '{"project":' + raw + '}'));
}

function restoreDialog() {
  const [box,files] = field("Evidence and optional choices","file");
  files.accept = ".json,application/json";
  files.multiple = true;
  const form = el("form","",note("Unzip a Workshop download. Select evidence.json and any choices files together. Leave out the Python files."),
    box,note("Workshop rebuilds the rule and scores before saving a local copy. This reuses recorded measurements. A different local check cannot be replaced."));
  submit(form,"Restore to history",async () => {
    const selected = [...files.files];
    if (selected.reduce((bytes,file) => bytes + file.size,0) > 4000000)
      throw new Error("Use JSON files totaling less than 4 MB.");
    const raw = await Promise.all(selected.map(file => file.text()));
    // Preserve exact numbers. The server also checks duplicate keys before rebuilding.
    try { raw.forEach(text => JSON.parse(text)); }
    catch { throw new Error("Choose the JSON files from an unzipped download."); }
    if (!mayLeave()) return;
    showSnapshot(await request("restore",'{"files":[' + raw.join(",") + ']}'));
  });
  pop("Restore a checked result",form);
}

function importDialog() {
  const upload = el("input");
  upload.type = "file";
  upload.accept = ".json,application/json";
  upload.hidden = true;
  upload.onchange = () => run(async () => {
    const file = upload.files[0];
    upload.value = "";
    if (!file) return;
    if (file.size > 4000000) throw new Error("Choose a project smaller than 4 MB.");
    openStudy(await request("open", '{"project":' + await file.text() + '}'));
  });
  const [nameBox,name] = field("Decision name");
  const [unitBox,unit] = field("Unit · higher wins");
  const [tableBox,table] = field("Rows with headers", "textarea");
  table.placeholder = "Paste comma or tab separated rows";
  const form = el("form", "paste",
    el("h3", "", "Paste a spreadsheet"),
    note("Use train for learning. Keep new cases for the final check in a separate file. Leave unknown alternatives blank."),
    button("Fill an example", () => {
      if ((table.value || name.value || unit.value) && !confirm("Replace the form with sample rows?")) return;
      name.value = "Which format fits? (synthetic)";
      unit.value = "points";
      table.value = ["id,group,split,current,number:words,value:short,value:long",
        "a,one,train,long,30,5,2","b,two,train,long,60,4,1","c,three,train,long,180,2,5",
        "d,four,train,long,240,2,4","e,five,train,long,45,,2","f,six,train,long,170,,4"].join("\n");
    }),
    div("fields", nameBox, unitBox), tableBox,
    note("Start with id, group, split, current. Add inputs like number:words or category:style and at least two outcomes like value:short and value:long.")
  );
  submit(form, "Review measurements", async () => openStudy(await request("open", {
    name:name.value.trim(), unit:unit.value.trim(), text:table.value,
  })));
  pop("Bring your own decision", div("actions", upload, button("Open a project (.json)", () => upload.click()),
    button("Load Decision lab", loadLab),button("Restore a check", restoreDialog)), form);
}
$("load").onclick = importDialog;

function facts(state) {
  return div("features", ...Object.entries(state).map(([k,v]) =>
    el("span", "", label(k) + " ", bold(typeof v === "boolean" ? (v ? "Yes" : "No") : String(v)))));
}
function values(item) {
  return div("features", ...Object.entries(item.values).map(([k,v]) =>
    el("span", "", label(k) + " ", bold(n(v)))));
}
function casesById(key) { return project.cases.find(c => c.id === key); }

function recordForm(row, next) {
  const fields = next.missing.map(action => {
    const [box, control] = field(label(action), "number");
    control.required = false;
    return {action, box, control};
  });
  const form = el("form", "", facts(row.state), values(row),
    note("Original choice · " + row.incumbent + ". Record measured outcomes only. Blank values stay unknown."),
    div("fields", ...fields.map(f => f.box)));
  submit(form, "Record outcomes", async () => {
    const measured = Object.fromEntries(fields.filter(f => f.control.value !== "")
      .map(f => [f.action, f.control.valueAsNumber]));
    if (!Object.keys(measured).length) throw new Error("Enter at least one measured outcome.");
    openStudy(await request("record", withProject({id:row.id, values:measured})), true);
  });
  pop("Measure " + row.id + " · " + project.unit, form);
}

function conflictList(conflicts) {
  const parts = conflicts.map(c => {
    const first = casesById(c.first), second = casesById(c.second);
    return div("conflict", facts(first.state),
      el("p", "", bold(first.id), " favors " + c.first_winners.join(" or ") + ". ",
        bold(second.id), " favors " + c.second_winners.join(" or ") + "."),
      values(first), values(second));
  });
  return fold(conflicts.length + " conflicting input " + (conflicts.length === 1 ? "pattern" : "patterns"),
    note("The same inputs lead to opposite winners. Check the measurements or add a fact available before the decision. A deeper tree can’t separate identical inputs."), ...parts);
}

function tape(train) {
  const box = div("tape");
  for (const c of train.slice(0, 96)) {
    const complete = !Object.values(c.values).includes(null);
    const cls = !complete ? "" : Object.hasOwn(extra,c.id) ? "new" : "known";
    const mark = el("span", cls);
    if (c.id === input.info.requests[0]?.id) mark.classList.add("next");
    mark.title = c.id + (complete ? " · complete" : " · incomplete");
    box.append(mark);
  }
  box.setAttribute("aria-hidden","true");
  return box;
}

function replay(count) {
  return request("replay", withProject({count})).then(result => openStudy(result,true));
}

function nextMeasurement() {
  const next = input.info.requests[0];
  if (!next) return div("card ready", el("h2","","All training outcomes recorded"),
    el("p","","You can compare rules now. Keep any final check cases separate."));
  const row = casesById(next.id);
  const body = div("card focus", div("line", el("h2","","Next measurement"),
    el("code","key",row.id)));
  if (input.sample) {
    const raw = next.input;
    body.append(div("original", bold(row.state.bytes + " bytes"), " uncompressed"),
      el("pre","snippet",raw.length > 116 ? raw.slice(0,113) + "…" : raw));
  } else {
    body.append(facts(row.state), values(row), el("p","missing","Missing · " + next.missing.join(", ")));
  }
  if (input.sample) {
    body.append(el("p","why","Try both formats. The smaller one wins."));
  } else body.append(el("p","why",next.reasons[0]));
  if (input.sample) {
    const left = input.info.incomplete;
    const actions = div("actions", button("Try gzip", () => replay(1), "primary"));
    if (left > 1) {
      const menu = numbers(Array.from({length:left-1},(_,i) => i+2),Math.min(6,left),"Measurements to run");
      actions.append(div("batch",button("Run batch",()=>replay(Number(menu.value)),""),menu));
    }
    body.append(actions);
  } else {
    body.append(button("Enter measurement", () => recordForm(row,next), "primary"));
  }
  body.append(fold("Why this case?",
    note("Two trial rules use the completed examples. We look for disagreements and gaps in their inputs."),
    ...next.reasons.slice(input.sample ? 0 : 1).map(note),
    note("Suggestions use training rows only. Measuring a case may help, change nothing, or hurt.")));
  return body;
}

function lastResult() {
  const batch = input.observed, first = batch[0];
  const last = div("last");
  last.setAttribute("role","status");
  if (input.sample) {
    const count = batch.length, wins = batch.filter(c => c.saved > 0).length;
    const larger = batch.filter(c => c.saved < 0).length;
    const headline = count > 1 ? "Gzip shrank " + wins + " of " + count + " messages."
      : first.saved === 0 ? "Both formats took the same space."
      : first.saved > 0 ? "Gzip saved " + first.saved + " bytes." : "Gzip added " + (-first.saved) + " bytes.";
    last.append(bold(headline),el("p","",
      el("code","",first.id)," · " + first.plain + " → " + first.gzip + " bytes · Decoded exactly"),
      count > 1 ? note(larger + " grew · " + (count-wins-larger) + " tied · All decoded exactly") : null);
  } else last.append(bold("Recorded " + first.id), values(casesById(first.id)));
  if (recent.length > 1) last.append(fold("See all " + recent.length + " measurements", ...[...recent].reverse().map(item =>
    div("line small",el("code","",item.id),
      input.sample ? el("span","",item.plain + " → " + item.gzip + " bytes") : "",
      input.sample ? score(item.saved) : Object.entries(item.values).map(([k,v]) => k + " " + n(v,true)).join(", ")))));
  return last;
}

function measurePage() {
  const {complete, incomplete, groups, conflicts, requests} = input.info;
  const total = complete + incomplete;
  const train = project.cases.filter(c => c.split === "train");
  page(0, project.task.question || project.task.name, input.sample
    ? "Gzip can shrink a long message or make a short one bigger. We started with eight measured examples. Teach a rule when to compress and when to leave a message plain."
    : "Record both the original result and the alternatives you measured. Higher values win. Unknown outcomes stay blank.");
  const tally = div("card progress",el("h2","","Training cases"),
    div("quantity",bold(n(complete)), " of " + total + " complete"),
    total <= 96 ? tape(train) : null,
    note(groups + " complete groups" + (changes() ? " · " + changes() + " cases updated" : "") +
      (project.cases.length > total ? " · " + (project.cases.length-total) + " development cases set aside" : "")));
  const useful = train.some(c => c.candidates.length > 1 && !Object.values(c.values).includes(null));
  const needUpdate = previousKey && !resumed && !returned && !changes();
  const hint = groups < 2 ? "Complete cases from two different groups to compare." :
    !useful ? "Measure at least two options on one training case." :
    needUpdate ? "Add a measurement before comparing with your saved rule." :
    "Only complete cases enter the comparison.";
  const go = button("Compare rules →", () => compareRules(), "primary");
  go.disabled = groups < 2 || !useful || !!needUpdate;
  tally.append(note(hint),go);
  const next = nextMeasurement();
  if (returned?.inputs) view.append(div("last",bold("Added " + returned.inputs.map(label).join(", ")),
    note(returned.rows + " rows matched by ID. All previous measurements stayed the same.")));
  else if (returned) view.append(div("last",bold((returned.table ? "Added " : "Replayed ") + returned.rows + " new observations"),
    note(returned.complete + " complete · " + (returned.table ? "From your spreadsheet" :
      returned.changed + " choices differed from the original · " + returned.unknown + " unknown · " +
      n(returned.net,true) + " " + project.unit))));
  if (recent.length) view.append(lastResult());
  view.append(div(recent.length || returned ? "split updated" : "split", next, tally));
  if (conflicts.length) view.append(conflictList(conflicts));
  if (!input.sample && requests.length > 1) {
    view.append(fold("Other missing outcomes",...requests.slice(1).map(r =>
      div("line",el("span","",r.id + " · " + r.missing.join(", ")),
        button("Record", () => recordForm(casesById(r.id),r))))));
  }
  view.append(fold("Inspect training rows", ...train.map(c => {
    const missing = c.candidates.filter(action => c.values[action] === null);
    return div("record", bold(c.id), el("span","",c.group), facts(c.state), values(c),
      missing.length && !input.sample ? button("Measure " + c.id, () => recordForm(c,{missing})) : null);
  })));
}

function bars(pairs) {
  const maxValue = Math.max(1,...pairs.map(([,v]) => Math.abs(v ?? 0)));
  const negative = pairs.some(([,v]) => v < 0);
  const panel = div("bars");
  for (const [title,value] of pairs) {
    const width = Math.abs(value ?? 0) / maxValue * (negative ? 50 : 100);
    const x = negative ? (value < 0 ? 50-width : 50) : 0;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox","0 0 100 8");
    svg.setAttribute("preserveAspectRatio","none");
    svg.setAttribute("aria-hidden","true");
    const rect = document.createElementNS(svg.namespaceURI, "rect");
    rect.setAttribute("x", x);
    rect.setAttribute("width", width);
    rect.setAttribute("height","8");
    svg.append(rect);
    panel.append(div("bar " + color(value),el("span","",title),svg,bold(n(value))));
  }
  return panel;
}
function trialName(sweep, id) {
  return sweep.trials.find(row => row.id === id)?.name || "Current choices";
}
async function compareRules() {
  plan = await request("search", withProject(settings()));
  const sweep = plan.sweep;
  page(1, "Which rule earned a closer look?", "We held out different groups in turn. Each rule faced the same " +
    sweep.complete + " training cases. These results help you choose a rule. The final check comes later.");
  const menu = numbers([1,2,3,4,5,6,7,8],budget,"Maximum rules to try");
  menu.onchange = () => run(async () => {
    const old = budget;
    budget = Number(menu.value);
    resumeChoice = null;
    try { await compareRules(); }
    catch (err) { budget = old; menu.value = old; throw err; }
  });
  const controls = div("line toolbar",
    button("← Measurements", measurePage,""),
    el("label","", "Rules to try ",menu));
  if (Object.keys(plan.ranges).length) {
    const checkbox = el("input");
    checkbox.type = "checkbox";
    checkbox.checked = limitRange;
    checkbox.onchange = () => run(async () => {
      const old = limitRange;
      limitRange = checkbox.checked;
      resumeChoice = null;
      try { await compareRules(); }
      catch (error) { limitRange = old; checkbox.checked = old; throw error; }
    });
    controls.append(el("label","range-choice",checkbox,"Keep original outside measured ranges"));
  }
  const candidates = div("card rules");
  const selected = div("card progress pick");
  function choose(row) {
    const isBest = row.id === sweep.selected;
    const hasRule = row.id !== "current";
    const hint = isBest ? sweep.reason : "Your choice differs from the highest-ranked result.";
    selected.replaceChildren(el("p","kicker", isBest ? "Suggested" : "Your choice"),
      el("h2","",row.name),div("quantity",bold(n(row.net,true)), " " + project.unit),
      note(hint),el("p","",[count(row.wins,"win"),count(row.losses,"loss","losses"),
        count(row.ties,"tie"),count(row.fallbacks,"fallback")].join(" · ")),
      ...(hasRule && row.worst < 0 ? [el("p","","Worst single change ",bold(n(row.worst)))] : []),
      button(hasRule ? "Freeze this rule →" : "Keep original choices →", () => freezeChoice(row.id), "primary"),
      note("Saves a local copy with its inputs. Nothing runs outside Workshop."));
    for (const option of candidates.querySelectorAll("button")) {
      option.setAttribute("aria-pressed",String(option.dataset.id === row.id));
    }
  }
  candidates.append(el("h2","","Training comparison"),
    note(sweep.groups + " groups · " + sweep.folds + " rounds · " + project.unit +
      (input.sample ? " compared with plain" : " compared with the original choices")),
    div("rule-row legend", el("span","","Rule"),el("span","","Net"),el("span","","Worst")));
  const sorted = [...sweep.trials].sort((a,b) => b.net-a.net ||
    Number(b.id === sweep.selected)-Number(a.id === sweep.selected));
  for (const row of sorted) {
    const opt = button("", () => {
      choose(row);
      if (matchMedia("(max-width:740px)").matches) selected.scrollIntoView({block:"nearest"});
    }, "rule-row");
    opt.dataset.id = row.id;
    opt.append(el("span","",row.name), score(row.net), score(row.worst));
    candidates.append(opt);
  }
  view.append(controls);
  if (limitRange) view.append(div("range-note",bold("Use the original outside these limits"),
    note(rangeText(plan.ranges)),
    note("Each training round used its own ranges. The final rule uses the ranges above.")));
  view.append(div("split comparison",candidates,selected));
  choose(sweep.trials.find(t => t.id === (resumeChoice || sweep.selected)));
  if (previousKey) view.append(note("The fresh check will compare this choice with your exact previous version."));
  else if (plan.without) view.append(note("The fresh check will also test the rule chosen without this round’s new observations."));
}
function settings() {
  return {budget, added:extra, ...(previousKey ? {parent:previousKey} : {}),limit_range:limitRange};
}

async function freezeChoice(choice) {
  const snapshot = await request("freeze",withProject({...settings(), choice, sha256:plan.sha256}));
  showSnapshot(snapshot);
}

function showSnapshot(snapshot) {
  dirty = false;
  previousKey = returned = null;
  plan = null;
  frozen = snapshot;
  input = snapshot;
  project = JSON.parse(snapshot.source);
  history.replaceState(null, "", "/improve#" + snapshot.key);
  if (snapshot.checked) resultsPage();
  else checkPage();
}

function rangeText(ranges) {
  return Object.entries(ranges).map(([key,[low,high]]) =>
    label(key) + " " + low + " to " + high).join(" · ");
}

function treeView(model) {
  const list = el("ul","paths");
  function visit(node, path) {
    if (node.counts) {
      const counts = Object.entries(node.counts);
      const total = counts.reduce((sum,[,v]) => sum+v,0);
      const best = Math.max(...counts.map(([,v]) => v));
      const winners = counts.filter(([,v]) => v === best);
      const pick = winners.length === 1 && best/total >= model.min_score ? winners[0][0] : "keep original";
      list.append(el("li","",path.length ? path.join(" and ") : "All inputs", " → ", bold(pick),
        el("span","", " · " + best + "/" + total + " labels")));
    } else {
      const feature = label(node.feature), value = JSON.stringify(node.value);
      visit(node.left,[...path,feature + (node.op === "<=" ? " ≤ " : " = ") + value]);
      visit(node.right,[...path,feature + (node.op === "<=" ? " > " : " ≠ ") + value]);
    }
  }
  visit(model.tree,[]);
  const limits = model.training.ranges;
  return fold("What the rule checks",limits ? note("Keep the original outside " + rangeText(limits) + ".") : null,
    list,note("Counts show support in training. Ties, a low score, an unavailable choice or an unfamiliar category keep the original action."));
}

function showRule() {
  const {model, choice, key} = frozen;
  const card = div("card progress pick", el("p","kicker","Frozen locally"),el("h2","",choice));
  if (model) {
    const {max_depth,min_leaf} = model.settings;
    card.append(note("Depth limit " + max_depth + " · At least " + min_leaf + " per child · Cutoff " + model.min_score),
      note("Model " + model.sha256.slice(0,12)),
      ...(model.training.ranges ? [note("Range limits on")] : []),treeView(model));
  } else card.append(el("p","","No tree was selected. Check the original behavior against the fixed alternatives."));
  card.append(link("Download evidence ↓","/api/improve/runs/" + key + "/download/evidence","on-dark"));
  return card;
}

function columns() {
  const head = ["id","group","split","current",
    ...Object.entries(project.task.features).map(([key,kind]) => kind + ":" + key),
    ...project.task.labels.map(k => "value:" + k)];
  return head.map(x => x.includes(",") || x.includes('"') ? '"' + x.replaceAll('"','""') + '"' : x).join(",");
}

function checkPage() {
  page(2, "Does it hold up on new cases?", "The rule is fixed. Check it once on a separate batch and keep the result, even if another option wins.");
  const left = div("card focus");
  if (frozen.sample) {
    left.append(el("h2","","32 fresh messages"),el("p","","Generate new inputs, try both formats and verify that every compressed message decodes exactly."),
      note("We’ll compare storage in bytes. Time spent compressing is outside this test."),
      button("Run the fresh check →", () => verify({sample:true}),"primary"));
  } else {
    const [box,table] = field("New rows with headers","textarea");
    const header = columns();
    table.placeholder = header;
    const form = el("form", "",el("h2","","Check your saved choice"),
      el("p","","Use new IDs and groups. Put check in the split column and leave unmeasured alternatives blank."),box,
      fold("Expected columns",el("pre","tree",header)));
    submit(form,"Run the fresh check →", () => verify({text:table.value}));
    left.append(form);
  }
  view.append(div("split",left,showRule()),button("Return to measurements", continueProject,""));
}

async function verify(body) {
  const key = frozen.key;
  showSnapshot(await request("runs/" + key + "/check",body));
}

function sensitivity(result) {
  if (!(result.net > 0)) return null;
  if (result.groups < 2) return note("Only one group contributed. Check more independent groups before switching.");
  if (result.min_without_one_group <= 0) return el("p","caution",
    "One group accounts for the gain. Without it, the difference is " +
    n(result.min_without_one_group,true) + " " + project.unit + ". Keep both versions for now.");
  return null;
}

function feedback(stats) {
  const box = div("card focus feedback",el("h2","",frozen.sample ? "Compared with plain messages" : "Against the original choices"),
    div("quantity",score(stats.net)," " + project.unit),
    el("p","",stats.scored + " of " + stats.total + " scored · " + count(stats.wins,"win") +
      " · " + count(stats.losses,"loss","losses") + " · " + count(stats.ties,"tie")),
    note(count(stats.positive_groups,"group") + " improved · " + count(stats.negative_groups,"group") +
      " lost · " + count(stats.fallbacks,"fallback")));
  if (stats.vs_previous) {
    const prior = stats.vs_previous;
    const manual = frozen.sweep.selected !== frozen.choice_id;
    const title = frozen.parent ? "Compared with your previous version" :
      manual ? "Compared with the earlier suggestion" : "With and without the new measurements";
    box.append(div("impact",bold(title),
      el("p","",score(prior.net), " " + project.unit + " on " + prior.scored + " shared cases."),
      frozen.parent ? (frozen.parent_available
        ? button("Open previous version",async () => showSnapshot(await request("runs/" + frozen.parent)),"")
        : note("The earlier rule was rebuilt from these inputs. Restore its separate check to open that version."))
        : note("Compared with " + trialName(frozen.without,frozen.without.selected) +
        ", chosen without the extra observations." +
        (manual ? " You changed the rule too, so this difference mixes both changes." : "")),
      sensitivity(prior)));
  }
  if (stats.unknown) box.append(note(stats.unknown + " proposed outcomes are unknown. Other cases could change the conclusion."));
  if (stats.net > 0) box.append(sensitivity(stats.vs_current) || "");
  const limits = Object.entries(frozen.ranges);
  const outside = frozen.receipt.cases.filter(c =>
    limits.some(([key,[lo,hi]]) => c.state[key] < lo || c.state[key] > hi));
  if (outside.length && frozen.model) {
    box.append(fold(outside.length + " outside the measured range",
      note(rangeText(frozen.ranges)),note(frozen.limit_range ?
        "The rule kept the original on these cases." :
        "The rule could still make suggestions here. Keep these cases separate from training and measure new examples before relying on them.")));
  }
  return box;
}

function laterCases(stats, cases) {
  const ordered = [...stats.cases].sort((a,b) => (a.delta ?? Infinity) - (b.delta ?? Infinity));
  const index = new Map(cases.map(row => [row.id,row]));
  const rows = ordered.map(c => {
    const source = index.get(c.id);
    return fold(div("line", el("code","",c.id),el("span","", c.current + " → " + c.action), score(c.delta)),
      facts(source.state), values(source), note("Group " + source.group +
        (c.reasons.length ? " · " + c.reasons.map(label).join(", ") : "")));
  });
  const section = div("card later",el("h2","","New cases · losses first"),...rows.slice(0,3));
  if (rows.length > 3) section.append(fold("All remaining cases ("+(rows.length-3)+")", ...rows.slice(3)));
  return section;
}

function compareDialog() {
  const [nameBox,name] = field("Strategy name");
  const [tableBox,table] = field("Choices by case ID","textarea");
  const first = frozen.receipt.cases[0];
  table.placeholder = "id,choice\n" + first.id + "," + first.candidates[0] + "\n…";
  const form = el("form","",note("What would another strategy have chosen? Paste id and choice for each of the " +
    frozen.receipt.cases.length + " checked cases. Use only information available at decision time."),
    nameBox,tableBox,note("This uses the same outcomes again. The original check stays unchanged. Confirm any new idea on fresh cases."));
  submit(form,"Compare on the same cases",async () => {
    showSnapshot(await request("runs/"+frozen.key+"/comparisons",{name:name.value.trim(),text:table.value}));
  });
  pop("Compare another strategy",form);
}

function strategyCard(item,total) {
  if (item.error) return el("p","caution",item.error);
  const {sheet, result} = item;
  const {paired, biggest} = result;
  const card = div("card strategy", el("p","kicker","Additional comparison · Same checked cases"),
    div("line",el("h2","",sheet.name),button("Choices ↓",() =>
      downloadJson(JSON.stringify(sheet),"choices-"+frozen.key.slice(0,12)+".json"),"")),
    div("quantity",score(paired.net)," " + project.unit + " vs. saved choice"),
    note(paired.scored + " of " + total + " scored · " + count(result.wins,"win") + " · " +
      count(result.losses,"loss","losses") + " · " + count(result.ties,"tie")));
  if (paired.scored !== total) card.append(note("Some results are unknown. This comparison only counts cases with both outcomes."));
  else card.append(sensitivity(paired) || "");
  if (biggest) {
    const source = frozen.receipt.cases.find(c => c.id === biggest.id);
    card.append(fold("Largest difference · " + n(biggest.gain,true),
      note(biggest.id + " · Saved choice " + biggest.saved + " · " + sheet.name + " chose " + biggest.choice),
      facts(source.state), values(source)));
  }
  return card;
}

function resultsPage() {
  const {comparison: stats, cases} = frozen.receipt;
  const worse = stats.fixed.filter(c => c.paired.scored === stats.total && c.paired.net < 0)
                           .sort((a,b)=>a.paired.net-b.paired.net)[0];
  const unknown = stats.fixed.some(c => c.paired.scored !== stats.total);
  const headline = stats.unknown ? "Some outcomes are still unknown." :
    stats.net < 0 ? "The original choices did better." :
    worse ? "A fixed choice did better." :
    stats.net === 0 ? "No gain over the original." :
    "The rule saved " + n(stats.net) + " bytes.";
  let title = !input.sample && stats.net > 0 && !worse && !stats.unknown ? "The rule improved on the original." : headline;
  let verdict = worse ? "Using “"+worse.action+"” whenever available performed better on this batch."
    : "These results describe this batch only.";
  const prior = stats.vs_previous;
  if (frozen.parent && stats.net > 0 && !worse && !stats.unknown && prior?.scored === stats.total) {
    if (prior.net === 0) {
      title = "The two versions tied.";
      const same = stats.cases.every((c,i) => c.action === stats.previous.cases[i].action);
      verdict = same ? "Every choice matched. Keep the earlier version for now."
        : "Some choices changed, but the total did not improve. Inspect the losses before switching.";
    } else if (prior.net < 0) {
      title = "The previous version did better.";
      verdict = "Keep the previous version and inspect the new losses below.";
    } else if (prior.groups < 2 || prior.min_without_one_group <= 0) {
      title = "One group tipped the result.";
      verdict = "The new version gained overall. Check more groups before switching.";
    } else {
      title = "The new version did better.";
      verdict = "Removing any one group still leaves a gain over the previous version.";
    }
  }
  const other = frozen.comparisons.filter(c => c.result?.paired.scored === stats.total && c.result.paired.net > 0)
    .sort((a,b) => b.result.paired.net - a.result.paired.net)[0];
  if (other) {
    title = "Another strategy beat the saved choice.";
    verdict = "“" + other.sheet.name + "” scored higher on the same cases. Try it on a fresh batch before switching.";
  }
  page(3,title, count(stats.total,other || frozen.restored ? "checked case" : "new case") + " across " + count(stats.groups,"group") + ". " + verdict);
  if (frozen.restored) view.append(note("Restored from your measurements. Scores were recomputed. No new cases were collected."));
  const right = div("card progress pick",el("p","kicker",frozen.limit_range ? "Local copy · Range limits on" : "Local copy"),el("h2","",frozen.choice));
  const url = "/api/improve/runs/" + frozen.key + "/";
  if (frozen.model) {
    right.append(treeView(frozen.model));
  } else right.append(el("p","","You kept your original behavior. There is no new program to download."));
  right.append(note("The ZIP includes a readable report, raw inputs, outcomes" +
    (frozen.model ? ", decision.py" : "") + " and an offline replay. Keep it private."),
    link("Download ZIP ↓",url+"download/bundle","on-dark"));
  right.append(link("Download interactive lab ↓",url+"download/lab","outline"),
    note("Open the HTML file to try a choice and inspect each checked case offline. Keep it private. It includes checked inputs, outcomes and rule tests that can name training categories."));
  if (frozen.model) right.append(link("Download decision.py ↓",url+"download/python",""),
    button("How to run it",howToUse,""),button("Bring back observations", observationDialog,""));
  right.append(link("Evidence and inputs ↓",url+"download/evidence",""));
  const chart = div("card compare",el("h2","","Fixed alternatives"),
    note("Each difference is your choice minus a fixed action, using only cases scored by both."),
    ...stats.fixed.map(r => div("line alt",div("",bold("Always " + r.action),
      note(r.paired.scored + " shared · " + r.fallbacks + " unavailable")),score(r.paired.net))));
  if (unknown) chart.append(note("Some comparisons have missing outcomes. Compare the number of shared cases."));
  if (frozen.sample) {
    const gzip = stats.fixed.find(row => row.action === "gzip");
    if (gzip.paired.scored === stats.total) chart.replaceChildren(el("h2","","Bytes saved over plain"),
      bars([["This choice",stats.net],["Always gzip",gzip.net]]),
      note(gzip.paired.net === 0 ? "Both choices saved the same amount." :
        "Your choice saved " + n(Math.abs(gzip.paired.net)) + (gzip.paired.net > 0 ? " more" : " fewer") +
        " bytes than always using gzip. This check excludes processing time."));
  }
  const reports = other ? [other,...frozen.comparisons.filter(c => c !== other)] : frozen.comparisons;
  for (const item of reports) view.append(strategyCard(item,stats.total));
  chart.append(div("actions",button("Compare another strategy",compareDialog)));
  view.append(div("split",feedback(stats),right));
  if (frozen.model) view.append(probe(cases,stats));
  view.append(chart,laterCases(stats,cases));
  const actions = div("actions",button("Add training rows", addRows));
  if (project.cases.some(c => c.split === "train" && Object.values(c.values).includes(null)))
    actions.append(button("Start another round",continueProject,""));
  const more = div("card more",el("h2","","Improve this version"),
    note("Keep checked cases separate. Your saved result stays available."));
  if (frozen.conflicts.length) {
    more.append(note("Some training cases have the same inputs but different winners. An extra fact could help more than another round of training."),
      conflictList(frozen.conflicts));
  }
  if (Object.keys(project.task.features).length < 24) actions.append(button("Add an input",inputDialog));
  more.append(actions);
  view.append(more);
}

function probe(cases,stats) {
  const worst = stats.cases.find(row => row.delta === stats.worst);
  const row = cases.find(c => c.id === worst?.id) || cases[0];
  const form = el("form","try-form");
  const answer = div("answer");
  answer.setAttribute("aria-live","polite");
  const card = div("card sandbox",el("h2","",frozen.sample ? "Try your own message" : "Try a different input"),
    note("This runs locally. Nothing you enter here is saved or counted in the check."),form,answer);
  let payload;
  if (frozen.sample) {
    const [box,text] = field("Text to try","textarea");
    text.placeholder = "Type anything, or use an example below";
    text.maxLength = 4096;
    form.append(box,div("actions",button("Short note",()=>{ text.value = "Meet at 7"; answer.replaceChildren(); }),
      button("Repeated text",()=>{ text.value = "la la la, tra la la. ".repeat(10); answer.replaceChildren(); })));
    payload = () => ({text:text.value});
  } else {
    const fields = div("fields"), entries = [];
    for (const [key,kind] of Object.entries(project.task.features)) {
      let box, control;
      if (kind === "boolean") {
        control = numbers(["true","false"],String(row.state[key]),key);
        box = el("label","field",key,control);
      } else {
        [box,control] = field(key,kind === "number" ? "number" : kind === "text" ? "textarea" : "text");
        control.value = row.state[key];
      }
      fields.append(box);
      entries.push([key, () => kind === "number" ? control.valueAsNumber :
        kind === "boolean" ? control.value === "true" : control.value]);
    }
    const current = numbers(project.task.labels,row.incumbent,"Original choice");
    const offered = el("fieldset","offered",el("legend","","Available actions"));
    const options = project.task.labels.map(name => {
      const input = el("input");
      input.type = "checkbox";
      input.checked = row.candidates.includes(name);
      offered.append(el("label","",input,name));
      return [name,input];
    });
    form.append(note("Starts with the inputs for " + row.id + "."),fields,
      el("label","field","Original choice ",current),offered);
    payload = () => ({state:Object.fromEntries(entries.map(([key,get]) => [key,get()])),
      incumbent:current.value,candidates:options.filter(([,check]) => check.checked).map(([key]) => key)});
  }
  form.oninput = () => answer.replaceChildren();
  submit(form,frozen.sample ? "Predict and measure" : "Show the decision",async () => {
    const body = payload();
    const result = await request("runs/" + frozen.key + "/try",body);
    if (JSON.stringify(body) !== JSON.stringify(payload())) return;
    answer.replaceChildren(el("h3","","Choose " + result.action));
    if (result.reasons.length) answer.append(note("Kept the original · " + result.reasons.map(label).join(", ")));
    let node = frozen.model.tree;
    for (const turn of result.path) {
      const op = node.op === "<=" ? (turn === "left" ? " ≤ " : " > ") : (turn === "left" ? " = " : " ≠ ");
      answer.append(el("p","",label(node.feature) + " · " + JSON.stringify(result.state[node.feature]) + op + JSON.stringify(node.value)));
      node = node[turn];
    }
    const m = result.measurement;
    if (m) {
      const best = Math.min(m.gzip,m.plain);
      const miss = m[result.action]-best;
      answer.append(bars([["Plain",m.plain],["Gzip",m.gzip]]),
        bold(miss === 0 ? (m.gzip === m.plain ? "Both formats tied." : "The rule picked the smaller format.") : "The rule missed by " + miss + " bytes."),
        note("Bytes measured after encoding as UTF-8. Decoded exactly."));
    }
  });
  return card;
}

function howToUse() {
  const c = frozen.receipt.cases[0];
  const snippet = ["import json","from decision import decide, observation","",
    "state = json.loads(" + JSON.stringify(JSON.stringify(c.state)) + ")",
    "available = " + JSON.stringify(c.candidates),
    "current = " + JSON.stringify(c.incumbent),
    "print(decide(state, available, current))"].join("\n");
  pop("Try the frozen rule",el("p","","Save decision.py beside a Python script. This input comes from the check you just ran."),
    el("pre","tree",snippet),note("To collect later training observations use observation() as shown in the downloaded file. Keep check cases separate. Nothing is recorded automatically."));
}

async function continueProject() {
  const prior = frozen.checked ? frozen.key : null;
  openStudy(await request("open",'{"project":'+input.source+'}'), false, prior, frozen.checked ? null : frozen);
}
function inputDialog() {
  const [box,rows] = field("Input columns with IDs","textarea");
  rows.placeholder = "id,number:words\n" + project.cases[0].id + ",...";
  const form = el("form","",note("Choose a fact you could know before deciding. Leave out results and any clues you only learned afterwards."),
    note("Supply all " + project.cases.length + " input rows, including development rows. Use each original ID once. Leave check rows out."),box,
    note("Start with id. Add a heading such as number:words, category:format or boolean:urgent. Keep the action and score columns out."));
  submit(form,"Match by ID",async () => {
    const result = await request("runs/" + frozen.key + "/inputs",{text:rows.value});
    openStudy(result, false, frozen.key);
  });
  pop("Add an input",form);
}

function addRows() {
  const [box,rows] = field("New training rows with headers","textarea");
  rows.placeholder = columns();
  const form = el("form","",note("Use train in every row, with new IDs and groups. Scores must use the same unit (" +
    project.unit + "). Leave unknown alternatives blank."),box,fold("Expected columns",el("pre","tree",columns())));
  submit(form,"Add to training",async () => {
    const result = await request("runs/" + frozen.key + "/observations",{table:rows.value});
    openStudy(result, false, frozen.key);
  });
  pop("Add training rows",form);
}
function observationDialog() {
  const [box,rows] = field("Observation lines from decision.py","textarea");
  const form = el("form","",note("Supply new training groups from this exact model. We’ll replay each choice before accepting your observations. This leaves the frozen result intact."),box);
  submit(form, "Check and reopen",async () => {
    const result = await request("runs/" + frozen.key + "/observations",{text:rows.value});
    openStudy(result, false, frozen.key);
  });
  pop("Bring back observations",form);
}
$("runs").onclick = () => run(async () => {
  const items = await request("runs");
  pop("Saved experiments",note(items.length ? "Opening an earlier version keeps every saved result." :
    "Freeze a rule to create a local version."),
    ...items.map(item => button("",async () => { if (mayLeave()) showSnapshot(await request("runs/"+item.key)); }, "saved"))
      .map((b,i) => {
        const item = items[i];
        b.append(bold(item.name),el("small","",item.choice + " · " + new Date(item.created_at).toLocaleString() +
          (item.limit_range ? " · Range limits on" : "") + (item.restored ? " · Restored" : item.checked ? " · Checked" : " · Awaiting a check")));
        return b;
      }));
});

run(async () => {
  const fragment = location.hash.slice(1);
  if (/^[a-f0-9]{64}$/.test(fragment)) showSnapshot(await request("runs/" + fragment));
  else if (fragment === "saved") await loadLab();
  else openStudy(await request("example"));
});
