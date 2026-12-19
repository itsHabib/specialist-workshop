"use strict";
const $ = id => document.getElementById(id);
const {data,report} = JSON.parse($("observations").textContent);
const labels = {gain:"Gained",loss:"Regressed",pass:"Both pass",fail:"Both fail",unknown:"Unresolved"};
const meanings = {gain:"Only the new run passes",loss:"Only the original passes",pass:"Both pass",
  fail:"Both fail",unknown:"Unresolved"};
const all = report.rows.map((_,i)=>i);
let filter = "all", selected, check, visible, quizCase;

function element(tag, text, cls="") {
  const el=document.createElement(tag);
  el.textContent=text;
  el.className=cls;
  return el;
}
function button(text, cls, action) {
  const el=element("button",text,cls);
  el.onclick=action;
  return el;
}
function pressed(btn,value) {
  btn.setAttribute("aria-pressed",String(value));
}
function mark(value) {
  if (value === null) return element("span","? Unknown","missing");
  return value ? element("span","✓ Pass","good") : element("span","× Fail","bad");
}
function showStage(i) {
  const item=data.cases[selected], row=report.rows[selected];
  check=i;
  Array.from($("steps").children).forEach((btn,n)=>pressed(btn,n===i));
  for (const [target,key,title] of [["before","baseline","Original"],["after","candidate","New run"]]) {
    const arm=item[key];
    $(target).replaceChildren(element("span",title,"kicker"),element("strong",data[key]),
      mark(arm.checks[i]),element("p",arm.notes?.[i] || "No recorded note for this check."));
  }
  $("status").textContent = row.first === null ? "The recorded checks match." :
    "First difference at check " + (row.first+1) + " of " + data.stages.length + ".";
  $("reason").textContent = "Viewing check " + (i+1) + " of " + data.stages.length +
    ". " + meanings[row.outcome] + " overall.";
}
function selectCase(i) {
  selected=i;
  const row=report.rows[i], item=data.cases[i], n=visible.indexOf(i);
  $("where").textContent="Case " + (n+1) + " of " + visible.length;
  $("case").textContent=row.id;
  $("result").className=row.outcome;
  $("result").textContent=labels[row.outcome];
  $("input").textContent="Matched input · " + item.baseline.input;
  $("prev").disabled=n===0;
  $("next").disabled=n===visible.length-1;
  Array.from($("cases").children).forEach((el,j)=>pressed(el,n===j));
  const active=$("cases").children[n];
  const box=$("cases").getBoundingClientRect(), rect=active.getBoundingClientRect();
  if (rect.top<box.top || rect.bottom>box.bottom) $("cases").scrollTop+=rect.top-box.top-5;
  $("steps").replaceChildren();
  data.stages.forEach((name,j)=>{
    const el=button((j+1)+" · "+name,"",()=>showStage(j));
    const pair=element("span","","check");
    pair.append(mark(item.baseline.checks[j])," → ",mark(item.candidate.checks[j]));
    el.append(pair);
    $("steps").append(el);
  });
  const failed = item.candidate.checks.findIndex(x=>x!==true);
  showStage(row.first ?? Math.max(0,failed));
}
function apply(key, preferred) {
  filter=key;
  const group=$("group").value;
  visible=all.filter(i=>(!group || report.rows[i].group===group) &&
    (key==="all" || report.rows[i].outcome===key));
  // Choosing a new outcome always searches the entire batch.
  Array.from($("filters").children).forEach(btn=>pressed(btn,btn.dataset.kind===key));
  $("number").textContent=visible.length+" of "+report.total;
  $("cases").replaceChildren();
  visible.forEach(i=>{
    const r=report.rows[i];
    const btn=button("","entry",()=>selectCase(i));
    btn.append(element("span",r.id),element("span",labels[r.outcome],"pill "+r.outcome));
    $("cases").append(btn);
  });
  selectCase(visible.includes(preferred) ? preferred : visible[0]);
}
function showTradeoffs() {
  const examples=report.tradeoffs;
  if (!examples.length) return;
  $("tradeoffs").hidden=false;
  $("tradeTitle").textContent=examples.length+
    (examples.length===1?" group has":" groups have")+" both gains and regressions";
  const ids=new Map(report.rows.map((r,i)=>[r.id,i]));
  examples.forEach((item,n)=>{
    const line=element("div","","trade");
    const gain=ids.get(item.gain), loss=ids.get(item.loss);
    const open=index=>{
      $("group").value=item.group;
      apply("all",index);
      $("steps").children[check].focus();
    };
    line.append(element("strong",item.group),
      button("See gain","good",()=>open(gain)),button("See loss","bad",()=>open(loss)),
      button("Save both ↓","",()=>download([gain,loss],"group-"+(n+1))));
    $("tradeList").append(line);
  });
}
function start() {
  showTradeoffs();
  const end=data.goal.indexOf("? ");
  $("question").textContent=end<0 ? data.goal : data.goal.slice(0,end+1);
  $("description").textContent=end<0 ? "" : data.goal.slice(end+2);
  $("coverage").textContent=report.total+" paired "+(report.total===1?"case":"cases")+" · "+
    report.groups+(report.groups===1?" group":" groups");
  for (const [key,label] of Object.entries({all:"All",...labels})) {
    const count=key==="all"?report.total:report.counts[key];
    const btn=button("",key,()=>{ $("group").value=""; apply(key); });
    btn.dataset.kind=key;
    btn.append(element("b",count),label);
    btn.disabled=count===0;
    $("filters").append(btn);
    if (key!=="all" && count) {
      const block=element("i","",key);
      block.style.flex=count;
      $("strip").append(block);
    }
  }
  $("group").append(new Option("All groups",""));
  for (const g of new Set(report.rows.map(r=>r.group))) $("group").append(new Option(g,g));
  $("group").onchange=()=>apply("all");
  $("prev").onclick=()=>selectCase(visible[visible.indexOf(selected)-1]);
  $("next").onclick=()=>selectCase(visible[visible.indexOf(selected)+1]);
  $("how").onclick=()=>$("help").showModal();
  const first=["loss","gain","unknown","fail","pass"].map(k=>report.rows.findIndex(r=>r.outcome===k)).find(i=>i>=0);
  apply("all",first);
}
function predict(i) {
  quizCase=i;
  $("prompt").textContent=[data.goal, "Original · "+data.baseline, "New run · "+data.candidate,
    "Input · "+data.cases[i].baseline.input, ...data.stages].join("\n");
  $("choices").replaceChildren();
  $("answer").textContent="";
  $("inspect").hidden=true;
  for (const [key,label] of Object.entries(meanings)) {
    const btn=button(label,"",()=>{
      const actual=report.rows[i].outcome;
      for (const el of $("choices").children) { pressed(el,el===btn); el.disabled=true; }
      $("answer").textContent=(key===actual?"Correct. ":"You chose “"+label+"”. ")+
        "Recorded result · "+meanings[actual]+".";
      $("inspect").hidden=false;
      $("inspect").focus();
    });
    $("choices").append(btn);
  }
  $("again").hidden=report.total===1;
}
$("practice").onclick=()=>{
  predict((selected+1)%report.total);
  $("quiz").showModal();
};
$("again").onclick=()=>{
  predict((quizCase+1)%report.total);
  $("choices").firstChild.focus();
};
$("inspect").onclick=()=>{
  $("quiz").close();
  $("group").value="";
  apply("all",quizCase);
  $("steps").children[check].focus();
};
function download(indices,filename) {
  const subset={...data,cases:indices.map(i=>data.cases[i])};
  const url=URL.createObjectURL(new Blob([JSON.stringify(subset,null,2)],{type:"application/json"}));
  const a=document.createElement("a");
  a.href=url;
  a.download=filename+".json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$("export").onclick=()=>download([selected],"pair-"+(selected+1));
start();
