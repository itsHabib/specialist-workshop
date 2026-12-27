"use strict";
const worlds=[]/* records */;
const el=id=>document.getElementById(id);
const fmt=v=>v.toFixed(2);
const ACTIONS={a:"turning up",direct:"staying straight",b:"turning down",center:"staying straight"};
const MOVES={a:"up",direct:"straight",b:"down",center:"straight"};
const labels={risk:"Distance model",nearest:"Win-rate model",gate:"Simple rule",hidden:"Cue removed",shuffled:"Shuffled groups",correction:"Mistakes only",original:"Random",oracle:"Hindsight",constant:"Fixed choice",direct:"Straight",center:"Center"};
const descriptions=[
"The sensor usually points the right way. Test whether a model that learns the cost of each mistake beats one that learns which answer wins most often.",
"Hide the sensor. Identical readings now hide opposite turns. Even the best possible choice after the fact cannot tell you which turn comes next.",
"Keep the sensor reading and reverse the actual turn. Training still rewards the old direction. Look at what happens to a strong signal.",
"Move the true finish nine units farther ahead. Choosing among the same three points cannot fix the missing distance."
];
let inspected=false,n=4,wi=0,method="risk",mine=null,revealed=false;
const current=()=>worlds[wi].rows[n];
const scoreRows=()=>worlds[wi].rows.slice(0,el("short").checked?48:192);
const point=(r,p)=>[r[3][0],r[3][1]+(p==="a"?8:p==="b"?-8:0)];
const err=([x,y],[a,b])=>Math.hypot(x-a,y-b);
const loss=(r,m)=>err(point(r,r[5][m]),r[4]);
const average=(rs,m)=>rs.reduce((sum,r)=>sum+loss(r,m),0)/rs.length;
const tests={
 better:r=>loss(r,method)<loss(r,"direct"),
 worse:r=>loss(r,method)>loss(r,"direct"),
 fixed:r=>loss(r,method)<=5&&loss(r,"direct")>5,
 broke:r=>loss(r,method)>5&&loss(r,"direct")<=5
};
function draw(){
 const r=current(),bias=r[2];
 el("index").textContent="Turn "+(n+1)+" of 192";
 el("signal").textContent=bias===0?"No direction":(bias>0?"↑  Up":"↓  Down")+(Math.abs(bias)===1?" · strong signal":" · weak signal");
 el("hint").textContent=bias===0?"The sensor gives no direction. Would you stay straight?":"Each turn moves the prediction eight units. A stronger signal can still be wrong.";
 const px=([x,y])=>[294+(x-r[3][0])*15,175-(y-r[3][1])*15];
 const sx=294-r[3][0]*15;
 const [tx,ty]=px(r[4]);
 let svg='<defs><pattern id="grid" width="30" height="30" x="24" y="25" patternUnits="userSpaceOnUse"><path d="M0 30V0H30" fill="none" stroke="#ccdad4" stroke-width="1.1"/></pattern></defs><rect x="10" y="3" width="556" height="344" fill="url(#grid)"/>';
 svg+='<path d="M'+sx+' 175H294" stroke="#9bb5b4" stroke-width="2.5" stroke-dasharray="6 5"/>';
 for(const arm of ["a","b","direct"]){
   const [x,y]=px(point(r,arm));
   const selected=mine===arm;
   if(arm!=="direct")svg+='<path d="M'+sx+' 175L'+x+' '+y+'" fill="none" stroke="#9bb5b4" stroke-dasharray="6 5" stroke-width="2.5"/>';
   if(selected)svg+='<path d="M'+sx+' 175L'+x+' '+y+'" fill="none" stroke="#1d5189" stroke-width="4"/>';
 }
 svg+='<circle cx="'+sx+'" cy="175" r="18" fill="#142f3510"/><circle cx="'+sx+'" cy="175" r="10" fill="#142f35"/><text x="'+sx+'" y="214" font-size="20" font-weight="600" text-anchor="middle">Start</text>';
 for(const arm of ["a","direct","b"]){
   const [x,y]=px(point(r,arm));
   const selected=mine===arm;
   const win=revealed&&r[5][method]===arm;
   const text=arm==="a"?"Up":arm==="direct"?"Straight":"Down";
   svg+='<g class="'+(revealed?"":"target")+'" data-spot="'+arm+'"><rect x="'+(x-40)+'" y="'+(y-40)+'" width="184" height="80" fill="transparent"/>';
   if(win)svg+='<circle cx="'+x+'" cy="'+y+'" r="24" stroke="#08746a" stroke-width="4" fill="none"/>';
   svg+='<circle cx="'+x+'" cy="'+y+'" r="15" fill="'+(selected?"#1d5189":"#fff")+'" stroke="'+(selected?"#1d5189":"#477188")+'" stroke-width="3"/>';
   if(selected)svg+='<path d="M287 '+y+'l5 5 10-11" stroke="white" stroke-width="3" fill="none"/>';
   if(!revealed)svg+='<text x="324" y="'+(y+7)+'" font-size="22" font-weight="600">'+text+'</text>';
   svg+='</g>';
 }
 if(revealed){
  const [ux,uy]=px(point(r,mine));
  svg+='<path d="M'+ux+' '+uy+'L'+tx+' '+ty+'" stroke="#bb4720" stroke-width="3.5" stroke-dasharray="6 5"/><path d="M'+tx+' '+(ty-9)+'l9 9 -9 9 -9-9z" fill="#bb4720" stroke="#fff" stroke-width="1.5"/>';
  svg+='<text x="'+(tx+30)+'" y="'+(ty+7)+'" fill="#a73d16" font-size="21" font-weight="650">Finish</text>';
 }
 el("track").innerHTML=svg;
 el("track").setAttribute("aria-label",revealed?"Finish "+fmt(r[4][1]-r[3][1])+" units vertically from straight. The selected method predicted "+MOVES[r[5][method]]+".":"Choose up, straight or down. A turn moves eight units from straight.");
 el("legend").innerHTML=revealed?'<span><i class="mine"></i>'+(inspected?"Straight":"You")+'</span><span><i class="chosen"></i>Model</span><span><i class="actual"></i>Finish</span>':'<span><i class="ink"></i>Start</span><span><i class="choice"></i>Possible finish</span>';
}
function guess(arm){
 if(revealed)return;
 mine=arm;
 for(const b of document.querySelectorAll("[data-arm]"))b.setAttribute("aria-pressed",String(mine===b.dataset.arm));
 el("reveal").disabled=!arm;
 draw();
}
function question(){
 inspected=false;
 revealed=false;
 el("guess").hidden=false;
 el("answer").hidden=true;
 el("evidence").hidden=true;
 el("after").textContent="Which strategy keeps the average miss small, even when the sensor is wrong?";
 guess(null);
}
function reveal(focus=true){
 if(!mine)return;
 revealed=true;
 const r=current(),yours=err(point(r,mine),r[4]),model=loss(r,method);
 const local=loss(r,"direct")-model;
 el("guess").hidden=true;
 el("answer").hidden=false;
 el("evidence").hidden=false;
 el("summary").textContent=inspected?"A "+fmt(model)+" unit miss":"You missed by "+fmt(yours);
 const action=ACTIONS[r[5][method]];
 const reason=method==="oracle"?"The best choice in hindsight was "+action+".":"The "+labels[method].toLowerCase()+" picked "+action+".";
 el("explain").textContent=reason+" "+(Math.abs(local)<1e-9?"It matched the straight forecast.":"That put it "+fmt(Math.abs(local))+" units "+(local>0?"closer to":"farther from")+" the finish than going straight.");
 el("cost").innerHTML=[["Your miss",yours],["Straight",loss(r,"direct")],[labels[method],model]].slice(inspected?1:0).map(([name,value])=>"<div><dt>"+name+"</dt><dd>"+fmt(value)+"</dd></div>").join("");
 el("after").textContent=inspected?"The orange line measures the straight forecast’s miss.":"The orange line measures your miss. The dot’s path between the start and finish is unknown.";
 el("announce").textContent=el("summary").textContent+". "+el("explain").textContent;
 draw();
 evidence();
 if(focus)el("summary").focus({preventScroll:true});
}
function evidence(){
 const w=worlds[wi],rows=scoreRows(),m=method;
 el("story").textContent=descriptions[wi];
 const old=average(rows,"direct"),now=average(rows,m),best=average(rows,"oracle");
 const div=el("bars");div.textContent="";
 const scale=Math.max(old,now,best,0.01);
 for(const [label,v] of [["Straight",old],[labels[m],now],["Best after reveal",best]]){
   const line=document.createElement("div");line.className="line";line.append(label);
   const value=document.createElement("b");value.textContent=fmt(v);line.append(value);
   const bar=document.createElement("div");bar.className="bar";
   const fill=document.createElement("i");fill.style.width=(v/scale*100)+"%";bar.append(fill);
   div.append(line,bar);
 }
 for(const [key,test] of Object.entries(tests)){
   const count=rows.filter(test).length;
   el(key).querySelector("strong").textContent=count;
   el(key).disabled=count===0;
 }
 el("counts").textContent="Mean miss, in units. "+rows.length+" calls in "+(rows.length/8)+" groups. Select a count to see a case.";
 const gap=old-now;
 const short=el("short").checked;
 const hint=short?"Six groups cannot settle the decision. Reopen the full test.":m==="oracle"?"Hindsight uses the answer. It is only a bound on these choices.":m!=="risk"?"This is a diagnostic comparison. Return to Distance model to inspect the original decision.":[
 "The distance model beats straight. Its lead over the win-rate model is small enough to be chance. Test more groups before switching.",
 "Without the reading, the model stays straight. Find another clue that separates opposite turns before you train again.",
 "The new rule still trusts the old signal. One wrong turn can cost about sixteen units. Keep the original forecast.",
 "Even a perfect choice among these points misses by over nine units on average. Add a longer move before retraining."
 ][wi];
 el("verdict").textContent=(short?"Small sample. ":"")+(Math.abs(gap)<.0001?"Same mean miss.":fmt(Math.abs(gap))+" units "+(gap>0?"closer.":"farther."));
 el("why").textContent=hint;
 const b=el("swarm");
 b.innerHTML=rows.map((r,i)=>'<rect x="'+(i%24*14+3)+'" y="'+(Math.floor(i/24)*12+2)+'" width="10" height="8" rx="2" fill="'+(tests.better(r)?"#08746a":tests.worse(r)?"#bb4720":"#cddad6")+'"/>').join("");
 b.setAttribute("viewBox","0 0 344 "+(rows.length/24*12+4));
 el("swarmcaption").textContent="One mark per call. Green is closer, rust is farther, gray is unchanged.";
 const [lo,hi]=w.interval;
 el("interval").textContent="Full test · The distance model vs. "+labels[w.comparator].toLowerCase()+" saved "+fmt(average(w.rows,w.comparator)-average(w.rows,"risk"))+" units per call. Paired 95% range "+fmt(lo)+" to "+fmt(hi)+".";
 el("pin").textContent=w.stamp;
}
function visit(index){
 n=index;inspected=true;mine="direct";reveal(false);el("stage").scrollIntoView({block:"start"});el("summary").focus({preventScroll:true});
}
el("stage").hidden=false;
for(const b of document.querySelectorAll("[data-arm]"))b.addEventListener("click",()=>guess(b.dataset.arm));
el("track").addEventListener("click",e=>{const a=e.target.closest("[data-spot]");if(a)guess(a.dataset.spot)});
el("reveal").addEventListener("click",()=>reveal());
el("next").onclick=()=>{n=(n+1)%scoreRows().length;question();el("stage").scrollIntoView({block:"start"});document.querySelector("[data-arm]").focus({preventScroll:true})};
el("undo").onclick=()=>{question();document.querySelector("[data-arm]").focus()};
el("method").onchange=e=>{method=e.target.value;reveal(false)};
el("world").onchange=e=>{wi=Number(e.target.value);reveal(false)};
el("short").onchange=()=>{if(n>=scoreRows().length)visit(0);else evidence()};
for(const [id,test] of Object.entries(tests))el(id).onclick=()=>{
 const rs=scoreRows(),hits=rs.map((r,i)=>test(r)?i:-1).filter(i=>i>=0);
 if(hits.length)visit(hits.find(i=>i>n)??hits[0]);
};
question();
