/* Grove is local. Its only inputs are gestures, settings and validated flight data. */
(() => {
  "use strict";
  const F=GroveFlight, E=GroveEvolve, A=GroveArt, L=GroveLab;
  const $=id=>document.getElementById(id);
  const sky=$("sky"), stage=GroveStage.create(sky), sheet=$("sheet");
  const reduced=matchMedia("(prefers-reduced-motion: reduce)").matches;
  const names=F.pilots.map(p=>p.name), all=F.pilots.map((_,i)=>i);
  const glyph={
    open:"M3 17V5a1 1 0 0 1 1-1h5l3 3h7a2 2 0 0 1 2 2v1M3 18l3-7h16l-3 9H5q-2 0-2-2Z",
    book:"M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
    sound:"M3 9h4l5-5v16l-5-5H3ZM16 8q4 4 0 8M19 4q8 8 0 16",
    quiet:"M3 9h4l5-5v16l-5-5H3ZM16 9l6 6M16 15l6-6",
    sprout:"M12 21c0-9 2-17 10-17 0 9-5 10-10 10ZM12 17Q2 17 2 8q9 0 10 9Z",
    wind:"M2 8h10a3 3 0 1 0-3-3M2 12h17a3 3 0 1 0-3-3M4 16h9a3 3 0 1 1-3 3",
    target:"M12 2v5m0 10v5M2 12h5m10 0h5M12 4a8 8 0 1 1-.01 0M12 10a2 2 0 1 1-.01 0",
    arrow:"M4 12h16m-7-7 7 7-7 7", back:"M20 12H4m7-7-7 7 7 7",
    next:"m9 5 7 7-7 7", prev:"m15 5-7 7 7 7", close:"M5 5l14 14M5 19 19 5",
    check:"m5 12 5 5 10-11", play:"M6 4v16l14-8Z", pause:"M7 5v14M17 5v14",
    skip:"M4 5v14l11-7ZM19 5v14", replay:"M3 10a9 9 0 1 1 1 7M3 4v6h6",
    edit:"M4 15 16 3a2 2 0 0 1 3 0l2 2a2 2 0 0 1 0 3L9 20l-7 2ZM14 5l5 5M4 15l5 5",
    tune:"M3 6h9m5 0h4M3 18h4m5 0h9M3 12h3m5 0h10M12 4h5v4h-5zm-6 6h5v4H6zm1 6h5v4H7z",
    sun:"M12 7a5 5 0 1 1-.01 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1.5 1.5m13 13L20 20M4 20l1.5-1.5m13-13L20 4",
    spark:"M10 2Q10 12 1 13q9 0 9 9 1-9 10-9-9-1-10-11ZM19 2v6m-3-3h6",
    flask:"M9 3h6m-5 0v6L3 19q-1 2 2 2h14q3 0 2-2L14 9V3M7 14q4-2 6 0t4 0",
    flag:"M5 22V4q4-3 9 0 4 2 7 0v10q-3 2-7 0-5-3-9 0",
    download:"M12 2v13m-5-5 5 5 5-5M3 15v6h18v-6",
    save:"M5 4q7-2 14 0v17l-7-5-7 5Z",
    swap:"M3 7h18l-4-4M21 17H3l4 4",
    layers:"M2 7l10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5",
    route:"M5 15a3 3 0 1 1-.01 0M19 3a3 3 0 1 1-.01 0M8 18h10a3 3 0 1 0 0-6H6a3 3 0 1 1 0-6h10",
    pin:"M12 22S4 14 4 10a8 8 0 0 1 16 0c0 4-8 12-8 12ZM12 7a3 3 0 1 1-.01 0",
    mountain:"m1 19 8-15 6 10 3-5 5 10ZM6 10l3 2 3-2",
    leaf:"M20 3C2 4 3 13 6 18c6 4 15 1 14-15ZM3 22l11-12",
    graph:"M3 20h18M5 16v-3m5 3V7m5 9v-6m5 6V3",
    clock:"M12 3a9 9 0 1 1-.01 0M12 7v5l3 2",
    thread:"M6 3a3 3 0 1 1-.01 0M6 15a3 3 0 1 1-.01 0M18 3a3 3 0 1 1-.01 0M6 9v6m12-6q0 5-12 5",
    right:"M3 12h18m-6-6 6 6-6 6", up:"M3 19 20 4M10 4h10v10", down:"M3 5l17 15M10 20h10V10",
    level:"M4 9h16M4 15h16", grid:"M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z"
  };
  const icon=k=>k?'<svg class="icon" aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"><path d="'+glyph[k]+'"/></svg>':"";
  const face=(i,cls="")=>'<canvas aria-hidden="true" class="face bird'+i+' '+cls+'" data-face="'+i+'" width="160" height="160"></canvas>';
  const btn=(action,label,ic="",cls="secondary",value="",attrs="")=>'<button class="'+cls+'" data-do="'+action+'" data-v="'+value+'" '+attrs+'>'+icon(ic)+label+'</button>';
  const tag=(str,cls="")=>'<span class="tag '+cls+'">'+str+'</span>';
  const grid=(html,cls="stack")=>'<div class="'+cls+'">'+html+'</div>';
  const head=(name,tail="")=>'<div class="subhead"><h3>'+name+'</h3>'+tail+'</div>';
  const title=(line,ic,large,desc="")=>'<div><div class="eyebrow">'+icon(ic)+line+'</div><h2>'+large+'</h2>'+(desc?'<p>'+desc+'</p>':'')+'</div>';
  const note=(s,ic="spark")=>icon(ic)+s;
  const idNum=c=>Number(c.id.slice(1))+1;
  const signs=["Strong lift","Light lift","Local gusts","Downwind","Strong sink"];
  const stops={rock:"Hit a rock",edge:"Left the sky",landed:"Landed",miss:"Missed"};
  const resultTag=r=>tag(stops[r.stop],r.success?"":"bad");
  const roundName=n=>"Generation "+(n+1);
  const format=n=>n.toLocaleString("en-US");
  const score=r=>r.score.toFixed(1);
  const signed=n=>n>0?"+"+n:String(n);
  const readyHelp="Draw between the nest and the flower, or tap once to steer through a point. Enter tries a sample route.";
  const seedMax=99999999;
  const nextSeed=()=>1+Math.floor(Math.random()*seedMax);
  const gardenName=w=>A.gardens[w.index].name;
  const controls = $("deck"), panel=$("panel"), below=$("below");
  const thumbs = new Map();
  let world=F.world(), lead=0, active=all.slice(), share=true, prior=[];
  let run=null, round=0, selected=null, lessonStroke=null, seed=1, mode="ready";
  let scene={}, timer=null, inspected=null, originPage="result", storyIndex=0;
  let relay=null, exam=null, revision=null, obstacle=null, dormant=null;
  let speed=1, sound=false, audio=null, bounds=false, toastHandle, draw=null;
  let dirty=true, lastTick=0, clock=2.12, modalPaused=false;
  let pausedMotion=reduced;
  const hasCrew=()=>active.length>1;

  function inform(text) {
    $("toast").textContent=text;
    clearTimeout(toastHandle);
    toastHandle=setTimeout(()=>$("toast").textContent="",3300);
  }

  function chime(tune=[660,880]) {
    if(!sound || !audio)return;
    tune.forEach((hz,i)=>{
      const oscillator=audio.createOscillator(), gain=audio.createGain();
      const start=audio.currentTime+i*.105;
      oscillator.type="sine";
      oscillator.frequency.value=hz;
      gain.gain.setValueAtTime(.0001,start);
      gain.gain.exponentialRampToValueAtTime(.066,start+.021);
      gain.gain.exponentialRampToValueAtTime(.0001,start+.54);
      oscillator.connect(gain);gain.connect(audio.destination);
      oscillator.start(start);oscillator.stop(start+.56);
    });
  }
  function toggleSound() {
    if(!sound){
      try {
        if(!audio)audio=new AudioContext();
        audio.resume().catch(()=>inform("Sound is unavailable in this browser."));
      }catch{inform("Sound is unavailable in this browser.");return}
    }
    sound=!sound;
    $("sound").innerHTML=icon(sound?"sound":"quiet");
    $("sound").setAttribute("aria-pressed",sound);
    $("sound").title=sound?"Turn sound off":"Turn sound on";
    $("sound").setAttribute("aria-label",$("sound").title);
    chime([523,659,784]);
  }
  function decorate(root) {
    root.querySelectorAll("[data-icon]").forEach(el=>{el.innerHTML=icon(el.dataset.icon)});
    root.querySelectorAll("[data-face]").forEach(el=>A.portrait(el,+el.dataset.face));
    root.querySelectorAll("[data-garden]").forEach(el=>{
      const i=+el.dataset.garden;
      if(!thumbs.has(i)){
        const canvas=document.createElement("canvas");
        canvas.width=340;canvas.height=204;
        A.scene(canvas,F.world(i)).draw(3);
        thumbs.set(i,canvas);
      }
      el.getContext("2d").drawImage(thumbs.get(i),0,0,el.width,el.height);
    });
  }
  function fill(root,html) {
    root.innerHTML=html;
    if(html)decorate(root);
  }
  function showSheet(name,html,large=false) {
    if(!sheet.open){
      modalPaused=Boolean(timer?.playing);
      if(timer)pause(true);
    }
    sheet.classList.toggle("large",large);
    fill($("sheetBody"),grid('<h2 id="sheetTitle">'+name+'</h2>'+html,"sheetIn"));
    if(!sheet.open)sheet.showModal();
    sheet.scrollTop=0;
  }
  function closeSheet(resume=true) {
    if(!sheet.open)return;
    sheet.close();
    if(resume && modalPaused && timer)pause(false);
    modalPaused=false;
  }
  sheet.addEventListener("cancel",e=>{e.preventDefault();closeSheet()});
  sheet.addEventListener("click",e=>{
    const b=sheet.getBoundingClientRect();
    if(e.target===sheet && (e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom))closeSheet();
  });
  function snap() {
    if($("stage").getBoundingClientRect().top<0)window.scrollTo(0,0);
  }

  // Declare the whole shot together. A new scene always discards the old clock.
  function show(next,shot,side,deck,annotation="",details="",announcement="") {
    mode=next;scene=shot;timer=null;dirty=true;draw=null;
    panel.className="panel "+(mode==="ready"?"intro":mode);
    fill(panel,side);fill(controls,deck);fill(below,details);
    sky.className=shot.hint||shot.drop?"draw":shot.wave || next==="result"?"pick":"";
    const w=shot.world;
    $("place").innerHTML=icon("mountain")+gardenName(w);
    const weather=$("wind");
    weather.innerHTML=icon("wind")+signs[w.breeze+2];
    weather.disabled=["relay","exam","duel","place","obstacle"].includes(mode);
    weather.title=weather.disabled?"Weather fixed for this comparison":"Change the weather or the garden seed";
    $("skyNote").innerHTML=annotation;
    $("skyHelp").textContent=shot.drop?"Tap the sky or move the rock with the arrow keys. Enter tests the new course.":shot.hint?readyHelp:shot.wave?"Choose a flyer in the air, or use the flight list.":"Use the replay controls to inspect this route.";
    sky.setAttribute("aria-label",gardenName(w)+(shot.drop?" · Position the rock":shot.hint?" · Draw a flight":shot.wave?(next==="mass"?" · 1,000 flights":" · "+roundName(round)):" · "+names[shot.hero.pilot]+" · "+stops[shot.hero.result.stop]));
    $("stamp").innerHTML=icon("leaf")+"Local simulation · Seed "+w.seed;
    $("live").textContent=announcement;
  }
  function teamRow(i,action,subtitle,right,state="",value=i) {
    const attr=state===""?"":'aria-pressed="'+state+'"';
    return btn(action,face(i)+'<span class="grow"><b>'+names[i]+'</b><small>'+subtitle+"</small></span>"+right,"","",value,attr);
  }
  function gardens() {
    return grid(A.gardens.map(({name},i)=>btn("garden",'<canvas width="340" height="204" data-garden="'+i+'" aria-hidden="true"></canvas><span>'+name+'<small>'+["One rock","Crosswinds","Tight turns","Split paths"][i]+"</small></span>","","garden",i,'aria-pressed="'+(i===world.index)+'"')).join(""),"gardens");
  }
  function ready() {
    mode="ready";run=null;selected=null;revision=null;lessonStroke=null;dormant=null;
    timer=null;exam=null;obstacle=null;relay=null;
    const loaded=prior.filter(b=>active.includes(b.pilot));
    const team=active.map(i=>teamRow(i,"lead",F.pilots[i].trait,i===lead?icon("check"):loaded.some(b=>b.pilot===i)?tag("Saved"):"",i===lead)).join("");
    const desc=loaded.length?
      "Fly a saved route here or add a lesson. The flock can build on "+(loaded.length===1?names[loaded[0].pilot]+"’s moves.":"the moves it remembers."):
      "Draw a path around the "+(world.rocks.length>1?"rocks":"rock")+" to the golden flower. "+(hasCrew()?"Your flock will try 1,000 flights"+(share?" and trade useful moves.":" independently.") : names[lead]+" will try 1,000 flights alone.");
    const intro=title(loaded.length?"Returning flyers":"Flight school",loaded.length?"open":"sprout",
      loaded.length?"Fly again.":"Teach "+names[lead]+" to fly.",desc);
    const crew=grid(head("Your flock",btn("team","Manage","tune","text"))+grid(team,"roster"),"team");
    const actions=loaded.length?
      btn("trainAgain","Train with memories","spark","primary")+btn("preview","Test saved flight","play","secondary")+
      btn("forget","Start fresh","","text"):
      btn("sample","Try a sample route","route","primary")+btn("alone",hasCrew()?"Let them explore on their own":"Explore without a lesson","","text");
    const starter=grid(btn("windSample","Try the broken windsock with a sample flock","flag","text"),"windHome");
    show("ready",{world,hint:true,lead},intro+crew+grid(actions,"stack actions"),gardens()+starter,
      note("Draw a path or tap to fly via that spot","edit"),"",names[lead]+" is ready. "+readyHelp);
  }

  // Playback deals in simulated seconds, independent of the speed of the device.
  function playback(extra="",skip=false) {
    return grid(btn("pause","","pause","circle solid","","id=\"toggle\" title=\"Pause\" aria-label=\"Pause\"")+
      '<input type="range" min="0" max="1000" value="0" id="seek" aria-label="Flight replay position">'+
      '<output id="elapsed" for="seek"></output>'+
      btn("speed",speed+"×","","mini","","id=\"speed\" title=\"Playback speed\" aria-label=\"Playback speed\"")+
      (skip?btn("finish","<span class=\"hide-phone\">Results</span>","skip","mini secondary","","aria-label=\"Skip to results\""):"")+extra,"player row");
  }
  function start(rate=1,done=null,duration=0,play=!pausedMotion) {
    const end=duration||Math.max(scene.hero.result.time,scene.ghost?.result.time||0)+.82;
    timer={rate,done,end,playing:play,notified:false};
    scene.sec=play?0:end;
    updatePlayer(true);dirty=true;
  }
  function togglePlayback() {
    if(!timer)return;
    if(scene.sec>=timer.end) {
      scene.sec=0;timer.notified=false;
    }
    pause(timer.playing);
  }
  function pause(value) {
    if(!timer)return;
    if(!value)scene.manualBeat=null;
    timer.playing=!value;
    updatePlayer(true);dirty=true;
  }
  function updatePlayer(force) {
    if(!timer || !$("seek"))return;
    const seek=$("seek"), text=scene.sec.toFixed(1)+"s";
    seek.value=Math.round(1000*scene.sec/timer.end);
    if($("elapsed").textContent!==text)$("elapsed").textContent=text;
    if(mode==="inspect"||mode==="edit")highlightBeat();
    if(force){
      const ended=scene.sec>=timer.end;
      const what=timer.playing?"Pause":ended?"Replay":"Play";
      $("toggle").setAttribute("aria-label",what);
      $("toggle").title=what;
      $("toggle").innerHTML=icon(timer.playing?"pause":ended?"replay":"play");
    }
  }
  function progress(ms) {
    const elapsed=lastTick?Math.min(.09,(ms-lastTick)/1000):0;
    lastTick=ms;
    if(!sheet.open && !document.hidden && !$("garden").hidden){
      if(!pausedMotion)clock+=elapsed;
      if(timer?.playing){
        scene.sec=Math.min(timer.end,scene.sec+elapsed*timer.rate*speed);
        if(scene.hero && !timer.notified && scene.sec>=scene.hero.result.time){
          timer.notified=true;
          chime(scene.hero.result.success?[659,830,988,1318]:[349,294]);
        }
        if(scene.sec>=timer.end){
          timer.playing=false;
          updatePlayer(true);
          if(timer.done)timer.done();
        }else updatePlayer(false);
        dirty=true;
      }
      if(dirty||!pausedMotion) {
        stage.paint({...scene,gusts:bounds},clock);
        dirty=false;
      }
    }
    requestAnimationFrame(progress);
  }
  function histogram(through,chosen=through) {
    const g=run.generations;
    return grid(g.map(({index:i,landed:n})=>{
      const future=i>through, label=roundName(i)+(future?"":" · "+n+" of 100 landed");
      const bar='<svg aria-hidden="true" viewBox="0 0 50 28" preserveAspectRatio="none"><rect x="0" y="'+(future?27:26-n*.25)+'" width="50" height="'+(future?1:2+n*.25)+'" rx="3" fill="currentColor"/></svg>';
      return btn("round",bar+"<span>"+(future?"·":n)+"</span>","","column",i,'aria-label="'+label+'" title="'+label+'" aria-pressed="'+(i===chosen)+'"');
    }).join(""),"hist");
  }
  function chart(through,chosen=through) {
    return grid('<div class="between"><h3>Landings per 100 flights</h3><small>Generation 1 → 10</small></div>'+histogram(through,chosen),"graph");
  }
  function go(stroke,prepared=null) {
    snap();
    chime([523,659]);
    const demo=prepared || (stroke?{pilot:lead,genes:F.teach(world,lead,stroke)}:null);
    lessonStroke=stroke;
    run=L.train({world,seed,active,share:share&&hasCrew(),demo,prior:prior.filter(b=>active.includes(b.pilot))});
    storyIndex=0;round=0;exam=null;relay=null;
    if(pausedMotion)finish(false);
    else if(run.lesson)lesson();
    else wave(0);
  }
  function lesson() {
    const pupil=run.lesson;
    const intro=title("The demonstration","edit",names[pupil.pilot]+" goes first.",
      "The lesson gives "+names[pupil.pilot]+" 24 flight commands. Momentum and gusts affect each turn.");
    const side=intro+grid(face(pupil.pilot,"big")+grid('<h3>'+names[pupil.pilot]+'</h3><small>'+F.pilots[pupil.pilot].trait+'</small>',"group"),"row")+
      '<p>Next, the flock will try ten generations of 100 flights. Tap a flyer to follow one attempt.</p>'+
      btn("finish","Skip to results","skip","secondary");
    show("lesson",{world,hero:pupil,stroke:lessonStroke},side,playback(),note("Your lesson","edit"),"","Flying your demonstration.");
    start(1.95,()=>wave(0),0,true);
  }
  function flightTable(index) {
    const g=run.generations[index], stats=active.map(i=>{
      const rows=g.candidates.filter(t=>t.pilot===i),n=rows.filter(t=>t.result.success).length;
      return teamRow(i,"inspect",n+" of "+rows.length+" landed",g.best.pilot===i?tag("Leader","gold"):icon("next"),"",L.best(rows).id);
    }).join("");
    return grid(stats,"roster");
  }
  function wave(index,play=true,through=index) {
    const g=run.generations[index];
    through=Math.max(through,index);
    round=index;
    const moves=L.newMoves(run,index).length;
    const learned=run.exchanges.filter(c=>c.generation<=index);
    const recent=learned.at(-1);
    const explain=recent?names[recent.pilot]+" improved a flight with help from "+names[recent.teacher]+".":index===0?
      "Each flyer explores. The strongest flights become parents for the next generation.":
      "The flock is changing commands and testing the results against earlier flights.";
    const side=title("Flight "+format(index*100+1)+" – "+format((index+1)*100),"layers",roundName(index)+".",explain)+
      grid(head("This generation",tag(g.landed+" landed"))+flightTable(index),"team")+
      '<div class="row">'+tag(moves+" new moves")+(hasCrew()&&share?tag(learned.length+" helpful trades"):"")+'</div>'+
      grid(btn("catalog","Inspect a flight","grid","secondary")+btn("finish","Results","skip","primary"),"pair");
    show("wave",{world,wave:g.candidates},side,playback("",true)+chart(through,index),note("Tap any flyer to inspect","target"),"",
      (index===0||!play)?roundName(index)+", "+g.landed+" landed.":"");
    start(3.18,()=>index<9?wave(index+1,true,Math.max(through,index+1)):finish(true),4.32,true);
    if(!play){scene.sec=1.9;pause(true)}
    if(index%2===0 && play)chime([392+index*22]);
    scene.through=through;
  }
  function stat(n,label) {
    return '<div><span class="number">'+n+'</span><small>'+label+'</small></div>';
  }
  function callout(c) {
    const {before,taught,changed}=L.contrast(run,c);
    const flight="Flight "+format(idNum(c));
    const source=taught.length && taught.length===changed.length?"Your lesson":c.teacher!==null?names[c.teacher]:null;
    const heading=source?source+" helped on "+flight:names[c.pilot]+" improved "+flight;
    const rescue=!before.result.success && c.result.success;
    return btn("story","<span>"+heading+"<small>Watch the "+(rescue?"rescue":"change")+"</small></span>"+icon("next"),"play","discovery",0);
  }
  function resultCard(a,b,w) {
    const carried=L.origins(run,w).filter((o,i)=>o.source==="demo" && i<L.completed(w)).length;
    const desc=(a<b?"Landings rose from ":a>b?"Landings fell from ":"Landings stayed at ")+a+(a!==b?" to "+b:"")+" per 100 flights.";
    const lesson=run.lesson?(carried?" The winning flight kept "+carried+" of your commands.":" The top route inherited none of your commands."):"";
    return title("1,000 flights","spark",w.result.success?names[w.pilot]+" leads the flock.":"No landings yet.",desc+(w.result.success?lesson:" Give them another lesson or a gentler wind."));
  }
  function option(action,ic,name,info,value="") {
    return btn(action,grid(icon(ic),"mark")+'<span class="grow"><b>'+name+'</b><small>'+info+'</small></span>'+icon("next"),"","option",value);
  }
  function experiments() {
    const dispatch=hasCrew()?btn("windTeam",'<span class="grow"><b>The broken windsock</b><small>Choose who flies in rising and sinking air. Take your rule home as working code.</small></span>'+icon("next"),"flag","windLink"):"";
    return grid(option("place","mountain","Drop a rock","Block the winning route. Can anyone still land?")+
      (active.length>=3?option("relay","flag","Run the relay","Three new gardens. Each flyer carries the light once."):option("new","sprout","Grow the flock","Bring three flyers to unlock the relay."))+
      option("measure","wind","Change the weather","Try 24 unfamiliar skies with learning switched off.")+
      option("control","flask",run.lesson?"Did your lesson help?":hasCrew()?"Did sharing help?":"Try another seed",
        run.lesson?"Repeat this search with your route left out.":hasCrew()?"Replay the same experiment with sharing "+(share?"off.":"on."):"Check how much the starting flights matter."),
      "experimentRow")+dispatch;
  }
  function windLab(sample) {
    const base=F.world();
    const flights=sample?L.train({world:base,seed:1,active:all,
      demo:{pilot:0,genes:F.teach(base,0,L.practiceStroke(0))}}):run;
    const main=$("garden"), lab=$("windLab"), nav=document.querySelector("header nav");
    const footer=document.querySelector("footer");
    main.hidden=nav.hidden=footer.hidden=true;
    lab.hidden=false;
    if(timer)pause(true);
    GroveWind.mount(lab,flights,{still:pausedMotion,exitLabel:sample?"Garden":"Results",
      exit(){
        lab.hidden=true;
        main.hidden=nav.hidden=footer.hidden=false;
        dirty=true;lastTick=0;
        const link=main.querySelector(sample?'[data-do="windSample"]':'[data-do="windTeam"]');
        link.focus({preventScroll:true});
        link.scrollIntoView({block:"nearest"});
      }
    });
    window.scrollTo(0,0);
    $("windTitle").focus({preventScroll:true});
  }
  function finish(play=false) {
    round=9;
    const w=run.winner, a=run.generations[0].landed, b=run.generations[9].landed;
    const example=L.discoveries(run)[0];
    const crew=grid(head("Best flights",btn("catalog","All 1,000","grid","text","all"))+
      grid(run.champions.map(c=>teamRow(c.pilot,"best",c.result.success?
        c.result.energy.toFixed(1)+" energy · "+Math.round(c.result.gap)+" from center":stops[c.result.stop],
        (c.id===w.id?tag("Leader","gold"):"")+icon("next"))).join(""),"roster"),"team");
    const side=resultCard(a,b,w)+
      (example?callout(example):"")+
      crew+grid(btn("save","Save brain","download","secondary")+btn("new","What’s next?","arrow","primary"),"pair");
    const deck=playback(btn("thousand","Fly all 1,000","spark","mini secondary"))+chart(9);
    const tail=(dormant?recoveryNote():"")+experiments()+grid(
      btn("moves",run.skills.length+" moves in the library","layers","text")+
      (run.lesson?btn("inspect","Your lesson","edit","text",run.lesson.id):"")+
      btn("race","Race "+names[w.pilot],"flag","text")+
      btn("watch","Replay all flights","replay","text")+
      btn("notebook","Save experiment","save","text"),"row actionsLine");
    show("result",{world,hero:w},side,deck,note(names[w.pilot]+" · "+(w.result.success?"Best landing":"Closest flight"),"spark"),tail,
      "All 1,000 flights complete. "+a+" landed in the first group and "+b+" in the last. "+names[w.pilot]+" leads.");
    start(1.6,null,0,play&&!pausedMotion);
  }

  function key(label,style="",bird=0) {
    return '<span class="lineKey bird'+bird+'"><i class="swatch '+style+'"></i>'+label+'</span>';
  }
  function back(label="Results",action="results") {
    return btn(action,label,"back","text back");
  }
  function switcher(action,labels,picked) {
    return grid(labels.map((name,i)=>btn(action,name,"","",i,'aria-pressed="'+(picked===i)+'"')).join(""),"mode");
  }
  function describeChange(q) {
    const {before,after,changed,taught}=q;
    const who=names[after.pilot], other=names[after.teacher];
    const origin=taught.length===changed.length && taught.length>0?
      (after.teacher===null?"The lesson supplied the change.":other+" passed part of your lesson to "+who+"."):
      after.teacher!==null?who+" borrowed from "+other+".":who+" tested a new maneuver.";
    if(changed.length!==1)return origin+" "+changed.length+" of 24 commands changed. Every other command stayed the same.";
    const i=changed[0], from=F.verbs[before.genes[i]], to=F.verbs[after.genes[i]];
    const beat=" On beat "+(i+1)+", ";
    // Y increases downward. Compare the end of this beat on both paths,
    // before any later gust or command can change the gap again.
    const path=after.result.path;
    if(from==="Level" && to==="Glide" && i>0 && i<L.completed(before) && i<L.completed(after)){
      const previous=path[i-1][1]-path[i][1], level=path[i][1]-before.result.path[i+1][1];
      const glide=path[i][1]-path[i+1][1], higher=+(glide-level).toFixed(1);
      if(previous>level && level>0 && higher>0)return origin+beat+"Level slowed "+who+"’s climb. "+
        "Glide kept more upward speed, carrying "+who+" "+higher+" "+(higher===1?"unit":"units")+" higher.";
    }
    return origin+beat+who+" replaced "+from+" with "+to+".";
  }
  function storyHistory(c,stories) {
    const {earlier,children,first}=L.landingHistory(run,c);
    const previous=first.includes(c)?names[c.pilot]+"’s first landing in this run.":
      names[c.pilot]+" had "+earlier+" earlier "+(earlier===1?"landing":"landings")+" in this run.";
    const later=(children?children+" later "+(children===1?"flight":"flights"):"No later flight")+
      " used Flight "+format(idNum(c))+" as a parent or donor.";
    const next=stories.findIndex(v=>v!==c && first.includes(v));
    const link=next<0?"":btn("story","See "+names[stories[next].pilot]+"’s first landing · Flight "+
      format(idNum(stories[next])),"play","text",next);
    return grid("<p>"+previous+" "+later+"</p>"+link,"row actionsLine");
  }
  function story(index=0,after=true) {
    const stories=L.discoveries(run);
    storyIndex=(index+stories.length)%stories.length;
    const c=stories[storyIndex], q=L.contrast(run,c), ghost=after?q.before:q.after, hero=after?q.after:q.before;
    const save=c.result.success && !q.before.result.success;
    const heading=save?(q.changed.length===1?"One beat made the difference.":names[c.pilot]+" landed this time."):names[c.pilot]+" improved this flight.";
    const keys=grid(key(after?"Without":"With","dash")+key(after?"With change":"Without change","",c.pilot)+key("Changed beats","gold"),"row keyRow");
    const info=(trial,label)=>grid('<span class="grow"><strong>'+label+'</strong><small>'+
      (["rock","edge"].includes(trial.result.stop)?trial.result.time.toFixed(2)+"s flown":trial.result.gap.toFixed(1)+" from center")+
      ' · '+score(trial.result)+' pts</small></span>'+resultTag(trial.result),"resultline");
    const radius=[q.before,c].some(v=>v.result.stop==="miss")?
      "<small>Land within "+world.radius+" of the flower’s center.</small>":"";
    const control=grid(info(q.before,"Without the change")+info(c,"With the change")+radius,"stack noteBox");
    const detail=grid(q.changed.map(i=>grid('<b>Beat '+(i+1)+'</b><span>'+F.verbs[q.before.genes[i]]+' '+icon("arrow")+' '+F.verbs[c.genes[i]]+'</span>','diff')).join(""),"diffList");
    const donor=c.teacher!==null && c.parents.find(id=>L.find(run,id).pilot===c.teacher);
    const extra=grid(head("Changed commands",tag("Flight "+format(idNum(c))))+detail+storyHistory(c,stories)+
      grid((donor?btn("inspect","See "+names[c.teacher]+"’s flight","thread","text",donor):"")+
      btn("inspect","Inspect the parent","back","text",q.base.id)+
      (c.source==="compose"&&c.teacher!==null?'<small>The comparison keeps the first half of the combination. Only the borrowed half is removed.</small>':""),"row actionsLine"),"paper");
    const nav=grid(btn("story","","prev","circle",storyIndex-1,'aria-label="Previous discovery"')+
      '<small>Discovery '+(storyIndex+1)+' of '+stories.length+'</small>'+
      btn("story","","next","circle",storyIndex+1,'aria-label="Next discovery"'),"between");
    const side=back()+title(roundName(c.generation)+" · Flight "+format(idNum(c)), "spark",heading,describeChange(q))+control+
      switcher("undo",["Without","With change"],after?1:0)+btn("inspect","Inspect flight "+format(idNum(c)),"target","primary",c.id)+nav;
    show("story",{world,hero,ghost,highlight:q.changed},side,playback()+keys,
      note((after?"With":"Without")+" · "+stops[hero.result.stop],"route"),extra,heading);
    start(.97);snap();
  }

  const verbs=["right","up","down","level","target"];
  function actionStrip(genes) {
    return grid(genes.map(n=>'<span class="verb v'+n+'" title="'+F.verbs[n]+'">'+icon(verbs[n])+'<span class="sr">'+F.verbs[n]+'</span></span>').join(""),"verbs");
  }
  function sourceText(c) {
    const guest=c.teacher===null?"":" from "+names[c.teacher];
    return {demo:"Your lesson",prior:"Saved brain",explore:"Independent discovery",mutate:"Changed commands",
      cross:"Copied a stretch"+guest,reuse:"Reused a move"+guest,compose:"Combined two moves"+(guest?" with "+names[c.teacher]:"")}[c.source];
  }
  function parentLinks(c) {
    if(!c.parents.length)return "";
    return head("Where it came from")+grid(c.parents.map((id,i)=>{
      const parent=L.find(run,id);
      return btn("parent",face(parent.pilot,"tiny")+"<span class=\"grow\">"+names[parent.pilot]+" · "+format(idNum(parent))+"</span>"+
          '<small>'+(i===0?"Parent":"Donor")+'</small>'+icon("next"),"","lineButton",id);
    }).join(""),"group");
  }
  function beatChange({parent,changes,copied},i) {
    if(!parent)return "";
    const previous=F.verbs[parent.genes[i]];
    if(copied.includes(i))return changes.includes(i)?"Copied in place of "+previous+".":
      "Copied unchanged. The parent already had "+previous+".";
    return changes.includes(i)?"Changed from "+previous+".":"Same as the parent.";
  }
  function commands(c,history) {
    const beats=grid(c.genes.map((n,i)=>{
      const o=history.origins[i], alt=history.changes.includes(i);
      const text="Beat "+(i+1)+", "+F.verbs[n]+", "+(o.source==="demo"?"lesson":names[o.pilot])+
        (i>=c.result.path.length-1?", unreached":i>=L.completed(c)?", interrupted":"")+". "+beatChange(history,i);
      return btn("beat",'<span>'+(i+1)+'</span>'+icon(verbs[n])+'<i></i>',"",
        "beat bird"+o.pilot+(i>=c.result.path.length-1?" future":"")+(alt?" changed":"")+(o.source==="demo"?" taught":""),
        i,'aria-label="'+text+'" title="'+text+'"');
    }).join(""),"beats");
    return grid(head("24 commands",btn("edit","Change a command","edit","text"))+beats+
      grid('<small>Pick a beat to trace it.'+(history.parent?" Underlined commands differ from the parent.":"")+'</small><div class="row legend">'+
        active.map(i=>'<span class="bird'+i+'"><i class="brandDot"></i>'+names[i]+'</span>').join("")+
        (run.lesson?'<span>✦ Lesson source</span>':"")+'</div>',"between beatCaption"),"recorder");
  }

  function highlightBeat() {
    if(!$("beatsNow"))return;
    const c=scene.hero;
    const idx=scene.manualBeat??GroveStage.at(c.result,scene.sec).step-1;
    if(scene.beat===idx && scene.beatPlaying===timer.playing)return;
    scene.beat=idx;scene.beatPlaying=timer.playing;
    const old=controls.querySelector(".beat.now");
    const current=controls.querySelector('.beat[data-v="'+idx+'"]');
    if(old!==current){
      if(old)old.classList.remove("now");
      if(current)current.classList.add("now");
    }
    const state=idx>=c.result.path.length-1?" · Unreached":idx>=L.completed(c)?" · Interrupted":"";
    $("beatsNow").textContent="Beat "+(idx+1)+" · "+F.verbs[c.genes[idx]]+state;
    if(timer.playing){
      scene.highlight=scene.changes;
      if($("beatInfo").children.length)$("beatInfo").textContent="Choose a beat below the sky to trace or change it.";
    }else {
      scene.highlight=[idx];
      const o=scene.origins[idx];
      const origin=o.source==="demo"?"Your lesson":o.source==="prior"?"From memory":names[o.pilot]+(o.source==="explore"?" explored":" tried this command");
      const link=o.id && o.id!==c.id?btn("parent","Flight "+format(idNum(L.find(run,o.id))),"thread","text",o.id):"";
      $("beatInfo").innerHTML="<div>"+origin+" "+link+'</div><div>'+beatChange(scene,idx)+'</div>'+btn("edit","Try another command","edit","text",idx);
    }
  }
  function inspectionFooter(c,{origins,copied,changes}) {
    const inherited=origins.slice(0,L.completed(c)).filter(o=>o.source==="demo").length;
    const used=c.placements.map(u=>{
      const s=L.skill(run,u.id);
      return moveLink(s,(c.uses.includes(u)?"Used":"Interrupted")+" at beat "+(u.start+1));
    });
    const learned=run.skills.filter(s=>s.candidateId===c.id);
    const copies=run.list.filter(other=>other.parents.includes(c.id));
    const births=copies.length?btn("children","See "+copies.length+" direct "+(copies.length===1?"descendant":"descendants"),"thread","text",c.id):"";
    const edits=copied.length?" Of "+copied.length+" copied "+(copied.length===1?"command":"commands")+
      ", "+changes.length+" differed from the parent.":"";
    const summary='<p>'+sourceText(c)+"."+edits+(run.lesson?" "+inherited+" completed "+(inherited===1?"command traces":"commands trace")+" back to your lesson.":"")+"</p>";
    return grid(grid(head("Flight history")+summary+births+parentLinks(c),"stack")+
      grid(head("Moves",btn("moves","Full library","layers","text"))+
        (used.length||learned.length?used.join("")+learned.map(s=>moveLink(s,"Discovered here")).join(""):'<p>No recorded move was inserted or discovered on this flight.</p>'),"stack"),"paper columns");
  }
  function inspect(c,record=true,autoplay=!pausedMotion) {
    if(record && mode!=="inspect") {
      originPage=mode==="story"?"story":mode==="wave"?"wave":"result";
      inspected={path:[],wave:round};
    } else if(record && selected && c!==selected)inspected.path.push(selected);
    selected=c;
    const history=L.commandHistory(run,c), parent=history.parent;
    const details=grid(stat(score(c.result),"Points")+stat(c.result.energy.toFixed(1),"Energy")+stat(c.result.time.toFixed(2)+"s","Time"),"metrics");
    const headline=title(roundName(c.generation)+" · Flight "+format(idNum(c)),"target",names[c.pilot]+"’s flight.",sourceText(c)+". "+stops[c.result.stop]+(c.result.success||c.result.stop==="miss"?" "+c.result.gap.toFixed(1)+" from the center.":" on beat "+(c.result.path.length-1)+"."));
    const side=back(inspected.path.length?"Previous flight":originPage==="story"?"Discovery":originPage==="wave"?"Generation":"Results","up")+
      headline+details+grid('<h3 id="beatsNow">Beat 1</h3><div id="beatInfo" aria-live="polite">Choose a beat below the sky to trace or change it.</div>',"stack noteBox")+
      (parent?grid(key("Parent","dash")+key("Flight "+format(idNum(c)),"",c.pilot),"row keyRow"):"")+
      grid(btn("catalog","All flights","grid","secondary","all")+btn("save","Save brain","download","primary"),"pair");
    show("inspect",{world,hero:c,ghost:parent,...history},side,
      playback()+commands(c,history),note(names[c.pilot]+" · "+stops[c.result.stop],"route"),inspectionFooter(c,history),names[c.pilot]+". "+sourceText(c)+". "+stops[c.result.stop]);
    start(1,null,0,autoplay);
    snap();
  }
  function beat(i) {
    const c=selected;
    const reached=i<c.result.path.length-1;
    scene.sec=reached?(c.result.times[i]+c.result.times[i+1])/2:c.result.time;
    scene.manualBeat=i;
    pause(true);
  }
  function up() {
    if(inspected.path.length)return inspect(inspected.path.pop(),false);
    if(originPage==="story")return story(storyIndex);
    if(originPage==="wave")return wave(inspected.wave,false,9);
    finish();
  }
  function edit(index,command) {
    const orig=selected, genes=orig.genes.slice();
    if(command===undefined)command=(orig.genes[index]+1)%5;
    genes[index]=command;
    const variant={pilot:orig.pilot,genes,result:F.fly(world,orig.pilot,genes)};
    revision={index,variant};
    const h=title("One change","edit","What if "+names[orig.pilot]+" did this?",
      "Try a different command at beat "+(index+1)+". All other commands and the weather stay fixed.");
    const choices=grid(F.verbs.map((v,n)=>btn("cmd",v+(n===orig.genes[index]?" · Original":""),verbs[n],"secondary mini",n,'aria-pressed="'+(command===n)+'"')).join(""),"commandChoice");
    const outcome=grid(grid(key("Original","dash")+resultTag(orig.result),"between")+grid(key("Yours","",orig.pilot)+resultTag(variant.result),"between")+
      '<small>'+score(orig.result)+' → '+score(variant.result)+' points. '+(index>=orig.result.path.length-1?"The flight stops before this beat.":"")+'</small>',"stack noteBox");
    const nav=grid(btn("edit","","prev","circle",Math.max(0,index-1),'aria-label="Previous beat"'+(index===0?' disabled':''))+
      '<h3>Beat '+(index+1)+' of 24</h3>'+btn("edit","","next","circle",Math.min(23,index+1),'aria-label="Next beat"'+(index===23?' disabled':'')),"between");
    const side=back("Back to flight","cancelEdit")+h+choices+outcome+btn("adopt","Teach this version","sprout","primary");
    const changed=command!==orig.genes[index];
    show("edit",{world,hero:variant,ghost:orig,highlight:changed?[index]:[]},side,playback()+grid(nav+actionStrip(genes),"stack recorder"),note(changed?"One command changed":"Original commands","edit"),"",stops[variant.result.stop]);
    start(1.55);snap();
  }

  function catalog(which,subset=null) {
    const rows=subset||run.list;
    const chosen=which==="all"?-1:round;
    const options=run.generations.map((g,i)=>'<option value="'+i+'" '+(chosen===i?"selected":"")+'>'+roundName(i)+'</option>').join("");
    const pilots=active.map(i=>'<option value="'+i+'">'+names[i]+'</option>').join("");
    const choice='<div class="filters">'+
      '<select aria-label="Generation" id="filterRound"><option value="-1">All generations</option>'+options+'</select>'+
      '<select aria-label="Flyer" id="filterPilot"><option value="-1">All flyers</option>'+pilots+'</select>'+
      '<select aria-label="Outcome" id="filterOutcome"><option value="all">Any outcome</option><option value="landed">Landed</option><option value="miss">Missed</option><option value="edge">Left the sky</option><option value="rock">Hit a rock</option></select>'+
      '</div>';
    showSheet(subset?"Direct descendants":"Flight recorder",
      choice+'<div id="recordNav"></div><div id="records" class="recordGrid"></div><small>Each tile is one recorded flight. A ring marks a landing. Choose any tile to replay it.</small>',true);
    let page=0;
    function pageView() {
      const g=+$("filterRound").value,p=+$("filterPilot").value,o=$("filterOutcome").value;
      const shown=rows.filter(c=>(g<0||g===c.generation)&&(p<0||p===c.pilot)&&(o==="all"||o===c.result.stop));
      const pages=Math.ceil(shown.length/100);
      page=Math.min(page,Math.max(0,pages-1));
      const current=shown.slice(page*100,page*100+100);
      $("recordNav").innerHTML=grid('<button class="circle" id="prevPage" aria-label="Previous page" '+(page===0?"disabled":"")+'>'+icon("prev")+'</button>'+
        '<span class="sub">'+(shown.length?format(page*100+1)+" – "+format(page*100+current.length)+" of "+format(shown.length):"No matching flights")+'</span>'+
        '<button class="circle" id="nextPage" aria-label="Next page" '+(page>=pages-1?"disabled":"")+'>'+icon("next")+'</button>',"between");
      $("records").innerHTML=current.map(c=>{
        const label=names[c.pilot]+" · Flight "+idNum(c)+" · "+stops[c.result.stop];
        return btn("inspect",idNum(c),"","tile bird"+c.pilot+(c.result.success?" landed":""),c.id,'aria-label="'+label+'" title="'+label+'"');
      }).join("");
      $("prevPage").onclick=()=>{page--;pageView()};
      $("nextPage").onclick=()=>{page++;pageView()};
    }
    for(const id of ["filterRound","filterPilot","filterOutcome"])$(id).onchange=()=>{page=0;pageView()};
    pageView();
  }
  const recipeName=s=>s.genes.length===3?s.genes.map(v=>F.verbs[v]).join(" · "):s.genes.length+" beats · Move "+(Number(s.id.slice(1))+1);
  function moveLink(s,label="") {
    return btn("move",face(s.owner,"tiny")+
      '<span class="grow">'+recipeName(s)+'<small>'+names[s.owner]+" · "+(label||(s.generation<0?"From a saved brain":roundName(s.generation)))+'</small></span>'+icon("next"),"","lineButton",s.id);
  }
  function moves() {
    const library=run.skills.slice().sort((a,b)=>b.genes.length-a.genes.length || b.generation-a.generation);
    const intro='<p>Flyers keep useful changes in groups of three commands. Pairs can become longer moves. Each new move beat its parent on this course.</p>';
    showSheet("Move library",intro+(library.length?grid(library.map(s=>moveLink(s)).join(""),"group"):"<p>No moves recorded.</p>"));
  }
  function moveTree(s) {
    if(!s.parts.length)return grid('<small>'+names[s.pilot]+' · '+recipeName(s)+'</small>'+actionStrip(s.genes),"group recipe");
    return grid(btn("move",names[s.pilot]+" · "+s.genes.length+" beats","layers","text",s.id)+
      grid(s.parts.map(id=>moveTree(L.skill(run,id))).join(""),"branches"),"recipe");
  }
  function move(id) {
    const s=L.skill(run,id), c=s.candidateId?L.find(run,s.candidateId):null;
    const borrowed=run.list.filter(t=>t.uses.some(u=>u.id===id));
    const trades=borrowed.filter(t=>t.pilot!==s.owner);
    const text=c?"At beat "+(s.start+1)+" of flight "+format(idNum(c))+", "+names[c.pilot]+" tried a group of "+s.genes.length+
      " commands. The score rose by "+s.gain.toFixed(2)+" points against the parent.":
      "This move came in with "+names[s.owner]+". Its discovery flight belongs to an earlier run.";
    const stats=grid(stat(borrowed.length,"Reuses")+stat(trades.length,"By other flyers")+stat(s.genes.length,"Commands"),"metrics");
    const acts=(c?btn("inspect","See the discovery","play","primary",c.id):"")+
      (borrowed.length?btn("uses","See flights using it","grid","secondary",s.id):"")+btn("moves","All moves","back","text");
    showSheet("Move "+(Number(id.slice(1))+1),'<p>'+text+'</p>'+moveTree(s)+stats+grid(acts,"stack"),s.genes.length===12);
  }

  function team() {
    const boxes=all.map(i=>'<label class="member">'+face(i)+'<span class="grow"><b>'+names[i]+'</b><small>'+F.pilots[i].trait+
      '</small></span><input type="checkbox" name="crew" aria-label="Include '+names[i]+'" value="'+i+'" '+(active.includes(i)?"checked":"")+'></label>').join("");
    showSheet("Choose your flock",'<p>Rest a flyer to see how the others adapt. They will split 100 attempts in each generation.</p>'+
      grid(boxes,"group")+grid('<label class="row"><input id="share" type="checkbox" '+(share?"checked":"")+'>Share moves between flyers</label>'+
        '<small>With sharing off, each flyer learns only from its own flights and saved moves.</small>',"group")+
        btn("applyTeam","Keep this flock","check","primary"));
    function limit() {
      const n=sheet.querySelectorAll("input[name=crew]:checked").length;
      sheet.querySelector("[data-do=applyTeam]").disabled=n===0;
      $("share").disabled=n<2;
    }
    sheet.querySelectorAll("input[name=crew]").forEach(el=>el.onchange=limit);
    limit();
  }
  function weather() {
    const opts=signs.map((name,i)=>'<option value="'+(i-2)+'" '+(i===world.breeze+2?"selected":"")+'>'+name+'</option>').join("");
    const draft=grid('<label for="breeze">Wind across the garden</label><select id="breeze">'+opts+'</select>'+
      '<small>Chevrons mark local gusts. This wind adds lift or downward force everywhere.</small>')+
      grid('<label for="seed">Garden seed</label>'+grid('<input id="seed" class="grow" type="number" min="1" max="'+seedMax+'" value="'+world.seed+'">'+btn("random","Shuffle","swap","secondary"),"row")+
        '<small>Change the seed to move rocks and gusts. Seed 1 restores the original layout.</small>')+
      (world.custom?'<label class="row"><input type="checkbox" id="keepRock" checked>Keep my extra rock</label>':"")+
      '<small id="seedError" role="alert"></small>';
    showSheet("Change the sky",draft+(run?"<p>Take the best brains into the new weather. The current replay will close.</p>":"")+
      btn("applyWind",run?"Carry the flock over":"Apply changes","wind","primary"));
  }
  function applyWind() {
    const value=+$("seed").value;
    if(!Number.isSafeInteger(value)||value<1||value>seedMax){
      $("seedError").textContent="Enter a whole number from 1 to "+format(seedMax)+".";return;
    }
    const fresh=F.world(world.index,value,+$("breeze").value);
    const rock=$("keepRock")?.checked?world.custom:null;
    closeSheet(false);
    if(run)prior=L.transfer(run);
    if(value!==world.seed)seed=value;
    world=rock?L.obstacle(fresh,rock.x,rock.y,rock.r):fresh;
    ready();snap();
  }
  function again() {
    showSheet("Where next?",
      grid(btn("challenge","Drop a rock in their path","mountain","primary")+
      (active.length>=3?btn("teamRelay","Try the three-garden relay","flag","secondary"):"")+
      btn("raceHere","Race "+names[run.winner.pilot],"wind","secondary"))+
      '<p>Starting a new lesson closes this replay. Going to the next garden carries each flyer’s route and a small library of moves forward.</p>'+
      grid(btn("transfer","Take the flock onward","arrow","secondary")+
      btn("reset","Draw a new lesson here","edit","secondary")+
      btn("save","Save a brain first","download","text")));
  }
  function introGuide() {
    showSheet("Field guide",'<div class="prose">'+
      '<p>Help a flock reach the golden flower. Draw a route through the sky, tap one point, or use the sample. Only a flyer’s center has to clear a rock.</p>'+
      '<h3>What is learned?</h3><p>Your route gives one flyer 24 commands. The others start by exploring. Each generation tests 100 flights. The best routes are kept as parents. New flights change a command, borrow a stretch or combine moves.</p>'+
      '<h3>What is built in?</h3><p>The weather, movement, scoring, bodies and relay planner are programmed. The 24 commands and useful combinations come from search. No model download or network is needed.</p>'+
      '<ul><li><b>Glide</b> keeps momentum. <b>Climb</b> and <b>Dive</b> add thrust.</li><li><b>Level</b> brakes. <b>Aim</b> steers toward the flower. Neither looks for rocks.</li>'+
      '<li>A landing beats every miss. Less energy, a shorter time and a more central landing earn more points. A miss earns progress and proximity points.</li></ul>'+
      '<h3>What did the lesson change?</h3><p>Pick a flyer in the sky or open the recorder. Select a beat to find its source. Try a single change, test the same commands in 24 skies or switch off sharing. Removing a borrowed stretch can explain a particular flight. It says little about a different garden.</p>'+
      '<h3>Keep a flyer</h3><p>Save a brain to fly it in a different garden. Save an experiment to reconstruct all 1,000 flights from their starting conditions. Open either JSON file here. Everything lives in this tab until you download it.</p>'+
      '<h3>Controls</h3><p>Enter on the sky tries the sample. Space on the sky pauses or plays a replay. Use the arrow keys on a slider to scrub. The target icon outlines collisions and the limits of the sky.</p></div>'+
      '<label class="row"><input id="still" type="checkbox" '+(pausedMotion?"checked":"")+'>Reduce motion and skip automatic playback</label>'+
      btn("close","Back to the garden","check","primary"),true);
    $("still").onchange=()=>{
      pausedMotion=$("still").checked;dirty=true;
      if(pausedMotion)modalPaused=false;
    };
  }

  function download(filename,data,mime="application/json") {
    const link=document.createElement("a");
    const uri=URL.createObjectURL(new Blob([data],{type:mime}));
    link.href=uri;link.download=filename;
    document.body.appendChild(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(uri),30000);
  }
  function saveDialog() {
    const candidate=mode==="inspect"?selected:run.winner;
    const brain=E.brain(candidate,run.skills,mode==="inspect"?candidate.generation:9);
    const extra=grid(face(candidate.pilot,"big")+grid('<h3>'+names[candidate.pilot]+' · Flight '+format(idNum(candidate))+'</h3>'+
      '<small>24 commands · '+brain.skills.length+' moves and components</small>',"group"),"row");
    const msg="The JSON reopens here. The JavaScript module exports decide(beat) for beats 0–23. Both use Grove’s flight rules.";
    showSheet("Save a brain",extra+'<p>'+msg+'</p>'+actionStrip(brain.genes)+btn("json","Download brain · JSON","download","primary",candidate.id)+
      btn("module","Download code · MJS","download","secondary",candidate.id)+'<small>Includes this route and up to four reusable moves with their parts.</small>'+
      btn("notebook","Save the whole experiment","save","text"));
  }
  function saveBrain(id,code) {
    const c=L.find(run,id), brain=E.brain(c,run.skills,mode==="inspect"?c.generation:9);
    const name="Grove-"+names[c.pilot]+"-"+idNum(c);
    if(code)download(name+".mjs",L.asModule(brain),"text/javascript");
    else download(name+".json",JSON.stringify(L.packet(brain),null,2)+"\n");
  }
  function openFile() {
    if(timer)pause(true);
    $("file").value="";
    $("file").click();
  }
  $("file").addEventListener("change",async()=>{
    const file=$("file").files[0];
    if(!file)return;
    let b;
    try{
      if(file.size>128000)throw new Error();
      const data=JSON.parse(await file.text());
      if(data?.format==="grove-experiment-1"){
        const saved=L.reopen(data);
        ready();
        run=saved;world=run.world;
        ({seed,active,share,prior}=run.options);
        lead=run.lesson?.pilot??active[0];
        finish(false);snap();
        inform("Rebuilt 1,000 flights from the saved experiment.");return;
      }
      b=L.unpack(data);
    }catch{
      inform("Choose a valid Grove brain or experiment JSON file up to 128 KB.");return;
    }
    const carry=(run?L.transfer(run):prior).filter(c=>c.pilot!==b.pilot);
    prior=[b,...carry];
    lead=b.pilot;
    if(!active.includes(lead))active=all.filter(i=>i===lead||active.includes(i));
    ready();preview(lead);
  });
  function preview(i) {
    const saved=prior.filter(b=>active.includes(b.pilot));
    if(!saved.length)return ready();
    const b=saved.find(b=>b.pilot===i)||saved.find(b=>b.pilot===lead)||saved[0];
    const hero={...b,result:F.fly(world,b.pilot,b.genes)};
    const side=back("Return to the garden","ready")+
      title("No practice","open",names[b.pilot]+" remembers.",
        "This is the exact sequence of 24 saved commands in "+gardenName(world)+". "+stops[hero.result.stop]+".")+
      grid(stat(b.skills.length,"Saved moves")+stat(hero.result.energy.toFixed(1),"Energy")+stat(score(hero.result),"Points"),"metrics")+
      grid(saved.map(br=>teamRow(br.pilot,"preview","Test saved sequence",br===b?icon("check"):icon("play"),br===b)).join(""),"roster")+
      btn("trainAgain","Adapt to this garden","sprout","primary");
    show("preview",{world,hero},side,playback()+grid(actionStrip(b.genes),"recorder"),note("Saved route · "+stops[hero.result.stop],"open"),"",names[b.pilot]+" · "+stops[hero.result.stop]);
    start(1);snap();
  }

  // Scouting, reusing one move, and practicing are deliberately separate budgets.
  function relayStart() {
    const worlds=L.relayWorlds(world);
    relay={worlds,rest:null,share:run.options.share,phase:0};
    planRelay(0);
  }
  function planRelay(phase) {
    const brains=L.transfer(run).filter(b=>b.pilot!==relay.rest);
    const plan=L.crossing(brains,relay.worlds,seed,relay.share,phase);
    Object.assign(relay,{phase,plan,brains});
    relayLeg(0,true,!pausedMotion);
  }
  function carrier(c) {
    return c.id?"After practice":c.move?(c.donor===c.pilot?"Own move":names[c.donor]+"’s move")+" · Beat "+(c.start+1):"Saved route";
  }
  function relayLeg(index,sequence=false,play=!pausedMotion,original=false) {
    const {phase,plan,worlds}=relay;
    relay.index=index;
    const {picks,carried}=plan.plan;
    const w=worlds[index], revised=picks[index];
    const saved=phase>0&&(revised.move||revised.id)?plan.scouts[index].find(s=>s.pilot===revised.pilot):null;
    const c=original?saved:revised, ghost=original?revised:saved;
    const status=carried===3?"The light made it.":carried===0?"Stopped at the start.":"Stopped at leg "+(carried+1)+".";
    const copy=[
      "Three gardens, one light. Each flyer can carry it once. A planner tries every assignment using their saved routes.",
      "Each flyer can replace one stretch with a "+(relay.share?"move from the flock.":"move of their own.")+" The planner tested "+format(plan.trials)+" replacements across the three gardens.",
      "The flock tried 1,000 more flights in each garden. The planner kept earlier routes when they scored better."
    ][phase];
    const crew=grid(picks.map((p,i)=>{
      const label=i>carried?"Scout only":p.result.success?"Landed":"Stopped";
      return teamRow(p.pilot,"leg",gardenName(worlds[i]),tag(label,i>carried?"gold":p.result.success?"":"bad"),i===index,i);
    }).join(""),"roster legs");
    const timeline=grid(["Saved","One move","Practice"].map((label,i)=>{
      const counts=[plan.before,plan.swapped,phase===2?plan.plan:null];
      return btn("phase",label+(counts[i]?" · "+counts[i].carried+"/3":""),"","",i,
        'aria-pressed="'+(phase===i)+'"');
    }).join(""),"mode relaySteps");
    const cta=phase===0?btn("phase","Try one move per flyer","layers","primary",1):
      phase===1?btn("phase","Give them practice","sprout","primary",2):btn("relayReplay","Replay the relay","replay","primary");
    const top=grid(back()+btn("lineup","Team","tune","text"),"between");
    const side=top+title("Relay · "+carried+" of 3 legs","flag",status,copy)+timeline+crew+cta;
    const deck=playback(btn("relayReplay","Relay","replay","mini secondary"))+
      grid(key(carrier(c),"",c.pilot)+(ghost?key(original?"Revised route":"Saved route","dash"):""),"row keyRow");
    const commentary=!c.move?"":'<p>'+names[c.pilot]+" inserted "+c.move.genes.length+" commands from "+
      (c.donor===c.pilot?"their own library":names[c.donor]+"’s library")+" beginning at beat "+(c.start+1)+". "+stops[ghost.result.stop]+" before, "+stops[c.result.stop].toLowerCase()+" after.</p>";
    const action=grid(head(names[c.pilot]+" · Leg "+(index+1),resultTag(c.result))+commentary+
      actionStrip(c.genes)+grid((c.move?btn("move","See move "+(Number(c.move.id.slice(1))+1),"layers","text",c.move.id):"")+
        btn("relaySave","Save this route","download","text")+
        (ghost?btn("original",original?"Fly the revision":"Fly the original","play","text"):""),"row actionsLine"),"paper stack");
    const caption=(original?"Original":index>carried?"Scouting":"Leg "+(index+1))+" · "+names[c.pilot]+" · "+gardenName(w);
    show("relay",{world:w,hero:c,ghost,original,spark:!original&&index<=carried,highlight:c.move?c.move.genes.map((_,i)=>i+c.start):[]},side,deck,note(caption,"spark"),
      grid(action+relayTable(),"stack"),caption+". "+status);
    start(1.45,sequence && index<2 && c.result.success?()=>relayLeg(index+1,true,true):null,0,play);
    snap();
  }
  function relayTable() {
    const {plan,worlds,brains}=relay;
    const top='<tr><th>Flyer</th>'+worlds.map(w=>'<th>'+gardenName(w)+'</th>').join("")+'</tr>';
    const lines=brains.map(b=>'<tr><th>'+names[b.pilot]+'</th>'+plan.choices.map((options,i)=>{
      const v=options.find(t=>t.pilot===b.pilot);
      return '<td class="'+(plan.plan.picks[i]===v?"picked":"")+'">'+(v.result.success?"✓ Landed":stops[v.result.stop])+'</td>';
    }).join("")+'</tr>').join("");
    return grid(head("Who can cross?",btn("lineup","Change team","tune","text"))+
      '<table><thead>'+top+'</thead><tbody>'+lines+'</tbody></table>'+
      '<small>Shaded cells show the assignment. The light stops at the first failure. Later flights are scouts. A flyer can teach more than once but can carry only once.</small>',"paper stack");
  }
  function lineup() {
    const rest=active.length===4?
      '<label for="rest">Rest one flyer</label><select id="rest"><option value="-1">Keep the whole flock</option>'+
      active.map(i=>'<option value="'+i+'" '+(i===relay.rest?"selected":"")+'>'+names[i]+'</option>').join("")+'</select>':
      '<small>Three flyers are needed. Add a fourth in Flight school to try resting one.</small>';
    showSheet("Relay team",'<p>The same three gardens will be replayed. A resting flyer takes their saved library away. Moves already learned by others stay with them.</p>'+
      rest+'<label class="row"><input id="swaps" type="checkbox" '+(relay.share?"checked":"")+'>Allow sharing during the relay</label>'+
      '<small>The saved flight phase uses fixed routes either way. Sharing changes the choices during swaps and practice.</small>'+
      btn("replan","Try this team","flag","primary"));
  }
  function original() {
    relayLeg(relay.index,false,true,!scene.original);
  }
  function relaySave() {
    const c=scene.hero;
    const b=c.id?E.brain(c,relay.plan.runs[relay.index].skills,9):{...relay.brains.find(b=>b.pilot===c.pilot),genes:c.genes};
    download("Grove-relay-"+names[c.pilot]+".json",JSON.stringify(L.packet(b),null,2)+"\n");
  }

  const caseLabels={gain:"Gain",loss:"Loss",both:"Both landed",neither:"Both failed"};
  function measurement(pilot) {
    exam=L.measure(run,pilot);
    const change=exam.cases.findIndex(t=>t.outcome==="loss"||t.outcome==="gain");
    testCase(Math.max(0,change));
  }
  function testCase(index) {
    const {first,last,cases}=exam;
    const context=cases[index], {world:w,a,b,outcome}=context;
    const earlier=cases.filter(e=>e.a.success).length, later=cases.filter(e=>e.b.success).length;
    const n=k=>cases.filter(e=>e.outcome===k).length;
    const desc="The best route in the first 100 landed "+earlier+" times. The best after 1,000 landed "+later+" times. Both flew the same 24 skies without practice.";
    const heading=title("Weather test · "+names[first.pilot],"wind",
      earlier===later?"The totals tied.":earlier>later?"The early route held up better.":"Practice carried over.",desc);
    const pick=grid(active.map(i=>btn("examPilot",face(i,"tiny")+names[i],"","",i,'aria-pressed="'+(i===first.pilot)+'"')).join(""),"mode faces");
    const stats=grid(stat(n("gain"),"Gains")+stat(n("loss"),"Losses")+stat(n("both"),"Both")+stat(n("neither"),"Neither"),"metrics");
    const details=grid(head("Sky "+(index+1)+" · "+caseLabels[outcome])+
      grid(key("Generation 1","dash")+resultTag(a),"between")+
      grid(key("Best through 10","",first.pilot)+resultTag(b),"between"),"stack noteBox");
    const side=back()+heading+pick+stats+details+btn("pairs","Download paired data","download","secondary");
    const casesGrid=grid(cases.map((v,i)=>btn("test",'<b>'+(i+1)+'</b><span>'+({gain:"+",loss:"−",both:"✓",neither:"×"}[v.outcome])+'</span>',"","case "+v.outcome,i,
      'aria-pressed="'+(i===index)+'" aria-label="Sky '+(i+1)+', '+caseLabels[v.outcome]+'" title="Sky '+(i+1)+' · '+caseLabels[v.outcome]+'"')).join(""),"cases");
    const deck=playback()+grid(head("Choose a sky",'<small>+ Gain · − Loss · ✓ Both · × Neither</small>')+casesGrid,"recorder");
    const tail=grid(head("What changed?")+
      '<p>Only the terrain and wind change between test skies. A gain means only the later route landed. A loss means only the earlier one did. These are fixed checks. Replaying them shows the same cases.</p>'+
      '<small>Optional analysis requires a local Specialist Workshop checkout. Put Grove-pairs.json in the repository root and run <code>python3 -m decision_workshop lab compare Grove-pairs.json --out comparison</code> there.</small>',"stack paper");
    show("exam",{world:w,hero:{...last,result:b},ghost:{...first,result:a}},side,deck,note("Sky "+(index+1)+" · "+caseLabels[outcome],"wind"),tail,desc);
    start(1.28);snap();
  }
  function control(kind=run.lesson?"lesson":hasCrew()?"share":"seed") {
    const opt={...run.options,world};
    if(kind==="lesson")opt.demo=null;
    if(kind==="share")opt.share=!run.options.share;
    if(kind==="seed")opt.seed=seed+1;
    const other=L.train(opt);
    const label=kind==="lesson"?"No lesson":kind==="share"?(opt.share?"Sharing on":"Sharing off"):"Seed "+opt.seed;
    const question=kind==="lesson"?"Did the lesson help?":kind==="share"?"Did sharing help?":"Did the seed matter?";
    const a=run.generations[9].landed,b=other.generations[9].landed;
    const text="In the last 100 flights, "+a+" landed in your run and "+b+" landed "+(kind==="lesson"?"without the lesson.":kind==="share"?"with sharing "+(opt.share?"on.":"off."):"with a new search seed.");
    const tabs=grid((run.lesson?btn("control","Lesson","","","lesson",'aria-pressed="'+(kind==="lesson")+'"'):"")+
      (hasCrew()?btn("control","Sharing","","","share",'aria-pressed="'+(kind==="share")+'"'):"")+
      btn("control","Seed","","","seed",'aria-pressed="'+(kind==="seed")+'"'),"mode");
    const rows=[[run,"Your run"],[other,label]].map(([r,name],i)=>{
      const c=r.winner;
      return grid(face(c.pilot)+grid(key(name,i?"dash":"",c.pilot)+'<b>'+names[c.pilot]+' · '+score(c.result)+' points</b>',"group grow")+resultTag(c.result),"row");
    }).join("");
    const side=back()+title("Same garden · Two searches","flask",question,text)+tabs+grid(rows,"stack")+
      '<p class="sub">Only the selected setting changes. Both searches spend 1,000 flights. A result on one garden can reverse on another.</p>'+
      btn("results","Return to your flock","back","secondary");
    const lines=grid(head("Landings per 100","<small>Generation 1 → 10</small>")+
      grid("<strong>Your run</strong>"+histRead(run),"comparisonLine")+grid("<strong>"+label+"</strong>"+histRead(other),"comparisonLine"),"recorder");
    show("duel",{world,hero:run.winner,ghost:other.winner},side,playback()+lines,note("Best routes · "+names[run.winner.pilot]+" and "+names[other.winner.pilot],"swap"),"",text);
    start(1.15);snap();
  }
  function histRead(r) {
    return grid(r.generations.map(({landed:n})=>'<span>'+n+'</span>').join(""),"historyRow");
  }
  function race(stroke) {
    const rival=run.winner;
    const pre=back()+title("Beat the flock","flag","Can you beat "+names[rival.pilot]+"?",
      "Draw a route for the same flyer. The dashed line is the best flight after practice. Win by landing closer to the center with less time and energy.");
    if(!stroke){
      const side=pre+grid(stat(score(rival.result),"To beat")+stat(rival.result.energy.toFixed(1),"Energy")+stat(rival.result.time.toFixed(2)+"s","Time"),"metrics")+
        btn("sample","Race with a sample","play","secondary");
      show("race",{world,ghost:rival,hint:true,lead:rival.pilot},side,"",note("Draw a faster route","edit"));
    }else{
      const genes=F.teach(world,rival.pilot,stroke);
      const hero={pilot:rival.pilot,genes,result:F.fly(world,rival.pilot,genes)};
      const outcome=hero.result.score>rival.result.score?"You won.":hero.result.score===rival.result.score?"A tie.":names[rival.pilot]+" held the lead.";
      const side=back()+title("Your rematch","flag",outcome,"Same flyer, same wind. "+stops[hero.result.stop]+". "+
        "Your flight used "+hero.result.energy.toFixed(1)+" energy and took "+hero.result.time.toFixed(2)+" seconds.")+
        grid(stat(score(hero.result),"Your score")+stat(score(rival.result),"Flock score"),"metrics")+
        btn("race","Draw again","edit","primary")+btn("raceTeach","Teach your route","sprout","secondary");
      show("rematch",{world,hero,ghost:rival,stroke},side,playback()+grid(key("You","",rival.pilot)+key("Flock","dash"),"row keyRow"),note(outcome,"flag"));
      start(1);
    }
    snap();
  }

  function thousand() {
    const count=run.list.filter(c=>c.result.success).length;
    const roster=active.map(i=>{
      const trials=run.list.filter(c=>c.pilot===i);
      return teamRow(i,"spot",trials.filter(c=>c.result.success).length+" of "+trials.length+" landed",icon("target"),false);
    }).join("");
    const side=back()+title("All ten generations","spark","A thousand flights.",
      "All 1,000 recorded attempts fly together. "+count+" reached the flower. Tap a flyer to trace its route or pick a name to follow one family.")+
      grid(roster,"roster")+btn("catalog","Open the flight recorder","grid","secondary","all");
    show("mass",{world,wave:run.list,focus:null},side,playback()+chart(9),note("1,000 flights · Tap a flyer","spark"),"","All 1,000 recorded flights.");
    start(1,null,6.9,true);snap();
  }

  function spot(i) {
    scene.focus=scene.focus===i?null:i;
    for(const el of panel.querySelectorAll("[data-do=spot]"))el.setAttribute("aria-pressed",+el.dataset.v===scene.focus);
    if(scene.sec>=timer.end)togglePlayback();
    dirty=true;
  }

  function place() {
    const winner=run.winner;
    const [x,y]=winner.result.path[Math.min(winner.result.path.length-1,8)];
    obstacle=L.obstacle(world,x,y);
    const h=title("A new obstacle","mountain","Break their best route.",
      "Drop a rock in the path of "+names[winner.pilot]+". Drag it or tap the sky. Each flyer gets one attempt with its best route and no practice.");
    const sizes=grid(head("Rock size")+switcher("size",["Small","Medium","Large"],1),"group");
    const label=grid("<b>Position</b><span id=\"coords\"></span>","between noteBox");
    const side=back()+h+sizes+label+btn("release","Release the flock","play","primary");
    show("place",{world:F.world(world.index,world.seed,world.breeze),hero:winner,drop:obstacle.custom},side,
      '<p class="sub center">The dotted line is the previous winner. The new rock can close a gap or force a detour.</p>',
      note("Move the rock","target"),"","Move the rock, then release the flock.");
    positionRock(x,y);snap();
  }
  function positionRock(x,y,r=obstacle.custom.r) {
    obstacle=L.obstacle(world,x,y,r);
    scene.drop=obstacle.custom;
    $("coords").textContent=scene.drop.x+" across · "+scene.drop.y+" down";
    for(const el of panel.querySelectorAll("[data-do=size]"))
      el.setAttribute("aria-pressed",[38,56,76][+el.dataset.v]===r);
    dirty=true;
  }
  function release(pilot=run.winner.pilot) {
    const frozen=L.challenge(run,obstacle), pass=frozen.filter(c=>c.result.success).length;
    const c=frozen.find(v=>v.pilot===pilot);
    const side=back()+title("One try each","mountain",pass===0?"Nobody got through.":pass===frozen.length?"Everyone got through.":pass+" of "+frozen.length+" landed.",
      "Same commands, same wind. Only the rock changed. Choose a flyer to replay the attempt.")+
      grid(frozen.map(v=>teamRow(v.pilot,"release","Route "+format(idNum(v)),resultTag(v.result),v===c)).join(""),"roster")+
      grid(btn("adapt","Give them 1,000 flights","sprout","primary")+btn("replace","Move the rock","target","text"));
    show("obstacle",{world:obstacle,hero:c,ghost:L.champion(run,pilot)},side,
      playback()+grid(key("New attempt","",pilot)+key("Before the rock","dash"),"row keyRow"),note(names[pilot]+" · "+stops[c.result.stop],"mountain"),"",pass+" of "+frozen.length+" landed.");
    start(1.2);snap();
  }
  function adapt() {
    const before=L.challenge(run,obstacle).filter(c=>c.result.success).length;
    dormant={world,run,prior,lead,lessonStroke,before};
    prior=L.transfer(run);
    world=obstacle;
    go(null);
  }
  function recoveryNote() {
    const n=run.champions.filter(c=>c.result.success).length;
    return grid('<span>'+dormant.before+" of "+active.length+" could land when you placed the rock. After practice, "+n+" of "+active.length+" can.</span>"+
      btn("restore","Restore previous garden","back","text"),"between recovery noteBox");
  }
  function restore() {
    ({world,run,prior,lead,lessonStroke}=dormant);
    dormant=null;obstacle=null;
    finish();snap();
  }

  // Pointer capture keeps a single stroke coherent if it crosses the frame.
  function locate(e) {
    const b=sky.getBoundingClientRect();
    return [(e.clientX-b.left)*1000/b.width,Math.min(540,Math.max(40,(e.clientY-b.top)*600/b.height))];
  }
  function sampleRoute() {
    if(!scene.hint)return;
    const stroke=L.practiceStroke(world.index);
    if(mode==="race")race(stroke);else go(stroke);
  }
  function addPoint(e,force=false) {
    const [x,y]=locate(e);
    if(x<111||x>889)return;
    const prev=draw.points.at(-1);
    if(prev && Math.hypot(x-prev[0],y-prev[1])<3 && !force)return;
    if(draw.points.length>=512)draw.points=draw.points.filter((_,i)=>i%2===0);
    draw.points.push([x,y]);
    scene.stroke=draw.points;
    const genes=F.teach(world,scene.lead,draw.points);
    scene.hero={pilot:scene.lead,genes,result:F.fly(world,scene.lead,genes)};
    dirty=true;
  }
  sky.addEventListener("pointerdown",e=>{
    if(!e.isPrimary||e.button!==0||draw)return;
    if(scene.drop) {
      e.preventDefault();sky.setPointerCapture(e.pointerId);
      draw={id:e.pointerId};
      positionRock(...locate(e));
    }else if(scene.hint) {
      e.preventDefault();
      sky.setPointerCapture(e.pointerId);
      draw={id:e.pointerId,points:[]};
      $("skyNote").innerHTML=note("Release to fly","spark");
      addPoint(e);
    } else if(scene.wave || mode==="result"){
      const hit=stage.nearest(locate(e),Math.max(29,21000/sky.clientWidth));
      if(hit)inspect(hit);
      else if(scene.wave)togglePlayback();
    }
  });
  sky.addEventListener("pointermove",e=>{
    if(draw?.id===e.pointerId){if(scene.drop)positionRock(...locate(e));else addPoint(e)}
  });
  function abandon() {
    draw=null;
    if(scene.drop)return;
    scene.hero=null;scene.stroke=null;dirty=true;
    $("skyNote").innerHTML=note("Draw a path or tap to fly via that spot","edit");
  }
  sky.addEventListener("lostpointercapture",e=>{if(draw?.id===e.pointerId)abandon()});
  sky.addEventListener("pointercancel",e=>{if(draw?.id===e.pointerId)abandon()});
  sky.addEventListener("pointerup",e=>{
    if(draw?.id!==e.pointerId)return;
    if(scene.drop){positionRock(...locate(e));draw=null;return}
    addPoint(e,true);
    const points=draw.points;
    draw=null;
    if(!points.length){abandon();return}
    if(mode==="race")race(points);
    else go(points);
  });
  sky.addEventListener("keydown",e=>{
    if(scene.drop){
      const {x,y}=scene.drop;
      const offsets={ArrowLeft:[-10,0],ArrowRight:[10,0],ArrowUp:[0,-10],ArrowDown:[0,10]};
      if(e.key==="Enter"){e.preventDefault();release()}
      else if(offsets[e.key]){e.preventDefault();const [dx,dy]=offsets[e.key];positionRock(x+dx,y+dy)}
      return;
    }
    if(e.key==="Enter"&&scene.hint){e.preventDefault();sampleRoute();return}
    if((e.key===" "||e.key==="Enter")&&timer){e.preventDefault();togglePlayback()}
  });
  controls.addEventListener("input",e=>{
    if(e.target.id==="seek"&&timer){
      scene.manualBeat=null;
      scene.sec=+e.target.value/1000*timer.end;
      pause(true);
    }
  });
  function resultOrRun() {closeSheet(false);finish();snap()}
  const actions={
    sound:toggleSound, guide:introGuide, import:openFile, close:()=>closeSheet(),
    bounds(){
      bounds=!bounds;
      $("bounds").setAttribute("aria-pressed",bounds);
      $("bounds").setAttribute("aria-label",bounds?"Hide flight boundaries":"Show flight boundaries");
      dirty=true;
    },
    weather, random:()=>{$("seed").value=nextSeed()},applyWind,team,
    applyTeam(){
      active=Array.from(sheet.querySelectorAll("input[name=crew]:checked"),el=>+el.value);
      share=$("share").checked;
      if(!active.includes(lead))lead=active[0];
      closeSheet(false);ready();
    },
    lead(v){lead=+v;ready()},
    garden(v){if(world.index!==+v)world=F.world(+v,world.seed,world.breeze);ready();snap()},
    sample:sampleRoute, alone:()=>go(null),trainAgain:()=>go(null),
    ready:()=>{ready();snap()}, preview:v=>preview(v===""?undefined:+v),
    forget(){prior=[];ready()},
    new:again,
    challenge(){closeSheet(false);place()},
    teamRelay(){closeSheet(false);relayStart()},
    raceHere(){closeSheet(false);race()},
    reset(){closeSheet(false);prior=[];ready();snap()},
    transfer(){
      prior=L.transfer(run);
      world=F.world((world.index+1)%4,world.seed,world.breeze);
      closeSheet(false);ready();snap();
    },
    speed(){
      speed=({0.5:1,1:2,2:4,4:.5})[speed];
      $("speed").textContent=speed+"×";
    },
    pause:togglePlayback,finish:()=>{finish(true);snap()},results:resultOrRun,
    watch(){snap();if(run.lesson)lesson();else wave(0)},
    round:v=>wave(+v,false,scene.through??9),
    catalog:v=>catalog(v),children:id=>catalog("all",run.list.filter(c=>c.parents.includes(id))),
    uses:id=>catalog("all",run.list.filter(c=>c.uses.some(u=>u.id===id))),
    best:v=>inspect(L.champion(run,+v)),
    story:v=>story(+v),undo:v=>story(storyIndex,+v===1),
    inspect(id){closeSheet(false);inspect(L.find(run,id))},
    parent:id=>inspect(L.find(run,id)),up,
    beat:v=>beat(+v),edit:v=>edit(v===""?scene.beat:+v),
    cmd:v=>edit(revision.index,+v),
    cancelEdit:()=>inspect(selected,false,false),
    adopt(){lead=revision.variant.pilot;go(null,{pilot:lead,genes:revision.variant.genes})},
    moves,move,save:saveDialog,json:id=>saveBrain(id,false),module:id=>saveBrain(id,true),
    notebook:()=>download("Grove-experiment.json",JSON.stringify(L.notebook(run))+"\n"),
    race:()=>race(), measure:()=>measurement(run.winner.pilot),control:v=>control(v||undefined),
    relay:()=>relayStart(),windSample:()=>windLab(true),windTeam:()=>windLab(false),
    test:v=>testCase(+v),examPilot:v=>measurement(+v),
    pairs(){download("Grove-pairs.json",JSON.stringify(L.pairs(exam),null,2)+"\n")},
    phase:v=>planRelay(+v),
    leg:v=>relayLeg(+v),relayReplay:()=>relayLeg(0,true,true),lineup,original,relaySave,
    replan(){
      const rest=$("rest")?+$("rest").value:-1;
      relay.rest=rest<0?null:rest;relay.share=$("swaps").checked;
      closeSheet(false);planRelay(relay.phase);
    },
    raceTeach(){lead=scene.hero.pilot;go(scene.stroke)},
    thousand,spot:v=>spot(+v),place,release:v=>release(v===""?undefined:+v),adapt,restore,
    size(v){positionRock(scene.drop.x,scene.drop.y,[38,56,76][+v])},
    replace(){const {x,y,r}=obstacle.custom;place();positionRock(x,y,r)},
  };
  document.addEventListener("click",e=>{
    const b=e.target.closest("button[data-do]");
    if(!b||b.disabled)return;
    const action=actions[b.dataset.do];
    if(!action)return;
    action(b.dataset.v??"");
    if(e.detail===0 && !b.isConnected && !sheet.open){
      const replacement=Array.from(document.querySelectorAll("button[data-do]")).find(el=>
        el.dataset.do===b.dataset.do && el.dataset.v===b.dataset.v && !el.closest("dialog"));
      (replacement||sky).focus({preventScroll:true});
    }
  });
  window.addEventListener("resize",()=>{dirty=true});
  document.addEventListener("visibilitychange",()=>{lastTick=0;dirty=true});
  decorate(document.body);
  ready();
  if(location.hash==="#windsock")windLab(true);
  // A lesson can open a specific recorded flight from the reproducible sample.
  // Only on load, so changing the hash cannot discard a learner's own run.
  const requested=location.hash.match(/^#flight-([1-9]\d{0,2}|1000)$/);
  if(requested){
    sampleRoute();
    round=9;
    const c=run.list[Number(requested[1])-1];
    const discovery=L.discoveries(run).indexOf(c);
    if(discovery>=0)story(discovery);
    else inspect(c);
  }
  requestAnimationFrame(progress);
})();
