/* Two real flights share one clock. The rule sees the breeze, never a score. */
(() => {
  "use strict";
  const A=GroveArt, F=GroveFlight, D=GroveDispatch;
  const name=id=>F.pilots[id].name;
  const portrait=id=>'<canvas class="face bird'+id+'" width="160" height="160" data-bird="'+id+'" aria-hidden="true"></canvas>';
  const stops={rock:"Hit a rock",edge:"Flew out",miss:"Missed",landed:"Landed"};
  const button=(action,text,cls="secondary",extra="")=>'<button data-wind="'+action+'" class="'+cls+'" '+extra+'>'+text+'</button>';
  const next=(action,text)=>button(action,text+' <span aria-hidden="true">→</span>',"primary");
  const hits=n=>n+" of 2";
  const questions={
    solo:"Which flyer will you send on both trips?",
    rule:"Who should fly in rising air and who should fly in sinking air?",
    check:"How many of the next 16 flights will land?",
    storm:"How many of the 16 flights will land when the wind doubles?",
    train:"Which flyer gets 1,000 practice flights in strong wind?",
    deploy:"Where would you use the new route to land on the most trips across both wind strengths?"
  };

  // Waiting at the nest. The dial is stuck and the fabric hangs slack.
  function windsock(c,x,y,t) {
    c.save(); c.translate(x,y);
    c.lineCap="round"; c.lineJoin="round";
    A.line(c,[0,0,0,-133],"#734831",9);
    A.line(c,[-2,-4,-2,-132],"#f8c979",3);
    A.oval(c,0,-136,9,9,"#8e4821");
    A.oval(c,-1,-139,6,5,"#ffcf5e");
    A.line(c,[0,-132,59,-132],"#754b35",5);
    A.line(c,[26,-108,59,-132,88,-108],"#734831",2.5);
    A.oval(c,-2,-81,28,28,"#734831");
    A.oval(c,-2,-82,25,25,"#ffc956");
    A.oval(c,-2,-82,20,20,"#fffbda");
    c.fillStyle="#824025";c.font="bold 32px Georgia";c.textAlign="center";
    c.fillText("?",-2,-71);
    c.translate(57,-108); c.rotate(.035*Math.sin(t*1.4));
    const rib=(i,side)=>{
      const u=i/5, w=31-18*u;
      return [side*w+3*Math.sin(i*1.3+t),17*i+side*Math.sin(i*2)*2];
    };
    for(let i=4;i>=0;i--){
      const corners=[rib(i,-1),rib(i,1),rib(i+1,1),rib(i+1,-1)];
      A.poly(c,corners.flat(),i%2?"#fff3cd":"#ee663e");
      A.poly(c,[rib(i,-1),rib(i,-.48),rib(i+1,-.48),rib(i+1,-1)].flat(),"#76341e37");
    }
    A.oval(c,0,0,32,7,"#ac4124");
    A.oval(c,0,0,28,4,"#713321");
    c.restore();
  }

  function welcome(canvas,trial) {
    const w=trial.world;
    const field=A.scene(canvas,{...w,breeze:0,gusts:[]});
    const r=w.rocks.find(rock=>rock.y-rock.r>155)||w.rocks[0];
    return t=>{
      const c=field.draw(t);
      windsock(c,r.x,r.y-r.r*.75,t);
      const [x,y]=w.from;
      trial.flights.forEach(({pilot},i)=>{
        const [dx,dy]=[[0,-1],[103,-48],[36,-117],[156,-137]][i];
        A.haze(c,x+dx,y+dy,70,"#ffedb1",.43);
        A.pilot(c,pilot,x+dx,y+dy+Math.sin(t*2+i)*6,39,t,.04*Math.cos(t+i),i?"fly":"rest");
      });
    };
  }

  function pairedStage(host,trials,picks,still) {
    const canvases=Array.from(host.querySelectorAll("canvas[data-scene]"));
    const clock=host.querySelector("input[type=range]");
    const toggle=host.querySelector("[data-clock]");
    const opening=!picks;
    const duration=opening?0:Math.max(...picks.map(f=>f.result.time))+.54;
    const draw=opening?[welcome(canvases[0],trials[0])]:canvases.map((el,i)=>{
      const stage=GroveStage.create(el);
      return (t,sec)=>stage.paint({world:trials[i].world,hero:picks[i],spark:true,sec},t);
    });
    let time=still?duration:0, running=!still, stamp=0, frame=0, air=2;
    function paint() {
      draw.forEach(fn=>fn(air,time));
      if(clock){
        clock.value=Math.round(1000*time/duration);
        clock.setAttribute("aria-valuetext",time.toFixed(1)+" seconds of "+duration.toFixed(1));
      }
      toggle.textContent=running?"Pause":opening?"Animate":time>=duration?"Replay":"Play";
    }
    function tick(now) {
      if(!running)return;
      const dt=stamp?Math.min(.08,(now-stamp)/1000):0;
      stamp=now;
      if(!document.hidden) {
        air+=dt;
        if(!opening)time=Math.min(duration,time+dt);
        if(!opening && time>=duration)running=false;
        paint();
      }
      if(running)frame=requestAnimationFrame(tick);
    }
    function play(on) {
      cancelAnimationFrame(frame);
      running=on;stamp=0;
      if(running && time>=duration)time=0;
      paint();
      if(running)frame=requestAnimationFrame(tick);
    }
    toggle.onclick=()=>play(!running);
    if(clock)clock.oninput=()=>{ time=duration*Number(clock.value)/1000;play(false) };
    const observer=new ResizeObserver(()=>paint());
    observer.observe(host);
    play(running);
    return ()=>{observer.disconnect();cancelAnimationFrame(frame)};
  }

  function sky(label,flight=null) {
    const result=flight?'<figcaption><b>'+name(flight.pilot)+'</b><span class="windTag'+(flight.result.success?'':' missed')+'">'+stops[flight.result.stop]+'</span></figcaption>':"";
    return '<figure><div class="windPicture"><canvas width="1000" height="600" data-scene role="img" aria-label="'+label+
      (flight?' · '+name(flight.pilot)+' · '+stops[flight.result.stop]:' · Flock waiting across a windy gap from a golden flower')+'"></canvas>'+
      '<span class="windBadge">'+label+'</span></div>'+result+'</figure>';
  }
  function films(trials,picks) {
    const playing=picks?
      sky('↑ Rising air',picks[0])+sky('↓ Sinking air',picks[1]):
      sky(A.gardens[trials[0].world.index].name);
    const controls='<button data-clock class="secondary">Pause</button>'+
      (picks?'<input type="range" aria-label="Time in both flights" min="0" max="1000" value="0">':
      '<span class="windGauge"><b aria-hidden="true">?</b> Light wind · direction unknown</span>');
    return '<div class="windFilms"><div class="windScenes">'+playing+'</div><div class="windClock">'+controls+'</div></div>';
  }

  function pilots(trial) {
    return '<div class="windRoster">'+trial.flights.map(({pilot:i})=>
      button("send",portrait(i)+'<span><b>'+name(i)+'</b><small>'+F.pilots[i].trait+'</small></span><span aria-hidden="true">→</span>',
        "bird"+i,'data-id="'+i+'" aria-label="Send '+name(i)+' on both trips"')).join("")+'</div>';
  }
  function selector(trial,dir,value) {
    return '<fieldset class="windChoices"><legend>'+(dir==="up"?'↑ Rising air':'↓ Sinking air')+'</legend>'+
      trial.flights.map(({pilot:i})=>'<label class="bird'+i+'"><input type="radio" name="'+dir+'" value="'+i+'" required '+
        (i===value?'checked':'')+'>'+portrait(i)+'<span>'+name(i)+'</span></label>').join("")+'</fieldset>';
  }
  function table(scores,count) {
    return '<table class="windTable"><caption>Every saved route · '+count+(count===1?' trip':' trips')+' each way</caption>'+
      '<thead><tr><th scope="col">Flyer</th><th scope="col">↑ Rising</th><th scope="col">↓ Sinking</th></tr></thead><tbody>'+
      scores.byPilot.map(row=>'<tr><th scope="row">'+portrait(row.pilot)+name(row.pilot)+'</th>'+
        ["up","down"].map(dir=>'<td><span class="'+(row[dir]?'made':'didnt')+'">'+
          (count===1?(row[dir]?'Landed':'Missed'):row[dir]+' / '+count)+'</span></td>').join("")+'</tr>').join("")+'</tbody></table>';
  }
  function firstLesson(s) {
    if(s.directed>s.fixed)return "The windsock gave the same reading twice, but no flyer can land on both trips. Look for a different winner in each column.";
    if(s.fixed===2)return "At least one route works both ways. Look for two landings in the same row. You can still try a different flyer for each wind.";
    return "At least one trip defeats every saved route. Reading the wind can help you choose a flyer only if someone can make the trip.";
  }
  function advice(s) {
    if(s.landed<s.directed)return "A different choice can help. In each column, find the flyer with the most landings. Test that rule on the same skies.";
    if(s.directed<s.possible)return "Your rule uses direction as well as it can here. Some skies with the same direction need different flyers. What else could you measure?";
    if(s.possible<s.total)return "Every missed trip also defeated all the other flyers. Changing who flies cannot rescue those trips. The flock needs new routes.";
    return "Your rule covered every trip here.";
  }

  function numbers(summary) {
    const item=(amount,label)=>'<div><b>'+amount+'</b><span>'+label+'</span></div>';
    return '<div class="windNumbers">'+item(summary.landed,"Your rule")+item(summary.fixed,"Best single flyer")+
      item(summary.directed,"Best by direction")+item(summary.possible,"Anyone can land")+'</div>';
  }
  function destinations(summary,at) {
    let buttons='';
    for(let i=0;i<summary.total;i+=2){
      const label='Garden '+(i/2+1), count=Number(summary.picks[i].result.success)+Number(summary.picks[i+1].result.success);
      buttons+=button('visit','<b>'+(i/2+1)+'</b><small>'+count+'/2</small>',"",
        'data-id="'+i+'" aria-label="'+label+', '+hits(count)+' landed" aria-pressed="'+(i===at)+'"');
    }
    return '<div class="windMap" role="group" aria-label="Choose a garden to replay">'+buttons+'</div>';
  }
  function saveRule(code,filename) {
    const uri=URL.createObjectURL(new Blob([code],{type:"text/javascript"}));
    const link=document.createElement("a");
    link.href=uri;link.download=filename;
    document.body.appendChild(link);
    link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(uri),30000);
  }

  const forecastOptions=["None","Some, but not all","All 16"];
  const plans={keep:"Keep the old route",always:"Use the new route everywhere",strong:"Use it in strong wind only"};
  function prediction(key) {
    return '<div class="windPredict"><h3>'+questions[key]+'</h3><div>'+
      forecastOptions.map((s,i)=>button("predict",s,"secondary",'data-id="'+i+'"')).join("")+'</div></div>';
  }
  function ruleNote(rule) {
    return '<div class="windRule">'+portrait(rule.up)+'<b>↑ '+name(rule.up)+'</b>'+portrait(rule.down)+'<b>↓ '+name(rule.down)+'</b></div>';
  }
  function pairNote(s) {
    const phrase=s.landed===2?"Both deliveries made it.":s.landed===1?"One delivery made it.":"Neither delivery made it.";
    return '<h2>'+phrase+'</h2><p>'+advice(s)+'</p>';
  }
  function panel(tag,title,content) {
    return '<div class="windPanel paper"><div class="windPrompt"><div class="eyebrow">'+tag+'</div>'+
      '<h2>'+title+'</h2></div>'+content+'</div>';
  }
  function stepName(key) {
    return {solo:"01 · The broken windsock",rule:"02 · Read the direction",
      check:"03 · Eight other gardens",storm:"04 · Double the wind"}[key];
  }

  function mount(root,run,options={}) {
    const pair=D.trials(run);
    let step="solo", trials=pair, rule=null, summary=null, idle=()=>{};
    let previous=null, predictionId=null, visit=0, first=null;
    const seen=[], inspected=[];
    let draft=null,storm=null,drill=null,rollout=null,weather="strong";
    const buttons='<div class="windActions">'+button("edit","Change the rule")+button("download","Save rule ↓")+'</div>';
    const still=options.still??matchMedia("(prefers-reduced-motion: reduce)").matches;
    const titleId="windTitle";
    function record(key,choice,prediction,result) {
      try{
        options.record?.({version:1,step:key,question:questions[key],rule:{...choice},prediction,
          revealed:seen.slice(),inspected:inspected.slice(),result});
      }
      catch(e){
        const err=root.querySelector("[role=alert]");
        err.textContent=e.message||"Could not save this flight. Your previous work is unchanged.";
        err.focus();return false;
      }
      if(!seen.includes(key))seen.push(key);
      return true;
    }
    function write(key,choice,forecast=null) {
      const rows=key==="solo"||key==="rule"?pair:D.trials(run,key);
      const scores=D.score(rows,choice), {landed,total,fixed,directed,possible}=scores;
      const flights=scores.picks.map((c,i)=>({
        seed:rows[i].world.seed,wind:rows[i].world.breeze,pilot:name(c.pilot),outcome:c.result.stop
      }));
      if(!record(key,choice,forecastOptions[forecast]??null,{landed,total,fixed,directed,possible,flights}))return;
      if(key==="solo")first=scores;
      if(key==="check")previous=scores;
      if(key==="storm")storm=scores;
      step=key;rule=choice;summary=scores;trials=rows;visit=0;predictionId=forecast;
      render();
    }
    function intro() {
      const intro='<p>Deliver pollen to the golden flower twice today. The wind can change direction between trips. The broken windsock only reports “light wind.”</p>'+
        '<p>Your automatic launcher gets the same reading twice, so it sends the same flyer. Pick one and watch both trips.</p>';
      return '<div class="windOpening">'+films(pair,null)+
        panel(stepName("solo"),"Who can deliver twice?",intro+pilots(pair[0]))+'</div>';
    }
    function replay() {
      const picked=trials.slice(visit,visit+2), flights=summary.picks.slice(visit,visit+2);
      const opts=summary.total===2?"":destinations(summary,visit);
      const selected=summary.total===2?"":'<h3>Garden '+(1+visit/2)+' of 8 · '+(Math.abs(picked[0].world.breeze)===2?"strong":"light")+' wind</h3>';
      const view=step==="deploy"?'<div class="mode" role="group" aria-label="Replay conditions">'+["light","strong"].map(k=>
        button("conditions",k==="light"?"Light wind":"Strong wind","","data-key="+k+' aria-pressed="'+(weather===k)+'"')).join("")+'</div>':"";
      return '<div class="windScreen">'+view+selected+films(picked,flights)+opts+'</div>';
    }
    function choice() {
      const status=step==="solo"?
        '<p>'+name(rule.up)+' landed on '+hits(summary.landed)+' trips. '+firstLesson(summary)+'</p>':
        '<p>Pick one flyer from each column of the flight log. Each keeps the same route. Only your choice changes.</p>';
      return panel(stepName("rule"),step==="solo"?"The wind reversed.":"Revise your rule.",status+
        '<form><p><b>You fixed the sensor.</b> Check the <a href="#windLog">flight log</a>, then pick a flyer for each direction.</p>'+
        selector(pair[0],"up",draft?.up)+selector(pair[1],"down",draft?.down)+
        '<button type="submit" class="primary wide">Fly my rule →</button></form>');
    }
    function verdict() {
      const s=summary;
      if(step==="rule"){
        const delta=s.landed-first.landed;
        const note=delta===0?"You matched your first try.":Math.abs(delta)+(Math.abs(delta)===1?" more trip":" more trips");
        const change=delta<0?"Your first choice landed on "+note+".":delta>0?"Your rule delivered on "+note+".":note;
        return '<div class="windPanel paper"><div><div class="eyebrow">'+stepName("rule")+'</div>'+pairNote(s)+'</div>'+
          ruleNote(rule)+'<p>'+change+' Keep the rule for eight other gardens. Each has a trip in rising air and one in sinking air.</p>'+
          prediction("check")+buttons+'</div>';
      }
      const right=(s.landed===0?0:s.landed===s.total?2:1)===predictionId;
      const note='<p>You predicted “'+forecastOptions[predictionId]+'”. '+(right?'That matches the flights. ':'The flights tell a different story. ')+advice(s)+'</p>';
      const more=step==="check"?'<p>Keep the same flyers and gardens. Double the steady wind on every trip.</p>'+prediction("storm"):
        '<p>In light wind, this rule landed '+previous.landed+' times. In strong wind it landed '+s.landed+' times. These are the same eight gardens.</p>'+
        '<div class="windPredict"><h3>'+questions.train+'</h3><div>'+
          button("train","↑ "+name(rule.up)+" in rising air","secondary",'data-key="up"')+
          button("train","↓ "+name(rule.down)+" in sinking air","secondary",'data-key="down"')+'</div></div>';
      return panel(stepName(step),s.landed+" of "+s.total+" landed.",ruleNote(rule)+note+more+buttons);
    }
    function practice(direction) {
      const session=D.practice(run,rule,direction);
      const result={pilot:name(session.pilot),wind:session.world.breeze,seed:session.world.seed,landings:session.landings};
      if(!record("train",rule,direction,result))return;
      drill=session;
      step="train";render();
    }
    function practicePanel() {
      const pilot=name(drill.pilot), n=drill.landings;
      const wind=drill.direction==="up"?"rising":"sinking";
      return panel("05 · One new route","When should "+pilot+" switch?",
        '<p>'+pilot+' practiced alone in strong '+wind+' air back home. In the first 100 tries, '+n[0]+' landed. In the last 100, '+n[9]+' landed.</p>'+
        '<p>The replay still shows the old routes. Try to deliver the most pollen across 16 light-wind trips and 16 strong-wind trips.</p>'+
        '<div class="windPlan">'+Object.entries(plans).map(([key,text])=>
          button("deploy",text,"secondary",'data-key="'+key+'"')).join("")+'</div>');
    }
    function totals() {
      const light=previous.landed, strong=storm.landed;
      const a=drill.lightScore.landed,b=drill.strongScore.landed;
      return {keep:[light,strong],always:[a,b],strong:[light,b]};
    }
    function deploy(key) {
      const result={pilot:name(drill.pilot),direction:drill.direction,counts:totals()};
      if(!record("deploy",rule,plans[key],result))return;
      rollout=key;step="deploy";visit=0;
      conditions("strong",true);
    }
    function conditions(key,focus=false) {
      weather=key;
      const strong=key==="strong";
      const change=rollout==="always" || (strong&&rollout==="strong");
      trials=change?drill[key]:D.trials(run,strong?"storm":"check");
      summary=change?(strong?drill.strongScore:drill.lightScore):(strong?storm:previous);
      render(focus);
      if(!focus)root.querySelector('[data-wind="conditions"][aria-pressed="true"]').focus({preventScroll:true});
    }
    function rolloutPanel() {
      const rows=totals(), total=([a,b])=>a+b;
      const best=Math.max(...Object.values(rows).map(total)), got=total(rows[rollout]);
      const phrase=got===best?"You matched the best of these three plans.":"Another plan delivers "+(best-got)+" more times.";
      const log='<table class="windTable plans"><caption>Landings with '+name(drill.pilot)+'’s new route</caption>'+
        '<thead><tr><th scope="col">Switch</th><th scope="col">Light</th><th scope="col">Strong</th><th scope="col">Total</th></tr></thead><tbody>'+
        Object.entries(rows).map(([key,[a,b]])=>'<tr'+(key===rollout?' class="picked"':'')+
          '><th scope="row">'+({keep:"Never",always:"Always",strong:"Strong only"}[key])+(key===rollout?' ✓':'')+'</th>'+
          '<td>'+a+'</td><td>'+b+'</td><td><b>'+(a+b)+'</b></td></tr>').join("")+'</tbody></table>';
      const old=rows.keep, changed=rows.always;
      const cost=changed[0]<old[0]?"Using the new route everywhere costs "+(old[0]-changed[0])+" light-wind landings. Switching only in strong wind keeps the original light-wind route.":
        "Using the new route everywhere preserves or improves the light-wind total. Compare the strong-wind column too.";
      const forward=options.next?next("next",options.nextLabel||"Try another case"):next("again","Start again");
      return panel("06 · Your flight plan",got+" of 32 delivered.",
        '<p><b>'+plans[rollout]+'.</b> '+phrase+'</p>'+log+'<p>'+cost+'</p>'+
        '<p class="sub">These are replays of gardens you’ve seen. Test the plan somewhere new before trusting it elsewhere.</p>'+
        forward+button("program","Save my flight plan ↓")+
        '<div class="windActions">'+button("revise","Switch differently")+button("another","Practice again")+'</div>');
    }
    function results() {
      const choosing=step==="solo"||step==="edit";
      const s=choosing?first:summary;
      const intro=choosing?'Each flyer tried its route twice. Only the wind reversed. A single flyer needs two landings in the same row.':
        'Compare your landings with the best single flyer, then the best choice for each direction. The last count includes every trip at least one flyer could finish.';
      const scores=choosing?"":numbers(s);
      const pane=choosing?choice():step==="train"?practicePanel():step==="deploy"?rolloutPanel():verdict();
      return '<div class="windResults">'+replay()+pane+
        '<div id="windLog" tabindex="-1" class="windEvidence paper"><div><h3>Flight log'+(s.total===16?' · '+(Math.abs(trials[0].world.breeze)===2?'Strong':'Light')+' wind':'')+'</h3><p>'+intro+'</p>'+scores+'</div>'+
        table(s,s.total/2)+'</div></div>';
    }
    function render(focus=true) {
      idle();
      const start=summary===null;
      const back=options.exit?button("exit","← "+(options.exitLabel||"Results"),"text"):"";
      root.innerHTML=(back?'<div class="windBack">'+back+'</div>':"")+(start?intro():results())+
        '<p role="alert" tabindex="-1"></p>'+
        '<p class="windFine">The flock starts with its best routes from 1,000 practice flights. These checks use fixed gardens. Repeating a check shows the same trips.</p>';
      root.querySelectorAll("[data-bird]").forEach(el=>A.portrait(el,Number(el.dataset.bird)));
      const heading=root.querySelector("h2");
      heading.id=titleId;heading.tabIndex=-1;
      const el=root.querySelector(".windFilms");
      idle=pairedStage(el,trials.slice(visit,visit+2),start?null:summary.picks.slice(visit,visit+2),still);
      if(focus){
        heading.focus({preventScroll:true});
        if(root.getBoundingClientRect().top<0)root.scrollIntoView({block:"start"});
      }
      options.onView?.(step,summary);
    }
    function submit(e) {
      e.preventDefault();
      const fields=new FormData(e.target);
      const selected={up:Number(fields.get("up")),down:Number(fields.get("down"))};
      write("rule",selected);
    }
    function handle(e) {
      const b=e.target.closest("button[data-wind]");
      if(!b)return;
      const i=Number(b.dataset.id);
      switch(b.dataset.wind){
        case "exit":destroy();options.exit();break;
        case "next":options.next();break;
        case "send":draft=null;write("solo",{up:i,down:i});break;
        case "predict":write(step==="rule"?"check":"storm",rule,i);break;
        case "visit":
          visit=i;
          if(!inspected.includes(step+"-"+i))inspected.push(step+"-"+i);
          render(false);
          root.querySelector('[data-wind="visit"][aria-pressed="true"]').focus({preventScroll:true});
          break;
        case "train":practice(b.dataset.key);break;
        case "deploy":deploy(b.dataset.key);break;
        case "conditions":conditions(b.dataset.key);break;
        case "revise":step="train";trials=D.trials(run,"storm");summary=storm;visit=0;render();break;
        case "another":step="storm";trials=D.trials(run,"storm");summary=storm;visit=0;render();break;
        case "download":saveRule(D.asModule(rule),"Grove-rule.mjs");break;
        case "program":saveRule(D.planModule(run,rule,drill,rollout),"Grove-flight-plan.mjs");break;
        case "edit":
          draft=rule;step="edit";trials=pair;visit=0;
          summary=D.score(pair,rule);render();break;
        case "again":restart();break;
      }
    }
    function restart(){summary=null;draft=null;step="solo";visit=0;trials=pair;render()}
    function destroy(){
      idle();
      root.removeEventListener("click",handle);
      root.removeEventListener("submit",submit);
      root.replaceChildren();
    }
    root.addEventListener("click",handle);
    root.addEventListener("submit",submit);
    render(false);
    return {destroy,restart};
  }
  globalThis.GroveWind={mount};
})();
