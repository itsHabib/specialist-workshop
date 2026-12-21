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
    return {pause:()=>play(false),destroy(){observer.disconnect();cancelAnimationFrame(frame)}};
  }

  function sky(label,flight=null) {
    const result=flight?'<figcaption><b>'+name(flight.pilot)+'</b><span class="windTag'+(flight.result.success?'':' missed')+'">'+stops[flight.result.stop]+'</span></figcaption>':"";
    return '<figure><div class="windPicture"><canvas width="1000" height="600" data-scene role="img" aria-label="'+label+
      (flight?' · '+name(flight.pilot)+' · '+stops[flight.result.stop]:' · Flock waiting across a windy gap from a golden flower')+'"></canvas>'+
      '<span class="windBadge">'+label+'</span></div>'+result+'</figure>';
  }
  function films(trials,picks,labels=["↑ Rising air","↓ Sinking air"]) {
    const playing=picks?
      sky(labels[0],picks[0])+sky(labels[1],picks[1]):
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
    return '<table class="windTable"><caption>Landings by flyer · '+count+(count===1?' trip':' trips')+' each way</caption>'+
      '<thead><tr><th scope="col">Flyer</th><th scope="col">↑ Rising</th><th scope="col">↓ Sinking</th></tr></thead><tbody>'+
      scores.byPilot.map(row=>'<tr><th scope="row">'+portrait(row.pilot)+name(row.pilot)+'</th>'+
        ["up","down"].map(dir=>'<td><span class="'+(row[dir]?'made':'didnt')+'">'+
          (count===1?(row[dir]?'Landed':'Missed'):row[dir]+' / '+count)+'</span></td>').join("")+'</tr>').join("")+'</tbody></table>';
  }
  function firstLesson(s) {
    if(!s.possible)return "No saved route landed here. Knowing the direction won’t change that. You can still test these routes in eight other gardens.";
    if(s.directed>s.fixed)return "The windsock gave the same reading twice. No saved route worked both ways. Look for a different winner in each column.";
    if(s.fixed===2)return "At least one route works both ways. Look for two landings in the same row. You can still try a different flyer for each wind.";
    return "At least one trip defeats every saved route. Reading the wind can help you choose a flyer only if someone can make the trip.";
  }
  function advice(s) {
    if(s.landed<s.directed)return "In each column, find the flyer with the most landings. Test that rule on the same skies.";
    if(s.directed<s.possible)return "Your rule uses direction as well as it can here. Some skies with the same direction need different flyers. What else could you measure?";
    if(s.possible<s.total)return "On every trip your rule missed, all the other flyers missed too. Switching flyers alone won’t help. The flock needs new routes.";
    return "";
  }

  function numbers(summary,switched=false) {
    const item=(amount,label)=>'<div><b>'+amount+'</b><span>'+label+'</span></div>';
    return '<div class="windNumbers">'+item(summary.landed,"Your rule")+item(summary.fixed,switched?"Best row total":"Best single flyer")+
      item(summary.directed,"Best by direction")+item(summary.possible,"At least one flyer landed")+'</div>';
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
  const plans={keep:"Keep the old route",always:"Use the new route at both strengths",strong:"Use it in strong wind only"};
  function prediction(key) {
    return '<div class="windPredict"><h3>'+questions[key]+'</h3><div>'+
      forecastOptions.map((s,i)=>button("predict",s,"secondary",'data-id="'+i+'"')).join("")+'</div></div>';
  }
  function ruleNote(rule) {
    return '<div class="windRule">'+portrait(rule.up)+'<b>↑ '+name(rule.up)+'</b>'+portrait(rule.down)+'<b>↓ '+name(rule.down)+'</b></div>';
  }
  function pairNote(s) {
    const phrase=s.landed===2?"Both deliveries made it.":s.landed===1?"One delivery made it.":"Neither delivery made it.";
    return '<h2>'+phrase+'</h2>'+(advice(s)?'<p>'+advice(s)+'</p>':"");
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
    let step="solo", trials=pair, rule=null, summary=null, stage;
    let previous=null, predictionId=null, visit=0, first=null, editFrom="rule";
    const seen=[], inspected=[];
    let draft=null,storm=null,drill=null,rollout=null,weather="strong",homeWind="strong";
    const buttons='<div class="windActions">'+button("edit","Change the rule")+button("download","Save rule ↓")+'</div>';
    const still=options.still??matchMedia("(prefers-reduced-motion: reduce)").matches;
    const titleId="windTitle";
    function record(key,choice,prediction,result) {
      try{
        const replay=(key==="check"||key==="storm") && prediction===null;
        const question=replay?"Which rule do you want to replay in "+(key==="check"?"light":"strong")+" wind?":questions[key];
        options.record?.({version:1,step:key,question,rule:{...choice},prediction,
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
      if(key==="storm"){
        storm=scores;
        // A revision here also changes the light-wind baseline for this same rule.
        previous=D.score(D.trials(run,"check"),choice);
      }
      step=key;rule=choice;summary=scores;trials=rows;visit=0;predictionId=forecast;
      render();
    }
    function intro() {
      const intro='<p>Deliver pollen to the golden flower twice. The wind can reverse, but the broken windsock reports “light wind” both times.</p>'+
        '<p>With the same reading, the launcher sends the same flyer. Each flyer follows a fixed list of 24 moves. Pick one and watch both trips.</p>';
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
        '<p>Compare the columns in this <a href="#windLog">flight log</a>. Each flyer keeps its route. Only your choices change.</p>';
      const title=!summary.possible?"Every route missed.":summary.fixed===2&&summary.total===2?
        "One flyer can do both.":"The wind reversed.";
      const shortcut=step==="solo"&&summary.directed===summary.fixed?
        button("keepSolo","Keep "+name(rule.up)+" for both directions","secondary wide"):"";
      const explain=step==="solo"?'<p><b>The repaired windsock now shows direction.</b> Check the <a href="#windLog">flight log</a>, then pick a flyer for each direction. Those two picks are your rule.</p>':"";
      return panel(stepName(step==="solo"?"rule":editFrom),step==="solo"?title:"Revise your rule.",status+shortcut+
        '<form>'+explain+selector(trials[0],"up",draft?.up)+selector(trials[1],"down",draft?.down)+
        '<button type="submit" class="primary wide">'+(step==="edit"?"Replay this test":"Fly my rule")+' →</button></form>');
    }
    function nextTest(key) {
      if(!seen.includes(key))return prediction(key);
      return '<p>You’ve seen these gardens. Test the revised rule on the same trips.</p>'+
        next("replay","Replay 16 "+(key==="check"?"light":"strong")+" wind trips");
    }
    function verdict() {
      const s=summary;
      if(step==="rule"){
        const change="With the broken windsock, "+name(first.picks[0].pilot)+" landed on "+hits(first.landed)+" trips.";
        return '<div class="windPanel paper"><div><div class="eyebrow">'+stepName("rule")+'</div>'+pairNote(s)+'</div>'+
          ruleNote(rule)+'<p>'+change+' Keep the rule for eight other gardens. Each has a trip in rising air and one in sinking air.</p>'+
          nextTest("check")+buttons+'</div>';
      }
      const observed=s.landed===0?0:s.landed===s.total?2:1;
      const predictionText=predictionId===null?'You replayed the same trips. ':
        'You predicted “'+forecastOptions[predictionId]+'”. '+(observed===predictionId?'That matches the flights. ':
        'The result was “'+forecastOptions[observed]+'”. ');
      const note='<p>'+predictionText+advice(s)+'</p>';
      const more=step==="check"?'<p>Keep the same flyers and gardens. Double the wind strength on every trip. Local gusts stay the same.</p>'+nextTest("storm"):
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
      drill=session;homeWind="strong";
      step="train";render();
    }
    function practicePanel() {
      const pilot=name(drill.pilot), n=drill.landings;
      const wind=drill.direction==="up"?"rising":"sinking";
      return panel("05 · One new route","When should "+pilot+" switch?",
        '<p>'+pilot+' practiced alone in strong '+wind+' air back home. In the first 100 tries, '+n[0]+' landed. In the last 100, '+n[9]+' landed.</p>'+
        '<p>Compare the two routes at home. The windsock tells you both strength and direction. Change the route only in <b>'+wind+' air</b>. The other direction keeps its old route.</p>'+
        '<p>Which plan will deliver the most pollen in the eight other gardens? Count 16 light-wind and 16 strong-wind trips.</p>'+
        '<div class="windPlan">'+Object.entries(plans).map(([key,text])=>
          button("deploy",text,"secondary",'data-key="'+key+'"')).join("")+'</div>');
    }
    function homeComparison() {
      const sample=drill.home[homeWind==="strong"?1:0];
      const air=drill.direction==="up"?"rising":"sinking";
      const view='<div class="mode" role="group" aria-label="Practice garden wind">'+["light","strong"].map(k=>
        button("home",k==="light"?"Light wind":"Strong wind","","data-key="+k+' aria-pressed="'+(homeWind===k)+'"')).join("")+'</div>';
      return '<div class="windResults"><div class="windScreen">'+view+'<h3>Home garden · '+homeWind+' '+air+' air</h3>'+
        films([sample,sample],sample.flights,["Old route","New route"])+'</div>'+practicePanel()+
        '<div class="windEvidence paper"><div><h3>Practice log</h3><p>Both routes flew in the original garden. These four flights give you a clue. Your plan will be scored on different terrain.</p></div>'+
        '<table class="windTable"><caption>'+name(drill.pilot)+' at home · '+air+' air</caption>'+
        '<thead><tr><th scope="col">Wind</th><th scope="col">Old route</th><th scope="col">New route</th></tr></thead><tbody>'+
        drill.home.map((row,i)=>'<tr><th scope="row">'+(i?"Strong":"Light")+'</th>'+row.flights.map(c=>
          '<td class="'+(c.result.success?"made":"didnt")+'">'+stops[c.result.stop]+'</td>').join("")+'</tr>').join("")+
        '</tbody></table></div></div>';
    }
    function totals() {
      const light=previous.landed, strong=storm.landed;
      const a=drill.lightScore.landed,b=drill.strongScore.landed;
      return {keep:[light,strong],always:[a,b],strong:[light,b]};
    }
    function deploy(key) {
      const result={pilot:name(drill.pilot),direction:drill.direction,plan:key,counts:totals()};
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
      const pilot=name(drill.pilot);
      const air=drill.direction==="up"?"rising":"sinking";
      const choices={keep:"You kept "+pilot+"’s old route.",always:"You used "+pilot+"’s new route in light and strong "+air+" air.",
        strong:"You used "+pilot+"’s new route only in strong "+air+" air."};
      const better=Object.keys(rows).find(k=>total(rows[k])===best);
      const phrase=got===best?"You matched the best of these three plans.":
        ({keep:"Keeping the old route",always:"Switching at both strengths",strong:"Switching only in strong wind"})[better]+
        " adds "+(best-got)+(best-got===1?" delivery.":" deliveries.");
      const log='<table class="windTable plans"><caption>Landings with '+name(drill.pilot)+'’s new route</caption>'+
        '<thead><tr><th scope="col">Switch</th><th scope="col">Light</th><th scope="col">Strong</th><th scope="col">Total</th></tr></thead><tbody>'+
        Object.entries(rows).map(([key,[a,b]])=>'<tr'+(key===rollout?' class="picked"':'')+
          '><th scope="row">'+({keep:"Never",always:"Always",strong:"Strong only"}[key])+(key===rollout?' (yours)':'')+'</th>'+
          '<td>'+a+'</td><td>'+b+'</td><td><b>'+(a+b)+'</b></td></tr>').join("")+'</tbody></table>';
      const old=rows.keep, changed=rows.always;
      const cost=changed[1]<old[1]?"In strong wind, landings fell from "+old[1]+" to "+changed[1]+". Practice in one garden can hurt performance in others.":
        changed[0]<old[0]?"Switching at both strengths costs "+(old[0]-changed[0])+" light-wind landings. Switching only in strong wind keeps the original light-wind route.":
        "Switching at both strengths preserves or improves the light-wind total. Compare the strong-wind column too.";
      const forward=options.next?next("next",options.nextLabel||"Try another case"):next("again","Start again");
      return panel("06 · Your flight plan",got+" of 32 delivered.",
        '<p><b>'+choices[rollout]+'</b> '+phrase+'</p>'+log+'<p>'+cost+'</p>'+
        '<p class="sub">You’ve seen these gardens. Try your plan in fresh gardens before trusting it on other trips.</p>'+
        forward+button("program","Save my flight plan ↓")+
        '<div class="windActions">'+button("revise","Switch differently")+button("another","Practice again")+'</div>');
    }
    function results() {
      if(step==="train")return homeComparison();
      const choosing=step==="solo"||step==="edit";
      const s=summary;
      const switched=step==="deploy"&&(rollout==="always"||(weather==="strong"&&rollout==="strong"));
      const intro=switched?name(drill.pilot)+' uses the new route in '+(drill.direction==="up"?"rising":"sinking")+
        ' air and the old route in the opposite direction. The best row can use both routes. The last count covers trips where at least one flyer landed.':
        choosing&&s.total===2?'Each flyer tried its route twice. Only the wind reversed. A single flyer needs two landings in the same row.':
        'Compare your landings with the best single flyer, then the best choice for each direction. The last count includes every trip at least one flyer could finish.';
      const scores=choosing&&s.total===2?"":numbers(s,switched);
      const pane=choosing?choice():step==="deploy"?rolloutPanel():verdict();
      return '<div class="windResults">'+replay()+pane+
        '<div id="windLog" tabindex="-1" class="windEvidence paper"><div><h3>Flight log'+(s.total===16?' · '+(Math.abs(trials[0].world.breeze)===2?'Strong':'Light')+' wind':'')+'</h3><p>'+intro+'</p>'+scores+'</div>'+
        table(s,s.total/2)+'</div></div>';
    }
    function render(focus=true) {
      stage?.destroy();
      const start=summary===null;
      const back=options.exit?button("exit","← "+(options.exitLabel||"Results"),"text"):"";
      root.innerHTML=(back?'<div class="windBack">'+back+'</div>':"")+(start?intro():results())+
        '<p role="alert" tabindex="-1"></p>'+
        '<p class="windFine">The flock shared 1,000 practice flights in its home garden. A route is a list of 24 moves. The wind changes where those moves take the flyer. Repeating a test uses the same trips.</p>';
      root.querySelectorAll("[data-bird]").forEach(el=>A.portrait(el,Number(el.dataset.bird)));
      const heading=root.querySelector("h2");
      heading.id=titleId;heading.tabIndex=-1;
      const el=root.querySelector(".windFilms");
      const home=step==="train"?drill.home[homeWind==="strong"?1:0]:null;
      stage=home?pairedStage(el,[home,home],home.flights,still):
        pairedStage(el,trials.slice(visit,visit+2),start?null:summary.picks.slice(visit,visit+2),still);
      if(focus){
        heading.focus({preventScroll:true});
        if(root.getBoundingClientRect().top<0)root.scrollIntoView({block:"start"});
      }
      // The displayed replay can show just one wind strength out of the 32 scored trips.
      const score=home?{landed:home.flights.filter(c=>c.result.success).length,total:2,weather:homeWind,picks:home.flights}:
        step==="deploy"?{landed:totals()[rollout].reduce((a,b)=>a+b),total:32,weather,replay:summary}:summary;
      options.onView?.(step,score);
    }
    function submit(e) {
      e.preventDefault();
      const fields=new FormData(e.target);
      const selected={up:Number(fields.get("up")),down:Number(fields.get("down"))};
      write(step==="edit"?editFrom:"rule",selected);
    }
    function handle(e) {
      const b=e.target.closest("button[data-wind]");
      if(!b)return;
      const i=Number(b.dataset.id);
      switch(b.dataset.wind){
        case "exit":destroy();options.exit();break;
        case "next":options.next();break;
        case "send":draft=null;write("solo",{up:i,down:i});break;
        case "keepSolo":write("rule",rule);break;
        case "predict":write(step==="rule"?"check":"storm",rule,i);break;
        case "replay":write(step==="rule"?"check":"storm",rule);break;
        case "home":
          homeWind=b.dataset.key;
          if(!inspected.includes("home-"+homeWind))inspected.push("home-"+homeWind);
          render(false);
          root.querySelector('[data-wind="home"][aria-pressed="true"]').focus({preventScroll:true});
          break;
        case "visit":
          if(step==="edit"){
            const fields=new FormData(root.querySelector("form"));
            draft={up:Number(fields.get("up")),down:Number(fields.get("down"))};
          }
          visit=i;
          const token=(step==="edit"?editFrom:step)+"-"+(step==="deploy"?weather+"-":"")+i;
          if(!inspected.includes(token))inspected.push(token);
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
          draft=rule;editFrom=step;step="edit";render();break;
        case "again":restart();break;
      }
    }
    function restart(){summary=null;draft=null;step="solo";visit=0;trials=pair;render()}
    function destroy(){
      stage?.destroy();
      root.removeEventListener("click",handle);
      root.removeEventListener("submit",submit);
      root.replaceChildren();
    }
    root.addEventListener("click",handle);
    root.addEventListener("submit",submit);
    render(false);
    return {destroy,restart,pause:()=>stage.pause()};
  }
  globalThis.GroveWind={mount};
})();
