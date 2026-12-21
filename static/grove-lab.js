/* Experiments shared by the garden and the offline measurement script. */
(function () {
  "use strict";
  const node = typeof module !== "undefined" && module.exports;
  const F = node ? require("./grove-flight.js") : globalThis.GroveFlight;
  const E = node ? require("./grove-evolve.js") : globalThis.GroveEvolve;
  const names = F.pilots.map(p => p.name);
  const best = candidates => candidates.reduce((a,b) => a.result.score >= b.result.score ? a : b);
  const completed = c => c.result.path.length - 1 - Number(["rock","edge"].includes(c.result.stop));
  const newMoves = (run, round) => run.skills.filter(s => s.generation >= 0 && s.generation <= round);
  const champion = (run, pilot, round=9) => run.generations[round].champions.find(c => c.pilot === pilot);
  const find = (run, id) => run.list[Number(id.slice(1))];
  const skill = (run, id) => run.skills[Number(id.slice(1))];

  function train({world, seed, active, demo=null, share=true, prior=[]}) {
    const options = {seed, active:active.slice(), demo, share, prior};
    const out = E.evolve({...options, evaluate:(id, genes) => F.fly(world, id, genes)});
    const list = out.generations.flatMap(g => g.candidates);
    const byId = id => list[Number(id.slice(1))];
    const run = {...out, world, options, list, winner:best(out.champions)};
    for(const g of run.generations) {
      g.landed = g.candidates.filter(c => c.result.success).length;
      g.best = best(g.candidates);
    }
    run.lesson = list.find(c => c.source === "demo") || null;
    // The local parent was flown on the same course by the same pilot.
    // A donor's raw result would be a misleading control.
    run.exchanges = list.filter(c => c.teacher !== null &&
      c.result.score > byId(c.parents[0]).result.score &&
      (c.source === "cross" ? completed(c) >= c.start+c.span : c.uses.length === c.placements.length) &&
      c.result.score > contrast(run,c).before.result.score);
    return run;
  }

  function transfer(run, round=9) {
    return run.generations[round].champions.map(c => E.brain(c,run.skills,round));
  }
  function packet(brain) {
    return {format:"grove-flight-1",brain:E.validateBrain(brain)};
  }
  function unpack(data) {
    if(data?.format !== "grove-flight-1")throw new TypeError("Choose a Grove brain file.");
    return E.validateBrain(data.brain);
  }

  // A notebook carries inputs, never purported outcomes. Opening it recomputes
  // every flight and its history against the same version of the experiment.
  function notebook(run) {
    const {index,seed,breeze,custom}=run.world;
    const o=run.options;
    return {format:"grove-experiment-1",garden:{index,seed,breeze,custom},searchSeed:o.seed,
      active:o.active.slice(),share:o.share,prior:o.prior.map(E.validateBrain),
      demo:o.demo?{pilot:o.demo.pilot,genes:o.demo.genes.slice()}:null};
  }
  function reopen(data) {
    const w=data?.garden, validSeed=n=>Number.isInteger(n)&&n>0&&n<=99999999;
    if(data?.format!=="grove-experiment-1" || !validSeed(w?.seed) ||
       !Number.isInteger(w.index) || !Number.isInteger(w.breeze) || !validSeed(data.searchSeed) ||
       !Array.isArray(data.active) || !Array.isArray(data.prior) || data.prior.length>4 ||
       typeof data.share!=="boolean")throw new TypeError("Invalid experiment");
    const base=F.world(w.index,w.seed,w.breeze);
    const world=w.custom?obstacle(base,w.custom.x,w.custom.y,w.custom.r):base;
    const demo=data.demo===null?null:{pilot:data.demo.pilot,genes:data.demo.genes};
    return train({world,seed:data.searchSeed,active:data.active,share:data.share,demo,
      prior:data.prior.map(E.validateBrain)});
  }
  // Exported programs expose a command per beat. The environment interprets
  // the five primitives. Imported files are always bounded data, never code.
  function asModule(brain) {
    const safe=E.validateBrain(brain);
    return [
      "// Grove · "+names[safe.pilot]+" · 24 flight commands",
      "// Use decide(beat) with zero-based beats. Aim steers toward the target.",
      "export const commands = Object.freeze("+JSON.stringify(F.verbs)+");",
      "export const pilot = "+safe.pilot+";",
      "export const genes = Object.freeze("+JSON.stringify(safe.genes)+");",
      "export function decide(beat) {",
      "  if (!Number.isInteger(beat) || beat < 0 || beat >= genes.length) return null;",
      "  return commands[genes[beat]];",
      "}",
      "export const brain = "+JSON.stringify(packet(safe))+";",
      ""
    ].join("\n");
  }

  // Trace actual copy operations. An identical command sampled twice is not
  // an inherited one. Previous runs are opaque at the import boundary.
  function origins(run, candidate) {
    const cache=new Map();
    function trace(c) {
      if(cache.has(c.id))return cache.get(c.id);
      const here = {pilot:c.pilot,source:c.source,id:c.id};
      const base = c.parents.length ? trace(find(run,c.parents[0])).slice() : c.genes.map(()=>here);
      if(c.source === "cross") {
        const from = c.parents[1] ? trace(find(run,c.parents[1])) : base;
        base.splice(c.start,c.span,...from.slice(c.start,c.start+c.span));
      } else if(c.source === "mutate") {
        base.fill(here,c.start,c.start+c.span);
      } else for(const u of c.placements) {
        const s=skill(run,u.id);
        const row=s.candidateId ? trace(find(run,s.candidateId)).slice(s.start,s.start+s.genes.length)
          : s.genes.map(()=>({pilot:s.owner,source:"prior",id:null}));
        base.splice(u.start,row.length,...row);
      }
      cache.set(c.id,base);
      return base;
    }
    return trace(candidate);
  }

  // Copying and changing are separate facts. The recorder compares the whole
  // program to its parent, including commands after a collision. A discovery
  // below instead tests only the donor's contribution.
  function commandHistory(run,c) {
    const parent=c.parents.length?find(run,c.parents[0]):null;
    const changes=parent?c.genes.flatMap((n,i)=>n!==parent.genes[i]?[i]:[]):[];
    const copied=c.source==="cross" || c.placements.length?
      Array.from({length:c.span},(_,i)=>c.start+i):[];
    return {parent,changes,copied,origins:origins(run,c)};
  }

  function landingHistory(run,c) {
    const index=run.list.indexOf(c);
    const earlier=run.list.filter((v,i)=>i<index && v.pilot===c.pilot && v.result.success).length;
    const children=run.list.filter(v=>v.parents.includes(c.id)).length;
    const first=run.options.active.map(pilot=>run.list.find(v=>v.pilot===pilot && v.result.success)).filter(Boolean);
    return {earlier,children,first};
  }

  // Remove only the donor's contribution. In a composition, keep the first
  // (local) half in both flights. This check never feeds back into the search.
  function contrast(run,c) {
    const base=find(run,c.parents[0]);
    const donorPart=c.source==="compose" && c.teacher!==null;
    const start=c.start+(donorPart?c.span/2:0), end=c.start+c.span;
    const genes=c.genes.map((n,i)=>i>=start && i<end?base.genes[i]:n);
    const before=donorPart?{pilot:c.pilot,genes,result:F.fly(run.world,c.pilot,genes)}:base;
    const changed=genes.flatMap((n,i)=>n!==c.genes[i]?[i]:[]);
    const trace=origins(run,c);
    const taught=changed.filter(i=>trace[i].source==="demo");
    return {base,before,after:c,start,end,changed,taught};
  }

  // Prefer a rescue that can be traced to the actual lesson. A combined
  // improvement alone does not establish the value of a donor's half.
  function discoveries(run, round=9) {
    const wins = newMoves(run,round).map(s=>find(run,s.candidateId)).filter(c=>c.teacher===null);
    const candidates = [...new Set([...run.exchanges.filter(c=>c.generation<=round),...wins])];
    const value = c => {
      const {before,taught,changed}=contrast(run,c);
      return 20000*Number(c.result.success) + 10000*Number(!before.result.success) +
        3300*Number(c.teacher!==null) + 2100*Number(taught.length>0) +
        800*Number(c.source==="compose") + 600*Number(c.source==="reuse") -
        12*changed.length + c.result.score-before.result.score;
    };
    return candidates.map(c=>({c,v:value(c)})).sort((a,b)=>b.v-a.v).map(row=>row.c);
  }

  function practiceStroke(index, variant=0) {
    // Explicitly offered starter gestures. Evolution has no access to these.
    const routes=[
      [[[500,142]],[[500,416]]],
      [[[370,192],[510,294],[653,350],[752,304]],[[353,465],[650,365]]],
      [[[300,340],[500,250],[700,337]],[[310,82],[686,80]]],
      [[[343,283],[486,283],[669,427]],[[420,271],[635,168]]]
    ];
    return routes[index][variant].map(p=>p.slice());
  }

  function obstacle(w,x,y,r=56) {
    if(!Number.isFinite(x)||!Number.isFinite(y)||![38,56,76].includes(r))
      throw new TypeError("Choose a valid obstacle");
    const custom={x:Math.min(790,Math.max(210,Math.round(x))),
      y:Math.min(474,Math.max(106,Math.round(y))),r};
    const fresh=F.world(w.index,w.seed,w.breeze);
    return {...fresh,custom,rocks:[...fresh.rocks,custom]};
  }

  function challenge(run,w) {
    return run.champions.map(c=>({...c,result:F.fly(w,c.pilot,c.genes)}));
  }

  function relayWorlds(world) {
    return [1,2,3].map(i=>F.world((world.index+i)%4,world.seed+1009*i,[-1,1,0][i-1]));
  }

  // Allocate the one spark across three stages. Each bird may fly once.
  // The planner can inspect scouting trials. No unseen-performance claim.
  function assign(stages) {
    let bestPlan=null;
    function visit(picks,points,landings){
      if(picks.length===stages.length){
        const first=picks.findIndex(c=>!c.result.success);
        const carried=first===-1?picks.length:first;
        const rank=carried*100000+landings*10000+points;
        if(!bestPlan||rank>bestPlan.rank)bestPlan={picks,carried,landings,rank};
        return;
      }
      for(const c of stages[picks.length]){
        if(!picks.some(previous=>previous.pilot===c.pilot))
          visit([...picks,c],points+c.result.score,landings+Number(c.result.success));
      }
    }
    visit([],0,0);
    if(!bestPlan)throw new RangeError("Each stage needs a different flyer.");
    return bestPlan;
  }

  // Try one whole remembered move at every possible beat of each route.
  // This is planning on the revealed course. Nothing is added to the library.
  function borrow(brains,world,scouts,share) {
    let trials=0;
    const choices=scouts.map(base=>{
      let choice=base;
      const seen=new Set([base.genes.join("")]);
      // Among identical moves give precedence to the pilot's own library.
      const own=brains.find(b=>b.pilot===base.pilot);
      const donors=share?[own,...brains.filter(b=>b!==own)]:[own];
      for(const donor of donors)for(const s of donor.skills){
        for(let start=0;start<=F.beats-s.genes.length;start++){
          const genes=base.genes.slice();
          genes.splice(start,s.genes.length,...s.genes);
          const key=genes.join("");
          if(seen.has(key))continue;
          seen.add(key);trials++;
          const result=F.fly(world,base.pilot,genes);
          if(result.score<=choice.result.score || completed({result})<start+s.genes.length)continue;
          choice={pilot:base.pilot,genes,result,donor:donor.pilot,move:s,start};
        }
      }
      return choice;
    });
    return {choices,trials};
  }

  function crossing(brains,worlds,seed,share=true,phase=0) {
    const active = brains.map(b=>b.pilot);
    if(worlds.length!==3 || new Set(active).size<3 || active.length!==new Set(active).size)
      throw new RangeError("Bring at least three different flyers to the relay.");
    const frozen=worlds.map(w=>brains.map(b=>({
      pilot:b.pilot,genes:b.genes,result:F.fly(w,b.pilot,b.genes)
    })));
    const before=assign(frozen);
    const outcome={worlds,before,plan:before,scouts:frozen,runs:[],trials:0,choices:frozen};
    if(phase===0)return outcome;
    const replans=worlds.map((w,i)=>borrow(brains,w,frozen[i],share));
    outcome.trials=replans.reduce((n,r)=>n+r.trials,0);
    outcome.choices=replans.map(r=>r.choices);
    outcome.swapped=outcome.plan=assign(outcome.choices);
    if(phase===1)return outcome;
    if(phase!==2)throw new RangeError("Choose a relay phase from 0 to 2.");
    const runs=[];
    let memory=brains;
    for(const world of worlds){
      const run=train({world,active,seed:seed+runs.length,prior:memory,share});
      runs.push(run);
      memory=transfer(run);
    }
    // Practice never erases a usable flight. Keep the original as a choice.
    outcome.choices=runs.map((run,i)=>outcome.choices[i].map(base=>
      best([base,champion(run,base.pilot)])));
    return {...outcome,plan:assign(outcome.choices),runs};
  }

  // Frozen comparison. Both sequences are selected before any test is flown.
  // Reserve the high seed range for inspection only, never use it for training.
  function measure(run,pilot,round=9){
    const first=champion(run,pilot,0);
    const last=champion(run,pilot,round);
    const cases=[];
    for(let i=0;i<24;i++){
      const seed=1600000000 + (run.world.seed*71+i)%400000000;
      const breeze=i%3===0?0:i%3===1?-2:2;
      const w=F.world(run.world.index,seed,breeze), r=run.world.custom;
      const world=r?obstacle(w,r.x,r.y,r.r):w;
      const a=F.fly(world,pilot,first.genes), b=F.fly(world,pilot,last.genes);
      const outcome=a.success?(b.success?"both":"loss"):b.success?"gain":"neither";
      cases.push({world,a,b,outcome});
    }
    return {first,last,cases,round};
  }
  function pairs(measurement) {
    const {first,last,cases,round}=measurement;
    return {
      goal:"Can "+names[first.pilot]+" reach the flower in unfamiliar weather without another lesson?",
      baseline:"First generation",candidate:"Best through generation "+(round+1),
      stages:["Avoid rocks and sky edges","Land in the flower"],
      cases:cases.map(({world,a,b},i)=>{
        const input=JSON.stringify({garden:world.index,seed:world.seed,breeze:world.breeze,pilot:first.pilot,extraRock:world.custom});
        const arm=(result,c)=>({input,checks:[!["rock","edge"].includes(result.stop),result.success],
          notes:["Commands "+c.genes.join(" · "),result.stop+" · "+result.gap.toFixed(1)+" units from center"]});
        return {id:"flight-"+(i+1),group:world.breeze===0?"natural":world.breeze<0?"up":"down",
          baseline:arm(a,first),candidate:arm(b,last)};
      })
    };
  }
  const api={train,transfer,packet,unpack,notebook,reopen,asModule,origins,discoveries,practiceStroke,assign,crossing,
    measure,pairs,newMoves,champion,find,skill,completed,best,contrast,commandHistory,landingHistory,
    borrow,obstacle,challenge,relayWorlds};
  if(node)module.exports=api;
  else globalThis.GroveLab=api;
})();
