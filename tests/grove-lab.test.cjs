"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const F = require("../static/grove-flight.js");
const E = require("../static/grove-evolve.js");
const L = require("../static/grove-lab.js");
const {sample} = require("../experiments/grove.cjs");
const run = sample();

test("one actual gesture teaches a single flyer, with a complete replayable history", () => {
  assert.equal(run.list.length,1000);
  assert.equal(run.list.filter(c=>c.source==="demo").length,1);
  assert.equal(run.lesson.pilot,0);
  assert.deepEqual(run.lesson.genes,F.teach(run.world,0,[[500,142]]));
  for(const c of run.list) {
    assert.deepEqual(c.result,F.fly(run.world,c.pilot,c.genes));
    const trace=L.origins(run,c);
    assert.equal(trace.length,24);
    for(const o of trace){
      assert.ok(["demo","explore","mutate"].includes(o.source));
      assert.equal(L.find(run,o.id).pilot,o.pilot);
    }
    if(c.source==="mutate") {
      const parent=L.find(run,c.parents[0]);
      const before=L.origins(run,parent);
      for(let i=0;i<24;i++){
        if(i>=c.start&&i<c.start+c.span)assert.equal(trace[i].id,c.id);
        else assert.deepEqual(trace[i],before[i]);
      }
    }
    for(const u of c.placements) {
      const s=L.skill(run,u.id);
      const source=L.origins(run,L.find(run,s.candidateId));
      assert.deepEqual(trace.slice(u.start,u.start+s.genes.length),source.slice(s.start,s.start+s.genes.length));
    }
  }
  const untaught=L.train({world:run.world,seed:1,active:[0,1,2,3]});
  assert.equal(untaught.lesson,null);
  for(const c of untaught.champions)assert.ok(L.origins(untaught,c).every(o=>o.source!=="demo"));
});

test("a teaching claim survives removal of just the donor, preserving the local half", () => {
  const stories=L.discoveries(run);
  for(const c of stories) {
    const q=L.contrast(run,c);
    assert.deepEqual(q.before.result,F.fly(run.world,c.pilot,q.before.genes));
    assert.ok(q.before.result.score<c.result.score);
    assert.ok(q.changed.length);
    assert.deepEqual(q.before.genes.map((n,i)=>q.changed.includes(i)?c.genes[i]:n),c.genes);
    assert.ok(q.taught.every(i=>q.changed.includes(i)));
    if(c.teacher!==null && c.source==="compose")assert.equal(q.start,c.start+c.span/2);
  }
  const first=L.contrast(run,stories[0]);
  assert.deepEqual(first.taught,[17]);
  assert.deepEqual(first.changed,[17]);
  assert.equal(first.before.result.stop,"miss");
  assert.equal(first.after.result.stop,"landed");
  // The whole combination rescued this flight, but the borrowed half alone did not.
  const combined=L.find(run,"c255"),ablation=L.contrast(run,combined);
  assert.ok(!ablation.base.result.success && ablation.before.result.success && combined.result.success);
  assert.ok(!stories.includes(combined));
  assert.ok(!run.exchanges.includes(combined));
  assert.equal(L.discoveries(run,0).length,0);
  assert.ok(L.discoveries(run,4).every(c=>c.generation<=4));
});

test("Flight 274 changed one of two copied beats, well after Lumi first landed",()=>{
  const stories=L.discoveries(run), c=stories[0];
  assert.equal(c.id,"c273");
  const {parent,copied,changes,origins}=L.commandHistory(run,c);
  assert.equal(parent.id,"c172");
  assert.deepEqual(copied,[16,17]);
  assert.deepEqual(changes,[17]);
  assert.deepEqual(copied.map(i=>origins[i].id),["c0","c0"]);
  assert.equal(L.origins(run,parent)[16].id,"c74");
  assert.deepEqual(copied.map(i=>F.verbs[parent.genes[i]]),["Aim","Level"]);
  assert.deepEqual(copied.map(i=>F.verbs[c.genes[i]]),["Aim","Glide"]);
  assert.deepEqual(c.result.path.slice(0,18),parent.result.path.slice(0,18));
  assert.ok(c.result.path[16][1]>c.result.path[17][1]);
  assert.equal(parent.result.path[18][1]-c.result.path[18][1],12);
  const {earlier,children,first}=L.landingHistory(run,c);
  assert.equal(earlier,23);
  assert.equal(children,0);
  assert.equal(first.find(v=>v.pilot===c.pilot).id,"c63");
  const ember=stories.find(v=>first.includes(v));
  assert.equal(ember.id,"c188");
  assert.equal(L.landingHistory(run,ember).earlier,0);
  assert.equal(L.landingHistory(run,ember).children,16);
});

test("the recorder compares every copied command to the parent, even after contact",()=>{
  for(const c of run.list) {
    const {parent,copied,changes}=L.commandHistory(run,c);
    if(!parent)assert.deepEqual(changes,[]);
    else assert.deepEqual(parent.genes.map((n,i)=>changes.includes(i)?c.genes[i]:n),c.genes);
    if(c.source==="cross")assert.deepEqual(copied,c.genes.flatMap((_,i)=>i>=c.start && i<c.start+c.span?[i]:[]));
    else assert.deepEqual(copied,c.placements.flatMap(u=>L.skill(run,u.id).genes.map((_,i)=>u.start+i)));
    if(copied.length)assert.deepEqual(changes,copied.filter(i=>parent.genes[i]!==c.genes[i]));
  }
  const interrupted=L.find(run,"c329");
  assert.equal(L.completed(interrupted),9);
  assert.deepEqual(L.commandHistory(run,interrupted).copied,[9,10,11]);
});

test("reopening a notebook recomputes outcomes even with an extra rock and transferred skills", () => {
  const altered=L.obstacle(run.world,500,150,76);
  const frozen=L.challenge(run,altered);
  assert.deepEqual(frozen.map(c=>c.genes),run.champions.map(c=>c.genes));
  assert.ok(frozen.some(c=>!c.result.success));
  assert.equal(run.world.rocks.length,1);
  const changed=L.train({world:altered,seed:18,active:[0,1,2,3],prior:L.transfer(run)});
  for(const source of [run,changed]){
    const archive=JSON.parse(JSON.stringify(L.notebook(source)));
    assert.ok(!("winner" in archive));
    const rebuilt=L.reopen({...archive,winner:"c5",landed:1000});
    assert.deepEqual(rebuilt.list,source.list);
    assert.deepEqual(rebuilt.skills,source.skills);
    assert.deepEqual(rebuilt.world,source.world);
    assert.deepEqual(rebuilt.winner,source.winner);
  }
  const saved=L.notebook(run);
  for(const bad of [{},null,{...saved,share:"true"},{...saved,searchSeed:0},
    {...saved,active:[0,0]},{...saved,garden:{index:0,breeze:0,seed:1600000001}},
    {...saved,demo:{pilot:0,genes:[1]}},{...saved,prior:[{}]}]){
    assert.throws(()=>L.reopen(bad));
  }
});

test("the portable module makes the same decisions as the imported JSON",async()=>{
  const brain=E.brain(run.winner,run.skills,9);
  const payload=L.packet(brain);
  const roundtrip=L.unpack(JSON.parse(JSON.stringify(payload)));
  assert.deepEqual(F.fly(run.world,roundtrip.pilot,roundtrip.genes),run.winner.result);
  const program=await import("data:text/javascript;base64,"+Buffer.from(L.asModule(brain)).toString("base64"));
  assert.deepEqual(program.brain,payload);
  assert.deepEqual(brain.genes.map((n,i)=>program.decide(i)),brain.genes.map(n=>F.verbs[n]));
  for(const n of [-1,0.3,24,"2",NaN])assert.equal(program.decide(n),null);
  assert.throws(()=>L.unpack(brain));
  assert.throws(()=>L.unpack({...payload,brain:{...brain,pilot:-1}}));
  assert.throws(()=>L.asModule({...brain,genes:brain.genes.map(String)}));
});

test("relay never reuses a carrier or borrows a missing move",()=>{
  const brains=L.transfer(run), worlds=L.relayWorlds(run.world);
  const saved=L.crossing(brains,worlds,1);
  const swapped=L.crossing(brains,worlds,1,true,1);
  const isolated=L.crossing(brains,worlds,1,false,1);
  const practiced=L.crossing(brains,worlds,1,true,2);
  assert.deepEqual([saved.plan.carried,isolated.plan.carried,swapped.plan.carried,practiced.plan.carried],[1,1,2,3]);
  assert.equal(saved.runs.length+swapped.runs.length,0);
  assert.equal(practiced.runs.length,3);
  assert.ok(swapped.trials>0);
  for(const group of isolated.choices)assert.ok(group.every(c=>!c.move || c.donor===c.pilot));
  for(const state of [saved,swapped,isolated,practiced]) {
    assert.equal(new Set(state.plan.picks.map(c=>c.pilot)).size,3);
    assert.deepEqual(state.before,saved.plan);
    for(const [i,c] of state.plan.picks.entries()){
      assert.deepEqual(c.result,F.fly(worlds[i],c.pilot,c.genes));
      if(c.move) {
        assert.ok(brains[c.donor].skills.includes(c.move));
        const start=brains[c.pilot].genes.slice();
        start.splice(c.start,c.move.genes.length,...c.move.genes);
        assert.deepEqual(start,c.genes);
      }
    }
  }
  const depleted=L.crossing(brains.filter(b=>b.pilot!==1),worlds,1,true,1);
  assert.ok(depleted.choices.flat().every(c=>c.pilot!==1&&c.donor!==1));
  assert.throws(()=>L.crossing(brains.slice(1,3),worlds,1));
  assert.throws(()=>L.crossing(brains,[worlds[0]],1));
});

test("paired weather data uses identical, separate skies with no updates to training",()=>{
  const before=L.notebook(run);
  const measurement=L.measure(run,0),pairs=L.pairs(measurement);
  assert.equal(new Set(measurement.cases.map(c=>c.world.seed)).size,24);
  assert.ok(measurement.cases.some(c=>c.outcome==="loss"));
  for(const [i,{world,a,b}] of measurement.cases.entries()) {
    const pair=pairs.cases[i];
    assert.equal(pair.baseline.input,pair.candidate.input);
    assert.ok(world.seed>=1600000000);
    assert.deepEqual(a,F.fly(world,0,L.champion(run,0,0).genes));
    assert.deepEqual(b,F.fly(world,0,L.champion(run,0,9).genes));
    assert.equal(pair.baseline.checks.at(-1),a.success);
    assert.equal(pair.candidate.checks.at(-1),b.success);
  }
  assert.deepEqual(L.notebook(run),before);
  assert.deepEqual(L.measure(run,0),measurement);
  assert.match(L.pairs(L.measure(run,0,3)).candidate,/4/);
});
