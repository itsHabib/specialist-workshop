"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const vm = require("node:vm");
const F = require("../static/grove-flight.js");
const L = require("../static/grove-lab.js");
const D = require("../static/grove-dispatch.js");
const {sample} = require("../experiments/grove.cjs");

const run = sample();
const rule = {up:1, down:2};
const pair = D.trials(run);

test("the sample separates the two pilots, then keeps the same decision in stronger wind", () => {
  assert.deepEqual(pair.map(t => t.flights.filter(c => c.result.success).map(c => F.pilots[c.pilot].name)),
    [["Moss"], ["Lumi"]]);
  for (const [set, expected] of [["pair",[2,2,1,2,2]], ["check",[16,16,9,16,16]], ["storm",[6,16,6,6,6]]]) {
    const rows = D.trials(run, set);
    const s = D.score(rows, rule);
    assert.deepEqual([s.landed,s.total,s.fixed,s.directed,s.possible], expected);
    s.picks.forEach((c,i) => assert.equal(c, rows[i].flights[i % 2 ? 2 : 1]));
  }
  assert.equal(D.score(pair, {up:2,down:1}).landed, 0);
  assert.equal(D.score(pair, {up:1,down:1}).landed, 1);
});

test("paired winds preserve terrain and fresh seeds, active pilots, extra rock and saved commands", () => {
  const world = L.obstacle(F.world(2,6), 400, 180, 38);
  const subset = L.train({world, seed:1, active:[3,0]});
  const before = structuredClone(subset.champions);
  const weather = L.measure(subset,0).cases.map(t => t.world.seed);
  for (const set of ["pair","check","storm"]) {
    const rows = D.trials(subset, set);
    assert.equal(rows.length, set === "pair" ? 2 : 16);
    for (const [i,t] of rows.entries()) {
      const seed = set === "pair" ? 7 : 1200000000 + Math.floor(i/2);
      const breeze = (i % 2 ? 1 : -1) * (set === "storm" ? 2 : 1);
      assert.ok(seed !== world.seed && !weather.includes(seed));
      assert.equal(t.direction, breeze < 0 ? "up" : "down");
      assert.deepEqual(t.world, L.obstacle(F.world(2,seed,breeze), 400, 180, 38));
      assert.deepEqual(t.flights, before.map(c => ({...c, result:F.fly(t.world,c.pilot,c.genes)})));
    }
    assert.throws(() => D.score(rows, rule));
  }
  assert.deepEqual(subset.champions, before);
});

test("retrospective limits agree with exhaustive choices and can fall short of any available lander", () => {
  const active = [3,0,2];
  const world = L.obstacle(F.world(0,3),240,474,38);
  const rows = D.trials(L.train({world,seed:1,active}), "check");
  const s = D.score(rows, {up:0,down:2});
  const wins = (up,down) => rows.filter(t => t.flights.some(c =>
    c.pilot === (t.world.breeze < 0 ? up : down) && c.result.success)).length;
  assert.equal(s.landed, wins(0,2));
  assert.equal(s.fixed, Math.max(...active.map(p => wins(p,p))));
  assert.equal(s.directed, Math.max(...active.flatMap(p => active.map(q => wins(p,q)))));
  assert.equal(s.possible, rows.filter(t => t.flights.some(c => c.result.success)).length);
  assert.ok(s.directed < s.possible);
  assert.deepEqual(s.byPilot, active.map(pilot => {
    const total = wins(pilot,pilot);
    const up = rows.filter(t => t.direction === "up" && t.flights.find(c => c.pilot === pilot).result.success).length;
    return {pilot,up,down:total-up,total};
  }));
});

test("browser and standalone exports select by sign alone and reject invalid inputs", async () => {
  const browser = {GroveFlight:F, GroveLab:L};
  vm.runInNewContext(fs.readFileSync(require.resolve("../static/grove-dispatch.js"),"utf8"), browser);
  const api = browser.GroveDispatch;
  assert.equal(JSON.stringify(api.score(api.trials(run),rule)), JSON.stringify(D.score(pair,rule)));
  for (const choice of [rule, {up:0,down:0}, {up:3,down:1}]) {
    const source = api.asModule(choice);
    const program = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));
    assert.deepEqual(program.pilots, ["Pip","Moss","Lumi","Ember"]);
    for (const breeze of [-2,-1,1,2]) assert.equal(program.choose(breeze), breeze < 0 ? choice.up : choice.down);
    for (const bad of [0,-3,3,0.5,"1",null,NaN]) assert.throws(() => program.choose(bad));
  }
  for (const up of [-1,4,1.5,"0",NaN,"0; return 1",undefined]) {
    assert.throws(() => D.asModule({up,down:1}));
    assert.throws(() => D.score(pair,{up:0,down:up}));
  }
  assert.throws(() => D.trials(run,"unknown"));
  assert.throws(() => D.score([],rule));
  assert.throws(() => D.score([pair[0],{...pair[1], flights:pair[1].flights.slice(1)}],rule));
});

test("one solo practice stays on the original map and the exported plans reproduce each flight", async () => {
  const before = JSON.stringify(L.notebook(run));
  const drill = D.practice(run,rule,"down");
  assert.equal(JSON.stringify(L.notebook(run)),before);
  assert.deepEqual(drill.world,F.world(0,1,2));
  const independent=L.train({world:drill.world,active:[2],share:false,seed:1,
    prior:[L.transfer(run).find(b=>b.pilot===2)]});
  assert.deepEqual(drill.replacement,independent.winner);
  assert.deepEqual(drill.landings,independent.generations.map(g=>g.landed));
  const original=[D.trials(run,"check"),D.trials(run,"storm")];
  for(const [choice,counts] of [["keep",[16,6]],["always",[12,11]],["strong",[16,11]]]){
    const source=D.planModule(run,rule,drill,choice);
    const program=await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
    for(const [i,newRows] of [drill.light,drill.strong].entries()){
      const rows=choice==="always" || (i===1&&choice==="strong") ? newRows : original[i];
      const s=D.score(rows,rule);
      assert.equal(s.landed,counts[i]);
      rows.forEach(({world:w},idx)=>{
        const {pilot,genes}=program.decide(w.breeze);
        assert.equal(pilot,s.picks[idx].pilot);
        assert.deepEqual(F.fly(w,pilot,genes),s.picks[idx].result);
        genes.fill(99);
        assert.deepEqual(program.decide(w.breeze).genes,s.picks[idx].genes);
      });
    }
    assert.throws(()=>program.decide(0));
  }
  assert.throws(()=>D.planModule(run,rule,drill,"bogus"));
  assert.throws(()=>D.practice(run,rule,"light"));
  const garden=L.obstacle(F.world(1,7),478,127,56);
  const partial=L.train({world:garden,seed:22,active:[3,1],share:false});
  const second=D.practice(partial,{up:3,down:3},"up");
  assert.deepEqual(second.world,L.obstacle(F.world(1,7,-2),478,127,56));
  assert.throws(()=>D.practice(partial,{up:0,down:1},"up"));
  for(const r of second.strong)assert.deepEqual(r.flights.find(f=>f.pilot===1).genes,L.champion(partial,1).genes);
});

test("training one direction never erases the same flyer's route in the opposite wind", async () => {
  for (const direction of ["down","up"]) {
    const choice = {up:1,down:1};
    const drill = D.practice(run,choice,direction);
    const before = L.champion(run,1);
    if(direction==="down") {
      assert.equal(drill.strongScore.landed,11);
      assert.equal(drill.strongScore.byPilot.find(r=>r.pilot===1).up,6);
      assert.equal(drill.strongScore.byPilot.find(r=>r.pilot===1).down,5);
    }
    for (const mode of ["keep","always","strong"]) {
      const source = D.planModule(run,choice,drill,mode);
      const program = await import("data:text/javascript;base64,"+Buffer.from(source).toString("base64"));
      for (const row of [...drill.light, ...drill.strong]) {
        const w = row.world;
        const trained = row.direction===direction;
        const candidate = row.flights.find(c=>c.pilot===1);
        assert.deepEqual(candidate.genes,trained?drill.replacement.genes:before.genes);
        const {pilot,genes} = program.decide(w.breeze);
        const active = mode==="always" || (mode==="strong" && Math.abs(w.breeze)===2);
        assert.equal(pilot,1);
        assert.deepEqual(genes,active?candidate.genes:before.genes);
        assert.deepEqual(F.fly(w,pilot,genes),active?candidate.result:F.fly(w,1,before.genes));
      }
    }
  }
});

test("the practice preview replays the original terrain with the two real programs", () => {
  const drill = D.practice(run,rule,"down");
  assert.deepEqual(drill.home.map(r=>r.flights.map(c=>c.result.stop)),[["landed","miss"],["miss","landed"]]);
  drill.home.forEach(({world,flights},i)=>{
    assert.deepEqual(world,F.world(0,1,i+1));
    assert.deepEqual(flights.map(c=>c.genes),[L.champion(run,2).genes,drill.replacement.genes]);
    for (const c of flights) assert.deepEqual(c.result,F.fly(world,c.pilot,c.genes));
  });
  assert.throws(()=>D.planModule(run,rule,{...drill,direction:"up"},"strong"));
});
