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
