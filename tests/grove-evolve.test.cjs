"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const vm = require("node:vm");
const {evolve, brain, validateBrain} = require("../static/grove-evolve.js");

// A different task from the garden. A pilot tries to reproduce a rhythm.
// A correct beat earns two points and the preceding note earns one.
function evaluate(pilot, genes) {
  let score = 0;
  const path = [[0, 0]];
  for (const [i, action] of genes.entries()) {
    const wanted = (i * 3 + pilot) % 5;
    score += action === wanted ? 2 : (action + 1) % 5 === wanted ? 1 : 0;
    path.push([i + 1, score]);
  }
  return {score, path, success:score >= 20};
}

const births = run => run.generations.flatMap(g => g.candidates);
const demo = {pilot:1, genes:Array(24).fill(2)};
const sample = evolve({seed:2, evaluate});

test("budget is real, pilots remain separate, champions retain their actual birth", () => {
  const active = [3, 1, 2];
  let calls = 0;
  const run = evolve({seed:36, active, demo, evaluate(p, genes) {
    calls++;
    return evaluate(p, genes);
  }});
  assert.equal(calls, 1000);
  assert.equal(run.generations.length, 10);
  const best = new Map();
  for (const [index, generation] of run.generations.entries()) {
    assert.equal(generation.index, index);
    assert.deepEqual(active.map(p => generation.candidates.filter(c => c.pilot === p).length), [34,33,33]);
    for (const c of generation.candidates) {
      assert.equal(c.generation, index);
      assert.equal(c.genes.length, 24);
      assert.ok(c.genes.every(n => Number.isInteger(n) && n >= 0 && n < 5));
      assert.deepEqual(c.result, evaluate(c.pilot, c.genes));
      if (!best.has(c.pilot) || best.get(c.pilot).result.score < c.result.score) best.set(c.pilot, c);
    }
    assert.deepEqual(generation.champions, active.map(p => best.get(p)));
  }
  assert.deepEqual(run.champions, run.generations[9].champions);
  for (const [i, c] of sample.champions.entries()) {
    assert.ok(c.result.score > sample.generations[0].champions[i].result.score);
  }
});

test("replay across Node and a standalone classic script, including the population history", () => {
  const browser = {};
  vm.runInNewContext(fs.readFileSync(require.resolve("../static/grove-evolve.js"), "utf8"), browser);
  const run = browser.GroveEvolve.evolve({seed:2, evaluate});
  assert.equal(JSON.stringify(run), JSON.stringify(sample));
  assert.notDeepEqual(run.generations[0].candidates[0].genes.slice().join(""),
    evolve({seed:3, evaluate}).generations[0].candidates[0].genes.join(""));
});

test("a drawing teaches one pilot; disabling sharing isolates all other histories", () => {
  const options = {seed:17, share:false, evaluate};
  const taught = births(evolve({...options, demo}));
  const independent = births(evolve(options));
  assert.equal(taught.filter(c => c.source === "demo").length, 1);
  const founder = taught.find(c => c.source === "demo");
  assert.deepEqual(founder.genes, demo.genes);
  assert.equal(founder.pilot, demo.pilot);
  assert.ok(taught.some(c => c.parents.includes(founder.id)));
  const history = new Map(taught.map(c => [c.id, c]));
  for (const [i, c] of taught.entries()) {
    if (c.pilot !== demo.pilot || c.generation === 0 && c.id !== founder.id) {
      assert.deepEqual(c.genes, independent[i].genes);
    }
    assert.equal(c.teacher, null);
    assert.ok(c.parents.every(id => history.get(id).pilot === c.pilot));
  }
});

test("all named skills have an improving matched intervention and traceable, reused parts", () => {
  const candidates = births(sample);
  const history = new Map(candidates.map(c => [c.id, c]));
  const library = new Map(sample.skills.map(s => [s.id, s]));
  assert.equal(history.size, 1000);
  assert.equal(library.size, sample.skills.length);
  for (const c of candidates) {
    assert.ok(c.parents.every(id => history.get(id).generation < c.generation));
    if (c.teacher !== null) {
      assert.notEqual(c.teacher, c.pilot);
      assert.ok(c.parents.some(id => history.get(id).pilot === c.teacher));
    }
    assert.deepEqual(c.skillIds, c.uses.map(u => u.id));
    for (const {id, start} of c.uses) {
      const s = library.get(id);
      assert.ok(s.generation < c.generation);
      assert.deepEqual(c.genes.slice(start, start + s.genes.length), s.genes);
    }
  }
  for (const s of sample.skills) {
    const birth = history.get(s.candidateId);
    const parent = history.get(birth.parents[0]);
    assert.equal(parent.pilot, s.pilot);
    assert.equal(birth.pilot, s.pilot);
    assert.equal(birth.generation, s.generation);
    assert.equal(s.gain, birth.result.score - parent.result.score);
    assert.ok(s.gain > 0);
    const reconstructed = parent.genes.slice();
    reconstructed.splice(s.start, s.genes.length, ...s.genes);
    assert.deepEqual(reconstructed, birth.genes);
    assert.deepEqual(s.parts, birth.skillIds);
    if (s.genes.length > 3) {
      assert.equal(s.parts.length, 2);
      assert.deepEqual(s.parts.flatMap(id => library.get(id).genes), s.genes);
    }
  }
  assert.ok(candidates.some(c => c.skillIds.some(id => library.get(id).genes.length === 12)));
  assert.ok(candidates.some(c => c.teacher !== null && c.skillIds.length &&
    c.result.score > history.get(c.parents[0]).result.score));
});

test("a flat score earns no discoveries, and interrupted grafts are not credited as executed", () => {
  const flat = evolve({seed:4, evaluate:(p,g) => ({...evaluate(p,g), score:2})});
  assert.deepEqual(flat.skills, []);
  const prior = [brain(sample.champions[0], sample.skills, 9)];
  const interrupted = evolve({seed:2, active:[0], prior,
    evaluate:(_p, g) => ({score:g[0], path:[0, 1, 2, 3], stop:"rock", success:false})});
  assert.ok(births(interrupted).some(c => c.placements.length));
  assert.ok(births(interrupted).every(c => c.skillIds.length === 0));
  assert.ok(interrupted.skills.every(s => s.generation === -1));
});

test("transfer re-evaluates founders, remaps imports, and bounds repeated exports", () => {
  let run = sample;
  const early = brain(run.generations[0].champions[0], run.skills);
  assert.deepEqual(early.skills, []);
  for (let seed = 1; seed <= 6; seed++) {
    const prior = run.champions.map(c => brain(c, run.skills, 9));
    assert.ok(prior.every(b => b.skills.length <= 28));
    run = evolve({seed, prior, evaluate:(p, g) => evaluate((p + seed) % 4, g)});
    const founders = run.generations[0].candidates.filter(c => c.source === "prior");
    assert.deepEqual(founders.map(c => c.genes), prior.map(b => b.genes));
    for (const c of founders) assert.deepEqual(c.result, evaluate((c.pilot + seed) % 4, c.genes));
    const imported = run.skills.filter(s => s.generation === -1);
    assert.equal(imported.length, prior.flatMap(b => b.skills).length);
    assert.equal(new Set(run.skills.map(s => s.id)).size, run.skills.length);
    assert.ok(births(run).some(c => c.skillIds.some(id => imported.some(s => s.id === id))));
  }
});

test("reject malformed input, unsafe IDs, missing children, cycles, and nonfinite outcomes", () => {
  const b = brain(sample.champions[0], sample.skills, 9);
  assert.deepEqual(validateBrain({...b, unused:"ignored"}), b);
  const invalid = mutate => {
    const copy = structuredClone(b);
    mutate(copy);
    assert.throws(() => validateBrain(copy), TypeError);
  };
  invalid(x => x.skills.push(x.skills[0]));
  invalid(x => x.skills = Array(29).fill(x.skills[0]));
  invalid(x => x.skills[0].id = "__proto__");
  invalid(x => x.skills[0].genes[1] = 9);
  invalid(x => x.skills[0].gain = NaN);
  invalid(x => {const s = x.skills.find(s => s.parts.length); s.parts[0] = s.id;});
  invalid(x => x.skills.find(s => s.parts.length).parts[1] = "s999");
  invalid(x => x.genes = Array(24));
  for (const opts of [{seed:0}, {active:[]}, {active:[0,0]}, {active:[4]}, {prior:[b,b]},
    {active:[1],prior:[b]}, {active:[0],demo}, {evaluate:() => ({score:Infinity})}]) {
    assert.throws(() => evolve({seed:1, evaluate, ...opts}), TypeError);
  }
});
