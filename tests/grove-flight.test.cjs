"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {runInNewContext} = require("node:vm");
const {beats, verbs, pilots, world, fly, teach} = require("../static/grove-flight.js");

const repeat = command => Array(beats).fill(verbs.indexOf(command));
const openSky = () => ({...world(), from: [110,300], to: [890,300], rocks: [], gusts: []});
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} differs from ${b}`);

test("the classic script and Node replay the same saved flight without mutating it", () => {
  const browser = {};
  runInNewContext(readFileSync(require.resolve("../static/grove-flight.js"), "utf8"), browser);
  assert.equal(beats, 24);
  assert.deepEqual(verbs, ["Glide", "Climb", "Dive", "Level", "Aim"]);
  assert.deepEqual(pilots.map(p => p.id), ["pip", "moss", "lumi", "ember"]);
  const w = world(3, 2147483647, -2);
  const genes = teach(w, 2, [[410,283], [675,420]]);
  const saved = JSON.stringify([w, genes]);
  const replay = browser.GroveFlight.fly(browser.GroveFlight.world(3, 2147483647, -2), 2, genes);
  const result = fly(w, 2, genes);
  assert.deepEqual(result, JSON.parse(JSON.stringify(replay)));
  assert.equal(JSON.stringify([w, genes]), saved);
  assert.deepEqual(result, fly(JSON.parse(saved)[0], 2, Uint8Array.from(genes)));
  assert.notDeepEqual(w.rocks, world(3).rocks);
  assert.notDeepEqual(w.gusts, world(3).gusts);
  assert.deepEqual({...w, breeze: 1}, world(3, w.seed, 1));
});

test("a straight lesson crashes while two sparse gestures teach opposite routes", () => {
  const w = world();
  const direct = fly(w, 0, teach(w, 0, [w.from, w.to]));
  assert.equal(direct.stop, "rock");
  assert.equal(direct.rockIndex, 0);
  const high = teach(w, 0, [[500,140]]);
  const low = teach(w, 0, [[500,410]]);
  assert.deepEqual(high, teach(w, 0, [w.to, [500,220], [500,140], w.from]));
  assert.equal(high.length, beats);
  const over = fly(w, 0, high), under = fly(w, 0, low);
  assert.ok(over.success && under.success);
  assert.ok(over.path[12][1] < w.rocks[0].y - w.rocks[0].r);
  assert.ok(under.path[12][1] > w.rocks[0].y + w.rocks[0].r);
  assert.ok(over.score > direct.score && under.score > direct.score);
  // The same commands fail for Pip in a downdraft, but Moss resists it.
  assert.equal(fly(world(0, 1, 2), 0, high).stop, "rock");
  assert.ok(fly(world(0, 1, 2), 1, high).success);
});

test("all four pilots can learn each authored route in every breeze", () => {
  const routes = [
    [[500,140]],
    [[370,198], [510,291], [653,350], [752,304]],
    [[300,340], [500,250], [700,337]],
    [[343,283], [486,283], [669,427]]
  ];
  for (const [index, points] of routes.entries()) {
    for (const pilot of pilots.keys()) {
      assert.equal(fly(world(index), pilot, repeat("Glide")).stop, "rock");
      assert.equal(fly(world(index), pilot, repeat("Aim")).stop, "rock");
      for (let breeze = -2; breeze <= 2; breeze++) {
        const w = world(index, 1, breeze);
        const r = fly(w, pilot, teach(w, pilot, points));
        assert.equal(r.stop, "landed", JSON.stringify({index, pilot, breeze}));
        assert.ok(r.success && r.gap <= w.radius && r.score > 800);
        assert.equal(r.path.length, beats + 1);
        assert.equal(r.time, r.times.at(-1));
        assert.deepEqual(r.path[0], w.from);
        for (let i = 1; i <= beats; i++) {
          assert.equal(r.path[i][0], 110 + i * 32.5);
          assert.ok(Math.abs(r.path[i][1] - r.path[i-1][1]) <= 31 + 1e-9);
          assert.ok(r.times[i] > r.times[i-1]);
        }
      }
    }
  }
});

test("contact between beats ends a flight at the nearest rock, even at a tangent", () => {
  const w = openSky();
  const level = repeat("Level");
  const free = fly(w, 0, level);
  w.rocks.push({x: 133, y: 300, r: 2}, {x: 126.25, y: 300, r: 3});
  const hit = fly(w, 0, level);
  assert.equal(hit.rockIndex, 1);
  assert.deepEqual(hit.path, [w.from, [123.25,300]]);
  close(hit.time, free.times[1] * 13.25 / 32.5);
  close(hit.energy, free.energy * 13.25 / 780);
  w.rocks[1].y = 303;
  assert.deepEqual(fly(w, 0, level).path.at(-1), [126.25,300]);
  w.rocks[1].y += 0.01;
  assert.deepEqual(fly(w, 0, level).path.at(-1), [131,300]);
});

test("momentum, gusts, edges, landing costs and near misses all affect the outcome", () => {
  const w = openSky();
  const level = fly(w, 0, repeat("Level")), aim = fly(w, 0, repeat("Aim"));
  const miss = fly(w, 0, repeat("Glide"));
  const near = fly({...w, to: [890,320]}, 0, repeat("Glide"));
  assert.ok(level.success && aim.success && level.energy < aim.energy && level.score > aim.score);
  assert.equal(miss.stop, "miss");
  assert.equal(near.stop, "miss");
  assert.ok(aim.score > near.score && near.score > miss.score && near.gap < miss.gap);
  const arc = repeat("Glide");
  arc[0] = verbs.indexOf("Climb");
  const [, first, next] = fly(w, 0, arc).path;
  assert.ok(next[1] < first[1] && first[1] < w.from[1]);
  for (const [action, limit] of [["Climb", 40], ["Dive", 540]]) {
    const crash = fly(w, 0, repeat(action));
    assert.equal(crash.stop, "edge");
    close(crash.path.at(-1)[1], limit);
    assert.ok(crash.time < level.time && crash.score < miss.score);
  }
  w.gusts.push({x: 110, y: 300, rx: 20, ry: 30, power: 10});
  const winds = pilots.map((_, i) => fly(w, i, repeat("Level")).path[1][1] - 300);
  assert.deepEqual(winds, [10, 5.5, 12, 10.5]);
});

test("rejects malformed worlds, gestures and commands even after the likely crash", () => {
  for (const args of [[4], [0, 0], [1, 2147483648], [0, 1, 3]]) {
    assert.throws(() => world(...args), RangeError);
  }
  const w = world(), genes = repeat("Aim");
  assert.throws(() => fly(w, -1, genes), RangeError);
  assert.throws(() => fly({...w, gusts: [{...w.gusts[0], rx: 0}]}, 0, genes), TypeError);
  assert.throws(() => teach(w, 0, [[500, NaN]]), TypeError);
  assert.throws(() => fly(w, 0, genes.slice(1)), TypeError);
  assert.throws(() => fly(w, 0, Array(beats)), RangeError);
  genes[beats - 1] = 5;
  assert.throws(() => fly(w, 0, genes), RangeError);
});
