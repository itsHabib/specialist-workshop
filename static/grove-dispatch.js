/* Replay unchanged routes on matched gardens. Only the wind sign reaches the rule. */
(function () {
  "use strict";
  const node = typeof module !== "undefined" && module.exports;
  const F = node ? require("./grove-flight.js") : globalThis.GroveFlight;
  const L = node ? require("./grove-lab.js") : globalThis.GroveLab;
  const E = node ? require("./grove-evolve.js") : globalThis.GroveEvolve;
  const valid = p => Number.isInteger(p) && p >= 0 && p < F.pilots.length;

  function trials(run, set = "pair") {
    if (!["pair", "check", "storm"].includes(set)) throw new RangeError("Unknown wind test");
    const {index, seed, custom} = run.world;
    const seeds = set === "pair" ? [seed === 6 ? 7 : 6] : Array.from({length:8}, (_,i) => 1200000000 + i);
    if (seeds.includes(seed)) throw new RangeError("Training garden overlaps the wind test");
    const strength = set === "storm" ? 2 : 1;
    return seeds.flatMap(n => [-strength, strength].map(breeze => {
      const base = F.world(index, n, breeze);
      const world = custom ? L.obstacle(base, custom.x, custom.y, custom.r) : base;
      return {world, direction:breeze < 0 ? "up" : "down", flights:L.challenge(run, world)};
    }));
  }

  function readRule({up, down}) {
    if (!valid(up) || !valid(down)) throw new RangeError("Choose a pilot for each wind direction");
    return {up, down};
  }

  function score(rows, rule) {
    const choice = readRule(rule);
    const crew = rows[0]?.flights.map(c => c.pilot) || [];
    if (!crew.every(valid) || new Set(crew).size !== crew.length ||
        !crew.includes(choice.up) || !crew.includes(choice.down)) throw new RangeError("Invalid pilot roster");
    const byPilot = crew.map(pilot => ({pilot, up:0, down:0, total:0}));
    const picks = [];
    let possible = 0;
    for (const {direction, flights} of rows) {
      if (direction !== "up" && direction !== "down") throw new RangeError("Unknown wind direction");
      const selected = choice[direction];
      const results = new Map(flights.map(c => [c.pilot, c]));
      if (flights.length !== crew.length || crew.some(p => !results.has(p)))
        throw new RangeError("Pilot roster changed between skies");
      picks.push(results.get(selected));
      for (const counts of byPilot) {
        if (results.get(counts.pilot).result.success) {
          counts[direction]++;
          counts.total++;
        }
      }
      if (flights.some(c => c.result.success)) possible++;
    }
    // These retrospective bounds never participate in selecting a flight.
    const best = key => Math.max(...byPilot.map(c => c[key]));
    return {landed:picks.filter(c => c.result.success).length, total:rows.length, picks,
      fixed:best("total"), directed:best("up") + best("down"), possible, byPilot};
  }

  function asModule(rule) {
    const {up, down} = readRule(rule);
    return [
      "export const pilots = " + JSON.stringify(F.pilots.map(p => p.name)) + ";",
      "export function choose(breeze) {",
      '  if (![-2, -1, 1, 2].includes(breeze)) throw new RangeError("Expected breeze -2, -1, 1 or 2");',
      "  return breeze < 0 ? " + up + " : " + down + ";",
      "}",
      ""
    ].join("\n");
  }

  // One pilot practises alone on the original map. Only the operator's choice
  // of wind crosses this boundary. No evaluation map or flight enters training.
  function practice(run, rule, direction) {
    if (direction !== "up" && direction !== "down") throw new RangeError("Choose rising or sinking air");
    const pilot = readRule(rule)[direction];
    const {index, seed, custom} = run.world;
    const base = F.world(index, seed, direction === "up" ? -2 : 2);
    const world = custom ? L.obstacle(base, custom.x, custom.y, custom.r) : base;
    const brains = L.transfer(run);
    if (![rule.up, rule.down].every(id => brains.some(b => b.pilot === id)))
      throw new RangeError("Invalid pilot roster");
    const solo = L.train({world, seed:run.options.seed, active:[pilot], share:false,
      prior:brains.filter(b => b.pilot === pilot)});
    const replacement = solo.winner;
    const changed = {world:run.world, champions:run.champions.map(c => c.pilot === pilot ? replacement : c)};
    const light = trials(changed,"check"), strong = trials(changed,"storm");
    return {pilot, direction, world, replacement, landings:solo.generations.map(g => g.landed),
      light, strong, lightScore:score(light,rule), strongScore:score(strong,rule)};
  }

  // Export only validated numeric data. decide() returns a fresh command list
  // for a host that supplies its own copy of GroveFlight.fly().
  function planModule(run, rule, drill, rollout) {
    if (!["keep","strong","always"].includes(rollout)) throw new RangeError("Choose a rollout");
    const prefix = asModule(rule);
    const original = L.transfer(run);
    const next = E.validateBrain({...drill.replacement,skills:[]});
    if (![rule.up, rule.down].includes(next.pilot)) throw new RangeError("Unexpected replacement");
    const data = {};
    for (const wind of [-2,-1,1,2]) {
      const pilot = wind < 0 ? rule.up : rule.down;
      const prior = original.find(b => b.pilot === pilot);
      if (!prior) throw new RangeError("Invalid pilot roster");
      const use = rollout === "always" || (rollout === "strong" && Math.abs(wind) === 2);
      data[wind] = use && next.pilot === pilot ? next.genes : prior.genes;
    }
    return prefix + [
      "// Negative wind rises. Positive wind sinks. Magnitude 2 is strong.",
      "const routes = " + JSON.stringify(data) + ";",
      "export function decide(breeze) {",
      "  return { pilot: choose(breeze), genes: routes[breeze].slice() };",
      "}",
      ""
    ].join("\n");
  }

  const api = {trials, score, asModule, practice, planModule};
  if (node) module.exports = api;
  else globalThis.GroveDispatch = api;
})();
