/* Replay unchanged routes on matched gardens. Only the wind sign reaches the rule. */
(function () {
  "use strict";
  const node = typeof module !== "undefined" && module.exports;
  const F = node ? require("./grove-flight.js") : globalThis.GroveFlight;
  const L = node ? require("./grove-lab.js") : globalThis.GroveLab;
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

  const api = {trials, score, asModule};
  if (node) module.exports = api;
  else globalThis.GroveDispatch = api;
})();
