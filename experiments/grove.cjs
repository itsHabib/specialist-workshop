#!/usr/bin/env node
"use strict";

// Recreate a browser experiment locally. stdout is one JSON document.
const fs = require("node:fs");
const F = require("../static/grove-flight.js");
const L = require("../static/grove-lab.js");

function sample() {
  const world = F.world();
  return L.train({world, seed:1, active:[0,1,2,3],
    demo:{pilot:0, genes:F.teach(world,0,L.practiceStroke(0))}});
}

function report(run) {
  const name = c => F.pilots[c.pilot].name;
  const c = L.discoveries(run)[0];
  const q = c && L.contrast(run,c);
  const measurement = L.measure(run,run.winner.pilot);
  const weather = measurement.cases.reduce((counts,t)=>{
    counts[t.outcome]++;
    return counts;
  }, {gain:0,loss:0,both:0,neither:0});
  let relay = null;
  if(run.champions.length>=3) {
    const result = L.crossing(L.transfer(run),L.relayWorlds(run.world),run.options.seed,run.options.share,2);
    relay = [result.before,result.swapped,result.plan].map((plan,i)=>({
      phase:["saved","one move","practice"][i], carried:plan.carried,
      assignments:plan.picks.map(t=>({pilot:name(t),stop:t.result.stop,moveFrom:F.pilots[t.donor]?.name}))
    }));
  }
  return {
    garden:L.notebook(run).garden, searchSeed:run.options.seed, sharing:run.options.share,
    flights:run.list.length, landingsPer100:run.generations.map(g=>g.landed),
    winner:name(run.winner), moves:L.newMoves(run,9).length, helpfulTrades:run.exchanges.length,
    discovery:q?{
      flight:Number(c.id.slice(1))+1, pilot:name(c), teacher:F.pilots[c.teacher]?.name,
      changes:q.changed.map(i=>({beat:i+1,from:F.verbs[q.before.genes[i]],to:F.verbs[c.genes[i]],
        fromLesson:q.taught.includes(i)})),
      without:q.before.result.stop, with:c.result.stop
    }:null,
    weather, relay
  };
}

function main(argv) {
  const usage = "node experiments/grove.cjs [Grove-experiment.json] [--pairs]";
  if(argv.includes("--help"))return console.log(usage);
  const inputs = argv.filter(arg=>arg!=="--pairs");
  if(inputs.length>1)throw new Error(usage);
  const run = inputs.length?L.reopen(JSON.parse(fs.readFileSync(inputs[0],"utf8"))):sample();
  const data = argv.includes("--pairs")?L.pairs(L.measure(run,run.winner.pilot)):report(run);
  console.log(JSON.stringify(data,null,2));
}
if(require.main===module)main(process.argv.slice(2));
module.exports={sample, report};
