# Grove

A flock needs to reach a golden flower across a windy gap. Draw a route for one flyer. Watch the others try, borrow and combine moves. Then drop a rock across their best route. Which flyers can still land without another lesson?

## Open the garden

From the repository root, make a single file and open it in a browser. The export needs Python and the repository files. Playing it needs only the browser. Grove makes no model calls or network requests.

```sh
python3 -m workshop grove --out Grove.html
```

The local Workshop app also serves [Grove](http://127.0.0.1:8787/grove). Start it with `python3 -m uvicorn workshop.app:app --host 127.0.0.1 --port 8787` after installing the Workshop requirements.

Drag through the sky or tap a waypoint. The route starts at the nest. A flyer's center must miss every rock and finish inside the flower. The chevrons mark gusts. The target icon reveals the exact boundaries. **Manage** lets you rest flyers or turn off sharing.

## Try the sample

In Sunbell Vale, leave the initial settings and choose **Try a sample route**. You can skip straight to **Results**. These are reproducible observations for seed 1.

1. Choose **Watch the rescue**. Pip passed two commands from the lesson to Lumi. Beat 17 was already **Aim**. On beat 18, **Glide** replaced **Level**. Glide kept Lumi climbing while Level slowed the climb. Switch between **Without** and **With change**. The distance from the flower’s center fell from 47.7 to 33.3, just inside the radius of 34. This saved one flight. Lumi had already landed 23 times.
2. **Inspect flight 274** and select beat 18 to trace the command to flight 1. Try another command, or teach a new version. Compare [flight 274](http://127.0.0.1:8787/grove#flight-274), which no later flight used as a parent, with [flight 189](http://127.0.0.1:8787/grove#flight-189), Ember’s first landing. Opening the page with `#flight-N` replays that numbered flight from the sample. On the results page, **Fly all 1,000** overlays the ten generations as one replay.
3. Choose **Drop a rock**. Place it on the winning route and release the flock. Practice and then restore the original garden to compare. You can position the rock with arrow keys while the sky has focus.
4. **Run the relay**. The light has to cross three gardens in order. Each carrier can fly once. Check the table to see why a single versatile flyer cannot solve the relay alone. Test the same course with a teammate resting, or switch off sharing under **Team**.
5. **Change the weather**. The best early route for Pip lands in 11 of the 24 test skies. The later one lands in seven. Look at a red loss to see the paths diverge. Improving the score on one garden can make a route more fragile.

For keyboard play, focus the sky and press Enter for a sample. Use Space to pause or play, or arrow keys on the time slider. **Field guide** includes a reduced motion setting. Sound is optional.

## The broken windsock

Two trips need pollen. The launcher sees the same wind strength twice. Can it pick a flyer for both trips? Open [the challenge](http://127.0.0.1:8787/grove#windsock) or choose **Try the broken windsock with a sample flock** below the garden. You can also take your own flock into the challenge from Results with at least two active flyers.

Choose a flyer and scrub both trips together. The flight log shows what every available route did on each trip. Once the windsock shows direction, choose a flyer for rising air and one for sinking air. Predict how your rule will do in eight other gardens before testing it. Then double the steady wind. The local gusts, terrain and routes stay fixed within each comparison. Revising a rule keeps the current log in view and replays that test. A flock you train yourself may already have one route that works both ways, or none that can land.

The log gives three limits for these trips. The best single flyer has the highest row total. The best rule using direction adds the highest value in each column. The last count includes each trip where at least one flyer could land. Computing that last number requires seeing all the outcomes. The launcher cannot see them.

Give one flyer 1,000 solo practice flights in strong wind on the **original training map**. Only that flyer’s saved route and moves go into practice. Replay the old and new routes at home under both wind strengths. The windsock now supplies direction and strength. In the direction you practiced, try keeping the old route, replacing it at both strengths or switching only in strong wind. The other direction always keeps its route, even when the same flyer handles both.

The three plans replay the same 32 trips you just saw. The pair uses garden 6 (7 if you trained on 6). The other eight use seeds 1200000000 through 1200000007. None of those eight enter training or the separate 24-sky test. Once you’ve inspected the results, use fresh gardens for an independent check.

**Save rule** exports a JavaScript module that chooses the pilot by wind direction. **Save my flight plan** also includes the exact 24 commands for each of the four wind readings. To replay your plan, put the downloaded file in the repository root and run this example with Node. Negative numbers mean rising air. Magnitude 2 means strong wind.

```sh
node --input-type=module <<'JS'
import F from './static/grove-flight.js'
import { decide, pilots } from './Grove-flight-plan.mjs'
for (const breeze of [-2, -1, 1, 2]) {
  const { pilot, genes } = decide(breeze)
  const result = F.fly(F.world(0, 81, breeze), pilot, genes)
  console.log(breeze, pilots[pilot], result.stop)
}
JS
```

## What learns

A gesture is fitted to 24 commands with the same motion model used in flight. A drawing can crash. The launch, acceleration, momentum, energy, gusts and collision rules are programmed. Pip turns quickly, Moss resists wind, Lumi spends less on climbs and Ember dives quickly. The five available actions are Glide, Climb, Dive, Level and Aim. Only Aim steers toward the current target. It cannot see rocks.

The search creates 100 flight programs per generation, spread across the active flyers. A demonstration seeds one slot. An imported route can seed a separate slot. The remaining first flights explore. Each subsequent generation changes commands, copies stretches or reuses tested moves. Selection favors landings first, then spends points on energy, flight time and distance from the center. A miss earns points for progress and proximity. Replays use the recorded times and stop on actual contact.

A three-command change can enter the library if it improves on the same flyer’s parent. Two known moves can form a six- or twelve-command move under the same rule. Both halves must change the parent and the whole move has to run. Each flyer keeps at most one new move per length per generation. A helpful exchange must also beat the route with just the borrowed portion removed. For a combination this preserves the local half. The comparison is a diagnostic replay outside the 1,000 search attempts.

The relay planner tries all distinct carrier assignments on the revealed gardens. It favors consecutive landings, then total landings, then points. **Saved** scouts each course using unchanged routes. **One move** also tries replacing one stretch at each possible position with a saved move, skipping duplicate routes. **Practice** spends 1,000 new attempts per garden, in order, and keeps the best available choices. The planner can use the scouting outcomes. Successful relay planning measures adaptation to those gardens.

The weather test asks a different question. It selects two routes for the same flyer before running them in 24 fixed, separate skies. Eight have only local gusts, eight add lift and eight add downward wind. Test outcomes never feed the learner. Reopening the same checks repeats the same cases. Use these cases for inspection. A benchmark claim would require a separate sealed evaluation.

## Take the evidence with you

The page keeps its state in memory. Save before closing it. **Open file** accepts validated JSON only.

- **Save brain** keeps one flyer’s commands and up to four reusable moves with their component moves. Reopen the JSON to test a route immediately or practice in another garden. The optional standalone JavaScript module exports `pilot`, `genes`, `brain` and `decide(beat)`. The latter returns a command name for a zero-based beat. The host supplies the motion rules.
- **Save experiment** records the garden, search seed, crew, sharing choice, saved brains and fitted demonstration. Opening it recomputes all 1,000 attempts with this version of Grove. It omits pointer samples and any previous run behind an imported brain.
- **Download paired data** exports the selected flyer's first and final routes on the 24 test skies for Workshop’s [comparison lab](INTERACTIVE-LABS.md). From the folder containing that file, run the following with the Workshop package on your Python path.

```sh
python3 -m decision_workshop lab compare Grove-pairs.json --out comparison
```

Open `comparison/index.html` to examine individual wins and losses. To reproduce the sample at the command line or inspect a saved run, use Node.js from the repository root.

```sh
node experiments/grove.cjs
node experiments/grove.cjs Grove-experiment.json
node experiments/grove.cjs --pairs > Grove-pairs.json
node --test tests/grove-*.test.cjs
python3 -m pytest -q tests/test_grove.py
```

The simulation, learner, analysis and illustration are separate scripts in `static/grove-*.js`. The browser and the command line use the same flight, learning and analysis code.

For the optional end-to-end checks, make Playwright and its browser engines available to Node. Run `node scripts/grove-browser.cjs Grove.html` and repeat with `--webkit`. To use a local Chrome installation, set `GROVE_CHROME_CHANNEL=chrome`. The script can also take `http://127.0.0.1:8787/grove` in place of the file.
