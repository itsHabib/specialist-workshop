# Can a later clue teach an earlier decision?

A moving point just started to rise. Will it finish above its starting height? You need to call it now. An early false alarm wastes one point. Missing a rise costs three. A teacher gets a second reading during practice. Decide whether its hints make the early call worth changing.

## Try it on your computer

Use Python 3.9 or newer. You can run the ZIP directly with no installs, accounts, network or server. Each command below starts in the folder containing the ZIP. Output paths must be new.

```sh
python3 -I -S workshop-trial.zip --out first.json
python3 -I -S workshop-trial.zip --share 0
```

Each student starts with the same 13 weights. One learns from actual finishes, one from the teacher’s estimated probabilities and the third from the teacher’s estimates reassigned to other groups. The teacher learned on 512 earlier examples. A pass shows 256 practice points to each student. Each of the 24 test groups has 16 unseen points. The second test flips the early cue on those same 384 points. No student can peek at a later reading to make a call. All data here is invented.

Read the first result at **25%**. Predict a rise if the probability is at least one quarter. That price puts three times as much weight on a miss as a false alarm. The table counts calls that the hinted student fixed or broke compared with the student trained on finishes. The 50% and 75% rows try different prices. A positive cost increase means the hints made things worse. The 25% summary uses the original three points and one point. The separate search for a harmful cutoff uses a scale where both penalties sum to one. At 25% these normalized prices are 0.75 for a miss and 0.25 for a false alarm. Compare only amounts on the same scale.

The probability test separately requires at least 0.005 lower mean squared error and 16 wins out of 24 groups against **each** comparison. Those are demonstration thresholds. A pass alone says nothing about cost at your chosen price. At zero hints all students should agree.

## Give this to an agent

> Run the trial and save a fresh report. Use `panels.stable.samples` and `panels.reversed.samples`, each an array of groups. Recompute mean (estimate minus actual) squared for `estimates.hard` (finishes) and `estimates.soft` (hints). Count fixes and breakages at 25% independently. Show one broken call with its actual finish and both probabilities. Calculate how many points the switch saves or costs when a missed rise costs three and a false alarm costs one. Run the zero-hint control. Should we keep the original student? Give the strongest objection to your answer.

## Check your own forecasts

For a quick counterexample, put this single array in a new file named `three.json`. The same file is inside the ZIP. Each row is [actual 0 or 1, old probability, new probability] for the **same held-out case**.

```json
[[1,0.5,0.25],[0,0.5,0.125],[0,0.5,0.125]]
```

```sh
python3 -I -S workshop-trial.zip --pairs three.json --out costs.json
python3 -I -S workshop-trial.zip --pairs three.json --low 3/10 --high 3/10
```

At 30% the old model makes two false alarms, costing 0.60 together. The new model makes just one mistake but that miss costs 0.70. Which would you use? The default check covers **every** cutoff from 25% through 75%, including changes immediately above a tie. Its report includes a concrete harmful cutoff (`witness`) when one exists and the first broken row counted from one. Read ratios as exact fractions. Positive savings favor the new model.

Choose the prices and test groups before you look at answers. Searching afterwards can find a failure but cannot establish a future win. Compare important groups separately. Use only trusted local input. Keep identifiers out of your rows.

## Inspect it

Unzip into a new folder to see the four Workshop modules and their original license. Read `experiments/forecast_lab/TEACHERS.md` to check who saw which groups, and `experiments/forecast_lab/COSTS.md` for the full cost calculation. Run the Python snippets in those guides from the extracted folder with Python 3.10 or newer. The launcher also supports Python 3.9 by checking paired sequence lengths before iteration. For exact checkpoint comparisons use the same Python version. Tiny floating-point differences can change a weight digest. `SOURCE.txt` lists the included sources. `SHA256SUMS` checks for accidental changes.
