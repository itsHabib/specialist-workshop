# Should a moving point change course?

A point travels straight unless it veers up or down. At the cutoff you have three predictions of its finish and one signed cue. Your current forecast continues straight. A switch can fix an eight-unit miss, or turn it into a sixteen-unit miss. Decide whether a small selector earns the switch before looking at the true finish.

From the repository root, with the Workshop dependencies installed, use fresh paths.

```sh
python -B -m experiments.forecast_lab --out trial.json --timings times.json --evidence-dir panel
python -B -m experiments.forecast_lab.view trial.json --out report.html
```

Open `report.html` locally. Pick a landing point, reveal the finish and try hiding the cue. The offline viewer accepts the bundled four-world report only. It includes the answers, so it cannot enforce a blind evaluation.

Only `--out` is required for the first command. The result is a **post-reveal replay**. For the first question use a row from `panel/cue/inputs.jsonl`. Pick `direct`, `a` or `b`. Now locate the same group and case under `worlds[0].cases` in the report. Read `predictions` and compare `losses`. Find one harmful switch and explain how far the chosen point moved the miss.

## Pick the next check

| What you see | Check to run |
|---|---|
| After the reveal, one of several paths looks perfect | [Grade the whole forecast](PATHS.md) |
| A selector is ready for local input | [Predict with the frozen contract](API.md) |
| A candidate looks better in the average | [Trace changed calls back to groups](AUDIT.md) |
| A tighter region looks good overall | [Measure area against coverage](REGIONS.md) and [check who loses coverage](PROFILES.md) |
| Small differences look like motion | [Test what the two readings can prove](DISPLACEMENT.md) |
| A full scan takes too long | [Try a cheaper reading and count costly misses](INPUTS.md) |
| Waiting seems to help | [Give the simple rule the same later cue](TIMING.md) |
| Mirrored inputs give different answers | [Reflect inputs and outputs together](SYMMETRY.md) |
| A student sees a teacher's predictions | [Audit the teacher's training history](TEACHERS.md) |
| A teacher has extra information | [Run a fixed comparison](DISTILL.md) or [retrain interactively](TEACHING.md) |
| A lower probability error changes little | [Count mistakes at your decision cost](COSTS.md) |
| Editing one label or deleting a row changes everything | [Hold unrelated training draws still](DRAWS.md) |

These checks answer different questions. Start with the failure you can
reproduce. Keep the outcome table separate until predictions are frozen.

## What actually trains

The frozen candidates are simple coordinate rules. Direct uses the baseline. Alternatives a and b add +8 and −8 vertically. Their center happens to match direct. The original chooser samples a named arm independently. A policy can see the coordinates and the normalized cue at time zero. The learned heads use only a bias, the cue and its magnitude. Group and case identify records only.

The conservative gate comes from `workshop.forecast_gate.fit` with nested grouped cross-validation on development. The same fit supplies the best constant. Two small readouts start from identical zero weights and see identical batches for 80 gradient updates of 32 cases each.

* **Nearest** fits one-hot targets for the closest candidate. It counts a narrow win as a win.
* **Risk** predicts distance saved against direct per candidate, subtracting half the harm again on costly errors. A candidate with gains 0.6 seven times and −8 three times wins most often and loses 19.8 units overall. Risk can keep direct when its advantage estimate fails to clear a margin. Calibration selects among 0, 0.25, 0.75 and 1.5 by grouped distance. Ties favor abstention.

Risk samples all development examples including already correct original decisions. **Correction** draws only from original mistakes with the same update budget when available. **Hidden** masks the cue at training and prediction. **Shuffled** rotates loss blocks between development groups. Check the donor mapping and changed-loss count in `controls`. Matched development blocks are required for this diagnostic. Check `training` for changed parameters, eligible pool, checkpoint, seed and serialized bytes. Timing is local elapsed time for fitting each head including margin selection, then cumulative prediction time on calibration and held examples. It excludes the shared gate and scoring.

## Why the worlds disagree

All four worlds reuse the same draws. The strongest observable cue usually points toward the right alternative. A weak cue often yields a small win and occasionally a large loss. Weak and neutral cues form the protected slice. Chosen endpoints are compared by Euclidean distance.

* **cue** provides the observed cue. Compare risk with nearest where the cue is weak.
* **missing** masks the cue in every phase. The candidate set and outcomes match cue. Check the gap between the nearest possible candidate after reveal and what a selector could choose beforehand.
* **reversed** flips only the held direction. Forecasts should be identical to cue before reveal. Check against direct even when another learned rule fails harder.
* **inadequate** moves outcomes nine units along the other axis. Even an oracle that sees the outcome must choose among the same points. Inspect support before training a stronger selector.

Each world uses 32 development, 12 calibration and 24 held groups of eight plays. These are paired interventions on the same examples. The oracle is the best named candidate in hindsight, never a forecast. The center is a separate arithmetic comparator. Exclusions with a reason retain their forecast and leave scoring. Each play gets one vote within a group and each scored group gets one vote overall.

## Reading the decision

Calibration freezes the lowest-error cheap rule among direct, original, constant, center, gate and nearest, with ties settled in that order. Risk must cut held distance by at least 5% against both that rule and direct. Positive gain means lower error. A paired 95% interval on gain must lie above zero. We resample complete groups 10,000 times with seed 20261226. These descriptive intervals assume independent groups and omit comparator selection uncertainty.

On protected and other cases separately, the increase in misses over five units against either reference must stay within two percentage points. The upper interval must also fit. A point failure rejects. An inconclusive interval, a missing group or fewer than eight groups or twenty cases per required held slice leaves that check unresolved. `decision.reasons` preserves both failure and support limits. The status `advance` would warrant a new trial with untouched groups.

In the supplied run, risk reduces useful-cue loss from 5.244 to 2.105 against direct. Nearest reaches 2.225. The 5.41% improvement over nearest has a paired interval of −0.056 to 0.305 distance units on the absolute saving. The comparison is unresolved. Correction and replay tie on this panel. The missing-cue tie, reversed losses and inadequate candidates all fail the screen. A matched replay adds no fresh evidence.

## Reproducibility and limits

The input contract accepts exactly `group, case, play, cutoff, baseline, alternatives, original, context, version`. Case and play are local to a group. Cutoff is integer zero. Context holds only a finite `cue` between −1 and 1. The alternative name order and version stay fixed. Labels independently carry `group, case, outcome, protected, excluded`. A missing outcome requires an exclusion reason. The validator catches field injection, mismatched identities and schema drift. It cannot establish how an allowed value was derived or detect semantics swapped behind consistent names. The generator is visible.

The evidence folder contains split, config, inputs and a separate label file per world. Treat the label file as sealed. The recipe records source, inputs, configuration, split, label digest, seeds, update budget and stop rule before training. The checkpoint records fitted heads, calibration scores and prediction hash. Forecast files contain calibration and held predictions without the oracle. The one-read receipt is a local record. It has no persistent cross-run enforcement. The decision uses paired gain and slice intervals in `decision`. The wear tracker records its own secondary interval.

For an independent check, lock the input files, label bytes, source and recipe externally before fitting. Use `workshop.forecast_trial.evaluate` with a phase-specific label reader. Its `lock` hook runs before opening development and calibration. Its `commit` hook receives the predictions and checkpoint before requesting held labels. The evaluator rechecks input identity, candidate order, the plan, forecasts and the receipt after callbacks. This catches accidental edits, including a changed play grouping. The callbacks run in the same Python process. Check external digests and score the frozen forecasts independently. The standalone CLI generates labels in memory and records a reproducible sequence. Its local files offer no access control or unseen confirmation.
