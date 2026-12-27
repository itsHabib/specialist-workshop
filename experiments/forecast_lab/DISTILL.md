# Can a later reading help an early forecast?

A small agent must predict whether a point will finish above its starting
height. During practice a teacher sees a second reading before the finish.
Should the agent learn from that probability or keep practicing on actual
finishes? Predict which wins if the early cue starts pointing the wrong way.

## Frozen before evaluation (v1)

Seed 261226. Generate 32 warmup, 16 practice and 24 reserved groups of
16 points. Each group shares a fair signed cue. Each point has 12 independent
fair noise signs and a later sign agreeing with the cue 90% of the time.
The finish agrees with that later sign 75% of the time. Pair two runs by
reversing only the reserved early cue in the second. This preserves the value
of waiting while breaking the early association.

Fit a smoothed frequency table on warmup for each later sign. Give the student
one hard-label pass on warmup from zero, then fork three logistic predictors
for 12 passes of online gradient descent (step 0.05, fixed order). Use finish
bits, teacher probabilities, or those same probabilities rotated one whole
practice group forward with wraparound. All targets come from one warmup fit,
so even the wrap uses a teacher fitted before its recipient.

Use mean squared probability error (Brier loss, lower wins). Count transfer
only if the soft student beats **each** continuation by at least 0.005 on
average and wins in at least 16 of 24 groups against each. Report the late
teacher separately. Keep both results whatever happens. These are practical
cutoffs for a fixed synthetic replay, not significance tests.

## Replay

Run `python3 -B -m experiments.forecast_lab.distill` from the repository root.
The JSON includes all paired group losses in period order, a history audit and
update counts. This is one public synthetic draw. Replays reuse the same points.

| Early cue | Finish labels | Teacher scores | Rotated scores | Waiting teacher | Soft wins vs labels / rotated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stable | .2090 | .2013 | .2420 | .1969 | 15 / 22 |
| Reversed | .4368 | .3688 | .2596 | .1969 | 24 / 0 |

**Neither run clears the rule.** With a stable cue the soft student saves
.0077 against labels but falls one group short. With reversal it beats labels
everywhere yet loses every group to the rotated control. An agent that learns
a strong early association can pay for it when that association changes.
The teacher still gets its second reading. Even in the stable world the true
chance of an above finish given a positive cue is .9 × .75 + .1 × .25 = .70.
A positive later reading gives .75. Practice can smooth noisy outcomes but
cannot reveal which individual reading will surprise the agent.

Each continuation changes all 13 weights after 3,072 updates from the same
512-update start. Producing soft targets adds a 512-point counting pass and
256 lookups shared with the rotated control. The teacher adds no work to an
early prediction. The rotation breaks group identity but two groups can still
share a cue by chance. A single training draw and rotation cannot establish
how often this effect repeats across training sets.
