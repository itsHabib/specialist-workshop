# Can you read the break?

A runner has moved downfield for one second. Where will they be 1.5 seconds later? Choose a straight path or a cut away from a defender. Then see the finish and how far each forecast missed. This is a synthetic field-sport trajectory exercise with generated examples. No teams, game film or real tracking records are included.

From the Workshop root run with Python 3.12+ and a fresh path.

    python3 -B -m experiments.scaling_lab.routes --out /tmp/receiver-lab.html

Open the output in a browser. Choose one ending. Move the time slider back to the snap and forward to the finish. Find a model mistake and compare the two dashed paths. Now select Reversed tendency. The start stays fixed. Which forecast has the lowest average error across all 96 plays now?

After playing, add --scores with a fresh output path to print the totals. To exercise the browser controls when Playwright and WebKit are already available, run:

    node skills/craft-lab/references/check-routes.cjs /tmp/receiver-lab.html

## What the test measures

Each of 40 synthetic training games contributes eight plays. A small selector learns when to switch from extrapolating current velocity to an alternative ending two yards shorter and four yards to the side. It can split on defender distance, receiver speed or neither. Rules are selected inside grouped cross-validation. Predictions use only the starting observations. The two scenarios share 12 additional game seeds and the same randomness. Do not count them as 24 independent games.

The generator usually favors a cut when the gap is under four yards. The stress test reverses that tendency. The model gets no retraining. A control shuffles whole training groups of losses. Errors are Euclidean endpoint distances in yards. The curve is an illustration between endpoints. There are no observations of the intervening motion.

## Before using your own data

Start with workshop.forecast_gate.Row and its named mapping. Keep the baseline first and preserve names and order at scoring. Only put frozen rules in fixed. Supply build(training_rows) for learned predictions so each inner and outer fold refits without its held groups. Never build a single cross-fitted pool from the whole development set for use across these folds.

For a new opponent, separate games before development, group related plays, freeze the observation cutoff and record all chosen forecasts before opening outcomes. Compare against every constant method and count switches. A selector that never switches is the baseline. If an exact tool solves the task, include it. For a separate experiment with real weight updates follow [Transfer](TRANSFER.md).
