# Should we train longer?

You corrected six entries in a directory. The model now answers every correction correctly. A user asks for a revised entry, then follows its answer to an unchanged one. Does another hour of training help that user?

[Try the interactive answer picker](../../skills/craft-lab/references/choice.md) to see when changing a decision rule fixes a mistake or creates one.

## Test generalization

[Read a receiver’s break](ROUTES.md) and reverse an opponent’s tendency without retraining. [Train a model against a misleading cue](TRANSFER.md) to check transfer and retention across checkpoint updates.

## Five-minute exercise

Open lesson.html in the offline pack or run the commands below from the repository root with Python 3.12+. No external packages, account or GPU required. Pick a new output path each time.

    python3 -B -m experiments.scaling_lab --html lesson.html --rows trial.jsonl > results.json
    python3 -B -m unittest discover -s tests -p test_scaling.py

1. Keep the first run selected. Compare the last two visible scores on unchanged entries. Predict the direction for both answers together and reveal the fourth measurement.
2. Open the numbered grid. Find an unchanged entry the model used to know. Check the answer for the other training method in that same world. An error that was already present before the update is a different problem.
3. Switch to replay at the same width. Compare the two runs after 192 updates. Also compare replay at 192 to edits at 96. Both have seen exactly 96 corrections. What did practicing the other entries buy?
4. Try width 48. Find the first budget where replay reaches its best score. Would you keep training if the table is available at prediction time? If the table is unavailable, how would you check that the result survives a new set of directories?

## Inspect a failure

[When the score stays the same](RETENTION.md) follows one answer through three changes, reruns training without the first disruptive update and shows how to compare your own checkpoints by case ID.

## What runs

Each of 20 seeded worlds has 24 keys with four possible values. A shared linear softmax classifier learns on fixed random features by stochastic gradient descent. Width counts features, so widths 12 and 48 have 48 and 192 trainable coefficients. The wider model also changes the input representation and costs more per update. This does not isolate parameter count or estimate GPU dollars.

Both arms start from identically reproduced weights after eight shuffled passes. Six answers then change. Edits practices only those six. Replay alternates the same corrections with examples from the other 18. Each training step uses one example. Test labels for composed questions never enter training. The host calls the classifier twice. Its first prediction chooses the second key using a supplied offset. Both answers must match. This tests whether the supplied procedure works after editing memory. The model has not learned the procedure.

For each revised key the 18 offsets span every unchanged key. Hence the joint score equals the product of the two accuracies within a world. It is not independent evidence of reasoning. Average across worlds after computing each product. The frozen and original scores expose failures that predate training. The table control uses the original directory plus the six supplied corrections. If that is available, prefer the exact operation here.

## Did the model produce a good answer and discard it?

[Inspect eight attempts per question](CAPABILITY.md) and compare two ways to pick an answer without another training run.

## Choosing between models

[When should a specialist take over?](SELECTOR.md) trains a small selection model and checks whether its forecast of improvement held up. The worked example includes a selector that makes things worse.

## Bring your own measurements

    python3 -B -m experiments.scaling_lab --input trial.jsonl --html replay.html > replay.json

Use one JSON object per line. This illustrates a single row, not a complete study.

    {"group":"seed-01","width":12,"method":"edits","steps":24,"joint":0.5,"stable":0.75,"edited":0.67}

Use pseudonymous independent groups, matching all groups across all methods, widths and four doubling budgets. Keep evaluation cases fixed within each group. All three scores are fractions with higher better. Stable measures protected performance, edited measures the new target, joint measures both. Imported reports accept scores as given. They cannot verify group independence, training history, leakage or availability of an exact tool. Use only the fields shown. Local row exports retain their input fields.

Read curves[].last_change for the last update doubling and comparisons[] for matched final differences (right minus left). A trend predicts the fourth score from the third plus half the first-to-third change, clipped to [0,1]. Mean absolute error across groups must beat repeating the third score. The reveal is a retrospective backtest, not a sealed dataset. Bootstrap ranges resample groups 1,000 times with a fixed seed. They are descriptive and do not correct for trying many arms.

A conservative screen holds if any group regresses on joint, fewer than ten groups exist, the trend fails, the lower joint change bound is nonpositive, the lower stable change bound is below −2 points or a group loses over ten stable points. These are teaching defaults. Even a pass only requests a fresh replication. Before investing, predeclare the gain that justifies actual cost, freeze the protocol and predict a new budget on untouched groups. Measure runtime, serving cost, protected slices and the strongest non-training alternative. Never infer a large-model scaling law from this exercise.
