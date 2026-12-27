---
name: training-readiness
description: Diagnose whether more updates help after a correction, compare replay and model width, and test a scaling forecast on matched groups.
---

# Should we spend more on training?

Work from the root of Specialist Workshop or its offline scaling pack. Start locally. Keep measurements private. Do not request credentials, launch a paid run or modify production. Read experiments/scaling_lab/README.md for the data contract.

1. State the user decision, target behavior, protected behavior and strongest cheap alternative. Specify what would change your mind. If no observations exist, label the result synthetic.
2. Use a new output folder. Run python3 -B -m experiments.scaling_lab --rows trial.jsonl --html lesson.html from the root with fresh paths. Capture stdout as JSON. With real measurements supply --input instead. Require matched groups and separate new cases from preserved cases. If the grid is incomplete, name the missing cells and stop.
3. Inspect controls when available. Report pre-update competence, frozen performance after edits and exact execution separately. Compare replay and edits at fixed width and steps. Then fix method and change width. A width change can also change cost and representation.
4. Independently recompute one joint score from the stored before, after and target arrays in the demo. Identify one specific old answer lost or show that there was none. Never treat composed examples from the same world as separate independent trials.
5. Compare forecast error to repeating the last score. Report the worst harmed slice even when the mean rises. Give one decision, one falsifier and the cheapest next experiment. A clean screen authorizes no spend.

If unchanged accuracy is flat, check individual cases before calling it stable. Run `python3 -B -m experiments.scaling_lab.inspect_loss` for an example. Use `workshop.retention.retention` on matched unchanged cases when predictions are available. Report losses and recoveries separately. If only averages exist, state that the lost IDs are unknown. Distinguish the first visible error from the result of removing an update.

When comparing a specialist against an existing method, read experiments/scaling_lab/SELECTOR.md. Evaluate the selector separately from the data used to train it. Report the forecast error on switches and the gain across all groups. Never promote from an exam that shaped the design.

Transfer challenge for the next agent: design fresh worlds in which only the second lookup changes. Predict whether the same intervention will help before seeing any labels. Explain how you will distinguish forgetting from an already weak base model. Keep that test separate from the demonstration.

If you have multiple judged attempts per case, follow experiments/scaling_lab/CAPABILITY.md. Separate absent correct samples from poor choices and rerun a cheap selector on identical attempts. Report both rescued and newly broken cases. Do not infer transfer from corrected training examples.

For continuous forecasts follow experiments/scaling_lab/ROUTES.md. Rebuild learned candidates inside folds and record the choice before revealing the future. For post-training transfer use experiments/scaling_lab/TRANSFER.md. Verify checkpoint identity, compare counterfactual pairs with random cues and report the protected task separately.
