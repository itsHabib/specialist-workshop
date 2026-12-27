---
name: craft-lab
argument-hint: "[evidence JSON, comparison CSV, or policy target]"
user_invocable: true
description: Choose a goal and build, improve or review an interactive lab, experiment replay or research visualization. Use when someone needs to manipulate a case, diagnose a surprising result or compare alternatives on evidence. For choosing what to test next, use next-experiment when available.
---

# Craft an interactive lab

A person types **tea**, then **team**. Search results arrive out of order. Could the older list replace the one they're about to click? Give them the two replies, a way to predict what will stay on screen and a way to test a fix.

> Use $craft-lab to turn this result into an interactive lab where I can predict a change and inspect a counterexample.

Use the current project as the brief. Find its intended user, existing interface, inputs, evaluator and one surprising case. For a build, complete one working experiment. For an improvement, reproduce the point of confusion and fix it in place. For a review, report observable failures, the smallest repair and how to verify it. Respect a request for design only.

## Choose a goal

Keep any objective the owner supplied. When the choice is open, inspect the project's evidence and choose a goal yourself. Look for a repeated cost, an unexplained failure or an important decision that current observations cannot settle. Compare the two best opportunities by who benefits, what a different answer would change and whether you can check that answer. Explain the choice in one sentence. The examples below illustrate the method. Any stage or combination of stages can be the goal.

Write down the outcome, scope, current behavior, one alternative, what must stay true, and the smallest useful improvement with its unit and direction. If a number would hide the decision, use an observable pass condition. Pick an ordinary case, one that might disprove the idea and a fresh group for a later check. Follow the consequences into subsequent steps. Never pay for a broken requirement with a better score. If evidence is missing, build the smallest measurement that could settle the question.

## Choose the evidence

Name the decision a result could change. If `next-experiment` supplied a test, carry over its competing explanations, control and success criterion. Otherwise choose one change and one observable outcome. Keep everything else that matters fixed.

Trace a case from its available inputs to an independently checkable outcome. Let the reader inspect the source, case ID, settings and run identity behind a result. Use development evidence and keep reserved tests separate. Label replay, live execution, prediction and simulation accurately. If no observations exist, a small, clearly synthetic example with an executable rule can teach the mechanism. Never invent measurements or turn missing outcomes into wins.

## Build around the decisive moment

This synthetic example compares two rules for displaying search results.

1. **Orient.** Open on the typed query, the current list and two pending replies. State the goal in ordinary language. The list should match the latest query. Explain the current rule, “Show each reply as it arrives.”
2. **Predict.** Draw two time tracks. Reply 2 for **team** arrives at 80 ms and reply 1 for **tea** at 120 ms. Pause at 80 ms. Ask “Which list will be visible after the last reply?” Keep the answer out of headings, colors and accessible labels until reveal.
3. **Inspect.** Step to 120 ms. Keep the prediction visible. Highlight reply 1 and the list it replaces. Explain “The query still says team. Reply 1 just changed the list to tea.” Give the reader a step back.
4. **Change one thing.** Pin that run. Switch to “Only show replies for the latest query” and replay the same events. Show where the two rules first differ. Now reverse arrival order for **both** rules to test whether the fix also preserves the ordinary case.
5. **Decide.** “In these two simulated orders, checking the query ID ended on the right list twice. Showing every reply worked once. Both searches succeeded here. What if the latest one fails?” Derive summaries from the same cases on both sides. Show gains, losses and unknowns. Say what to do next and where the evidence runs out.

Adapt the interaction to the material. Use [small interface improvements](references/interface.md) for choosing a visual, troubleshooting feedback, comparing runs and refining the rendered result.

## Optional local rendering

Use the host project's UI or a standalone page. With a repeatable choice and measured alternatives, start an empty project with `python -m decision_workshop lab init --help`. The goal becomes the question readers see. A one-off experiment can use its own evaluator. In a Workshop checkout with the lab command, try the demo or render a compatible evidence file to standalone HTML, or export the offline studio (`workshop.studio_export.export_standalone_studio`) for interactive Policy X-Ray, Pipeline Ceiling, Proof Bundle, and `@evaporate` Occam-ladder studios. Choose fresh output paths and keep local evidence private.

```sh
python -m decision_workshop lab demo --out lab-demo
python -m decision_workshop lab render evidence.json --out lab.html
python3 -m workshop studio --out studio.html
python3 -m workshop lab-ui demo --out tactile-lab.html
python3 -m workshop lab-ui render spec.json --eval-js custom_kernel.js --out tactile-lab.html
python3 -m workshop lab-ui verify --input tactile-lab.html
python3 -m workshop posttrain-xray candidates.jsonl --k-values 1,2,4,8 --shifted-slice shifted
```

For spatial, temporal, multi-hypothesis, or post-training experiments, prefer `workshop.lab_ui` (`compile_tactile_lab` / `export_tactile_lab`) paired with `workshop.posttrain_xray` (`audit_capability_vs_selection`, `compute_retention_matrix`, `fit_scaling_frontier`). It compiles a zero-server `#FAF8F4` HTML5 Canvas instrument with Predict-First blind lock, live 60fps direct-manipulation counterfactual handles, Pass@K vs Top-1 selection decomposition, interactive checkpoint retention/forgetting witness filtering, and programmatic offline/touch/theme contract verification (`verify_tactile_lab_html`).

## Test a model decision

For post-training or answer selection, use the [answer picker exercise and browser checks](references/choice.md). Generate a real local run, keep the sample pool fixed, expose both rescues and losses, and prove the two rules agree with a single attempt. The viewer accepts other four-option studies with the same evidence format.

## Check the experience

- Open the actual artifact at desktop and phone widths. Inspect the first view and the result. Can someone identify the situation, stakes and next action from the opening alone? Check clipping, overlap, tap targets and legibility.
- Follow the main path using pointer and then keyboard alone. Verify visible focus, feedback, a changed input, replay and reset. Check a displayed result against its source or work it out by hand.
- Pick a plausible wrong answer. Here, predict **team** under the original rule when reply 1 arrives last. Look for the conflicting evidence and retry. Reverse the order and predict **team** again. It should now pass for the right reason.
- Return a clickable local artifact or working entry point, one revealing action, the bounded finding, checks performed and any gaps. Distinguish a viewport check from a real device test and a self-check from a fresh reader's observation.

## Teach from one example

In Workshop run `python3 -m decision_workshop lab compare --example --out reply-lab`. Inspect one improvement and one regression. The output includes a small executable `example.py`, the generated `pairs.json`, `report.json` and a standalone `index.html`. For a new project, keep the interaction and replace the question, evidence and checks. Run `python3 -m decision_workshop lab compare my-pairs.json --out my-lab` to render your own pairs. Both runs need the same input identity. Use `null` for a missing observation.

To test what an example teaches, give a fresh agent the finished page and one different problem. Let it choose the goal. Preserve its first attempt, verify the new calculations independently and try to make the alternative lose. A strong result transfers the reasoning and interaction even when the display changes. On a small screen, put the first decision near the opening. Move optional background and rules into disclosures.

## Look for a failure that a total hides

Change one detail within a related group while holding each input identical across options. Move an event just before, onto and just beyond a boundary. Include a true absence, an event the detector could miss and a missing record. Check the answer independently. If a conclusion changes with a harmless change of sampling, show both readings and leave unsupported decisions open.

Try `python3 -m decision_workshop lab compare --stress-example --out alert-lab` in Workshop. Inspect both a gain and a regression from one group and use **Save both**. For another subject, preserve the two small examples and the full observations. Label which inputs the agent saw before making the change. Check any repair against fresh groups.

## No-shell / prose-only fallback

When running without shell execution:
1. Design a self-contained single-file HTML artifact (or structured Markdown walkthrough when only text is requested) built around one decisive case: **Orient -> Predict (answer hidden from headings, styles, and ARIA labels until reveal) -> Inspect -> Change one variable -> Decide**.
2. Compute paired gains, regressions, and unknowns directly from the provided observations, labeling replay, simulation, and missing records (`null`) explicitly without inventing outcomes.
3. Verify keyboard navigation, mobile legibility, and a plausible wrong prediction by hand trace before handing back the artifact.
