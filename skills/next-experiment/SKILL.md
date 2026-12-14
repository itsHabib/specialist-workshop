---
name: next-experiment
description: Use when a project is stuck, a score has plateaued, two changes tie, or someone asks what to try next, how much automation is possible, or whether one more question would help. Inspect local evidence, invent competing explanations and choose one experiment that could change the decision.
---

# Choose the next experiment

A team is about to spend a week improving a system. They tested two versions on the same 100 requests. Each solved 94. Did they solve the **same** 94? Six repairs and six new failures would call for different work than zero changes. Check for per-request results before drawing a conclusion.

Use the current project as the brief. One line from the user is enough. Keep records local. Respect project permissions and existing owners. Keep cases reserved for final evaluation out of experiments used to choose a change. Advice requests get a design. Run authorized local checks when they can answer the question.

## Find the decision

1. Read the nearest project instructions, current result, evaluator and the last failed attempt. Trace one failing case from the information available when the choice was made to an independently observable outcome. Cite a file, command or count. Label missing evidence.
2. Finish this sentence in plain language. **If we saw [result], we would change our plan from [A] to [B].** If both results lead to the same work, choose a different test.
3. Define one complete success from the user's perspective. Freeze required items before either version runs. Count all eligible cases, those observed, and those ungraded. Compare gains **and** regressions on the same cases. If you only have totals, bound what could have changed. In the opening example, at most six failures could be repaired because only six existed. Every repair requires a new failure to keep the total at 94. Zero changes also fits. Never invent pairs.
4. When there are no labels, design one reversible comparison on a known success and a deliberately incomplete example. Plant deliberate omissions and wrong choices into accepted drafts with `workshop.evaluator_audit.audit_planted_defects`, and calibrate candidate checks on accepted outputs first with `workshop.evaluator_audit.calibrate_reference_checks` so missing evidence stays `None` rather than earning a silent pass. If the evaluator accepts both or scores an empty draft higher, fix that measurement first.

## Invent a test the last attempt missed

Write two credible explanations for the same fact. Make one challenge an assumption shared by the current solution and its evaluator. For each, predict an observation that the other would struggle to explain. Use [Experiments that separate causes](references/probes.md) for ideas, then adapt one to an actual dependency in the project.

For a fresh idea, ask **what could I swap while the right answer must stay the same?** Try arrival time, source, identity, grouping, order or prior suggestions. Pair that change with one that *should* affect the answer. Explain why the first preserves meaning here. A test that never responds to either change may be measuring nothing. Discard a swap that changes the task.

Choose the cheapest test whose possible results lead to different actions. Prefer one reproducible case that distinguishes causes over another average. Then measure how often it occurs on independent groups before recommending a broad change. If nine of ten failures come from one account, report each account's failures and request count. An account sending 90% of requests would be expected to contribute 90% of failures at equal rates. Keep each account together across evaluation splits. Avoid recycling an abandoned approach unless a changed assumption gives it a new prediction.

- **Many capabilities are missing.** Before ranking work by task share, run `python3 scripts/blockers.py /path/to/blockers.csv` (`request,cohort,blockers,ungraded`, `--demo` for a synthetic sample) or `workshop.blocker_unlocks.rank_conjunctive_unlocks` to find single-capability keystones, optimal pairs, and cohort splits while keeping ungraded checks unresolved.
- **Two proposals look weak.** Replay baseline, A, B and both on identical inputs. Look for cases only the pair repairs, and working cases only the pair breaks. In the directory containing this SKILL.md file, run `python3 scripts/compare.py /path/to/results.csv` on saved outcomes. The header is `case,base,a,b,both` with a unique case key and `1` for pass, `0` for failure or `?` for unknown in each remaining column. Use `--demo` to see a synthetic case. The script works on its own.
- **A question might help.** Replay truthful answers in sets of zero, one, two and three. Compare the best set in hindsight with a selector limited to visible evidence and its own prior answers. Before improving the selector, group identical visible inputs and question menus (`workshop.question_budget` for yes/no facts, or `workshop.intervention_budget.evaluate_intervention_budget` for categorical choices, exact multi-step adaptive bounds, and recurring rescue motifs across groups). If even the adaptive bound loses to hindsight, find a distinguishing signal. If hindsight also stalls, check missing actions or missing evidence. Details and runnable examples are in the guide.
- **No clear winner.** Say what remains indistinguishable. Before spending a reserved evaluation set to arbitrate between two variants under sparse item labels, check whether their disagreements are actually labelled (`workshop.intervention_budget.audit_disagreement_observability`). Choose the smallest open-set observation that separates the alternatives first.

## Hand back one decision

Lead with the recommendation and the fact that makes it worth doing. Include the strongest rival, the exact comparison and control, the outcome that would change your mind, and the next action for each result. Mark what was measured versus proposed. Keep the answer short enough to act on.

For a team, give one lead the comparison and final decision. Split only independent checks that can return evidence against that same comparison. After a run, update the decision in the existing local record if authorized. If the result overturns the idea, retire it and follow the surviving explanation.
