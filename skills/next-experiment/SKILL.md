---
name: next-experiment
description: Use when a project is stuck, a score has plateaued, two changes tie, or someone asks what to try next, how much automation is possible, or whether one more question would help. Inspect local evidence, invent competing explanations and choose one experiment that could change the decision.
---

# Choose the next experiment

A team is about to spend a week improving a system. They tested two versions on the same 100 requests. Each solved 94. Did they solve the **same** 94? Six repairs and six new failures would call for different work than zero changes. Check for per-request results before drawing a conclusion.

Use the current project as the brief. One line from the user is enough. Keep records local. Respect the project's permissions, evaluation split and existing owners. Advice requests get a design. Run authorized local checks when they can answer the question.

## Find the decision

1. Read the nearest project instructions, current result, evaluator and the last failed attempt. Trace one failing case from the information available when the choice was made to an independently observable outcome. Cite a file, command or count. Label missing evidence.
2. Finish this sentence in plain language. **If we saw [result], we would change our plan from [A] to [B].** If both results lead to the same work, choose a different test.
3. Define one complete success from the user's perspective. Freeze required items before either version runs. Count all eligible cases, those observed, and those ungraded. Compare gains **and** regressions on the same cases. If you only have totals, give bounds or request the smallest paired replay. Never invent pairs.
4. When there are no labels, design one reversible comparison on a known success and a deliberately incomplete example. If the evaluator accepts both or rejects both, fix that measurement first. If nothing is runnable, name the one observation that would distinguish them.

## Invent a test the last attempt missed

Write two credible explanations for the same fact. Make one challenge an assumption shared by the current solution and its evaluator. For each, predict an observation that the other would struggle to explain. Use [the probe guide](references/probes.md) for ideas, then adapt one to an actual dependency in the project.

For a fresh idea, ask **what could I swap while the right answer must stay the same?** Try arrival time, source, identity, grouping, order or prior suggestions. Pair that change with one that *should* affect the answer. Explain why the first preserves meaning here. A test that never responds to either change may be measuring nothing. Discard a swap that changes the task.

Choose the cheapest test whose possible results lead to different actions. Prefer one reproducible case that distinguishes causes over another average. Then measure how often it occurs on independent groups before recommending a broad change. Avoid recycling an abandoned approach unless a changed assumption gives it a new prediction.

- **Two proposals look weak.** Replay baseline, A, B and both on identical inputs. Look for cases only the pair repairs, and working cases only the pair breaks. With saved outcomes, run `python3 <skill-dir>/scripts/compare.py results.csv`. Columns are `case,base,a,b,both` with `1`, `0` or `?` per outcome. Use `--demo` to see a synthetic case. The script works on its own.
- **A question might help.** Replay truthful answers in sets of zero, one, two and three. Compare the best set in hindsight with a selector limited to visible evidence and its own prior answers. Before improving the selector, group identical visible inputs and question menus. With one ask, each group must choose the same question or stop. If even the best shared choice loses to hindsight, find a distinguishing signal. If hindsight also stalls, check missing actions or missing evidence. Details and a runnable example are in the guide.
- **No clear winner.** Say what remains indistinguishable. Choose the smallest new observation that would separate the alternatives. Do not spend a reserved evaluation set to pick the idea.

## Hand back one decision

Lead with the recommendation and the fact that makes it worth doing. Include the strongest rival, the exact comparison and control, the outcome that would change your mind, and the next action for each result. Mark what was measured versus proposed. Keep the answer short enough to act on.

For a team, give one lead the comparison and final decision. Split only independent checks that can return evidence against that same comparison. After a run, update the decision in the existing local record if authorized. If the result overturns the idea, retire it and follow the surviving explanation.
