---
name: next-experiment
argument-hint: "[stalled metric, comparison CSV, or pipeline]"
user_invocable: true
description: Use when a project is stuck, a score has plateaued, two changes tie, or someone asks what to try next, how much automation is possible, or whether one more question would help. Inspect local evidence, invent competing explanations and choose one experiment that could change the decision.
---

# Choose the next experiment

A team is about to spend a week improving a system. They tested two versions on the same 100 requests. Each solved 94. Did they solve the **same** 94? Six repairs and six new failures would call for different work than zero changes. Check for per-request results before drawing a conclusion.

Use the current project as the brief. One line from the user is enough. Keep records local. Respect project permissions and existing owners. Keep cases reserved for final evaluation out of experiments used to choose a change. Advice requests get a design. Run authorized local checks when they can answer the question.

## Find the decision

1. Read the nearest project instructions, current result, evaluator and the last failed attempt. Trace one failing case from the information available when the choice was made to an independently observable outcome. Cite a file, command or count. Label missing evidence.
2. Finish this sentence in plain language. **If we saw [result], we would change our plan from [A] to [B].** If both results lead to the same work, choose a different test.
3. Define one complete success from the user's perspective. Freeze required items before either version runs (`expected_unit_stages` in `conjunctive_unit_coverage`), and count a success status accompanied by an error diagnostic or zero effect as a failure (`ProbeVerdict.clean_pass`, `audit_vacuous_pass`). Count all eligible cases, those observed, and those ungraded. Compare gains **and** regressions on the same cases. If you only have totals, bound what could have changed. In the opening example, at most six failures could be repaired because only six existed. Every repair requires a new failure to keep the total at 94. Zero changes also fits. Never invent pairs.
4. When there are no labels, design one reversible comparison on a known success and a deliberately incomplete example. Plant deliberate omissions and wrong choices into accepted drafts with `workshop.evaluator_audit.audit_planted_defects`, and calibrate candidate checks on accepted outputs first with `workshop.evaluator_audit.calibrate_reference_checks` so missing evidence stays `None` rather than earning a silent pass. If the evaluator accepts both or scores an empty draft higher, fix that measurement first.

## Invent a test the last attempt missed

Write two credible explanations for the same fact. Make one challenge an assumption shared by the current solution and its evaluator. For each, predict an observation that the other would struggle to explain. Use [Experiments that separate causes](references/probes.md) for ideas, then adapt one to an actual dependency in the project.

For a fresh idea, ask **what could I swap while the right answer must stay the same?** Try arrival time, source, identity, grouping, order or prior suggestions. Pair that change with one that *should* affect the answer. Explain why the first preserves meaning here. A test that never responds to either change may be measuring nothing. Discard a swap that changes the task.

Choose the cheapest test whose possible results lead to different actions. Prefer one reproducible case that distinguishes causes over another average. Then measure how often it occurs on independent groups before recommending a broad change. If nine of ten failures come from one account, report each account's failures and request count. An account sending 90% of requests would be expected to contribute 90% of failures at equal rates. Keep each account together across evaluation splits. Avoid recycling an abandoned approach unless a changed assumption gives it a new prediction.

- **Many capabilities are missing.** Before ranking work by task share, run `python3 scripts/blockers.py /path/to/blockers.csv` (`request,cohort,blockers,ungraded`, `--demo` for a synthetic sample) or `workshop.blocker_unlocks.rank_conjunctive_unlocks` to find single-capability keystones, optimal pairs, and cohort splits while keeping ungraded checks unresolved.
- **Two proposals look weak.** Replay baseline, A, B and both on identical inputs. Look for cases only the pair repairs, and working cases only the pair breaks. In the directory containing this SKILL.md file, run `python3 scripts/compare.py /path/to/results.csv` on saved outcomes. The header is `case,base,a,b,both` with a unique case key and `1` for pass, `0` for failure or `?` for unknown in each remaining column. Use `--demo` to see a synthetic case. With only pass counts for the same fully graded cases, use `--totals N BASE A B BOTH` to bound joint gains and losses. See the [worked example](references/probes.md#when-you-have-only-totals).
- **A multi-stage pipeline plateaus downstream.** Before retraining a downstream stage, compute stage-by-stage equivalence-bucket ceilings (`python3 -m workshop ceiling` / `workshop.pipeline_ceiling.diagnose_pipeline_ceiling`, or `python3 skills/policy-xray/scripts/policy_xray.py ceiling`) to quarantine high-cardinality identifier memorization, test whether an earlier stage dropped or overwrote a discriminating field, and check stage boundaries with `workshop.handoff_contracts.StageHandoffContractVerifier`.
- **A hand-written rule module behaves erratically near boundaries.** Run symbolic AST threshold harvesting and finite-cell proving (`python3 -m workshop xray` / `workshop.ast_xray.xray_policy_function`, or `python3 skills/policy-xray/scripts/policy_xray.py xray`) to expose unreachable branches, IEEE-754 float rounding jumps, and non-monotone cliffs before proposing a learned replacement.
- **Errors vanish after rerouting.** Follow earlier failures to their new destination. Replay one known bad result with only its route label changed. If the grade improves, [test the check itself](references/probes.md#did-the-problem-disappear-or-did-the-check-stop-running).
- **Users keep repeating themselves.** [Trace the first loss of useful information](references/probes.md#did-the-caller-forget-something-the-user-already-told-us) with `python3 -m experiments.information_loss` or `python3 -m experiments.sequence_visibility` in a checkout. Try recovering the missing fact or fixing action resolution before asking again.
- **A batch fails partway or hides future hints.** Project decision inputs with an explicit decision-time allowlist (`workshop.prefix_replay.allowlist_projector`) and vary hidden future archive fields to confirm candidates, scores and choices never move (`audit_future_invariance`). When isolating failing members of a batch (`workshop.bounded_repair.isolate_and_verify_obligations`), reset to a clean snapshot before every probe, verify the recombined kept items together because passing halves can fail together, and charge every set-aside item as remaining manual work.
- **A question might help.** First check whether indistinguishable cases already share an acceptable plan (`workshop.shared_plan.synthesize_shared_plan`) so zero questions are needed. Otherwise replay truthful answers in sets of zero, one, two and three (`workshop.question_budget` for yes/no facts, or `workshop.intervention_budget.evaluate_intervention_budget` for categorical choices, exact multi-step adaptive bounds, and recurring rescue motifs across groups). If even the adaptive bound loses to hindsight, find a distinguishing signal. If one answer affects several choices, [compare an ordinary batch of the same size](references/probes.md#can-one-answer-settle-several-choices) and try an exception.
- **No clear winner.** Say what remains indistinguishable. Before spending a reserved evaluation set to arbitrate between two variants under sparse item labels, check whether their disagreements are actually labelled (`workshop.intervention_budget.audit_disagreement_observability`). Choose the smallest open-set observation that separates the alternatives first.

## Hand back one decision

Lead with the recommendation and the fact that makes it worth doing. Include the strongest rival, the exact comparison and control, the outcome that would change your mind, and the next action for each result. Mark what was measured versus proposed. Keep the answer short enough to act on.

For a team, give one lead the comparison and final decision. Split only independent checks that can return evidence against that same comparison. After a run, update the decision in the existing local record if authorized. If the result overturns the idea, retire it and follow the surviving explanation.

## No-shell / prose-only fallback

When running without shell execution:
1. Write down the exact decision sentence (**If we saw [result], we would change our plan from [A] to [B]**) and discard any proposed probe where both outcomes lead to the same work.
2. Separate paired per-case gains, regressions, joint rescues, and ungraded cases by hand; when only aggregate pass counts `(N, base, a, b, both)` exist, bound possible joint rescues as `[max(0, both - base - a - b), min(both, N - max(base, a, b))]` without inventing pairs.
3. State two competing explanations with opposite observable predictions and recommend the single smallest open-set comparison that separates them across independent groups.
