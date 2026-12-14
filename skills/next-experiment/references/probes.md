# Experiments that separate causes

Pick the section closest to the evidence. Write down what would make the proposed explanation lose before looking at another case. The optional Python modules live in a Specialist Workshop checkout. Each comparison also works by hand.

## Can the score improve by doing less?

A summarizer gets more accurate after dropping difficult messages. Freeze the source inbox, including messages nobody attempted. Remove a required summary on purpose. If the score rises or stays perfect, inspect the denominator. Cross-check with an unchanged inbox in a different order. For independent requirements, count the requests that pass every requirement and report extra actions separately.

Inspect who disappeared at each join. If 80 of 100 cases can be graded and 60 pass, whole-population success could be anywhere from 60% to 80%. Recover a sample from the missing 20 before extrapolating. Check matches in both directions and compare revisions or cohorts. A matched identifier alone need not imply unchanged content.

See `workshop.suggester.conjunctive_unit_coverage` after checking that every expected case and requirement is represented. Treat a missing grade as unknown. To stress-test the scorecard itself, plant deliberate defects (empty draft, half-dropped items, invalid option, wrong-sized valid option) with `workshop.evaluator_audit.audit_planted_defects`, and calibrate reference-free checks on accepted examples first (`workshop.evaluator_audit.calibrate_reference_checks`, `python3 -m experiments.evaluator_audit`) so inapplicable checks return `None` instead of inflating pass rates.

## Which improvement would finish the most requests?

List every remaining blocker per request. Suppose 30 requests lack both indexing and retrieval, and eight others lack only formatting. Perfect formatting could finish eight. Indexing alone would finish zero if everything else were fixed in place. The pair could finish 30. Count requests whose entire set of blockers a proposal would resolve, including pairs when every single proposal looks weak.

Challenge the assumption that other blockers stay fixed. Temporarily supply a verified index on a development example and rerun the real retrieval stage. If retrieval now works, one failure caused two symptoms. If it still fails, supply a verified retrieval result too and check the final output. Use this to decide whether to build one capability or investigate a pair. Compare the recoveries with effort, regressions and remaining manual work.

Run `python3 skills/next-experiment/scripts/blockers.py --demo` (without dependencies) or `python3 -m experiments.blocker_unlocks` (`workshop.blocker_unlocks.rank_conjunctive_unlocks`) to contrast individual task share against whole-request conjunctive unlocks, spot universal keystones, and check whether the optimal second capability diverges by cohort while keeping ungraded requirements unresolved.

## Did the evidence change or did the clock move?

A digest takes the wrong route until its last message arrives. Replay the first message, then the first two, and so on in arrival order. Start each run from the same clean state. Find the **first** change in the decision. At that boundary, if the contract allows it, vary separately whether the message is informative and whether the batch is marked complete. Use an irrelevant message of the same form as a placebo. Repeat at the same size in a different order.

- If an empty completion event alone changes the route, inspect the completeness rule.
- If only content matters, find the smallest fact that changes it.
- If it follows order, compare two equivalent histories ending with the same visible facts. Check whether order carries genuine meaning before calling it a defect.

With a checkout, run `python3 -m experiments.decision_stability`. For within-stage prefixes, slice the event stream explicitly. The phase projector in `workshop.plan_time_dropout` retains whole stages.

## Did our suggestion become its own evidence?

On the same saved state, add the previous suggestion with its origin preserved. Separately vary whether that suggestion is visible as a preference and whether its result remains an available option. Keep explicit human corrections fixed. If the decision moves only with preference visibility, inspect evidence attribution. If removing the option drives the change, inspect availability. A repeat without any added suggestion checks ordinary instability.

To test this prospectively, preserve a small authorized group that never sees suggestions. Log eligibility, exposure and edits. Accepted defaults alone cannot tell you what people would have chosen independently.

## Is the best possible policy already too weak?

First, put a known acceptable choice through the real candidate generator and every guard. Distinguish absent, blocked, outranked, and selected but ineffective. Compare the options available in evaluation and in actual use with `workshop.suggester.audit_caller_candidate_parity`. Validate the judge on known acceptable and deliberately broken choices.

If the problem is excessive suggestions, group records that look identical at decision time. A deterministic filter using only those fields must treat a group alike. Try `workshop.filter_bounds.bound_filter_rejections` with the maximum number of verified useful suggestions you can afford to lose. For example, set `max_positive_loss=2` to allow two losses among 100 verified useful suggestions, counting each suggestion once. If even the upper bound misses the target, seek a new signal. An attainable sample target still needs testing on new groups. Never group by the outcome.

## How many answers could finish a case?

Suppose a message needs the right audience, timing and format. A user can confirm one binary fact at a time. Define the allowable questions before seeing the outcome. Never make “supply the correct output” one question.

1. Freeze the starting state and the independent completion check. For every case, replay all subsets of known answers through size three from that same state. Rerun the downstream decision each time. Two facts can help together even when neither helps alone.
2. Record the smallest successful subset per case. A smaller ungraded subset leaves the minimum unresolved. Failure through the budget says nothing about larger budgets or answers you could not obtain.
3. On the same cases, let a policy ask using only visible inputs, known question names and answers so far. Charge for unanswered questions. The policy may stop. Keep the evaluator, hidden answers, row IDs and future events out of its inputs.
4. For each budget report whole successes, newly solved cases, newly broken cases, unknowns and actual asks. The best subset per case in hindsight is an optimistic benchmark among tested answers. A real policy can get worse as it asks more. Compare its next gain with the time and effort of asking.

**Can the selector ever catch up?** Take two indistinguishable requests. One needs an audience correction and the other needs a timing correction. Each can be rescued by one question, but no single first question rescues both. Group cases with identical visible input and question menu. Within each group count successes for each possible first question and for stopping. Sum the best count from each group.

The report's `first_choice_bound` does this for one ask. It gives a range by scoring ungraded outcomes as failures and then successes. Unavailable answers consume an ask and leave the draft unchanged. If the upper end falls below measured hindsight wins, a different selector alone cannot close that gap on this sample. Look for a new observable clue or change the question menu. If most groups contain one case, the bound mainly reflects memorization. Exclude arbitrary identifiers. Combining merely similar inputs tests a more restricted policy.

Run `python3 -m experiments.question_budget` from a checkout. See `workshop.question_budget.evaluate_question_budget`. It treats answers as unordered facts. For categorical or integer answers, exact adaptive decision-tree bounds across budgets `0..K`, and recurring multi-answer rescue motifs across groups (often pointing to one missing rule rather than scattered errors), run `python3 -m experiments.intervention_budget` (`workshop.intervention_budget.evaluate_intervention_budget`). If asking changes state, measure ordered sequences separately. Fix the question menu and selector before using fresh evaluation data.

## Can a reserved holdout even separate two variants?

Suppose a conservative rule changes 280 items and a wide variant changes 750 items, yet only 5% of items carry reference labels and extra claims on unlabelled items incur zero penalty. If 90% of the 470 disputed items lack labels in both open and reserved cohorts, spending a reserved holdout read cannot measure the wide variant's false-positive cost and will turn a holdout into a noisy hyperparameter selector.

Before reading the holdout, run `workshop.intervention_budget.audit_disagreement_observability` on open-set item decisions (`variant_a`, `variant_b`, `reference`). Check `disagreement_observability_rate`, `unlabelled_expansion_share`, and `projected_holdout_labelled_disagreements`. When `holdout_can_arbitrate` is `False`, inspect or label a small open sample of the disputed items with an independent check and freeze one variant before touching the holdout.

## Do two changes need each other?

Run the four versions on a frozen cohort. Keep the evaluator independent. For saved observations, use the bundled `scripts/compare.py` relative to the skill directory. It reads whole-case outcomes and distinguishes joint rescues from hidden regressions. Report how many cases lack any outcome. Inspect those before generalizing from complete cases.

When only the pair helps, run A then B and B then A. Capture the first intermediate state where the versions diverge. Run B twice, once from the original state and once from the state after A. If its behavior changes, restore just the field A changed and repeat B. If this removes the effect, inspect who should supply that field. Mirror the comparison with A held fixed. If both orders work, test whether they satisfy independent requirements. For callable rules, see `workshop.rule_interaction_matrix.audit_rule_interactions`.

## Would anyone notice if we removed the action?

A status says success. From one checkpoint run the reference twice to estimate variation, then omit one action and then substitute a known effective action. Compare the immediate state and the final state independently.

- No immediate difference even for the substitute suggests a broken observer or an invalid test.
- An immediate difference that vanishes downstream suggests redundancy or a later overwrite. Stop after each subsequent action to locate it.
- A durable difference could be beneficial or harmful. Compare against the intended outcome before counting a win.

See `workshop.apply_repair_ledger.audit_vacuous_pass` for recorded evidence of empty results. Missing effect measurements stay unknown.
