# Experiments that separate causes

Pick the section closest to the evidence. Write down what would make the proposed explanation lose before looking at another case. The optional Python modules live in a Specialist Workshop checkout. Each comparison also works by hand.

## Can the score improve by doing less?

A summarizer gets more accurate after dropping difficult messages. Freeze the source inbox, including messages nobody attempted. Remove a required summary on purpose. If the score rises or stays perfect, inspect the denominator. Cross-check with an unchanged inbox in a different order. For independent requirements, count the requests that pass every requirement and report extra actions separately.

Inspect who disappeared at each join. If 80 of 100 cases can be graded and 60 pass, whole-population success could be anywhere from 60% to 80%. Recover a sample from the missing 20 before extrapolating. Check matches in both directions and compare revisions or cohorts. A matched identifier alone need not imply unchanged content.

See `workshop.suggester.conjunctive_unit_coverage` after checking that every expected case and requirement is represented. Treat a missing grade as unknown. To stress-test the scorecard itself, plant deliberate defects (empty draft, half-dropped items, invalid option, wrong-sized valid option) with `workshop.evaluator_audit.audit_planted_defects`, and calibrate reference-free checks on accepted examples first (`workshop.evaluator_audit.calibrate_reference_checks`, `python3 -m experiments.evaluator_audit`) so inapplicable checks return `None` instead of inflating pass rates.

## Did the problem disappear or did the check stop running?

An inbox assistant sends every long message to a new summarizer. The original summarizer’s error count drops to zero. The new route has no reviewer yet. How many summaries improved?

Freeze the original message list and one requirement that applies to both routes, such as preserving each due date. Follow every earlier failure. Count verified repairs, continuing failures and unknowns, including anything moved or dropped without a comparable check. Look for new failures among former successes too. A required summary missing from the final inbox is a failure when you can observe the omission. Missing evidence about delivery leaves it unknown.

Try a negative control. Change only the route label on a known bad summary and keep its text identical. If its grade improves, fix the evaluator before changing the assistant. Then restore the missing date and check that the grade responds. When work hands off conditionally across stages, audit exact obligation conservation with `workshop.role_handoff.audit_obligation_ownership` (`DeferralRecord`, `python3 -m experiments.role_handoff`) so deferred items dropped by the receiving stage or double-claimed across stages are charged directly to manual review. When comparing manual action debt across runs, track fixed step identifiers with `workshop.verified_debt.evaluate_verified_debt_budget` (`StepExecutionEvidence`, `python3 -S -m experiments.verified_debt`) so prior failures moved to unmeasured queues or covered only by stale cached passes remain in retained debt until fresh run-hashed execution verifies resolution, and certify an action cap only when the upper action bound clears it.

## Which improvement would finish the most requests?

List every remaining blocker per request. Suppose 30 requests lack both indexing and retrieval, and eight others lack only formatting. Perfect formatting could finish eight. Indexing alone would finish zero if everything else were fixed in place. The pair could finish 30. Count requests whose entire set of blockers a proposal would resolve, including pairs when every single proposal looks weak.

Challenge the assumption that other blockers stay fixed. Temporarily supply a verified index on a development example and rerun the real retrieval stage. If retrieval now works, one failure caused two symptoms. If it still fails, supply a verified retrieval result too and check the final output. Use this to decide whether to build one capability or investigate a pair. Compare the recoveries with effort, regressions and remaining manual work.

Run `python3 skills/next-experiment/scripts/blockers.py --demo` (without dependencies) or `python3 -m experiments.blocker_unlocks` (`workshop.blocker_unlocks.rank_conjunctive_unlocks`) to contrast individual task share against whole-request conjunctive unlocks, spot universal keystones, and check whether the optimal second capability diverges by cohort while keeping ungraded requirements unresolved.

## Did the evidence change or did the clock move?

A digest takes the wrong route until its last message arrives. Replay the first message, then the first two, and so on in arrival order. Start each run from the same clean state. Find the **first** change in the decision. At that boundary, if the contract allows it, vary separately whether the message is informative and whether the batch is marked complete. Use an irrelevant message of the same form as a placebo. Repeat at the same size in a different order.

- If an empty completion event alone changes the route, inspect the completeness rule.
- If only content matters, find the smallest fact that changes it.
- If it follows order, compare two equivalent histories ending with the same visible facts. Check whether order carries genuine meaning before calling it a defect.

With a checkout, run `python3 -m experiments.decision_stability` and `python3 -m experiments.prefix_replay`. For cold-start replays, project state with a strict allowlist (`workshop.prefix_replay.allowlist_projector`), perturb hidden future archive fields to check candidate, score and choice invariance (`audit_future_invariance`), release held items early only when their decision is invariant across unconfirmed option supersets (`filter_superset_stable_releases`), and separate candidate generation, upstream execution and completion flags via `cross_root_factors`.

## Did the caller forget something the user already told us?

Notify the last editor of a shared note. The histories **A → B → A** and **A → A → B** have identical editor counts. A caller that sends only counts makes the two requests look the same, yet the correct recipients differ.

1. Compare the inputs the receiving system actually gets. If it already knows the last editor, try a shared “notify last editor” action and verify delivery in both histories.
2. Otherwise, pass the last editor from the existing event log. Ask the user only if the distinction matters and cannot be recovered. A missing delivery receipt leaves the result unknown.
3. Try an intervening change. A possible recipient can keep the notification pending without authorizing delivery. Test what happens if the user returns to an earlier choice.

Run `python3 -m experiments.information_loss` from a Workshop checkout. Add `--json` for the full trace. The synthetic example includes **B → A → A** too. Summarizing the edits makes two requests look identical while preserving a correct choice for both. Sending counts alone loses a correct answer. Retaining the last editor restores it. In the control, the receiving service can already resolve the last editor, so retaining anything extra would be wasted work.

To audit your own flow, pass `SharedPlanCase` records to `workshop.audit_information_loss`. Put only the initial visible data in `visible`. Give each case its available choices with `True`, `False` or `None` for verified, rejected or untested. Put possible questions and their answers in `answers`. Keep the menus fixed through the steps. Pass ordered `stages` that each receive only the preceding state and named `facts` that each read one scalar from the initial data. Exclude identifiers, future events and grades from these functions.

Read `first_merge` beside `first_verified_loss`. A proven loss means even optimistic results after the merge fall below verified wins before it on the affected rows. Inspect `trace` for unknowns. Check `loss_by_budget` starting at zero. A lost team preference might leave the initial score unchanged while turning one follow-up into two.

The audit tests facts in increasing set size and breaks ties by name. `minimum_facts` restores the original verified win counts at **each** budget on this sample. An empty list means those counts already hold. A null result means no supplied combination recovered them. The search raises an error if it would exceed `max_subsets` (256 by default). Savings are worst-case question bounds for the supplied menu. Null savings mean the count was uncertain or outside the budget. Test the chosen facts again on independent cases before changing the caller.

**Check the middle too.** Suppose a draft needs review only when X and Y are selected without Z. The empty set, each single choice and the full set all agree. Only testing the pair reveals the reversal. In `filter_superset_stable_releases`, keep the exhaustive default for small menus. The faster sample can miss this case. If order matters, replay sequences separately (`python3 -m experiments.sequence_visibility`, `workshop.sequence_visibility.compress_consecutive_runs`, `audit_caller_history_visibility`), keep possible options distinct from confirmed ones (`workshop.batch_controls.partition_possible_vs_confirmed`), and separate role-specific option grants, explicit vetoes, and uncreated host endpoints across roles (`workshop.role_handoff.partition_role_conditioned_items`, `resolve_effective_role_options`).

## Did our suggestion become its own evidence?

On the same saved state, add the previous suggestion with its origin preserved. Separately vary whether that suggestion is visible as a preference and whether its result remains an available option. Keep explicit human corrections fixed. If the decision moves only with preference visibility, inspect evidence attribution. If removing the option drives the change, inspect availability. A repeat without any added suggestion checks ordinary instability.

To test this prospectively, preserve a small authorized group that never sees suggestions. Log eligibility, exposure and edits. Accepted defaults alone cannot tell you what people would have chosen independently.

## Is the best possible policy already too weak?

First, put a known acceptable choice through the real candidate generator and every guard. Distinguish absent, blocked, outranked, and selected but ineffective. Compare the options available in evaluation and in actual use with `workshop.suggester.audit_caller_candidate_parity`. Validate the judge on known acceptable and deliberately broken choices.

If the problem is excessive suggestions, group records that look identical at decision time. A deterministic filter using only those fields must treat a group alike. Try `workshop.filter_bounds.bound_filter_rejections` with the maximum number of verified useful suggestions you can afford to lose. For example, set `max_positive_loss=2` to allow two losses among 100 verified useful suggestions, counting each suggestion once. If even the upper bound misses the target, seek a new signal. An attainable sample target still needs testing on new groups. Never group by the outcome.

## Do we even need to ask a question?

Two visibly identical requests carry different archived human choices: one team picked `plan_a` (though `plan_a` and `plan_b` both succeed) and another picked `plan_c` (though `plan_b` and `plan_c` both succeed). Scoring against single historical picks falsely demands a question (`plan_a` versus `plan_c`), whereas intersecting verified-acceptable plans (`{plan_a, plan_b} ∩ {plan_b, plan_c} = {plan_b}`) solves both requests with **zero questions**.

Run `python3 -m experiments.shared_plan` (`workshop.shared_plan.synthesize_shared_plan`) to measure how many apparent conflicts vanish at budget `0` when you choose from the acceptable intersection, and solve the minimum worst-case adaptive question tree only when that intersection is empty.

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

### Can one answer settle several choices?

A digest contains two messages from Blue and two from Gold. All four start short. Ask whether Blue’s first message should be detailed, then ask the same for Gold. Keep these questions fixed and change only which messages use the answers.

Try all four possible pairs of yes/no replies. First assume each sender’s two messages need the same format. Count a digest only when all four messages are right.

| Where each answer goes | Correct digests |
|---|---:|
| Only the first message for that sender | 1 of 4 |
| Both messages for that sender | 4 of 4 |
| The first message and the other sender’s second message | 2 of 4 |

The last version changes the same number of settings through deliberately scrambled links. It still wins whenever both answers agree. On a second run, make Blue’s second message always require the opposite format from its first. The shared rule now gets zero right. This synthetic example tests the comparison, with no claim about how often preferences coincide.

**Can ordinary batching do just as well?** A group of five has an automatic advantage over editing one item at a time. Check prerequisites first. Use only links visible before asking. In replay and human review, compare the proposed group with a batch of the same size that starts with the same item. Choose the remaining members in a fixed order without using the proposed links. Match difficulty and eligibility for the action. If no credible match exists, report it and keep the request in the overall count.

Give both batches the same preview, question, time budget and option to split or decline. Never infer agreement from a completed record. Keep all original members in the score after a split, without quietly replacing rejected ones. Count each independent decision and any work left for later (`python3 -m experiments.batch_controls`, `workshop.batch_controls.evaluate_linked_vs_ordinary_batch`, and `bound_coupled_edit_rescue` when hard cases carry two categories of remaining edits). Introduce an exception in replay and check that it can be reopened. If ordinary batching ties on verified outcomes and effort, prefer the simpler version.

## Do two changes need each other?

Run the four versions on a frozen cohort. Keep the evaluator independent. For saved observations, use the bundled `scripts/compare.py` relative to the skill directory. It reads whole-case outcomes and distinguishes joint rescues from hidden regressions. Report how many cases lack any outcome. Inspect those before generalizing from complete cases.

When only the pair helps, run A then B and B then A. Capture the first intermediate state where the versions diverge. Run B twice, once from the original state and once from the state after A. If its behavior changes, restore just the field A changed and repeat B. If this removes the effect, inspect who should supply that field. Mirror the comparison with A held fixed. If both orders work, test whether they satisfy independent requirements. For callable rules, see `workshop.rule_interaction_matrix.audit_rule_interactions`.

### When you have only totals

Twelve requests have complete yes/no grades on every version. The baseline passes five. A passes three, B passes four and the pair passes ten. Did any request need both changes?

```sh
python3 scripts/compare.py --totals 12 5 3 4 10
```

Run this from the skill directory. The arguments are cohort size followed by passes for baseline, A, B and both. The pair succeeds where each single fails on **3 to 8** requests. Even with no overlap the singles cover at most seven. Yet the baseline could already pass all three. The pair could therefore be the sole success on **0 to 7** requests and the sole failure on **0 to 2**. These are separate possible ranges. Their extremes need not occur together.

For a target set of size T and alternatives with sizes S, the count unique to the target lies between `max(0, T − sum(S))` and `min(T, N − max(S))`. Apply the same reasoning to failures for new breaks. Recover the case rows when the range crosses your decision threshold. If membership changed or outcomes are missing, use the paired input with explicit unknowns instead.

## Would anyone notice if we removed the action?

A status says success. From one checkpoint run the reference twice to estimate variation, then omit one action and then substitute a known effective action. Compare the immediate state and the final state independently.

- No immediate difference even for the substitute suggests a broken observer or an invalid test.
- An immediate difference that vanishes downstream suggests redundancy or a later overwrite. Stop after each subsequent action to locate it.
- A durable difference could be beneficial or harmful. Compare against the intended outcome before counting a win.

See `workshop.apply_repair_ledger.audit_vacuous_pass` for recorded evidence of empty results or passed statuses carrying diagnostic errors (`DIAGNOSTIC_MASKED_FAILURE`). Missing verification evidence stays ineligible for training (`MISSING_VERIFICATION_EVIDENCE`). When isolating bad items inside a batch (`python3 -m experiments.bounded_repair`, `workshop.bounded_repair.isolate_and_verify_obligations`), freeze the full obligation list up front (`expected_unit_stages` in `conjunctive_unit_coverage`), reset to a clean snapshot before every probe, check for pairwise conflicts where two passing subsets fail together, verify the recombined batch before committing, and charge set-aside items as manual work.
