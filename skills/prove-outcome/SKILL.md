---
name: prove-outcome
description: Use when an agent must choose between multi-step plans, verify the final user result, or leave a repeatable investigation for another agent. Works from local evidence and checks the chosen plan on fresh cases.
---

# Prove the outcome

An export succeeds. At the destination, two distinct records with the same label have become one. A check at the receiving end would have caught the loss. Start there.

Keep project vocabulary, measurements, private examples, notes and adapters in the owning project. In a shared skill, retain only a reusable method demonstrated on independently invented inputs. Before a fresh trial, check that the agent received only the intended brief and approved evidence. Discard a contaminated run.

## Set the destination before optimizing

1. Write one sentence stating who should be able to do what, and name a plausible false success. Inspect a real output or the customer's acceptance test. If two readings lead to different decisions, explain the choice early.
2. Work backward from the final observable result. For each dependency name the independent measurement, bound, and evidence source. Preserve the caller's fixed choices. Separate required checks from preferences like speed. Use a rejected example to check that the evaluator can actually say no.
3. Freeze the baseline, the smallest competing change and a credible alternative. Reserve genuinely different cases grouped by origin. Use only facts visible at the time of the choice. Keep outcomes, hidden answers and later events out of the decision inputs.

## Test the judge before trusting its answer

When building or adapting a verifier, run these controls on a disposable copy. They apply even if you write your own checker.

- Start with a known success. Corrupt one final item while leaving its success flag intact. The check should reject the change.
- Remove an expected case, then remove all evidence. Neither run may certify completion. Build the expected set independently of the returned rows. Require at least one expected case and exact coverage before using `all(...)`. Count duplicate IDs before converting to a dictionary or set.
- Preserve a valid empty result. A measured request that correctly returned zero items is different from zero requests measured. An unavailable reading is unknown.

If a control fools the verifier, save that reproducer, repair the verifier and rerun the original successes before optimizing. Report controls you could not run.

## Run the comparison

For a finite comparison with integer measurements, use [the local command](references/format.md). It works offline with standard Python 3.12+. Try `python3 -IS scripts/demo.py NEW_DIRECTORY` from this folder. When a goal and observations already exist, start with `python3 -IS scripts/outcome.py compare GOAL DEVELOPMENT --json`. Read the failing and missing checks separately.

Run each plan from the same untouched state through the actual receiving step. Keep failed attempts. Use independent observations. A model's confident verdict, a cached success, or an earlier phase finishing cannot substitute for a missing result. If the task has no trustworthy measurement, state the smallest observation needed and leave it open.

## Locate the decision that matters

- Find the first unresolved prerequisite on each affected path. That narrows the search. It does not establish cause.
- Try a pair differing in just one setting. Predict which case should improve and which success must stay unchanged. Replay both through the end. When a change fixes one case and breaks another, retain both as regression cases.
- If all plans fail, compare the earliest failures and test the cheapest explanation that would change your next move. If a preferred plan lacks evidence, distinguish the best **verified** choice from the unresolved alternative and name the missing measurement. Never silently drop a hard case.
- Save the decision before opening reserved cases. Run only the frozen choice. A failed confirmation stays failed. Start a new comparison with new reserved cases after revision. Never pick a substitute on those answers.

## Leave something the next agent can use

Give the decision and its limits first. Save the goal, versioned inputs, untouched observations, decision, confirmation and exact replay command locally. Finish with one small lesson in this form.

> When ___, try ___ first because case ___ changed from ___ to ___. Keep ___ as the counterexample. Recheck ___ if ___ changes.

Distinguish an observed contrast from a causal claim. Include the first unresolved fact and how to measure it. If the only evidence is synthetic, say so. Keep private records in the project that owns them.
