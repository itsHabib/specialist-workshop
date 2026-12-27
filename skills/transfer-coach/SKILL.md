---
name: transfer-coach
description: Use when an agent has a plausible shortcut but cannot show it works, a good score hides failures, or a weaker model needs to turn a mistake into a reusable check. Requires the Workshop checkout.
---

# From a wrong answer to a better rule

The user should leave with a working improvement, a case that used to fail, and a clear reason to trust or reject the change. Keep examples local. Run commands from the Workshop root with Python 3.12+.

1. Name the decision, the facts visible at the time, and who can independently say whether the answer is right. Start with the simplest rule. If no independent check exists, show the ambiguity and ask for one separating example.
2. Before implementing more, predict what happens on an ordinary case and a trap. Try a duplicate for counting, a tie for ranking, an empty group for aggregation, a reordered event for state, or an exact boundary for intervals. Work the answer out separately. If both pass, proceed to normal verification.
3. If a plausible approach fails, minimize the failure. Run `python3 -m experiments.transfer_lab find "intervals"` with words from your problem or use `list`. Choose one lesson by the assumption it tests. Try it before revealing the repair. Explain where the analogy breaks.
4. Implement two competing approaches on tiny inputs. Get the machine to enumerate cases and compute answers. Never ask the language model to fill in long answer tables by eye. For competing predictions use `probe` to choose what to label next. For existing labeled runs use `diagnose`. See [formats](../../experiments/transfer_lab/README.md).
5. If identical visible facts demand different answers, check labels, timing and omitted information before changing the algorithm. If every strategy is contradicted or the pool cannot separate them, say so. A lone survivor still needs an independent challenge.
6. Freeze the chosen change. Evaluate on a different family held back from development. Compare paired gains, losses, cost and abstentions against the simple rule, including the version without the model. Keep the simpler approach on ties. Do not move a failed test into practice and reuse its original score.
7. Save one small regression test with the failure, mechanism and limits. Retain a lesson only if it helps on fresh cases. Retire it if an assumption changes. If the user needs to explore the tradeoff, use the existing craft-lab skill.

## First exercise

Two reports agree on 3 of 4 answers. Is the second safe to substitute? Run `python3 -m experiments.transfer_lab demo` and identify who loses a correct result. Then run `python3 -m experiments.transfer_lab select 1`, choose a rule and rerun with `--pick A` or your choice. Inspect the first counterexample. Repeat with `select 9`. Why would stopping at a single survivor be dangerous?

Keep the final handoff short. Show the smallest failure, the tested patch, the exact rerun and one remaining limitation.

## When no tool fits

Run the [discovery and retirement exercise](../../experiments/transfer_lab/README.md#when-the-menu-has-no-right-answer). Identify which operation the old menu lacked. Compose the smallest bounded alternatives and ask for a case that distinguishes the closest pair. Keep the recipe, counterexample and input limits together. At reuse, get a fresh label under the current rules. If it contradicts the recipe, retire it for that context and demonstrate a replacement. Report tool results separately from what an unaided agent can do.

If every available count rule fails, try the [threshold learner](../../experiments/transfer_lab/README.md#learn-a-missing-count) to separate an unknown count from overlapping matches. Ask for its next label instead of choosing among tied explanations. Test a different pattern and a value just above the inferred count.

## Before training a better chooser

Suppose an agent must fill two slots in one move. It can write either slot. Can any amount of training make it fill both? Run `python3 -m workshop.action_reachability`. The first goal takes one changed decision. The second has a joint conflict even though each slot can be filled individually.

For your own labeled development rows, use independent, finite menus in a fixed order. Supply a deterministic replay function that accepts each tuple of choices and returns a fixed sequence of integers or None. None means an explicit empty field. Every field must match.

```python
from workshop.action_reachability import assess, require_reachable

def replay(path):
    return (1, None) if path == ("left",) else (None, 1)

finding = assess([("left", "right")], ("left",), (1, 1), replay)
print(finding.status, finding.conflict)  # impossible (0, 1)
```

For a repairable row, inspect the closest successful choices. For an impossible row, inspect missing fields or the inclusion-minimal conflicting set, then test one extra action on fresh cases. An unknown result means the replay limit ran out. Keep every row in the denominator. Use `require_reachable(findings)` before fitting to block incomplete or impossible sets. Keep labels, repairs and witnesses out of evaluation prompts.

## Which operation is missing?

A tool can rotate a string. Your agent tried once and failed. Ask it to change xyz into zxy, then into yxzz, with two moves each. Predict which target needs a new operation. Run `python3 -m workshop.operation_repair` to see both witnesses.

The first task takes two rotations. The second needs both a swap and a duplication under the example's rewrite rules. A rewrite like `(2, (1, 0))` reads a two-symbol window and emits the second symbol followed by the first. The action also records where that window starts.

Use [repairs](../../workshop/operation_repair.py) offline with a finite action generator. First allow no additions. If a witness exists, improve search or training. Otherwise generate candidate edits independently of the answer and rerun. Each returned set is sufficient and no strict subset works within the depth bound. Count a repeated operation once. An empty result rules out only the supplied options at that depth. Record SearchLimit as unknown. Replay witnesses independently, freeze the vocabulary, then compare on fresh tasks. Never expose labeled search results during evaluation.

For a transformation described by examples, [infer a program and ask a separating question](../../experiments/transfer_lab/README.md#can-two-examples-teach-an-agent-the-wrong-program). Run `python3 -m experiments.transfer_lab.induce` for the demonstration. Check the vocabulary against the task before trusting consensus. Seek an independent example with a different length or repetition pattern.
