---
name: ask-workshop
argument-hint: "[messy CSV/JSON rows, rollout logs, second-verifier scores, or before/after predictions]"
user_invocable: true
description: Get one checked next command for a decision or rollout dataset. Track progress, separate dataset scopes and guard against regressions.
---

# Ask Specialist Workshop

Start with `workshop_guide_me` and a goal or local file, for example `{"input":"rows.jsonl","scope":"synthetic_lab"}`. From a shell use `python3 -B -S -m workshop guide --input rows.jsonl --scope synthetic_lab`. Without data, supply `--goal "Flag late parcels"` instead of a file.

Run only `next_command`. Respect `blocked_now` and stop when the command is null. Use a separate `--state` for each dataset. If a metric is unmeasured, use `advise preflight --dataset rows.jsonl --scope synthetic_lab` on observed cases before blocking training. Keep reserved data out of training.

Mount the zero-dependency stdio MCP server in `.mcp.json`.

```json
{
  "mcpServers": {
    "specialist-workshop": {
      "command": "python3",
      "args": ["-B", "-m", "workshop", "mcp"]
    }
  }
}
```

## Individual diagnostics for custom comparisons

1. **`workshop_generalize_problem`** — Pass `goal_summary`, 5–50 raw `sample_records`, `mistake_costs` (`fp_cost`, `fn_cost`), and optional `latency_budget_ms`.
   - Returns 1 of 7 canonical decision archetypes, rejects trivial row-index group keys (`row_id`), flags repeated-group leakage (`user_id`, `scene_id`, `session_id`), and emits a runnable Python adapter.
2. **`workshop_diagnose_and_next_step`** (or **`workshop_check_second_verifier`** before stacking a 2nd judge) — Pass your intake or normalized records.
   - Returns `< 400` tokens with exact `evidence_numbers`, **1** `do_this_next` command, and `blocked_traps` (`do_not_do` rules blocking premature GRPO on zero support, `0.90`-correlated judges, Brier-vs-cost traps, and uncoupled seed draws).
3. **`workshop_ratchet_compare`** — Pass `before` and `after` predictions plus `ratchet_path` (`.workshop_ratchet.json`).
   - Enforces 5 simultaneous gates (group-leakage, asymmetric Bayes cutoff cost, per-case retention, worst-slice loss, and latency/parity). Automatically outputs `REVERT_REGRESSION` if average score improved while asymmetric cost or old solved cases degraded.

When `diagnosed_bottleneck` reaches `FRONTIER_READY` (or `NATIVE_KERNEL_LATENCY_BREACH`), call **`workshop_compile_edge_bundle`** to compile a `<= 1e-12`-parity `clang -O3` C11/C99 native library or `#FAF8F4` SHA-256 pre-commit instrument.

## Zero-MCP Shell Fallback

```sh
python3 -B -S -m workshop mcp --self-test
python3 -B -S -m workshop advise generalize --input problem.json
python3 -B -S -m workshop advise next-step --input problem.json --ratchet .workshop_ratchet.json
python3 -B -S -m workshop advise ratchet --before before.json --after after.json --ratchet .workshop_ratchet.json
python3 -B -S -m experiments.advisor_lab.evaluate_advisor
```
