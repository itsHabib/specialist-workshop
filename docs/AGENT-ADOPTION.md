# Agent Adoption Guide: Applying Specialist Workshop to Any Host System

This guide shows a coding agent how to apply **Specialist Workshop 2.0** (`workshop/cascade.py`, `workshop/counterfactual.py`, `workshop/verifier_train.py`, `workshop/multimodal.py`, `workshop/edge_export.py`, and `skills/`) to an existing deterministic planner, solver, or decision host.

---

## 1. Install the Companion Agent Skills

Copy the three portable skills into `~/.claude/skills/` or `~/.codex/skills/` (or sync via `skill-sync`):

```sh
cp -R skills/first-slice skills/counterfactual-data-engine skills/invariant-cascade-bakeoff ~/.claude/skills/
```

- **`first-slice`:** Scout existing host constraints -> define the 3-layer depth stack -> run sequential `Systems Builder -> Craft Finisher -> Blind Breaker` passes.
- **`counterfactual-data-engine`:** Instrument multi-step hosts to log leak-free candidate sets `(group_id, state_features, candidates[], admissible_flags, violation_codes, downstream_outcome, repair_traces)`.
- **`invariant-cascade-bakeoff`:** Separate deterministic pre/post constraint guards from learned candidate ranking, and benchmark every model against lookup-table and tree baselines on end-to-end replay.

---

## 2. Five-Step Recipe for an Existing Host Codebase

### Step 1 — Reconstruct Counterfactual Episodes (Even From Final-Only Snapshots)
If historical archives only store finished human outputs rather than live decision traces:
1. Extract the raw problem inputs (before human edits) and run your pure deterministic candidate generator offline to emit `(state_features, options[1..K], incumbent_choice)`.
2. Match the finished human choice against `options[]` (`human_in_options` audit catches candidate-generator blind spots immediately).
3. Wherever `incumbent_choice != human_choice`, run your deterministic verifier / simulator on **both** choices to distinguish **objective rescues** (`incumbent` failed verification while `human_choice` passed) from **valid style ties** (both passed cleanly).
4. Also log any pre-commit options rejected or unticked in UI preview so survivorship bias never hides obvious planner misses.

### Step 2 — Run a State-Aliasing Collision Check Before Adding Model Capacity
Before training larger models, group held-out records whose normalized `state_features` vectors are nearly identical yet systematically diverge in verified outcomes. High-entropy collision clusters indicate **missing deterministic features in `state_features`** (or spatial shape lost by scalar averages, solvable by fusing a `16x16` / `32x32` spatial patch via `workshop/multimodal.py`).

### Step 3 — Wrap Decisions in the Guard Sandwich (`ConstraintGuard`)
Never rely on model weights to enforce hard domain invariants:
1. **Pre-mask (`legal_actions`):** Remove inadmissible candidates in deterministic code *before* scoring, and check that accumulated user-taught rules do not over-prune historical valid choices (`false_vetoes == 0`).
2. **Fail-closed pins:** Verify schema/feature version and policy hash before scoring; fall back to `incumbent` on any mismatch, and represent missing downstream verification joins explicitly as `UNVERIFIED` rather than `0` errors.
3. **Post-verify + bounded ranked recovery:** Validate the top pick deterministically. On uncertain margins, if Candidate #1 fails verification, automatically try Candidate #2 from the ranked admissible list using structured `{violation_code}` repair conditioning (`VerifierRewardTrainer`).

### Step 4 — Run the Mandatory 4-Way End-to-End Bakeoff (`GroupWalkForwardSplit`)
Partition strictly by top-level `group_id` (plus `cutoff_ts` + outcome-horizon purging for time series) and compare four policies side-by-side on end-to-end completion:
0. Current deterministic `incumbent` rule
1. Empirical bucket lookup table
2. `< 0.1 ms` regularized decision tree (`Tier0LookupTree`)
3. Calibrated **3-Tier Abstention Cascade** (`Tier 0 Lookup/Tree -> Tier 1 Verifier-Trained Specialist -> Tier 2 Offline/Teacher Oracle` via `ThreeTierCascade`)

When evaluating shadow disagreements against a pre-filled UI default, report **Override Rescue Rate** (rows where the operator changed `incumbent`) alongside headless verification ties to avoid status-quo inertia bias.

### Step 5 — Compile Winners to Zero-Dependency Edge Code (`edge_export.py`)
Once a cascade beats simpler baselines on held-out replay, compile it into a `< 50 KB` standalone `.mjs`, C99 `.h`, or stdlib `.py` module (`python -m workshop.edge_export`) and assert `100%` bit-exact parity against Python evaluation before shipping.
