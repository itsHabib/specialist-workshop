# Specialist Workshop

**[Find a shortcut that fails](experiments/transfer_lab/README.md)** · Two rules score equally. Which one breaks a previously correct decision? Run `python3 -m experiments.transfer_lab` or give your agent the [transfer coach](skills/transfer-coach/SKILL.md).

**[Teach a flock to fly](docs/GROVE.md)** · Draw a route around a rock. Watch 1,000 flights, undo a borrowed move and see which flyers can still land when the wind changes. Open `/grove` on the local app or run `python3 -m workshop grove --out Grove.html` for the offline version.

**[The broken windsock](docs/GROVE.md#the-broken-windsock)** · Pick a flyer for two deliveries, watch both trips at once and decide when a new route should take over. Download your flight plan as runnable JavaScript.

**[Build an interactive lab](docs/INTERACTIVE-LABS.md)** · Start with your own goal using `python3 -m decision_workshop lab init --help`. Compare existing runs with [a five-case example](docs/INTERACTIVE-LABS.md#start-with-two-recorded-runs). When totals tie, [look for a gain and a regression in the same group](docs/INTERACTIVE-LABS.md#stress-a-decision-that-looks-unchanged). For a fitted rule, run `python3 -m decision_workshop lab demo --out my-lab` and open `my-lab/index.html`. Pick a strategy, find its largest loss and try a decision before seeing the answer. The [craft-lab skill](skills/craft-lab/SKILL.md) helps an agent design its own experiments.

**[What should we try next?](skills/next-experiment/SKILL.md)** Give an agent one line, `Use $next-experiment on this project.` It will look for competing explanations and propose the cheapest test that could change your decision. [Use it with or without installation](docs/AGENT-ADOPTION.md#start-with-one-question).

**[Improve a decision](docs/IMPROVE.md)** · Start with a choice you make repeatedly. Measure an alternative on one case, compare small rules, then check a frozen choice on new cases. Take the resulting Python function with you. When it gets something wrong, bring the observation back.

**Find out whether you need a lookup table, a `0.05 ms` decision tree, a verifier-trained specialist, or a frontier LLM—then compile the winner into `< 50 KB` of zero-dependency code.**

**[Agent Adoption Guide](docs/AGENT-ADOPTION.md)** · **[Portable Agent Skills](skills/)** · **[Hands-On Project Course (Free to Learn)](https://github.com/itsHabib/free-to-learn/tree/main/courses/specialist-cascade-lab)** · **[Decision Maker CLI](docs/DECISION-MAKER.md)** · **[Design](docs/DESIGN.md)**

Most narrow engineering decisions do not need a slow, unguarded frontier LLM in the inner loop. Specialist Workshop lets you wrap candidate choices in **deterministic constraint guards**, train small specialists on **counterfactual outcomes and diagnostic repairs** (fusing scalar invariants with **`16x16` / `32x32` spatial patches** under leak-free group/walk-forward splits), stack them into a **self-shrinking 3-tier abstention cascade**, and export the finished policy into standalone `.mjs`, C99 `.h`, or Python stdlib files.

![Task packages in Specialist Workshop](artifacts/public-packages-desktop.png)

---

## Headline results across benchmarks

| Benchmark | Baseline vs. Specialist / Cascade | What it demonstrates |
| --- | --- | --- |
| **Workshop 12.0: Live `@evaporate` self-distilling endpoints, AST branch X-Ray & CEGIS auto-repair, mathematical pipeline blame X-Ray, 4-target proof-carrying edge compiler (`.py`, `.mjs`, `.go`, ISO C99 `.h`) & offline Browser Studio** (`workshop/evaporate.py`, `workshop/ast_xray.py`, `workshop/pipeline_ceiling.py`, `workshop/proof_carrying_edge.py`, `workshop/studio_export.py`) | `OracleEvaporator` (`@evaporate`) routes live traffic into cryptographic open/sealed cohorts (`CryptographicModuloGroupSealer`), promotes the simplest verified Occam rung (`Lookup < Depth-3 Tree < Repaired Ensemble`) via `AdaptiveHoldoutWearTracker` (`0` holdout violations, `>= 75%` post-promotion calls served locally on the flagship demo), and reverts to the teacher on empirical Fisher step-change drift; `xray_policy_function` harvests branch splits directly from Python ASTs (`harvest_polyglot_thresholds` extracts Go/JS splits), detects dead shadowed branches and non-monotone cliffs, and repairs them into `< 15 KB` `VerifiedEdgePolicy` tables; `diagnose_pipeline_ceiling` quarantines unique high-cardinality IDs, proves exact stage-by-stage deterministic accuracy ceilings, and pinpoints minimal upstream field rescues; `compile_proof_carrying_bundle` compiles bounded `< 15 KB` verified policies into **`< 25 KB` zero-dependency `.py` / `.mjs` / `.go` / ISO C99 `.h`** modules (`~5–8 KB` on 36-cell benchmarks) with `certificate.json`, rolling `lgamma` Fisher drift canaries, and sealed artifact hashes (`100.0%` 4-compiler parity). | Turns live slow oracles into self-compiling proof-carrying edge modules, proves mathematical pipeline impossibility before wasted downstream retraining, repairs hidden legacy `if/elif` cliffs straight from Python ASTs, and runs 100% offline in the interactive `/studio` HTML workbench. |
| **Workshop 10.0: Exact poset dominance quotients (`< 15 KB` edge export), sequential holdout wear ledgers, blind 2-round consensus arbiters & exact Fisher step-change detectors** (`workshop/dominance_quotient.py`, `workshop/holdout_wear_budget.py`, `workshop/blind_consensus_arbiter.py`) | `DominanceEnvelopeQuotient` collapses identical `(equivalence_key, normalized_axes)` tuples and evaluates two-sided upper/lower antichains + greedy cone bisection for **`5×–50×` fewer oracle queries** at **`100.0%` exact brute-force parity** (`0` false positives, `0` false negatives), compiling to **`7.1–11.7 KB` zero-dependency `.py` / `.mjs` / ISO C99 `.h`** (`128` classes); `AdaptiveHoldoutWearTracker` bounds cumulative sequential alpha expenditure (`<= total_alpha`) across O'Brien-Fleming / Pocock / Holm-Šidák / Exponential schedules, masks holdout micro-noise via Dwork Thresholdout, and blocks unsealed multi-rule release bundles; `AnonymizedCrossExamArbiter` enforces SHA-256 reviewer anonymization and anti-steamroll minority blocker protection; `TemporalStepChangeDetector` isolates post-release regressions via overflow-safe `math.lgamma` exact Fisher testing. | Eliminates redundant oracle evaluations on monotone catalogs, prevents silent holdout overfitting and untested rule-bundle releases, stops sycophantic or majority-steamrolled committee reviews, and pinpoints exact regression step-changes. |
| **Workshop 9.0: Feasibility-first scorecards, rule-interaction auditing, causal plan-time lifecycle dropout, 4-state ownership reconcilers, composite referential rebind guards & bidirectional cache integrity** (`workshop/feasibility_agreement_split.py`, `workshop/rule_interaction_matrix.py`, `workshop/plan_time_dropout.py`, `workshop/declarative_reconciler.py`, `workshop/referential_rebind_verifier.py`, `workshop/bidirectional_cache_guard.py`) | `FeasibilityVsHabitScorecard` enforces hard feasibility (`<= 2%` false vetoes) ahead of habit mimicry with group-bootstrapped paired CIs; `RuleCompositionOrderVerifier` catches upstream rule starvation and reject-cascade noise inflation and synthesizes non-interfering rule orders; `CausalPlanTimeStateSimulator` flags `t0` cold-start silent suppression hidden by completed archive benchmarks; `FourStateOwnershipReconciler` eliminates foreign-lineage partial-adopt corruption, freezes human-overridden items, and verifies Pass-2 convergence via $O(K)$ dirty-scope readback (`63/64` untouched reads avoided); `ReferentialRebindGuard` prevents composite `(scope_id, item_id)` orphan/invalidation regressions across UUID rotations; `BidirectionalCacheGuard` + `PayloadPresenceSanitizer` catch additive cache drift and zero-entity container envelopes. | Prevents multi-rule composition bugs, archive-vs-live cold-start cliffs, human-override clobbering, rotated-ID orphan leaks, and additive cache staleness before production rollout. |
| **Workshop 8.0: Feasibility-releasing claim DAGs, intake/namespace/handoff guards, *Primum Non Nocere* draft quarantine, cryptographic group sealer & `< 50 KB` cohort habit tie-breaker** (`workshop/claim_fallback_dag.py`, `workshop/intake_sanitizer.py`, `workshop/namespace_join_auditor.py`, `workshop/handoff_contracts.py`, `workshop/clean_draft_quarantine.py`, `workshop/sealed_hash_ledger.py`, `workshop/habit_tiebreaker.py`) | `FeasibilityReleasingClaimDAG` lifts whole-batch DAG completion from **`0/100` -> `100/100`** (`6.7 ms` / 1,000 nodes) by releasing infeasible specialist claims to generalist lanes; `orient_vectors_by_enclosure` scores **`6/6` (`100%`)** on heavy-cavity annular keyspaces where centroid dot-products score `0/6`; `PrimumNonNocereDraftFilter` reduces operator cleanup burden by **`75.0%`** (`138.0 -> 34.5`); `FeasibilityFirstCohortTieBreaker` holds **`100.0%`** validity (`0.0%` loss vs `50.6%` unconstrained prior), trims jumbo-resource default selection **`92.3% -> 20.8%`**, lifts sealed-holdout cohort agreement **`25.6% -> 98.2%`**, and compiles to **`9.9–12.9 KB` bit-exact `.py` / `.mjs` / C99 `.h`** (`max_score_diff = 0.0` across 100 vectors). | Eliminates silent pipeline starvation, zero-clamped extent traps, cloned-namespace ID shifts, Hoare producer/consumer threshold mismatches, high-burden broken draft steps, holdout leakage, and jumbo-default over-provisioning. |
| **Workshop 5.0: Scoped objectives, transient guards, fidelity ledgers, binary gates & `uint8` HistGBDT** (`workshop/scoped_objective.py`, `workshop/transient_guard.py`, `workshop/apply_repair_ledger.py`, `workshop/binary_stage.py`, `workshop/fast_hist_gbdt.py`) | `ColumnMajorHistGBDT` cuts post-root row accumulations by **`>= 50%`** via `O(bins)` sibling subtraction + `SHA-256` deterministic folds (`examples/fast-hist-gbdt-golden-vectors.json`); `TransientObservationGuard`, `AsymmetricBinaryGateCascade`, and `ColumnMajorHistGBDT` compile to **`< 50 KB` bit-exact C99 `.h` / `.mjs` / `.py`**. | Stage-scoped Pareto chain ranking, friction-bounded unit sizing, corroborated `k_of_m` telemetry guards, host-defect vs model-miss ledgers, and regime-asymmetric binary stage gates eliminate cross-stage and deployment pitfalls. |
| **Workshop 4.0: Conformal sets, 2-margin GBDT, cohesive set-cover & Doubly-Robust eval** (`workshop/conformal.py`, `workshop/listwise_gbdt.py`, `workshop/set_cover_search.py`, `workshop/off_policy.py`, `workshop/slice_finder.py`) | Hierarchical `GroupSplitConformalSet` holds guaranteed $\ge 1 - \alpha$ group-equal coverage at $N_{\text{eff}} = 30$ imbalanced clusters; `MultiValidListwiseBoostedRanker` (`0` tie penalty) compiles to **`< 50 KB` bit-exact C99 `.h` / `.mjs` / `.py`**; `DoublyRobustCascadeEvaluator` recovers true `+0.22` policy lift under `85%` status-quo UI anchoring; `CohesiveSetCoverPlanner` + `CopyOnWriteBeamSearch` eliminate split-component faults with `0` prefix recomputations. | Calibrated multi-choice abstention, tie-aware tree boosting, zero-copy Lagrangian search, off-policy debiasing, and automated `ResidualFailureSliceMiner` (`--report-slices`) work together end-to-end. |
| **5-stage distributed SQL pipeline synthesis (Out-of-Sample LOFO)** (`workshop/program_composer.py`, `examples/multi-stage-query-pipeline.json`) | Unseen-Family LOFO stage accuracy **`86.8%`** -> Chronological + `T0.5` Twin Memory **`93.8%`** (**`+6.9%`** lift); held-out LOFO chain hits **`94.8%`** strategy / **`98.4%`** resource equivalence, **`0.0%`** guarded chain drop (vs **`+5.7%`** drop without Upstream-Confidence Guard), **`9`** auto-rescued violations, **`85.0%`** Top-2 tie recall, and **`0`** DAG violations. | Separating raw-graph clustering, DAG precedence, `T0.5` causal twin memory, residual quota sizing (`>= 0.6`), and `Top2BatchVerifier` beats naive unguarded cascades on held-out LOFO replay. |
| **Anti-stubborn-agent Step-0 preflight gate** (`workshop/preflight.py`) | Mechanically refuses **9** training/eval failure modes (`INVERTED_CASCADE_ORDER` through Trap D `BARE_PIPELINE_SNAPSHOT_LEAKAGE`, plus `EMPTY_RECORDS`) before any model fits; includes `auto_remediate_records` (`--write-sanitized`) and `CommitteeDisagreementGate`. | Blocks candidate-blind features, over-zealous guards (`> 2%` pre/post/combined false veto), unpooled correlated jobs, tiny-dev margin overfitting, information-ceiling text escalations, and snapshot leakage up front. |
| **2D PCB trace routing & counterfactual repair** (`examples/pcb-clearance-routing.package.json`) | Behavioral cloning stalled at **`75% -> 75%`** across 3 retries (`6` violations unmasked); counterfactual verifier-reward + diagnostic repair hit **`75% -> 100%`** with **`0` violations**. | Standard cloning repeats its first error; conditioning on `(failed_action, violation_code) -> repair` unlocks bounded retries. |
| **Self-shrinking 3-tier cascade** (`workshop/cascade.py`, `24` held-out board families) | Round `0 -> 3` auto-distillation shrank Tier-2 Teacher calls **`100% -> 4.2% -> 0.0%`** at **`100%` verified accuracy**, compiling to **`42 KB` bit-exact `.mjs` / `.h` / `.py`**. | Calibrated margin abstention + nightly distillation compiles away expensive teacher calls over time. |
| **Validator-guided retry economics** ([docs/RETRY-EXPERIMENT.md](docs/RETRY-EXPERIMENT.md)) | `GPT-5.6 Luna` matched `GPT-6 Astra` at **`12/12`** after one validator-guided repair at **`38.5×` lower API cost** (`$0.00358` vs `$0.13805`, `1.75s` vs `2.15s`). | A smaller model paired with deterministic validator errors beats one-shot frontier calls on cost and latency. |
| **Two-stage pipeline shift** ([experiments/import_recovery](experiments/import_recovery/README.md)) | Swapping Stage 1 fixed `+50` first attempts, yet end-to-end completions stayed at `193/256` until Stage 2 retrained on the shifted failures (`240/256`, tying coded handler). | Improving an upstream classifier in isolation shifts edge cases downstream; always grade the end-to-end chain. |
| **Shared verification budget** ([experiments/date_probe](experiments/date_probe/README.md)) | Decision tree corrected **`502`** dates vs BERT **`497`** and largest-feed-first **`420`**—and a plain historical error-rate table also corrected **`502`**. | Always benchmark empirical lookup tables and `< 0.1 ms` trees before shipping neural weights. |

---

## Quick start (zero model downloads required)

Python 3.12+ runs the Cascade & Edge Workbench, counterfactual trainer, deterministic controls, and test suite out of the box (Apple Silicon is only needed if you also run local MLX QLoRA text adapters):

```sh
git clone https://github.com/itsHabib/specialist-workshop.git
cd specialist-workshop
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/uvicorn workshop.app:app --host 127.0.0.1 --port 8787
```

- Open **http://127.0.0.1:8787/studio** (or export a zero-server single-file HTML copy via `python3 -m workshop studio --out studio.html`) for the **Proof & Evaporation Studio**: stage-by-stage pipeline ceiling blame, exhaustive cell-cliff CEGIS repair, single-variable counterfactual flips, rolling Fisher drift canary simulation, and in-browser `.go` / `.py` / `.mjs` / ISO C99 `.h` compilation.
- Or drive the closed loop from the unified flagship CLI:
  ```sh
  python3 -m workshop xray path/to/policy.py:choose --actions DEFER,QUEUE,EXPEDITE --monotone urgency:non_decreasing --out-policy policy.json
  python3 -m workshop ceiling path/to/traces.jsonl --target-accuracy 0.95 --format text
  python3 -m workshop compile policy.json --out-dir dist/ --targets py,mjs,go,c --verify-parity
  python3 -m workshop evaporate-demo --inject-drift --out-dir dist-evap/
  ```
- Open **[Improve a decision](http://127.0.0.1:8787/improve)** to start from incomplete observations. [Run the example](docs/IMPROVE.md) or [try a second decision in a standalone program](experiments/bookmark_trial/README.md).
- Open **[Decision lab](http://127.0.0.1:8787/lab)** to compare two trees against your current choices. [Inspect the losses, add an example, and take the result with you.](docs/DECISION-LAB.md)
- Open **http://127.0.0.1:8787/cascade** for the interactive **3-Tier Cascade, Counterfactual Repair & `< 50 KB` Edge Compiler Workbench**.
- Open **http://127.0.0.1:8787/packages** to import task packages (`examples/pcb-clearance-routing.package.json`, `examples/support-intake.package.json`, `examples/roxiq-planning.package.json`, `examples/ci-practice.package.json`), run baselines, inspect errors, and version immutable corrections.

### Where did the system lose information?

Run `python3 -m experiments.information_loss` with no extra dependencies. Follow three synthetic edit histories through a notification service. The audit finds the first step that loses a correct choice, tests which facts could recover it, and estimates how many questions that could save. A second run shows when a common action already works. [Adapt the audit to your own steps](skills/next-experiment/references/probes.md#did-the-caller-forget-something-the-user-already-told-us).

---

## Architecture: Preflight gates, 5-stage program synthesis, cascades & edge export

### 0. Step-0 Anti-Stubborn-Agent Gate & Committee Abstainer (`workshop/preflight.py`)

Run `python -m workshop.preflight records.jsonl --bare-pipeline` before training or reporting metrics (or pass `--write-sanitized clean.jsonl` to auto-pool correlated jobs, collapse equivalences, and demote `> 2%` rules):

- **9 mechanical refusals + `EMPTY_RECORDS` (`CascadePreflightAuditor`):** Blocks `INVERTED_CASCADE_ORDER`, `CANDIDATE_BLIND_FEATURES` (inline candidate dicts, `> 5%` blind tolerance, partial/identical spatial patches), `OVER_ZEALOUS_GUARD_FALSE_VETO` (`> 2%` pre/post/combined veto), `CORRELATED_SUB_UNIT_SPLITTING`, `UNCOLLAPSED_EQUIVALENCE_CLASSES` (1-line fix via `collapse_equivalent_candidates`), `TINY_DEV_MARGIN_OVERFITTING`, `INFORMATION_CEILING_ESCALATION`, `CANDIDATE_SOURCE_LEAKAGE`, and Trap D `BARE_PIPELINE_SNAPSHOT_LEAKAGE` (fail-closed provenance + `>= 80%` Jaccard boundary canary).
- **`CommitteeDisagreementGate`:** Replaces fragile grid-searched float thresholds on small dev sets with parameter-free multi-view agreement.

### 1. The Guard Sandwich & 3-tier abstention cascade (`workshop/cascade.py`)

- **Pre-scoring admissibility mask & post-verifier (`ConstraintGuard`):** `DeclarativeRule` filters out inadmissible actions *before* any model scores candidates (abstaining safely with `abstain_no_legal_action` if zero candidates remain) and verifies outputs deterministically afterward.
- **Counterfactual GRPO/RWR & diagnostic repair (`workshop/counterfactual.py`, `workshop/verifier_train.py`):** Evaluates every guard-admissible candidate per state, computes group-relative advantages $A(s, a) = (R(s, a) - \mu_G) / (\sigma_G + \varepsilon)$, trains a `PolicyHead` with advantage weights $\exp(\beta A)$, and trains a conditioned `RepairHead` on `(state, failed_action, violation_code) -> repaired_action`.
- **Self-shrinking Round `0->3` distillation (`ThreeTierCascade`):**
  1. **Tier 0 (`< 0.1 ms`, `$0`):** Lookup table + Gini decision tree (`Tier0LookupTree`) answers when support and top-2 score margin clear calibrated thresholds; otherwise **abstains**.
  2. **Tier 1 (`Tier1LocalSpecialist`):** Scores uncertain states (with 1 bounded diagnostic repair if verification fails).
  3. **Tier 2 (`Tier2TeacherOracle`):** Solves remaining ambiguous cases and logs verified trajectories back into Tier 0 and Tier 1 on the next training pass.

### 2. Multimodal `(Numbers + 2D Spatial Patch)` & leak-free splits (`workshop/multimodal.py`)

Scalar summary statistics often alias distinct spatial shapes onto identical numbers. `workshop/multimodal.py` pairs scalar features with 2D grids:

- **`PatchDescriptorExtractor` & `MultimodalFeatureFuser`:** Validates `16x16` or `32x32` numeric grids and extracts 18 deterministic spatial descriptors (quadrant means, N/S/E/W/center corridor densities, directional gradients, center of mass, peak coordinates, plus optional `4x4` average pooling) in microseconds.
- **`GroupWalkForwardSplit`:** Enforces chronological `cutoff_ts` ordering, outcome-horizon purging (`horizon_end_ts`), configurable `embargo`, and strict `group_id` isolation so correlated steps never leak across train and test.

### 3. Zero-server `< 50 KB` edge compiler (`workshop/edge_export.py`)

Compile any serialized `ThreeTierCascade` (including constraint guards and optional 2D patch extractors) into a standalone, zero-dependency file with verified bit-exact parity:

```sh
python -m workshop.edge_export --cascade path/to/cascade.json --target js --out router.mjs --include-patch-extractor
python -m workshop.edge_export --cascade path/to/cascade.json --target c  --out router.h   --include-patch-extractor
python -m workshop.edge_export --cascade path/to/cascade.json --target py --out router.py  --include-patch-extractor
```

- **`.mjs` (ES module):** Runs directly in browser tabs, Cloudflare Workers, and web games with zero external imports.
- **`.h` (C99 header):** Zero-malloc `static inline` implementation compiling cleanly under `clang -std=c99 -O2 -Wall -Wextra -Werror`.
- **`.py` (Python stdlib):** Uses only `math` and `json` with `100%` decision parity.

### 4. 5-Stage Bare-Pipeline Composer, `T0.5` Twin Memory & Residual Sizing

- **5-stage causal pipeline (`workshop/program_composer.py`):** `SubgoalGrouper` -> `PrimarySkeletonSelector` -> `PrecedenceDAGGuard` -> `ScopedStrategyCascade` (`T0` uncontended `HASH_LOCAL` lock + `Upstream-Confidence Guard`) -> `ResidualDeltaRanker` -> `Top2BatchVerifier` (auto-rescuing contention/SLA violations with `RepairPair` logging and emitting 1-click `Top2OperatorCard`s on `< 0.25` margin ties). Try `python -m workshop.program_composer --demo`.
- **`T0.5` `TwinRevisionMemory` (`workshop/twin_memory.py`):** Enforces strict causal `captured_at < query_ts` and scale-normalized descriptor lookup over prior family revisions and cross-family nearest twins, paired with out-of-sample **Unseen-Family LOFO** vs **Chronological Stream + `T0.5`** reporting and `2,000`-resample family bootstrap CIs.
- **`ResidualDeltaRanker` (`workshop/residual_ranker.py`):** Filters transient jitter spikes (`< 0.6`) via `effective_structural_floor`, predicts relative quota/concurrency adjustments (`KEEP_DEFAULT`, `STEP_DOWN_CONCURRENCY`, `EXPAND_MEMORY_QUOTA`), and grades SLA + allocation-band (`[0.55, 1.35]`) equivalence via `score_resource_equivalence`.

### 5. Workshop 4.0: Conformal Sets, 2-Margin Listwise GBDT, Cohesive Search, Off-Policy DR & Slice Mining

- **Group-weighted split conformal sets (`workshop/conformal.py`):** `GroupSplitConformalSet` calibrates distribution-free prediction sets $C(x)$ at the `group_id` / `family_id` cluster level ($w_{g,i} = \frac{1}{G \cdot n_g}$, $\tau = \frac{(G+1)(1-\alpha)}{G}$), safe at $N_{\text{eff}} = 30$ imbalanced groups. Emits singleton `auto_apply`, size `2–3` `operator_card`, or empty `ood_abstain` sets with guaranteed $P(y^* \in C(x)) \ge 1 - \alpha$ on unseen groups.
- **2-margin multi-valid listwise GBDT (`workshop/listwise_gbdt.py`):** `MultiValidListwiseBoostedRanker` trains multi-output Newton trees under a factored Plackett-Luce loss (`chosen_clean > unchosen_verified_clean >> verified_illegal`, with `0` pairwise penalty across verified objective ties when `zero_tie_penalty=True`) and compiles directly into `< 50 KB` zero-dependency `.json`, `.py`, `.mjs`, and C99 `.h` files via `workshop/edge_export.py`.
- **Cohesive set-cover & copy-on-write Lagrangian beam search (`workshop/set_cover_search.py`):** `CohesiveSetCoverPlanner` pairs submodular weighted coverage with connected-component cohesion to eliminate split-component boundary cuts, while `CopyOnWriteBeamSearch` (`CoWExecutionState.checkpoint() / fork()`) finds budget-feasible multi-step sequences with `0` prefix recomputations.
- **Off-policy Doubly-Robust evaluation (`workshop/off_policy.py`):** `DoublyRobustCascadeEvaluator` combines group-cross-fitted reward models, clipped IPS, `SNIPS`, and Doubly-Robust (`DR`) estimators with a randomized `no_suggestion_control` arm to remove status-quo UI anchoring bias (`measure_anchoring_bias` + cluster-bootstrap CIs).
- **Automated failure & aliasing slice miner (`workshop/slice_finder.py`):** `ResidualFailureSliceMiner` (`python -m workshop.preflight <records.jsonl> --report-slices`) fits a minimum-support shallow tree to errors and high-entropy states, flagging `aliasing_warning` whenever identical scalar states diverge in verified outcomes.

### 6. Workshop 5.0: Scoped Objectives, Transient Telemetry Guards, Fidelity Ledgers, Binary Gates & `uint8` HistGBDT

- **Scoped chain ranker & friction-bounded unit sizer (`workshop/scoped_objective.py`):** `audit_objective_scope_leakage` (wired into `workshop.preflight` as `UNSCOPED_STAGE_OBJECTIVE`) blocks objectives that penalize residual work on target nodes owned by a different stage; `ScopedChainRanker` ranks Pareto-admissible `1..K`-step canonical resource chains under `max_in_scope_residual <= downstream_capacity` and `k * switch_cost`; `RiskAndFrictionUnitSizer` + `FrictionDominanceGuard` bound unit counts via `unit_cost_floor`, `risk_cap / worst_case_unit_loss`, and `round_trip_overhead / expected_unit_gain <= max_overhead_ratio`.
- **Transient observation guard & corroborated abort policy (`workshop/transient_guard.py`):** `TransientObservationGuard` + `CorroboratedAbortPolicy` prevent false rollbacks from boundary warmup spikes (`WARMUP_BLACKOUT`) or wide noisy sensor intervals (`(upper - lower) / midpoint > threshold` -> `UNRELIABLE_OBSERVATION`), requiring `k_of_m` persistence + primary-driver corroboration (with `< 15 KB` `.py` / `.mjs` / C99 `.h` parity).
- **Execution fidelity ledger & coupled-parameter repair validator (`workshop/apply_repair_ledger.py`):** `ExecutionFidelityClassifier` separates `MODEL_RANKING_MISS` (`train_eligible=True`) from `HOST_APPLY_DEFECT` (grouped by `defect_signature` burndown), `UPSTREAM_ALREADY_SATISFIED`, and `VACUOUS_PASS_ZERO_EFFECT` (`audit_vacuous_pass`), while `CoupledRepairValidator` catches `STALE_COUPLED_PARAMETER` retries.
- **Regime-asymmetric binary stage gate (`workshop/binary_stage.py`):** `AsymmetricBinaryGateCascade` combines `must_include` / `must_skip` guards with false-omission-calibrated `include` / `skip` scoring and regime-conditioned action mapping (`fast_internal` permits `auto_skip`; `high_assurance` maps predicted skip to `flagged_review`) and `< 50 KB` `.py` / `.mjs` / C99 `.h` export.
- **Column-major `uint8` HistGBDT & `SHA-256` group folds (`workshop/fast_hist_gbdt.py`):** `deterministic_group_folds` assigns cross-language `SHA-256` folds immune to `PYTHONHASHSEED`; `ColumnMajorHistGBDT` uses `O(bins)` sibling histogram subtraction (`parent_hist - smaller_child_hist`) with cross-language golden vectors in `examples/fast-hist-gbdt-golden-vectors.json`.

#### Can a filter meet its target with these inputs?

Suppose you want to remove at least 12 negatives while losing at most three positives. Each distinct input gets one deterministic keep or reject decision. Put positive and negative counts in that order. Here a second observation splits group `a` without adding any records.

```python
from workshop import bound_filter_rejections

for groups in ({"a": (3, 9), "b": (3, 9)},
               {"a0": (0, 8), "a1": (3, 1), "b": (3, 9)}):
    bounds = bound_filter_rejections(groups, max_positive_loss=3)
    print(bounds.lower, bounds.upper, bounds.verdict(12))
# 9 9 impossible
# 17 17 attainable_in_sample
```

The [calculation](workshop/filter_bounds.py) uses whole groups to establish an attainable count and fractional groups for an optimistic upper bound. A target between those results is `unresolved`. Use integer counts or fixed integer weights. Include every observation available to the filter in the grouping key. The verdict applies only to these groups and labels. Check a learned rule on separate data, especially when most inputs occur just once.

### 7. Pairwise Cold-Start Speed Interview (`workshop/pairwise_coldstart.py`)

When zero historical counterfactual logs exist yet, bootstrap Day-1 guards, personal anchors, and listwise rankers in `25–30` side-by-side comparisons instead of hand-writing brittle blank-page rules:

- **3-phase active pair generator (`PairwiseColdStartEngine`):** Phase 1 spans structural archetypes across representative contexts (`phase_1_space_filling`), Phase 2 generates controlled 1-factor twins holding `>= 75%` of descriptors fixed while flipping 1 target feature (`phase_2_controlled_twin`), and Phase 3 fits a live Bradley-Terry scorer to probe high-uncertainty and opposing-feature pairs (`phase_3_uncertainty_probe`).
- **Guard-sandwich compiler (`compile_interview_to_counterfactuals`):** Ingests `pick_a`, `pick_b`, `tie` (`objective_tie_actions` with `zero_tie_penalty=True`), and `pass_both`, plus optional 1-tap micro-tags (`dose_nudge` updating `T0.5` `DoseAnchorOffset` entries without penalizing the structural archetype, `state_mismatch` conditional context interactions, and `hard_veto_candidate` gated by an automatic `<= 2%` false-veto contradiction check against all `pick_a`/`pick_b`/`tie` wins) into `workshop.preflight`-compliant episodes.
- **Warm-start concordance bakeoff (`evaluate_coldstart_bakeoff`):** Runs leak-free `Leave-K-Pairs-Out` cross-validation comparing `T0` (default heuristic), `T1` (`EmpiricalCategoryWinRateTable`), and `T2` (`RegularizedColdStartRanker` — regularized Bradley-Terry interactions + shallow depth-2 listwise GBDT).

### 8. Workshop 8.0: Releasing Claim DAGs, Intake/Namespace/Handoff Guards, Clean-Draft Quarantine, Sealed Ledgers & Cohort Tie-Breaking

- **Feasibility-releasing claim DAG (`workshop/claim_fallback_dag.py`):** `FeasibilityReleasingClaimDAG` pairs specificity-ranked `FeasibilityAwareClaimer` rules with `feasibility_fn` checks so any node whose high-specificity stage has zero feasible catalog options (`release_on_infeasible=True`) cascades cleanly to lower-specificity fallback lanes instead of stranding the node (`stranded_infeasible` vs `unclaimed`), while reporting `conjunctive_batch_coverage` across whole multi-node requests.
- **Extent, orientation & catalog binding sanitizer (`workshop/intake_sanitizer.py`):** `audit_zero_clamped_intervals` catches `upper = 0.0` / `lower = 0.0` accumulator initialization bugs on signed intervals; `orient_vectors_by_enclosure` distinguishes interior-enclosed cavities from exterior boundaries via ray-escape parity before voting vector orientation; `quarantine_unbindable_catalog_assets` + `verify_selected_asset_bindings` strip catalog entries with blank runtime handles prior to planning.
- **Shifted-namespace join auditor (`workshop/namespace_join_auditor.py`):** `ShiftedNamespaceJoinAuditor` and `verify_read_write_namespace_parity` verify entity-ID alignment across cloned document generations, separating `CLEAN_ALIGNMENT`, `SPARSE_PARTIAL_DROP`, and `CLONED_GENERATION_SHIFT` (`100%` missing target IDs shifted strictly above `max(source_ids)`).
- **Hoare stage handoff contracts (`workshop/handoff_contracts.py`):** `StageHandoffContractVerifier` statically checks producer postconditions against consumer preconditions across every pipeline edge (`TRIGGER_STARVATION_NOOP` when `producer.residual_output <= consumer.activation_minimum`, `DOMAIN_ENVELOPE_EXCEEDED`, and `SAFETY_MINIMUM_INTRUSION`), with `derive_safe_consumer_thresholds` for automatic threshold synthesis.
- ***Primum Non Nocere* clean-draft quarantine (`workshop/clean_draft_quarantine.py`):** `PrimumNonNocereDraftFilter` commits only steps clearing fail-closed pre-commit gates (`readback_ok`, `handoff_ok`, `feasibility_ok`, `non_empty_dry_run_ok`) and converts failing steps into low-burden `QuarantinedChoiceCard` items with ranked feasible alternatives—provably reducing operator edit burden whenever `deletion_penalty > choice_card_penalty`.
- **Cryptographic modulo group sealer (`workshop/sealed_hash_ledger.py`):** `CryptographicModuloGroupSealer` enforces `SHA-256(f"{salt}:{group_id}")[:8] % modulo` group holdouts, open-only training guards (`assert_open_only`), SHA-256-chained pre-seal disclosures (`record_pre_seal_disclosure`), and single-shot tamper-evident `UnsealReceipt` emission (`unseal_once`).
- **Feasibility-first cohort habit tie-breaker (`workshop/habit_tiebreaker.py`):** `FeasibilityFirstCohortTieBreaker` separates Gate-1 invariant admissibility (hard `opposed_clearance_cap` vs soft-relaxable `adjacent_bottleneck_cap` with `adjacent_bottleneck_caveat=True`) from Gate-2 Dirichlet `(cohort_id, capacity_band)` preference tie-breaking, compiling into `< 15 KB` zero-dependency `.py`, `.mjs`, and ISO C99 `.h` artifacts with `0.0` IEEE-754 score drift.

### 9. Workshop 9.0: Feasibility-First Scorecards, Rule-Interaction Matrices, Causal Lifecycle Dropout & 4-State Reconciliation

- **Feasibility-first vs. habit scorecard (`workshop/feasibility_agreement_split.py`):** `FeasibilityVsHabitScorecard` separates hard feasibility defects (`false_veto_rate_weighted`, `proposed_infeasible_rate_weighted`) and resource cost ratio from diagnostic human-habit agreement (`exact` & `equivalent`), blocking any promotion that trades feasibility for mimicry via group-bootstrapped paired comparisons (`compare`).
- **Rule-composition order & cascade auditor (`workshop/rule_interaction_matrix.py`):** `RuleCompositionOrderVerifier` evaluates solo rules, every ordered pair `(r_i -> r_j)`, and the full stack to flag upstream starvation, order asymmetry, and reject-cascade noise inflation—synthesizing a non-interfering `recommended_order` before spending sealed holdout reads.
- **Causal plan-time lifecycle simulator (`workshop/plan_time_dropout.py`):** `CausalPlanTimeStateSimulator` replays policies across progressive causal workflow stages (`t0_cold_start`, `t1_partial_upstream`, `t2_archive`) using `drop_keys_projector` and `prefix_phase_projector`, catching silent cold-start suppression when upstream context has not yet been created live.
- **Decision stability.** Would your policy change its answer if the same signals arrived in a different order? Run `python3 -m experiments.decision_stability` from the repository root. [Two synthetic policies](experiments/decision_stability.py) both score 90%, 90%, then 100%. Reordering the signals changes 20 of 100 decisions for one policy. Ten corrections cancel ten regressions in the average. Both policies can still revise their answers when a third signal arrives.
  - To track your own decisions, return a canonical `decision_key` string in every `PolicyStageOutcome`. Use the same key for equivalent answers and a distinct key for deferral. Each case needs a unique `record_id` that stays fixed throughout the replay.
  - Mark a `LifecycleStageSpec` with `expect_unchanged=True` only when you know the update should preserve each decision from the preceding stage. Any change on that step sets `cold_start_safe=False`. Keep randomness fixed for this comparison. Ordinary updates report changes and remain subject to the existing checks for accuracy loss, silent suppression and false vetoes.
  - Read `report.transitions` in stage order. Regressions and recoveries count changed decisions that went from correct to incorrect or vice versa. A reversal returns to the previous distinct answer, so A → B → B → A counts once. Omitting both options keeps the original serialized report.
- **Four-state ownership reconciler (`workshop/declarative_reconciler.py`):** `FourStateOwnershipReconciler` classifies every entity into disjoint ownership states (`OWNED_CLEAN`, `HUMAN_TAKEN_OVER_FREEZE`, `FOREIGN_LINEAGE_ABORT`, `UNMANAGED_IGNORE`, `MISSING_CREATE`), enforces all-or-abort protection on foreign lineages, freezes human-edited entities via `last_applied_hash != live_hash`, and confirms Pass-2 idempotence via $O(K)$ dirty-scope readback.
- **Composite referential rebind guard (`workshop/referential_rebind_verifier.py`):** `ReferentialRebindGuard` keys dependent children by `CompositeChildKey(scope_id, item_id)` (detecting naive `item_id` collisions), verifies atomic rebinding across both in-place and rotated-UUID parent mutations, and flags silent precomputed artifact invalidations.
- **Bidirectional cache guard & payload sanitizer (`workshop/bidirectional_cache_guard.py`):** `BidirectionalCacheGuard` enforces exact sorted ID-set SHA-256 equality between live state and cached indexes (catching additive drift that one-way deleted-ID checks miss, plus disjoint monotonic generation shifts), while `PayloadPresenceSanitizer` separates empty-hash / zero-entity container envelopes from actionable payloads and large zero-entity importer anomalies.

### 10. Workshop 10.0: Poset Dominance Quotients (`< 15 KB` Edge Export), Holdout Wear Ledgers & Blind Consensus Arbiters

- **Exact poset dominance quotient & `< 15 KB` edge compiler (`workshop/dominance_quotient.py`):** `DominanceEnvelopeQuotient` partitions candidate catalogs (`CatalogCandidate`) by `equivalence_key`, collapses duplicate normalized axis vectors (`MonotoneAxisSpec` with `HIGHER_MORE_PERMISSIVE` / `LOWER_MORE_PERMISSIVE`), precomputes upward/downward dominance cones and upper/lower antichains, and screens the maximal/minimal frontiers before bisecting undecided interior cones (`5×–50×` oracle call reduction with `0` false positives and `0` false negatives). Includes `verify_poset_monotonicity` for empirical truth-table validation and `compile_dominance_quotient_edge` / `verify_dominance_quotient_parity` emitting `< 15 KB` standalone `.py`, `.mjs`, and zero-malloc ISO C99 `.h` evaluators.
- **Sequential holdout wear ledger & Thresholdout guard (`workshop/holdout_wear_budget.py`):** `AdaptiveHoldoutWearTracker` governs repeated pre-registered evaluations against a sealed holdout cohort across `OBRIEN_FLEMING`, `POCOCK`, `HOLM_SIDAK`, and `EXPONENTIAL_DECAY` alpha-spending schedules (`sum <= total_alpha`), masks holdout micro-fluctuations inside `thresholdout_tolerance` (`thresholdout_masked=True`), calibrates deterministic group-bootstrap confidence intervals per read, retires exhausted cohorts (`WORN_OUT_ROTATE_COHORT`), and flags unsealed multi-rule release bundles (`audit_cohort_wear`).
- **Blind 2-round consensus arbiter & exact temporal step-change detector (`workshop/blind_consensus_arbiter.py`):** `AnonymizedCrossExamArbiter` permutes reviewer labels via salted SHA-256 (`Reviewer A..Z`), strips `seat_id` / `model_family` / `role_lens` tokens from Round-2 cross-examination briefs, early-stops on unanimous blocker-free Round-1 agreement, and enforces the Anti-Steamroll Invariant (`DEADLOCKED_NEEDS_HUMAN` whenever a minority Round-1 blocker lacks substantive peer `REFUTE_WITH_EVIDENCE` / `SYNTHESIZE` responses). `TemporalStepChangeDetector` scans ordered `TimeWindowObservation` buckets using overflow-safe `math.lgamma` exact hypergeometric / Fisher p-values with Bonferroni split correction.

### 11. Workshop 11.0: Exhaustive Finite-Cell Prover, CEGIS Auto-Repair & Two-Key Contract Locks

- **Finite-cell exhaustive prover (`workshop/rule_prover.py`):** `FeatureAxis` (`numeric`, `categorical`, `boolean`) and `CellSpace` enumerate open-interval midpoints and exact threshold boundaries so `prove_policy` verifies totality in `action_order`, `MonotoneSpec` ordering across every adjacent cell pair, and `tier0_invariant` safety across `100%` of the bounded domain, emitting a SHA-256 `PolicyProofCertificate`.
- **Counterexample-guided lattice repair (`workshop/cegis_repair.py`):** `cegis_repair_policy` propagates `tier0_invariant` safety ceilings backward and `MonotoneSpec` lower bounds forward across `CellSpace` (optionally refitting a learner on synthetic counterexample records across `<= max_rounds`), returning a `< 15 KB` `VerifiedEdgePolicy` that refuses instantiation unless re-proven clean.
- **Two-key sealed contract lock (`workshop/contract_lock.py`, [`skills/contract-lock-harness`](skills/contract-lock-harness/SKILL.md)):** Separates spec authority (`seal`) from builder authority (`verify --pin SHA`), enforcing non-vacuous witness counts, `100%` planted-mutant kill rates (crashes excluded), AST/token escape-hatch scanning, isolated subprocess target evaluation, and greedy counterexample shrinking.

### 12. Workshop 12.0: Live `@evaporate` Endpoints, AST Branch X-Ray, Pipeline Ceiling Bounds, 4-Target Proof Compiler & Offline Studio

- **Mathematical pipeline blame & information-ceiling X-Ray (`workshop/pipeline_ceiling.py`):** Before tuning downstream models, `diagnose_pipeline_ceiling` partitions multi-stage `stage_states` episodes into canonical equivalence buckets at each stage, proving the exact deterministic accuracy ceiling achievable by *any* downstream model, checking net-win binary filter bounds (`bound_filter_rejections`) and Hoare stage handoffs (`StageHandoffContractVerifier`), and ranking minimal `1..2`-field upstream rescues (`python3 -m workshop ceiling traces.jsonl --target-accuracy 0.95 --format text`).
- **AST split harvester, dead-branch tracer & auto-repair (`workshop/ast_xray.py`):** `harvest_python_cell_space` (and `harvest_polyglot_thresholds` for Go and JS/TS) extracts numeric thresholds, string categories (`+ "__other__"`), and boolean flags straight from branching functions and transitive helpers. `xray_policy_function` sweeps `100%` of the induced `CellSpace` under `sys.settrace` to locate unreachable shadowed branch lines, `<` vs `<=` off-by-one cliffs, and non-monotone inversions, automatically synthesizing a `< 15 KB` `VerifiedEdgePolicy`:
  ```python
  from workshop import MonotoneSpec, xray_policy_function

  report = xray_policy_function(
      choose_route,
      action_order=("DEFER", "QUEUE", "EXPEDITE"),
      monotone_specs=(MonotoneSpec("urgency", "non_decreasing"),),
  )
  assert report.repaired_result and report.repaired_result.verified
  ```
- **4-target proof-carrying edge compiler (`workshop/proof_carrying_edge.py`):** `compile_proof_carrying_bundle` compiles bounded `< 15 KB` `VerifiedEdgePolicy` tables into `< 25 KB` zero-dependency **Python (`.py`)**, **ES Module (`.mjs`)**, **`gofmt`-clean Go (`.go` + black-box `edge_policy_lock_test.go`)**, and **zero-malloc ISO C99 (`.h`)** modules alongside `certificate.json`. Every target embeds out-of-domain envelope detection (`ood_alert`), an `lgamma` exact Fisher `RollingDriftCanary` / `DriftCanary` / `WorkshopDriftCanary` with `.reset()`, and SHA-256-sealed artifact hashes verified across all emitted compilers by `verify_four_target_parity`.
- **Self-evaporating `@evaporate` live oracle wrapper (`workshop/evaporate.py`):** `OracleEvaporator` and `@evaporate` wrap an expensive `teacher_fn(state)`, split `group_id` traffic into cryptographic open/sealed cohorts (`CryptographicModuloGroupSealer`) with fail-closed `tier0_invariant` enforcement, fit the 3-rung Occam ladder (`rung_0_lookup` < `rung_1_depth3_tree` < `rung_2_repaired_ensemble`) on open records, spend one pre-registered holdout read via `AdaptiveHoldoutWearTracker`, serve covered cells locally in microseconds, and auto-revert to `teacher_fn` in `< 1 ms` if `TemporalStepChangeDetector` detects an OOD or abstention step-change:
  ```python
  from workshop import CellSpace, FeatureAxis, MonotoneSpec, evaporate

  space = CellSpace((
      FeatureAxis.numeric("urgency", 0, 100, (50, 80)),
      FeatureAxis.boolean("paused"),
  ))

  @evaporate(
      cell_space=space,
      action_order=("DEFER", "QUEUE", "EXPEDITE"),
      monotone_specs=(MonotoneSpec("urgency", "non_decreasing"),),
      tier0_invariant=lambda s, a: (not (s["paused"] and a != "DEFER"), "paused must defer"),
  )
  def route_request(state: dict) -> str:
      return slow_oracle_call(state)
  ```
- **Zero-server offline Proof & Evaporation Studio (`workshop/studio_export.py`, `/studio`):** Open `http://127.0.0.1:8787/studio` or run `python3 -m workshop studio --out studio.html` for a single-file offline browser workbench featuring stage-by-stage ceiling blame, 2-pass topological CEGIS cliff repair, single-variable counterfactual flips, live Fisher drift canary simulation, and instant `.go` / `.py` / `.mjs` / `.h` compilation.

---

## For coding agents: Applying this to an existing host system

Point your coding agent at **[docs/AGENT-ADOPTION.md](docs/AGENT-ADOPTION.md)** and install the portable decision and verification skills under `skills/` (via [skill-sync](https://github.com/itsHabib/skill-sync) or `cp`):

```sh
cp -R skills/next-experiment skills/policy-xray skills/contract-lock-harness skills/craft-lab skills/first-slice skills/counterfactual-data-engine skills/invariant-cascade-bakeoff skills/pairwise-coldstart-interview ~/.claude/skills/
```

- **[`next-experiment`](skills/next-experiment/SKILL.md)** starts from a stalled result. [Try a synthetic comparison](skills/next-experiment/references/probes.md), bound joint rescues from totals (`compare.py --totals`) or rank conjunctive capability bundles (`blockers.py --demo`, `workshop/blocker_unlocks.py`), eliminate zero-ask habit conflicts via acceptable-plan intersections (`python3 -m experiments.shared_plan`, `workshop/shared_plan.py`), trace lost input facts (`python3 -m experiments.information_loss`, `workshop/information_loss.py`), detect revisit state loss and caller binding gaps (`python3 -m experiments.sequence_visibility`, `workshop/sequence_visibility.py`), test linked groups against equal-size ordinary batches and coupled two-debt ceilings (`python3 -m experiments.batch_controls`, `workshop/batch_controls.py`), enforce cold-start allowlist invariance and superset-stable early release (`python3 -m experiments.prefix_replay`, `workshop/prefix_replay.py`), isolate non-monotone batch conflicts against frozen obligations (`python3 -m experiments.bounded_repair`, `workshop/bounded_repair.py`), separate per-role option vetoes and audit cross-stage obligation handoffs (`python3 -m experiments.role_handoff`, `workshop/role_handoff.py`), prevent unmeasured transitions or stale cached passes from shrinking reported action debt (`python3 -S -m experiments.verified_debt`, `workshop/verified_debt.py`), stress-test scorecards (`python3 -m experiments.evaluator_audit`), or bound multi-step interventions (`python3 -m experiments.intervention_budget`).
- **[`first-slice`](skills/first-slice/SKILL.md):** Backward-from-vision 3-layer depth planning and multi-pass `Systems Builder -> Craft Finisher -> Blind Breaker` execution.
- **[`pairwise-coldstart-interview`](skills/pairwise-coldstart-interview/SKILL.md):** Bootstrap cold-start decision systems in 5 minutes via active pairwise card comparisons (`Pick A / Pick B / Tie / Pass Both` + 1-tap reason tags) and `coldstart_audit.py` contradiction checks before live traffic exists.
- **[`counterfactual-data-engine`](skills/counterfactual-data-engine/SKILL.md):** Reconstruct leak-free counterfactual candidate sets, repair pairs, stage-handoff contracts, and `@evaporate` shadow traces with `dataset_gate.py` leakage, ID-memorization, and false-veto gates.
- **[`policy-xray`](skills/policy-xray/SKILL.md):** Run zero-dependency AST policy X-rays (`policy_xray.py xray`), multi-stage pipeline information ceilings (`policy_xray.py ceiling`), `< 25 KB` 4-target proof-carrying edge compilation (`.py`, `.mjs`, `.go`, C99 `.h`), and `@evaporate` oracle distillation.
- **[`invariant-cascade-bakeoff`](skills/invariant-cascade-bakeoff/SKILL.md):** Enforce pre/post deterministic guards, X-ray `Tier 0` baselines, and enforce group-cluster Occam gates across 4-tier lookup/tree/cascade bakeoffs (`bakeoff_gate.py`).
- **[`contract-lock-harness`](skills/contract-lock-harness/SKILL.md):** Seal a read-only two-key specification (`requires`, `ensures`, seeded witness generator, and 3–5 planted mutants) before dispatching a builder agent, then verify delivery on unseen seeds with shrunk counterexamples.
- **[`craft-lab`](skills/craft-lab/SKILL.md):** Turn any measured decision comparison into an offline interactive browser lab with prediction-before-reveal and paired case diffs.

---

## Standalone Decision Model Maker (`decision_workshop`) & QLoRA packages

You can also train standalone CPU decision trees and BERT classifiers on structured task folders via `decision_workshop`:

```sh
python3 -m venv .venv-decisions
source .venv-decisions/bin/activate
python -m pip install -r requirements-decisions.txt
python -m decision_workshop prepare-base --out .state/base
python -m decision_workshop make examples/decisions/software --out .state/ci-run
python -m decision_workshop predict --model .state/ci-run/model --input examples/decisions/software/request.json
```

- **Guides:** [Create a task and evaluate it](docs/DECISION-MAKER.md) · [Multi-step verified sequences](docs/DECISION-SEQUENCES.md) · [Bring your own task](docs/MONDAY.md) · [Cost comparison protocol](docs/ECONOMICS.md) · [Training readiness](docs/READINESS.md) · [Analytics study](docs/ANALYTICS-EXPERIMENT.md) · [Classifier API](docs/CLASSIFIER.md)
- **Additional studies:** [Workflow experiments](docs/WORKFLOW-EXPERIMENTS.md) · [Engineering failure discovery](experiments/engineering_screen/README.md) · [Independent investigators](experiments/investigation_bridge/README.md) · [Boost repair workloop](experiments/boost_workloop/README.md) · [Cheap-model geometry pilot](experiments/cheap_model_boost/RESULTS.md)

---

## Development & checks

```sh
.venv/bin/python -m pytest -q
python3 -B skills/contract-lock-harness/scripts/verify_skill_templates.py
node --check static/app.js
node --check static/packages.js
node --check static/practice.js
node --check static/analytics.js
node --check static/cascade.js
node --check static/improve.js
node --check static/lab.js
node --check static/studio.js
```

Keep `.state/`, credentials, model weights, and private exports out of Git. [Design](docs/DESIGN.md) · [Publication notes](docs/PUBLICATION.md) · [MIT license](LICENSE)
