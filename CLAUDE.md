# Specialist Workshop

Read `README.md`, `docs/DESIGN.md`, and `docs/AGENT-ADOPTION.md`. This is a local decision-systems laboratory, separate from Workbench's production services.

## Flagship Closed-Loop Entry Points (`python3 -m workshop`)

- **Diagnose pipeline information ceilings before fitting models (`workshop/pipeline_ceiling.py`):**
  `python3 -m workshop ceiling path/to/traces.jsonl --target-accuracy 0.95 --format text`
  Computes exact equivalence-bucket plurality upper bounds at every pipeline stage, constrained binary `bound_filter_rejections` verdicts, Hoare `StageHandoffContractVerifier` checks, and minimal `1..2`-field upstream rescues.
- **X-Ray & repair legacy branching functions from source (`workshop/ast_xray.py`, `workshop/rule_prover.py`, `workshop/cegis_repair.py`):**
  `python3 -m workshop xray path/to/policy.py:choose --actions DEFER,QUEUE,EXPEDITE --monotone urgency:non_decreasing --out-policy repaired.json`
  Harvests threshold and category splits directly from Python ASTs (including transitive helpers and affine threshold comparisons; `harvest_polyglot_thresholds` extracts threshold/category tables from Go and JS/TS source), flags dead shadowed branches and non-monotone cliffs across the induced `CellSpace`, and synthesizes a `< 15 KB` `VerifiedEdgePolicy`.
- **Compile 4-target proof-carrying edge binaries (`workshop/proof_carrying_edge.py`, `workshop/contract_lock.py`):**
  `python3 -m workshop compile repaired.json --out-dir dist/ --targets py,mjs,go,c --verify-parity`
  Emits standalone zero-dependency `.py`, `.mjs`, `gofmt`-clean `.go`, and zero-malloc ISO C99 `.h` modules (`< 25 KB`) with out-of-domain envelope checks, rolling `lgamma` exact Fisher drift canaries, and a SHA-256-sealed `contract-lock` verification suite.
- **Self-evaporate live slow oracles (`workshop/evaporate.py`):**
  Decorate or wrap `teacher_fn(state)` with `@evaporate(cell_space=..., action_order=..., tier0_invariant=...)` (or preview via `python3 -m workshop evaporate-demo --inject-drift --out-dir dist-evap/`). Routes `group_id` traffic into cryptographic open/sealed cohorts (`CryptographicModuloGroupSealer`), promotes the simplest verified Occam rung via `AdaptiveHoldoutWearTracker`, and reverts to `teacher_fn` in `< 1 ms` on Fisher step-change drift.
- **Interactive Proof & Evaporation Studio (`workshop/studio_export.py`, `/studio`):**
  Open `http://127.0.0.1:8787/studio` when running `uvicorn workshop.app:app`, or export a single zero-server offline HTML file via `python3 -m workshop studio --out studio.html`.
- **Lower-Model Stdio MCP Autopilot & Stateful Ratchet (`workshop/problem_generalizer.py`, `workshop/next_step_advisor.py`, `workshop/mcp_server.py`):**
  `python3 -m workshop mcp --self-test` · `python3 -m workshop advise next-step --demo` · `python3 -B -S -m experiments.advisor_lab.evaluate_advisor`
  Exposes 5 zero-dependency JSON-RPC 2.0 MCP tools (`workshop_generalize_problem`, `workshop_diagnose_and_next_step`, `workshop_check_second_verifier`, `workshop_ratchet_compare`, `workshop_compile_edge_bundle`) and `< 400`-token prescriptions via [`skills/ask-workshop/SKILL.md`](skills/ask-workshop/SKILL.md).
- **Choose the next falsifiable experiment or build a custom lab:**
  Follow [`skills/next-experiment/SKILL.md`](skills/next-experiment/SKILL.md) when a metric stalls, [`skills/policy-xray/SKILL.md`](skills/policy-xray/SKILL.md) for zero-dependency AST X-Ray and pipeline ceiling gates, [`skills/contract-lock-harness/SKILL.md`](skills/contract-lock-harness/SKILL.md) to seal two-key contracts before dispatching builders, and [`skills/craft-lab/SKILL.md`](skills/craft-lab/SKILL.md) (`python3 -m decision_workshop lab init --help`) for case-by-case interactive labs.

## Non-Negotiable Invariants

- **Domain neutrality:** Keep examples synthetic and broadly applicable. Keep organization-specific rules outside this repository. Run pytest -q tests/test_domain_neutrality.py to check key headers and example portability.
- **Preserve real execution:** Never replace model training, replay, or proof checks with fabricated scores, mocked predictions, hardcoded benchmark numbers, or retrieval labeled as fine-tuning.
- **Leak-free evaluation:** Keep sealed holdout cohorts (`CryptographicModuloGroupSealer`, `GroupWalkForwardSplit`) and external evaluation inputs strictly out of training. Charge sequential holdout reads through `AdaptiveHoldoutWearTracker` and run `python3 -m workshop.preflight` before claiming cascade lift.
- **Skill vs. backend boundary:** Skill-specific policy belongs in skill packages; numerical model execution and formal verification belong in `workshop/` and `decision_workshop/`.
- **Local-only security & git hygiene:** Bind to `127.0.0.1` with one app worker and preserve strict `default-src 'self'` CSP on all browser routes (light theme only). Keep `.state/`, credentials, model weights, and private exports out of Git. Do not mutate Workbench authority state or merge without operator authority.
- **Verification commands:**
  - `.venv/bin/python -m pytest -q`
  - `node --check static/app.js && node --check static/cascade.js && node --check static/improve.js && node --check static/lab.js && node --check static/studio.js && node --check static/packages.js && node --check static/practice.js && node --check static/analytics.js`
  - `python3 -B skills/contract-lock-harness/scripts/verify_skill_templates.py`
