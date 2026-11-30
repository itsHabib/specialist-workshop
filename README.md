# Specialist Workshop

**Find out whether a small specialist is worth training for your task.**

Bring a narrow task, train real LoRA weights, and compare the results with a base model or an API model. Inspect the answers, add useful corrections, and try again. Task packages keep your examples, output contract and evaluation cases together so you can build on each experiment.

The interesting question is **what does it cost to finish the task well?** A smaller model that needs a few attempts can still be worthwhile. Compare quality, total cost and latency—including retries, verification and fallbacks. [Our first experiment](docs/RETRY-EXPERIMENT.md) puts that idea to the test.

This is an open experiment to try, fork or take ideas from. Start with the included tasks, bring your own examples, or borrow the training and evaluation loop.

![Task packages in Specialist Workshop](artifacts/public-packages-desktop.png)

## Make a decision model

Train one CPU specialist per question using the same command for each task. From the repository root, set up the trainer and run the synthetic software-routing example.

```sh
python3 -m venv .venv-decisions
source .venv-decisions/bin/activate
python -m pip install -r requirements-decisions.txt
python -m decision_workshop prepare-base --out .state/base
python -m decision_workshop make examples/decisions/software --out .state/ci-run
```

Open `.state/ci-run/report.json` to compare the fine-tuned Google BERT model with a decision tree on held-out development cases. To ask the trained model for a suggestion, run `python -m decision_workshop predict --model .state/ci-run/model --input examples/decisions/software/request.json`. To train your own specialist, define its question, actions, and labeled records in a task folder. The same trainer reads it directly. [Create a task and evaluate it](docs/DECISION-MAKER.md)

For structured inputs, a fresh checkout can train a tree offline with standard Python. Ship the trained tree, its decision settings and the runtime with your application. [Train and deploy the tree](docs/DECISION-MAKER.md#ship-a-trained-tree-with-its-decision-settings)

To decide whether to use the model, compare what the incumbent and candidate actually did on the same arrivals. The offline report counts fallback, harm and missing evidence alongside improvements. [Compare verified host outcomes](docs/DECISION-MAKER.md#measure-what-the-application-delivered)

For a decision that takes several steps, supply a local operation, replay its available actions and grade the result the caller received. [Train from verified outcomes](docs/DECISION-SEQUENCES.md)

To train two specialists together, try the CSV import experiment. Swapping the first model improved 50 first attempts. Final successes stayed at 193 of 256 until the second model learned from the new failures or saw better diagnostics. The public example compares tree, Google BERT and coded handlers, with a standard-library audit you can run before downloading weights. [Train and compare a two-stage decision pipeline](experiments/import_recovery/README.md)

When several cases compete for the same limited checks, a model can choose what to verify next. The date-import experiment trains a tree and BERT, compares fixed order, adaptive ranking and lookahead, and lets you replay a batch where planning helped and one where it lost. [Allocate a shared verification budget](experiments/date_probe/README.md)

## Start locally

Python 3.12+ is enough to explore packages and deterministic controls. **The web app’s MLX backend requires Apple Silicon for model inference and training.** No API key is needed for the local path. First model use downloads pinned weights from Hugging Face: about 2.5 GB for task packages.

```sh
git clone https://github.com/itsHabib/specialist-workshop.git
cd specialist-workshop
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn workshop.app:app --host 127.0.0.1 --port 8787
```

Open **http://127.0.0.1:8787/packages**. Download the starter package from the page and import it, or use `examples/support-intake.package.json`.

1. **Inspect the contract.** Inputs, output schema, provenance, and separate practice/development/final cases travel together.
2. **Establish a baseline.** Try the base model before deciding training is worthwhile.
3. **Train and compare.** Load an actual checkpoint and compare on development cases. Run final evaluation explicitly once the approach is frozen.
4. **Inspect mistakes.** See raw responses alongside format validity and semantic scores.
5. **Correct the next version.** Add reviewed practice examples without changing past runs or evaluation data.

For a first run without downloading a model, open another terminal in this directory:

```sh
TASK_REF=$(.venv/bin/python -m workshop.experiment import examples/support-intake.package.json | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["reference"])')
.venv/bin/python -m workshop.experiment run "$TASK_REF" evaluate --policy majority
```

Reload the packages page and open the recorded run. The `majority` control always emits the most common training output, giving you a simple baseline before running a model.

## Three examples to build on

| Package | What it exercises |
| --- | --- |
| [Support intake](examples/support-intake.package.json) | A tiny JSON-output task and immutable corrections |
| [Analytics planning](examples/roxiq-planning.package.json) | Interpret a request, then calculate with deterministic code |
| [CI evidence](examples/ci-practice.package.json) | A resettable environment with observable final outcomes |

[Bring your own task](docs/MONDAY.md) explains data design, baselines, training, comparison, and the limits of the current backend. The [original classifier and API](docs/CLASSIFIER.md) are also available.

## Experiments so far

### Can a cheaper model catch up with a retry?

On 12 analytics tasks, **Luna reached the same 12/12 score as Astra after one validator-guided repair, at 38.5× lower estimated API cost**. Median task latency was 1.75 seconds for Luna and 2.15 seconds for Astra.

| Model | Correct on first attempt | Correct with up to 3 attempts | Total estimated API cost |
| --- | ---: | ---: | ---: |
| GPT-6 Astra | 12/12 | One-shot control | $0.13805 |
| GPT-5.6 Luna | 11/12 | 12/12 | $0.00358 |
| Local Qwen3-4B base | 3/12 | 5/12 | Local cost unpriced |
| Trained Qwen3-4B adapter | 7/12 | 7/12 | Local cost unpriced |

Retries received schema/context validation errors, never the expected answer. The local adapter outscored the base on this sample; retries helped the base recover two tasks but left the adapter's score unchanged. This was a small replay of previously exposed cases, with different API/local token caps, so it is an encouraging example of the cost tradeoff rather than a general benchmark. [Full experiment, costs and raw outputs](docs/RETRY-EXPERIMENT.md).

### What else can you explore?

- **Real local fine-tuning:** the support and analytics experiments train and load actual adapters. The tiny support run exercises the full loop; the analytics study explores output formatting and task accuracy. [Training and evaluation notes](docs/READINESS.md) · [Analytics study](docs/ANALYTICS-EXPERIMENT.md).
- **Engineering failure discovery:** exact geometry, concurrent lease histories, and constrained flow, screened with executable validators before adding helpers. [Tasks and protocol](experiments/engineering_screen/README.md).
- **Independent investigators:** a synthetic repair comparison of solo Opus, an Opus investigation team, and Astra, with candidate execution in Rooms or Docker. [Protocol and reproduction](experiments/investigation_bridge/README.md).
- **Tasks with observable outcomes:** the CI evidence example lets a policy inspect fixture evidence and write an advisory in a resettable environment. [Workflow experiments](docs/WORKFLOW-EXPERIMENTS.md).
- **Your own comparison:** import a package, establish a baseline, train, inspect responses and save corrections as a new version. Evaluation defaults to development cases, with an explicit final step. A portable script compares bounded retries using your package and checkpoint. [Walkthrough](docs/MONDAY.md) · [Cost comparison protocol](docs/ECONOMICS.md).

These are early experiments, and the trained adapters still need work before practical deployment. The reports retain the original scores and failures so you can see what changed and choose where to take the next experiment.

## Constraint-guarded 3-tier cascades & edge compilation

Open **http://127.0.0.1:8787/cascade** for the local Cascade & Edge Workbench, or run the modules directly without model downloads.

### 1. Constraint-guarded 3-tier cascades & counterfactual repair

`workshop/cascade.py`, `workshop/counterfactual.py`, `workshop/verifier_train.py`, and `examples/pcb-clearance-routing.package.json` pair deterministic constraint checks with verifier-trained specialists:

- **Pre-scoring admissibility mask & post-verifier (`ConstraintGuard`):** `DeclarativeRule` filters out illegal actions *before* any model scores candidates (abstaining safely with `abstain_no_legal_action` when zero actions remain), and verifies the chosen output afterward.
- **Counterfactual GRPO/RWR & diagnostic repair (`CounterfactualDatasetBuilder`, `VerifierRewardTrainer`):** Evaluates every guard-admissible candidate per board, computes group-relative advantages $A(s, a) = (R(s, a) - \mu_G) / (\sigma_G + \varepsilon)$, trains a `PolicyHead` with advantage weights $\exp(\beta A)$, and trains a conditioned `RepairHead` on `(state, failed_action, violation_code) -> repaired_action` so bounded retries recover instead of repeating the same mistake.
- **Self-shrinking Round `0->3` distillation (`ThreeTierCascade.run_distillation_rounds`):** Routes high-support, high-margin decisions to Tier 0 (`Tier0LookupTree`), ambiguous or repairable cases to Tier 1 (`Tier1LocalSpecialist`), and remaining uncertain cases to Tier 2 (`Tier2TeacherOracle`), folding verified oracle trajectories back into Tier 0 and Tier 1 each round to shrink Tier-2 calls with `0` guard violations.

### 2. Multimodal `(Numbers + 2D Patch)` walk-forward splits

`workshop/multimodal.py` adds deterministic spatial feature fusion and leak-free temporal splitting:

- **`PatchDescriptorExtractor` & `MultimodalFeatureFuser`:** Validates `16x16` or `32x32` numeric patches and extracts 18 spatial descriptors (quadrant means, N/S/E/W/center corridor densities, gradients, center of mass, peak coordinates, plus optional `4x4` average pooling) into a flat state vector.
- **`GroupWalkForwardSplit`:** Enforces chronological `cutoff_ts` ordering, horizon purging (`horizon_end_ts`), configurable `embargo`, and strict `group_id` isolation so no board family or trajectory spans train and evaluation splits.

### 3. Zero-server `< 50 KB` edge compiler

Compile any serialized `ThreeTierCascade` into a standalone, zero-dependency artifact under `50 KB` with bit-exact parity across runtimes:

```sh
python -m workshop.edge_export --cascade path/to/cascade.json --target js --out router.mjs --include-patch-extractor
python -m workshop.edge_export --cascade path/to/cascade.json --target c  --out router.h   --include-patch-extractor
python -m workshop.edge_export --cascade path/to/cascade.json --target py --out router.py  --include-patch-extractor
```

- **`.mjs` (ES module):** Runs directly in browser tabs, Cloudflare Workers, and `Bytecade` games with zero external imports.
- **`.h` (C99 header):** Zero-malloc static inline implementation compiling cleanly under `-std=c99 -O2 -Wall -Wextra -Werror`.
- **`.py` (Python stdlib):** Zero third-party dependencies (`math`, `json`) matching the Python cascade decision and `extract_patch_descriptors` output.

### 4. Companion agent skills & host adoption guide

See **[Agent Adoption Guide](docs/AGENT-ADOPTION.md)** for a step-by-step recipe coding agents can follow to apply counterfactual backfill, state-collision checks, guard sandwiches, and 3-tier cascades to any existing planner or solver. Three portable skills under `skills/` capture the workflow:

- `skills/first-slice/SKILL.md` — backward-from-vision 3-layer depth planning and multi-pass `Builder -> Finisher -> Blind Breaker` execution.
- `skills/counterfactual-data-engine/SKILL.md` — instrument planners or decision hosts to log leak-free counterfactual candidate sets, repair pairs, and disjoint `group_id` splits.
- `skills/invariant-cascade-bakeoff/SKILL.md` — separate deterministic admissibility masks from learned ranking and compare lookup tables, trees, and cascades on end-to-end replay.

Install them into your agent skills directory via `skill-sync` or copy them directly:

```sh
cp -R skills/first-slice skills/counterfactual-data-engine skills/invariant-cascade-bakeoff ~/.claude/skills/
```

## Development and scope

```sh
.venv/bin/python -m pytest -q
node --check static/app.js
node --check static/packages.js
node --check static/practice.js
node --check static/analytics.js
node --check static/cascade.js
```

This is a single-user localhost application. Keep `.state/`, credentials, model weights, and your imported data out of Git. Run one app worker. Hosted access, arbitrary uploaded tools, and automatic promotion are outside the current scope; QLoRA text runs use supervised fine-tuning while `/cascade` implements counterfactual GRPO/RWR and `< 50 KB` edge compilation for structured and 2D patch decisions.

[Design](docs/DESIGN.md) · [Publication notes](docs/PUBLICATION.md) · [MIT license](LICENSE)

### Repair loops that do useful work

[Boost workloop](experiments/boost_workloop/README.md) lets a cheap model inspect, edit, test and retry a Python repository in Docker. Add a caller-owned check, continue a stalled attempt, or reuse previously verified code. [Results and lessons](experiments/boost_workloop/RESULTS.md) distinguish accepted repairs from failed local-model and lesson-transfer trials.

### Cheap-model assistance experiments

[Geometry pilot and lessons](experiments/cheap_model_boost/RESULTS.md): Sonnet,
Haiku, local 1B and 7B runs, exact checks, negative results and one useful format
repair. Includes receipts and [next experiments](experiments/cheap_model_boost/NEXT.md).
