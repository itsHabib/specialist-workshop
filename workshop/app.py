"""Local UI and a small reusable skill / inference / experiment API."""

from contextlib import asynccontextmanager
import json
import os
import signal
import subprocess
import sys
import threading
import time

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from typing import Any

from workshop.domain import Example, Skill, digest, input_key
from workshop import store
from workshop.forecast_api import BODY_LIMITS as FORECAST_LIMITS, router as forecast_router
from workshop.lab_api import router as lab_router
from workshop.improve_api import router as improve_router

operation_lock = threading.Lock()
data_lock = threading.Lock()
cascade_lock = threading.Lock()
cascade_cache: dict[str, Any] = {}
children = set()


@asynccontextmanager
async def lifespan(app):
    store.initialize()
    for job in store.jobs():
        if job["status"] in ("queued", "running") and not store.runtime_busy():
            job.update(status="interrupted", error="Server restarted; this run was not completed.")
            store.atomic_json(store.STATE / "jobs" / job["id"] / "job.json", job)
    for path in (store.STATE / "package-runs").glob("*/run.json"):
        run = store.read_json(path)
        if run["status"] in ("queued", "running") and not store.runtime_busy():
            run.update(status="interrupted", error="Server restarted without an active runtime owner", finished_at=time.time())
            store.atomic_json(path, run)
    yield
    for child in list(children):
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=10)


app = FastAPI(title="Specialist Workshop", version="0.1.0", lifespan=lifespan)
app.include_router(forecast_router)
app.include_router(lab_router)
app.include_router(improve_router)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.middleware("http")
async def local_requests(request: Request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Cross-origin writes are disabled."}, status_code=403)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"detail": "Use application/json."}, status_code=415)
        # The forecast endpoints enforce smaller limits while reading the
        # stream. Do not buffer the whole request ahead of those checks.
        if request.scope["path"] not in FORECAST_LIMITS:
            body = await request.body()
            if len(body) > 4_000_000:
                return JSONResponse({"detail": "Request exceeds 4 MB."}, status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
    return response


def skill_or_404(skill_id):
    try:
        return store.load_skill(skill_id)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Skill not found.")


def job_or_404(job_id):
    try:
        return store.load_job(job_id)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Run not found.")


def adapter_for(skill, model, checkpoint):
    if model != "specialist":
        return None
    if not checkpoint:
        raise HTTPException(409, "Train and select a completed checkpoint first.")
    job = job_or_404(checkpoint)
    if job["kind"] != "train" or job["status"] != "completed" or job["skill_id"] != skill.id:
        raise HTTPException(409, "Checkpoint does not belong to this skill or is incomplete.")
    if job["model_id"] != store.MODEL_ID or job["model_revision"] != store.MODEL_REVISION:
        raise HTTPException(409, "Checkpoint uses a different base model than the active runtime.")
    import hashlib
    from pathlib import Path
    weights = Path(job["adapter_path"]) / "adapters.safetensors"
    if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != job["adapter_sha256"]:
        raise HTTPException(409, "Checkpoint weights are missing or no longer match the recorded hash.")
    trained_skill = Skill.model_validate(store.read_json(store.STATE / "jobs" / checkpoint / "skill.json"))
    from workshop.domain import prompt_for
    if prompt_for(trained_skill) != prompt_for(skill):
        raise HTTPException(409, "Skill contract changed since this checkpoint was trained.")
    return job["adapter_path"]


def reference_guard(model):
    if model == "reference" and not (os.environ.get("WORKSHOP_REFERENCE_URL") and os.environ.get("WORKSHOP_REFERENCE_MODEL")):
        raise HTTPException(409, "Configure a reference endpoint and model on the server first.")


@app.get("/api/status")
def status():
    return dict(busy=operation_lock.locked() or store.runtime_busy(), model=store.MODEL_ID, revision=store.MODEL_REVISION,
                grader_version="v2-label-schema-separated",
                reference_model=os.environ.get("WORKSHOP_REFERENCE_MODEL"),
                reference_configured=bool(os.environ.get("WORKSHOP_REFERENCE_URL") and os.environ.get("WORKSHOP_REFERENCE_MODEL")),
                mode="local", training="QLoRA · MLX · Apple Silicon")


@app.get("/api/skills")
def skills():
    return [store.skill_summary(Skill.model_validate(store.read_json(path)))
            for path in sorted((store.STATE / "skills").glob("*.json"))]


@app.get("/api/skills/{skill_id}")
def skill_detail(skill_id: str):
    return skill_or_404(skill_id).model_dump()


@app.post("/api/skills", status_code=201)
def create_skill(skill: Skill):
    with data_lock:
        path = store.STATE / "skills" / f"{skill.id}.json"
        if path.exists():
            raise HTTPException(409, "Skill already exists. Use a new id for a new contract.")
        store.atomic_json(path, skill.model_dump())
    return store.skill_summary(skill)


class Correction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: str = Field(min_length=1, max_length=16000)
    expected: str = Field(min_length=1, max_length=80)
    evidence: str = Field(min_length=1, max_length=2000)


@app.post("/api/skills/{skill_id}/corrections", status_code=201)
def correct(skill_id: str, correction: Correction):
    with data_lock:
        skill = skill_or_404(skill_id)
        key = input_key(correction.input)
        reserved = {input_key(row.input) for row in skill.test + skill.validation}
        if key in reserved:
            raise HTTPException(409, "This input is reserved for evaluation. Add a new practice example instead.")
        row = Example(id=store.new_id("correction"), source="user-correction", **correction.model_dump())
        payload = skill.model_dump()
        payload["train"] = [r.model_dump() for r in skill.train if input_key(r.input) != key] + [row.model_dump()]
        try:
            updated = Skill.model_validate(payload)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        store.atomic_json(store.STATE / "skills" / f"{skill.id}.json", updated.model_dump())
    return dict(example=row.model_dump(), skill=store.skill_summary(updated))


class Inference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skill_id: str
    input: str = Field(min_length=1, max_length=16000)
    model: str = Field(default="base", pattern="^(base|specialist|reference)$")
    checkpoint: str | None = None


@app.post("/api/infer")
def infer(request: Inference):
    skill = skill_or_404(request.skill_id)
    reference_guard(request.model)
    adapter = adapter_for(skill, request.model, request.checkpoint)
    if store.runtime_busy():
        raise HTTPException(409, "Another process is using the local runtime.")
    if not operation_lock.acquire(blocking=False):
        raise HTTPException(409, "An experiment is using the local runtime. Wait for it to finish.")
    identity = store.new_id("inference")
    path = store.STATE / "inferences" / f"{identity}.json"
    child = None
    try:
        store.atomic_json(path, dict(**request.model_dump(), skill=skill.model_dump(), adapter_path=adapter))
        with path.with_suffix(".log").open("w") as log:
            child = subprocess.Popen([sys.executable, "-m", "workshop.worker", "infer", str(path)],
                                     cwd=store.ROOT, stdout=log, stderr=log, start_new_session=True)
            children.add(child)
            child.wait(timeout=180)
        if child.returncode:
            raise HTTPException(500, "Inference failed. Inspect the local inference log: " + identity)
        result = store.read_json(path.with_suffix(".result.json"))
        result.update(id=identity, checkpoint=request.checkpoint, skill_id=skill.id,
                      skill_fingerprint=digest(skill.model_dump()), input=request.input)
        store.atomic_json(path.with_suffix(".result.json"), result)
        return result
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=10)
        raise HTTPException(504, "Inference timed out after 180 seconds.")
    finally:
        if child:
            children.discard(child)
        operation_lock.release()


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skill_id: str
    kind: str = Field(pattern="^(train|evaluate)$")
    model: str = Field(default="base", pattern="^(base|specialist|reference)$")
    checkpoint: str | None = None
    iterations: int = Field(default=150, ge=10, le=300)


def monitor(child, job_id, log):
    try:
        code = child.wait(timeout=2400)
        job = store.load_job(job_id)
        if code or job["status"] in ("queued", "running"):
            job.update(status="failed", error="Worker exited unexpectedly; inspect run log.", finished_at=time.time())
            store.atomic_json(store.STATE / "jobs" / job_id / "job.json", job)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=10)
        job = store.load_job(job_id)
        job.update(status="failed", error="Run exceeded the 40-minute limit.", finished_at=time.time())
        store.atomic_json(store.STATE / "jobs" / job_id / "job.json", job)
    finally:
        log.close()
        children.discard(child)
        operation_lock.release()


@app.post("/api/runs", status_code=202)
def start_run(request: RunRequest):
    skill = skill_or_404(request.skill_id)
    if request.kind == "train" and request.model != "base":
        raise HTTPException(422, "This recipe trains a fresh adapter from the base model.")
    reference_guard(request.model)
    adapter = adapter_for(skill, request.model, request.checkpoint)
    if store.runtime_busy():
        raise HTTPException(409, "Another process is using the local runtime.")
    if not operation_lock.acquire(blocking=False):
        raise HTTPException(409, "Another operation is using the runtime.")
    identity = store.new_id("job")
    directory = store.STATE / "jobs" / identity
    job = dict(**request.model_dump(), id=identity, status="queued", created_at=time.time(),
               progress=0, total=request.iterations if request.kind == "train" else len(skill.test), adapter_path=adapter,
               model_id=store.MODEL_ID, model_revision=store.MODEL_REVISION,
               skill_fingerprint=digest(skill.model_dump()),
               test_fingerprint=digest([r.model_dump() for r in skill.test]),
               training_count=len(skill.train), validation_count=len(skill.validation))
    from workshop.domain import prompt_for
    job.update(grader_version="v2-label-schema-separated", prompt_fingerprint=digest(prompt_for(skill)),
               inference_settings=dict(temperature=0, max_tokens=220, seed=17))
    if request.model == "reference":
        job.update(model_id=os.environ["WORKSHOP_REFERENCE_MODEL"], model_revision=None)
    log = None
    try:
        store.atomic_json(directory / "skill.json", skill.model_dump())
        store.atomic_json(directory / "job.json", job)
        log = (directory / "worker.log").open("w")
        child = subprocess.Popen([sys.executable, "-m", "workshop.worker", "job", identity],
                                 cwd=store.ROOT, stdout=log, stderr=log, start_new_session=True)
        children.add(child)
        threading.Thread(target=monitor, args=(child, identity, log), daemon=True).start()
    except Exception:
        if log:
            log.close()
        operation_lock.release()
        raise
    return job


@app.get("/api/runs")
def runs():
    return [{k: v for k, v in job.items() if k != "rows"} for job in store.jobs()]


@app.get("/api/runs/{job_id}")
def run_detail(job_id: str):
    job = job_or_404(job_id)
    directory = store.STATE / "jobs" / job_id
    log_path = directory / "training.log"
    if not log_path.exists():
        log_path = directory / "worker.log"
    job["log"] = log_path.read_text(errors="replace")[-16000:] if log_path.exists() else ""
    return job


class PracticeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario_id: str = Field(max_length=100)
    actions: list[str] = Field(default_factory=list, max_length=5)


@app.get("/api/practice")
def practice_cases():
    from workshop.practice import ACTIONS
    cases = store.read_json(store.ROOT / "experiments/workflows/scenarios.json")["train"]
    selected = list({row["family"]: row for row in reversed(cases)}.values())
    return dict(actions=ACTIONS, scenarios=[dict(id=s["id"], family=s["family"]) for s in selected])


@app.post("/api/practice/step")
def practice_step(request: PracticeRequest):
    import tempfile
    from workshop.practice import Practice
    cases = store.read_json(store.ROOT / "experiments/workflows/scenarios.json")["train"]
    case = next((s for s in cases if s["id"] == request.scenario_id), None)
    if case is None:
        raise HTTPException(404, "Practice scenario not found")
    with tempfile.TemporaryDirectory(prefix="workshop-demo-") as directory:
        env = Practice(case, directory)
        try:
            for action in request.actions:
                env.step(action)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        outcome = env.outcome()
        if not env.done:
            outcome.pop("expected")
        return dict(observation=env.observe(), outcome=outcome, trace=env.trace)


@app.get("/api/workflow-experiments")
def workflow_experiments():
    results = []
    for skill in ("blox-arithmetic", "ci-diagnostic"):
        for policy in ("majority", "rules", "base", "specialist", "frontier"):
            path = store.ROOT / "experiments/workflows" / f"{skill}-{policy}.json"
            if path.exists():
                result = store.read_json(path)
                results.append(result)
    return results


class PackageCorrection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case: dict


class PackageRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference: str
    operation: str = Field(pattern="^(train|evaluate|qualify|infer|episodes)$")
    policy: str = Field(default="base", pattern="^(base|specialist|reference|majority|rules)$")
    checkpoint: str | None = None
    input: str | dict | None = None
    steps: int = Field(default=120, ge=1, le=300)


@app.get("/api/packages")
def package_list():
    from workshop import packages
    return [packages.summary(packages.Package.model_validate(store.read_json(path)))
            for path in (store.STATE / "packages").glob("*/*.json")]


@app.post("/api/packages")
def package_import(payload: dict):
    from workshop import packages
    try:
        return packages.import_package(packages.Package.model_validate(payload))
    except ValueError as exc:
        raise HTTPException(422, str(exc)[:1000])


@app.get("/api/package-template")
def package_template():
    return FileResponse(store.ROOT / "examples/support-intake.package.json", filename="task.package.json")


@app.get("/api/packages/{reference}")
def package_detail(reference: str):
    from workshop import packages
    try:
        return packages.load(reference).model_dump()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))


@app.post("/api/packages/{reference}/corrections")
def package_correction(reference: str, request: PackageCorrection):
    from workshop import packages
    try:
        return packages.correct(reference, packages.Case.model_validate(request.case))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)[:1000])


def monitor_package(child, identity, log):
    from workshop import experiment
    try:
        child.wait(timeout=3000)
        run = experiment.read_run(identity)
        if child.returncode or run["status"] in ("queued", "running"):
            run.update(status="failed", error="Package worker exited unexpectedly", finished_at=time.time())
            store.atomic_json(experiment.runs_root() / identity / "run.json", run)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=10)
        run = experiment.read_run(identity)
        run.update(status="failed", error="Package run timed out", finished_at=time.time())
        store.atomic_json(experiment.runs_root() / identity / "run.json", run)
    finally:
        log.close()
        children.discard(child)
        operation_lock.release()


@app.post("/api/package-runs", status_code=202)
def package_start(request: PackageRunRequest):
    from workshop import experiment
    if store.runtime_busy() or not operation_lock.acquire(blocking=False):
        raise HTTPException(409, "Local runtime is busy")
    log = None
    try:
        run = experiment.new_run(request.reference, request.operation, request.policy, request.checkpoint, request.input, request.steps)
        log = (experiment.runs_root() / run["id"] / "worker.log").open("w")
        child = subprocess.Popen([sys.executable, "-m", "workshop.experiment", "worker", run["id"]],
            cwd=store.ROOT, stdout=log, stderr=log, start_new_session=True,
            env={**os.environ, "WORKSHOP_STATE": str(store.STATE)})
        children.add(child)
        threading.Thread(target=monitor_package, args=(child, run["id"], log), daemon=True).start()
        return run
    except Exception as exc:
        if log:
            log.close()
        operation_lock.release()
        raise HTTPException(422, str(exc)[:1000])


@app.get("/api/package-runs")
def package_runs():
    from workshop import experiment
    return [{k:v for k,v in store.read_json(path).items() if k not in ("rows","input","source_training")}
            for path in sorted(experiment.runs_root().glob("*/run.json"), key=lambda p:p.stat().st_mtime, reverse=True)]


@app.get("/api/package-runs/{identity}")
def package_run(identity: str):
    from workshop import experiment
    try:
        return experiment.read_run(identity)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc))


@app.get("/packages")
def package_page():
    return FileResponse(store.ROOT / "static/packages.html")


class AnalyticsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    policy: str = Field(default="structured", pattern="^(base|structured|specialist)$")


@app.get("/api/analytics")
def analytics_catalog():
    directory = store.ROOT / "experiments/analytics"
    cases = store.read_json(directory / "test-inputs.json")
    results = []
    for policy in ("clarify-control", "base", "structured", "specialist", "frontier"):
        path = directory / f"{policy}.json"
        if path.exists():
            results.append(store.read_json(path))
    training = directory / "training.json"
    return dict(context=cases[0]["context"], examples=[c["request"] for c in cases], results=results,
                training=store.read_json(training) if training.exists() else None)


@app.post("/api/analytics/infer")
def analytics_infer(request: AnalyticsRequest):
    if store.runtime_busy() or not operation_lock.acquire(blocking=False):
        raise HTTPException(409, "The local model runtime is busy; retry after the current operation.")
    identity = store.new_id("analytics")
    path = store.STATE / "inferences" / f"{identity}.json"
    child = None
    try:
        context = store.read_json(store.ROOT / "experiments/analytics/test-inputs.json")[0]["context"]
        store.atomic_json(path, dict(**request.model_dump(), context=context))
        with path.with_suffix(".log").open("w") as log:
            child = subprocess.Popen([sys.executable, str(store.ROOT / "scripts/run_analytics.py"), "infer", str(path)],
                                     cwd=store.ROOT, stdout=log, stderr=log, start_new_session=True)
            children.add(child)
            child.wait(timeout=180)
        if child.returncode:
            raise HTTPException(500, "Analytics inference failed; inspect local record " + identity)
        result = store.read_json(path.with_suffix(".result.json"))
        result["id"] = identity
        return result
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=10)
        raise HTTPException(504, "Analytics inference timed out")
    finally:
        if child:
            children.discard(child)
        operation_lock.release()


class CascadeSimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: dict[str, Any]
    patch: list[list[float]] | None = None
    recompute_patch_descriptors: bool = False
    candidates: list[str] | None = None
    tier0_min_margin: float = Field(default=0.25, ge=0.0, le=1.0)
    tier1_min_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    guard_enabled: bool = True


class CascadeBenchmarkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(default=29, ge=0, le=10000)


class CascadeExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str = Field(default="js", pattern="^(js|c|py)$")
    include_patch_extractor: bool = True


def _build_pcb_cascade(seed: int = 29):
    from workshop.cascade import ThreeTierCascade, Tier0LookupTree, Tier1LocalSpecialist, Tier2TeacherOracle
    from workshop.pcb_routing import (
        PCB_ACTIONS,
        build_pcb_constraint_guard,
        evaluate_pcb_action,
        generate_pcb_splits,
    )

    splits = generate_pcb_splits(seed=seed)
    guard = build_pcb_constraint_guard()
    batches = [
        splits["train"][0:10],
        splits["train"][10:26],
        splits["train"][26:43],
        splits["train"][43:60],
    ]
    cascade = ThreeTierCascade(
        labels=list(PCB_ACTIONS),
        guard=guard,
        tier0=Tier0LookupTree(
            features={},
            labels=list(PCB_ACTIONS),
            min_support=4,
            min_bucket_support=2,
            min_margin=0.25,
            max_entropy=0.50,
        ),
        tier1=Tier1LocalSpecialist(min_confidence=0.60),
        tier2=Tier2TeacherOracle(outcome_fn=evaluate_pcb_action),
        metadata={"domain": "pcb-clearance-routing", "seed": seed},
    )
    distill_report = cascade.run_distillation_rounds(batches, splits["final"], seed=seed)
    return cascade, distill_report


def _select_cascade_presets(pkg: dict[str, Any], cascade) -> list[dict[str, Any]]:
    from workshop.pcb_routing import PCB_ACTIONS

    pool: list[tuple[str, dict[str, Any]]] = []
    for split_name in ("final", "development", "train"):
        for row in pkg.get(split_name, []):
            pool.append((split_name, row))

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    preferred_ids = (
        "pcb-final-002",
        "pcb-development-000",
        "pcb-development-011",
        "pcb-development-013",
        "pcb-final-017",
        "pcb-final-000",
        "pcb-final-001",
    )

    def _add_row(split_name: str, row: dict[str, Any]) -> None:
        if row["id"] in seen_ids:
            return
        seen_ids.add(row["id"])
        inp = row["input"]
        st = inp["state"]
        cands = list(inp.get("candidates") or PCB_ACTIONS)
        probe = cascade.decide(st, cands)
        expected = row.get("expected", {}).get("action")
        selected.append({
            "id": row["id"],
            "family": row["family"],
            "split": split_name,
            "label": f"{row['id']} · {st.get('signal_class', 'signal')} → {probe['tier_used']} ({expected})",
            "expected_action": expected,
            "default_tier": probe["tier_used"],
            "state": st,
            "patch": inp["patch"],
            "candidates": cands,
        })

    by_id = {row["id"]: (split_name, row) for split_name, row in pool}
    for pid in preferred_ids:
        if pid in by_id:
            _add_row(*by_id[pid])

    # Ensure every PCB action has at least one preset if present
    covered_actions = {p["expected_action"] for p in selected}
    for action in PCB_ACTIONS:
        if action in covered_actions:
            continue
        for split_name, row in pool:
            if row.get("expected", {}).get("action") == action:
                _add_row(split_name, row)
                covered_actions.add(action)
                break

    for split_name, row in pool:
        if len(selected) >= 12:
            break
        _add_row(split_name, row)

    return selected


def _get_pcb_workbench() -> dict[str, Any]:
    with cascade_lock:
        if "workbench" in cascade_cache:
            return cascade_cache["workbench"]
        from workshop.pcb_routing import build_pcb_package
        from workshop.verifier_train import benchmark_pcb_counterfactual_vs_naive

        pkg_path = store.ROOT / "examples" / "pcb-clearance-routing.package.json"
        if pkg_path.is_file():
            pkg = store.read_json(pkg_path)
        else:
            pkg = build_pcb_package(seed=29).model_dump()

        cascade, distill_report = _build_pcb_cascade(seed=29)
        bench_report = benchmark_pcb_counterfactual_vs_naive(seed=29)
        presets = _select_cascade_presets(pkg, cascade)
        workbench = {
            "package": pkg,
            "cascade": cascade,
            "distillation": distill_report,
            "benchmark": bench_report,
            "presets": presets,
        }
        cascade_cache["workbench"] = workbench
        return workbench


@app.get("/api/cascade/presets")
def cascade_presets():
    from workshop.pcb_routing import PCB_ACTIONS, build_pcb_rules

    wb = _get_pcb_workbench()
    pkg = wb["package"]
    return {
        "package_id": pkg["id"],
        "package_name": pkg["name"],
        "actions": list(PCB_ACTIONS),
        "rules": [r.to_dict() for r in build_pcb_rules()],
        "default_settings": {
            "tier0_min_margin": 0.25,
            "tier1_min_confidence": 0.60,
            "guard_enabled": True,
        },
        "presets": wb["presets"],
    }


@app.post("/api/cascade/simulate")
def cascade_simulate(request: CascadeSimulateRequest):
    from workshop.cascade import (
        ConstraintGuard,
        ThreeTierCascade,
        Tier0LookupTree,
        Tier1LocalSpecialist,
        Tier2TeacherOracle,
    )
    from workshop.multimodal import extract_patch_descriptors, validate_patch
    from workshop.pcb_routing import PCB_ACTIONS, build_pcb_constraint_guard, evaluate_pcb_action

    wb = _get_pcb_workbench()
    base_cascade = wb["cascade"]
    candidates = list(request.candidates) if request.candidates is not None else list(PCB_ACTIONS)
    if not candidates:
        raise HTTPException(422, "candidates must be non-empty")

    sim_state = dict(request.state)
    if request.patch is not None:
        try:
            validated_patch = validate_patch(request.patch)
            if request.recompute_patch_descriptors or "corridor_north" not in sim_state:
                sim_state.update(extract_patch_descriptors(validated_patch))
        except ValueError as exc:
            raise HTTPException(422, str(exc))

    base_t0 = base_cascade.tier0
    tier0 = Tier0LookupTree(
        features=base_t0.features,
        labels=base_t0.labels,
        tree=base_t0.tree,
        buckets=base_t0.buckets,
        seen_categories=base_t0.seen_categories,
        quant_steps=base_t0.quant_steps,
        min_support=base_t0.min_support,
        min_bucket_support=base_t0.min_bucket_support,
        min_bucket_purity=base_t0.min_bucket_purity,
        min_margin=request.tier0_min_margin,
        max_entropy=base_t0.max_entropy,
        max_depth=base_t0.max_depth,
        min_leaf=base_t0.min_leaf,
    )
    tier1 = Tier1LocalSpecialist(
        specialist=base_cascade.tier1.specialist,
        min_confidence=request.tier1_min_confidence,
    )
    real_guard = build_pcb_constraint_guard()
    active_guard = real_guard if request.guard_enabled else ConstraintGuard(rules=[], post_verifier=None)
    sim_cascade = ThreeTierCascade(
        labels=list(PCB_ACTIONS),
        guard=active_guard,
        tier0=tier0,
        tier1=tier1,
        tier2=Tier2TeacherOracle(outcome_fn=evaluate_pcb_action),
    )

    try:
        res = sim_cascade.decide(sim_state, candidates)
        real_mask = real_guard.admissibility_mask(sim_state, candidates)
        legal_pool = real_mask["legal"] if request.guard_enabled else list(candidates)

        t0_probe = tier0.predict(sim_state, legal_pool) if legal_pool else {"abstained": True, "reason": "no_legal_actions", "probs": {}}
        spec = tier1.specialist

        if res["tier_used"] == "guard":
            candidate_probs = {a: 0.0 for a in candidates}
        elif res["tier_used"] == "tier0":
            t0_probs = t0_probe.get("probs", {})
            candidate_probs = {a: round(float(t0_probs.get(a, 0.0)), 6) for a in candidates}
        elif spec is not None and legal_pool:
            if res["repaired"] and res["diagnostics"].get("failed_action"):
                failed_act = res["diagnostics"]["failed_action"]
                viol_code = res["diagnostics"].get("violation_code") or "ERR_VERIFIER"
                rem = [a for a in legal_pool if a != failed_act]
                rep_res = spec.repair_predict(sim_state, failed_act, viol_code, rem)
                raw_probs = rep_res.get("probs", {})
            else:
                raw_probs = spec.predict_proba(sim_state, legal_pool)
            candidate_probs = {a: round(float(raw_probs.get(a, 0.0)), 6) for a in candidates}
        else:
            candidate_probs = {a: 0.0 for a in candidates}

        if res["action"] == "abstain_no_legal_action":
            post_ver = {
                "passed": True,
                "code": None,
                "message": "Safe abstention: zero guard-admissible actions exist.",
                "repair_hint": None,
            }
            guard_verified = True
        else:
            post_ver = real_guard.verify(sim_state, res["action"])
            guard_verified = bool(res["guard_verified"]) if request.guard_enabled else bool(post_ver["passed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, f"Invalid board state for simulation: {exc}")

    return {
        "action": res["action"],
        "tier_used": res["tier_used"],
        "masked_actions": res["masked_actions"],
        "legal_actions": legal_pool,
        "would_mask_actions": real_mask["masked"],
        "triggered_rules": real_mask["triggered_rules"] if request.guard_enabled else [],
        "would_trigger_rules": real_mask["triggered_rules"],
        "repaired": res["repaired"],
        "attempt_count": res["attempt_count"],
        "guard_enabled": request.guard_enabled,
        "guard_verified": guard_verified,
        "post_verifier": post_ver,
        "confidence": round(float(res["confidence"]), 6),
        "margin": round(float(res["margin"]), 6),
        "latency_ms": round(float(res["latency_ms"]), 4),
        "candidate_probabilities": candidate_probs,
        "diagnostics": {
            **res["diagnostics"],
            "tier0_probe": {
                "abstained": t0_probe.get("abstained"),
                "reason": t0_probe.get("reason"),
                "source": t0_probe.get("source"),
                "support": t0_probe.get("support"),
                "confidence": round(float(t0_probe.get("confidence", 0.0)), 6),
                "margin": round(float(t0_probe.get("margin", 0.0)), 6),
            },
            "tier0_min_margin": request.tier0_min_margin,
            "tier1_min_confidence": request.tier1_min_confidence,
        },
    }


@app.post("/api/cascade/benchmark")
def cascade_benchmark(request: CascadeBenchmarkRequest = Body(default_factory=CascadeBenchmarkRequest)):
    if request.seed == 29:
        wb = _get_pcb_workbench()
        bench = wb["benchmark"]
        distill = wb["distillation"]
    else:
        from workshop.verifier_train import benchmark_pcb_counterfactual_vs_naive

        _, distill = _build_pcb_cascade(seed=request.seed)
        bench = benchmark_pcb_counterfactual_vs_naive(seed=request.seed)

    return {
        "seed": request.seed,
        "benchmark": bench,
        "distillation": distill,
        "rounds": distill["rounds"],
    }


@app.post("/api/cascade/export")
def cascade_export(request: CascadeExportRequest = Body(default_factory=CascadeExportRequest)):
    from workshop.edge_export import MAX_EDGE_BYTES, compile_cascade

    wb = _get_pcb_workbench()
    code = compile_cascade(
        wb["cascade"],
        target=request.target,
        include_patch_extractor=request.include_patch_extractor,
    )
    filenames = {
        "js": "pcb_cascade_edge.mjs",
        "c": "pcb_cascade_edge.h",
        "py": "pcb_cascade_edge.py",
    }
    byte_len = len(code.encode("utf-8"))
    return {
        "target": request.target,
        "filename": filenames[request.target],
        "bytes": byte_len,
        "max_bytes": MAX_EDGE_BYTES,
        "within_budget": byte_len < MAX_EDGE_BYTES,
        "include_patch_extractor": request.include_patch_extractor,
        "code": code,
    }


@app.get("/cascade")
def cascade_page():
    return FileResponse(store.ROOT / "static" / "cascade.html")


@app.get("/studio")
def studio_page():
    return FileResponse(store.ROOT / "static" / "studio.html")


@app.get("/grove")
def grove_page():
    return FileResponse(store.ROOT / "static" / "grove.html")


@app.get("/analytics")
def analytics_page():
    return FileResponse(store.ROOT / "static/analytics.html")


@app.get("/improve")
def improve():
    return FileResponse(store.ROOT / "static" / "improve.html")


@app.get("/practice")
def practice_page():
    return FileResponse(store.ROOT / "static" / "practice.html")


@app.get("/teach")
def teaching():
    return FileResponse(store.ROOT / "static" / "teach.html")


@app.get("/")
def index():
    return FileResponse(store.ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=store.ROOT / "static"), name="static")
