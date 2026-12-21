"""End-to-end tests for 4-target proof-carrying edge compilation and oracle evaporation."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping

import pytest

from tests.test_domain_neutrality import (
    REPO_ROOT,
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.cegis_repair import VerifiedEdgePolicy, cegis_repair_policy
from workshop.contract_lock import ContractTamperError, verify_contract
from workshop.evaporate import (
    RUNG_0_LOOKUP,
    RUNG_1_DEPTH3_TREE,
    RUNG_2_REPAIRED_ENSEMBLE,
    EvaporationConfig,
    OracleEvaporator,
    evaporate,
)
from workshop.proof_carrying_edge import (
    MAX_PROOF_EDGE_BYTES,
    compile_proof_carrying_bundle,
    compile_verified_policy_target,
    verify_four_target_parity,
)
from workshop.rule_prover import CellSpace, FeatureAxis, MonotoneSpec


ACTION_ORDER = ("ALLOW", "REVIEW", "BLOCK")


def _build_mixed_verified_policy(*, include_other_category: bool = False) -> VerifiedEdgePolicy:
    tiers = ("standard", "elevated", "__other__") if include_other_category else ("standard", "elevated", "critical")
    space = CellSpace((
        FeatureAxis.numeric("latency_ms", 0.0, 100.0, thresholds=(25.0, 75.0)),
        FeatureAxis.categorical("tier", tiers),
        FeatureAxis.boolean("flagged"),
    ))
    specs = (MonotoneSpec("latency_ms", "non_decreasing"),)

    def raw_policy(cell: dict[str, Any]) -> str:
        lat = float(cell["latency_ms"])
        tier = str(cell["tier"])
        flagged = bool(cell["flagged"])
        if flagged and lat >= 75.0:
            return "BLOCK"
        if tier in ("critical", "__other__") and lat > 25.0:
            return "BLOCK"
        if flagged or lat > 25.0 or tier == "elevated":
            return "REVIEW"
        return "ALLOW"

    def tier0_guard(cell: dict[str, Any], action: str) -> tuple[bool, str]:
        if bool(cell["flagged"]) and float(cell["latency_ms"]) >= 75.0 and action == "ALLOW":
            return (False, "high_latency_flagged_must_not_allow")
        return (True, "ok")

    res = cegis_repair_policy(
        raw_policy,
        [],
        space,
        action_order=ACTION_ORDER,
        monotone_specs=specs,
        tier0_invariant=tier0_guard,
    )
    assert res.verified and res.policy is not None
    return res.policy


def test_v12_files_and_emitted_artifacts_satisfy_strict_domain_neutrality(tmp_path: Path) -> None:
    pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    owned_paths = (
        REPO_ROOT / "workshop/proof_carrying_edge.py",
        REPO_ROOT / "workshop/evaporate.py",
        Path(__file__),
    )
    for path in owned_paths:
        text = path.read_text(encoding="utf-8")
        match = pattern.search(text)
        assert match is None, f"{path.name} matched forbidden token {match.group(0)!r}"

    policy = _build_mixed_verified_policy()
    report = compile_proof_carrying_bundle(policy, tmp_path / "bundle")
    for emitted_file in (tmp_path / "bundle").iterdir():
        if emitted_file.is_file():
            text = emitted_file.read_text(encoding="utf-8")
            match = pattern.search(text)
            assert match is None, f"emitted {emitted_file.name} matched {match.group(0)!r}"
    assert report.certificate_sha256 == policy.certificate.certificate_sha256


def test_compile_bundle_sizes_and_go_style_invariants(tmp_path: Path) -> None:
    policy = _build_mixed_verified_policy()
    bundle = compile_proof_carrying_bundle(policy, tmp_path / "edge_out")
    payload = bundle.to_dict()

    assert set(payload["targets_emitted"].keys()) == {"py", "mjs", "go", "c"}
    for target, size in bundle.byte_sizes.items():
        assert 0 < size < MAX_PROOF_EDGE_BYTES, f"{target} exceeded byte budget: {size}"
        assert Path(bundle.targets_emitted[target]).is_file()

    go_src = Path(bundle.targets_emitted["go"]).read_text(encoding="utf-8")
    lock_test_path = Path(bundle.out_dir) / "edge_policy_lock_test.go"
    assert lock_test_path.is_file()
    assert (Path(bundle.out_dir) / "go.mod").is_file()
    assert re.search(r"\belse\b", go_src) is None
    assert re.search(r"\belse\b", lock_test_path.read_text(encoding="utf-8")) is None

    gofmt_bin = shutil.which("gofmt")
    if gofmt_bin is not None:
        diff = subprocess.run(
            [gofmt_bin, "-d", bundle.targets_emitted["go"], str(lock_test_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert diff.stdout == ""


def test_four_target_exhaustive_cell_and_ood_parity(tmp_path: Path) -> None:
    policy = _build_mixed_verified_policy()
    bundle = compile_proof_carrying_bundle(policy, tmp_path / "parity_bundle")

    all_cells = [policy.cell_space.cell_at(i) for i in range(policy.cell_space.cell_count)]
    interior_probes = [
        {"latency_ms": 0.0, "tier": "standard", "flagged": False},
        {"latency_ms": 12.345, "tier": "standard", "flagged": False},
        {"latency_ms": 25.0, "tier": "elevated", "flagged": True},
        {"latency_ms": 49.999, "tier": "critical", "flagged": False},
        {"latency_ms": 75.0, "tier": "standard", "flagged": True},
        {"latency_ms": 99.5, "tier": "critical", "flagged": True},
        {"latency_ms": 100.0, "tier": "elevated", "flagged": False},
    ]
    ood_probes = [
        {"latency_ms": -0.01, "tier": "standard", "flagged": False},
        {"latency_ms": 150.0, "tier": "critical", "flagged": True},
        {"latency_ms": float("nan"), "tier": "standard", "flagged": False},
        {"latency_ms": float("inf"), "tier": "elevated", "flagged": False},
        {"latency_ms": float("-inf"), "tier": "elevated", "flagged": True},
        {"latency_ms": 30.0, "tier": "unknown_tier", "flagged": False},
        {"latency_ms": 30.0, "tier": "standard", "flagged": 1},
        {"latency_ms": True, "tier": "standard", "flagged": False},
        {"tier": "standard", "flagged": False},
        {},
    ]
    states = [*all_cells, *interior_probes, *ood_probes]
    result = verify_four_target_parity(policy, states, bundle=bundle)

    assert result["parity_ok"] is True
    assert result["contract_verified"] is True
    assert result["states_checked"] == len(states)
    assert result["in_domain_count"] == len(all_cells) + len(interior_probes)
    assert result["ood_count"] == len(ood_probes)
    assert set(result["targets_verified"]) == {"py", "mjs", "go", "c"}


def test_categorical_other_bucket_preserves_action_and_flags_ood(tmp_path: Path) -> None:
    policy = _build_mixed_verified_policy(include_other_category=True)
    bundle = compile_proof_carrying_bundle(policy, tmp_path / "other_bundle")

    states = [
        *[policy.cell_space.cell_at(i) for i in range(policy.cell_space.cell_count)],
        {"latency_ms": 50.0, "tier": "__other__", "flagged": False},
        {"latency_ms": 50.0, "tier": "unseen_enterprise_tier", "flagged": False},
        {"latency_ms": 10.0, "tier": "unseen_free_tier", "flagged": False},
    ]
    parity = verify_four_target_parity(policy, states, bundle=bundle)
    assert parity["parity_ok"] is True

    spec = importlib.util.spec_from_file_location("other_edge", bundle.targets_emitted["py"])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    declared_other = mod.decide({"latency_ms": 50.0, "tier": "__other__", "flagged": False})
    unseen_other = mod.decide({"latency_ms": 50.0, "tier": "unseen_enterprise_tier", "flagged": False})
    assert declared_other["ood_alert"] is False
    assert unseen_other["ood_alert"] is True
    assert unseen_other["cell_index"] == declared_other["cell_index"]
    assert unseen_other["action"] == declared_other["action"] == "BLOCK"


def test_sealed_contract_lock_passes_and_detects_tampering(tmp_path: Path) -> None:
    policy = _build_mixed_verified_policy()
    bundle = compile_proof_carrying_bundle(policy, tmp_path / "locked_bundle")
    py_path = Path(bundle.targets_emitted["py"])

    bom_default = verify_contract(
        bundle.lock_path,
        bundle.contract_path,
        [sys.executable, "-I", "-B", str(py_path)],
        [py_path],
        num_trials=None,
        seed=None,
        pin=bundle.contract_lock_sha256,
    )
    assert bom_default.passed is True
    assert bom_default.mutants_verified == 3
    assert bom_default.escape_hatches == ()

    bom_fresh_seed = verify_contract(
        bundle.lock_path,
        bundle.contract_path,
        [sys.executable, "-I", "-B", str(py_path)],
        [py_path],
        num_trials=120,
        seed=99173,
        pin=bundle.contract_lock_sha256,
    )
    assert bom_fresh_seed.passed is True

    with pytest.raises(ContractTamperError):
        verify_contract(
            bundle.lock_path,
            bundle.contract_path,
            [sys.executable, "-I", "-B", str(py_path)],
            [py_path],
            pin="0" * 64,
        )

    contract_file = Path(bundle.contract_path)
    original_contract = contract_file.read_text(encoding="utf-8")
    contract_file.write_text(original_contract + "\n# unauthorized edit\n", encoding="utf-8")
    try:
        with pytest.raises(ContractTamperError):
            verify_contract(
                bundle.lock_path,
                bundle.contract_path,
                [sys.executable, "-I", "-B", str(py_path)],
                [py_path],
                pin=bundle.contract_lock_sha256,
            )
    finally:
        contract_file.write_text(original_contract, encoding="utf-8")


def test_rolling_drift_canary_across_all_four_languages(tmp_path: Path) -> None:
    policy = _build_mixed_verified_policy()
    bundle = compile_proof_carrying_bundle(policy, tmp_path / "canary_bundle")

    stationary_stream = [i % 25 == 19 for i in range(60)]
    jump_stream = [*([False] * 20), *([i < 14 for i in range(20)])]

    # 1. Python compiled canary
    spec = importlib.util.spec_from_file_location("py_canary_mod", bundle.targets_emitted["py"])
    assert spec is not None and spec.loader is not None
    py_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(py_mod)

    py_stat = py_mod.RollingDriftCanary(window_size=20, p_threshold=0.01)
    assert all(not py_stat.observe(x)["step_change_alert"] for x in stationary_stream)
    assert py_stat.fallback_to_teacher is False

    py_jump = py_mod.RollingDriftCanary(window_size=20, p_threshold=0.01)
    py_jump_out = [py_jump.observe(x) for x in jump_stream]
    assert not any(r["step_change_alert"] for r in py_jump_out[:20])
    assert py_jump_out[-1]["step_change_alert"] is True
    assert py_jump_out[-1]["fallback_to_teacher"] is True
    assert py_jump_out[-1]["p_value"] <= 0.01

    # 2. Node .mjs compiled canary
    mjs_driver = tmp_path / "canary_mjs_check.mjs"
    mjs_driver.write_text(
        f"import {{ RollingDriftCanary }} from {json.dumps(Path(bundle.targets_emitted['mjs']).resolve().as_uri())};\n"
        f"const stat = {json.dumps(stationary_stream)};\n"
        f"const jump = {json.dumps(jump_stream)};\n"
        "const c1 = new RollingDriftCanary(20, 0.01);\n"
        "const sAlert = stat.some((v) => c1.observe(v).step_change_alert);\n"
        "const c2 = new RollingDriftCanary(20, 0.01);\n"
        "const jOut = jump.map((v) => c2.observe(v));\n"
        "process.stdout.write(JSON.stringify({sAlert, last: jOut[jOut.length - 1]}));\n",
        encoding="utf-8",
    )
    mjs_proc = subprocess.run(
        ["node", str(mjs_driver)],
        capture_output=True,
        text=True,
        check=True,
    )
    mjs_res = json.loads(mjs_proc.stdout)
    assert mjs_res["sAlert"] is False
    assert mjs_res["last"]["step_change_alert"] is True
    assert mjs_res["last"]["fallback_to_teacher"] is True
    assert math.isclose(mjs_res["last"]["p_value"], py_jump_out[-1]["p_value"], rel_tol=1e-9)

    # 3. Go compiled canary
    bundle_dir = Path(bundle.out_dir)
    go_canary_dir = bundle_dir / "_canary_cmd"
    go_canary_dir.mkdir(parents=True, exist_ok=True)
    (go_canary_dir / "main.go").write_text(
        "package main\n\n"
        'import (\n\t"encoding/json"\n\t"os"\n\n\ttarget "example.com/edgepolicy"\n)\n\n'
        "func main() {\n"
        "\tc1 := target.NewDriftCanary(20, 0.01)\n"
        "\tsAlert := false\n"
        "\tfor i := 0; i < 60; i++ {\n"
        "\t\tf, _ := c1.Observe(i%25 == 19)\n"
        "\t\tif f {\n\t\t\tsAlert = true\n\t\t}\n"
        "\t}\n"
        "\tc2 := target.NewDriftCanary(20, 0.01)\n"
        "\tlastAlert := false\n"
        "\tlastP := 1.0\n"
        "\tfor i := 0; i < 40; i++ {\n"
        "\t\tood := i >= 20 && i < 34\n"
        "\t\tlastAlert, lastP = c2.Observe(ood)\n"
        "\t}\n"
        "\tenc, _ := json.Marshal(map[string]any{\n"
        '\t\t"sAlert": sAlert, "lastAlert": lastAlert, "lastP": lastP, "fb": c2.FallbackToTeacher,\n'
        "\t})\n"
        "\tos.Stdout.Write(enc)\n"
        "}\n",
        encoding="utf-8",
    )
    go_env = {**dict(subprocess.os.environ), "GOCACHE": "/tmp/agy-workshop-v12-gocache"}
    try:
        go_proc = subprocess.run(
            ["go", "run", "./_canary_cmd"],
            cwd=str(bundle_dir),
            env=go_env,
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        shutil.rmtree(go_canary_dir, ignore_errors=True)
    go_res = json.loads(go_proc.stdout)
    assert go_res["sAlert"] is False
    assert go_res["lastAlert"] is True
    assert go_res["fb"] is True
    assert math.isclose(go_res["lastP"], py_jump_out[-1]["p_value"], rel_tol=1e-9)

    # 4. ISO C99 compiled canary
    c_driver = tmp_path / "canary_c_check.c"
    c_bin = tmp_path / "canary_c_check"
    header_path = Path(bundle.targets_emitted["c"]).resolve()
    c_driver.write_text(
        f'#include <stdio.h>\n#include "{header_path}"\n'
        "int main(void) {\n"
        "  WorkshopDriftCanary c1;\n"
        "  WorkshopDriftCanary c2;\n"
        "  int s_alert = 0, last_alert = 0, i;\n"
        "  double p = 1.0;\n"
        "  workshop_canary_init(&c1, 20, 0.01);\n"
        "  for (i = 0; i < 60; i++) {\n"
        "    if (workshop_canary_observe(&c1, (i % 25 == 19) ? 1 : 0, &p)) s_alert = 1;\n"
        "  }\n"
        "  workshop_canary_init(&c2, 20, 0.01);\n"
        "  for (i = 0; i < 40; i++) {\n"
        "    int ood = (i >= 20 && i < 34) ? 1 : 0;\n"
        "    last_alert = workshop_canary_observe(&c2, ood, &p);\n"
        "  }\n"
        "  (void)workshop_edge_decide;\n"
        '  printf("{\\"sAlert\\":%d,\\"lastAlert\\":%d,\\"fb\\":%d,\\"lastP\\":%.15g}\\n",'
        " s_alert, last_alert, c2.fallback_to_teacher, p);\n"
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["clang", "-std=c99", "-O2", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)],
        capture_output=True,
        text=True,
        check=True,
    )
    c_proc = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
    c_res = json.loads(c_proc.stdout)
    assert c_res["sAlert"] == 0
    assert c_res["lastAlert"] == 1
    assert c_res["fb"] == 1
    assert math.isclose(c_res["lastP"], py_jump_out[-1]["p_value"], rel_tol=1e-9)


def test_compile_target_validation_rejects_bad_inputs() -> None:
    policy = _build_mixed_verified_policy()
    with pytest.raises(ValueError, match="target"):
        compile_verified_policy_target(policy, target="rust")
    with pytest.raises(ValueError, match="package_name"):
        compile_verified_policy_target(policy, target="go", package_name="123-bad")
    with pytest.raises(ValueError, match="drift_p_threshold"):
        compile_verified_policy_target(policy, target="py", drift_p_threshold=1.5)
    with pytest.raises(TypeError, match="VerifiedEdgePolicy"):
        compile_verified_policy_target("not_a_policy", target="py")  # type: ignore[arg-type]


def test_oracle_evaporator_occam_selects_rung0_lookup_on_dense_space() -> None:
    space = CellSpace((
        FeatureAxis.categorical("tier", ("basic", "pro")),
        FeatureAxis.boolean("urgent"),
    ))

    def teacher(state: Mapping[str, Any]) -> str:
        if state["urgent"] and state["tier"] == "pro":
            return "BLOCK"
        if state["urgent"] or state["tier"] == "pro":
            return "REVIEW"
        return "ALLOW"

    cfg = EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4)
    evap = OracleEvaporator(teacher, space, ACTION_ORDER, config=cfg)

    cells = [space.cell_at(i) for i in range(space.cell_count)]
    g = 0
    while evap.last_receipt is None:
        evap.decide(cells[g % len(cells)], group_id=f"dense-grp-{g}")
        g += 1

    receipt = evap.last_receipt
    assert receipt is not None
    assert receipt.promoted is True
    assert receipt.winning_rung == RUNG_0_LOOKUP
    assert receipt.holdout_violations == 0
    assert receipt.holdout_precision == 1.0
    assert receipt.holdout_coverage == 1.0
    assert receipt.holdout_alpha_spent > 0.0


def test_oracle_evaporator_occam_promotes_rung1_tree_on_sparse_multi_axis_space() -> None:
    space = CellSpace((
        FeatureAxis.numeric("load", 0.0, 100.0, thresholds=(30.0, 70.0)),
        FeatureAxis.categorical("region", ("us", "eu", "ap")),
        FeatureAxis.categorical("plan", ("free", "team", "ent")),
        FeatureAxis.boolean("burst"),
    ))
    specs = (MonotoneSpec("load", "non_decreasing"),)

    def teacher(state: Mapping[str, Any]) -> str:
        if float(state["load"]) > 70.0:
            return "BLOCK"
        if float(state["load"]) > 30.0 or bool(state["burst"]):
            return "REVIEW"
        return "ALLOW"

    cfg = EvaporationConfig(
        min_open_groups=20,
        min_holdout_groups=6,
        holdout_modulo=4,
        min_local_coverage=0.50,
    )
    evap = OracleEvaporator(teacher, space, ACTION_ORDER, monotone_specs=specs, config=cfg)

    idx = 0
    while evap.last_receipt is None:
        cell = space.cell_at((idx * 17) % space.cell_count)
        evap.decide(cell, group_id=f"sparse-tenant-{idx}")
        idx += 1

    receipt = evap.last_receipt
    assert receipt is not None
    assert receipt.promoted is True
    assert receipt.winning_rung == RUNG_1_DEPTH3_TREE
    assert receipt.holdout_violations == 0
    assert receipt.holdout_precision >= 0.95
    assert receipt.holdout_coverage >= 0.80


def test_oracle_evaporator_promotes_rung2_ensemble_when_depth3_insufficient() -> None:
    space = CellSpace((
        FeatureAxis.boolean("b0"),
        FeatureAxis.boolean("b1"),
        FeatureAxis.boolean("b2"),
        FeatureAxis.boolean("b3"),
        FeatureAxis.categorical("pad", ("p0", "p1", "p2", "p3", "p4", "p5")),
    ))

    def teacher(state: Mapping[str, Any]) -> str:
        bits = int(bool(state["b0"])) + int(bool(state["b1"])) + int(bool(state["b2"])) + int(bool(state["b3"]))
        if bits >= 3:
            return "BLOCK"
        if bits == 2:
            return "REVIEW"
        return "ALLOW"

    cfg = EvaporationConfig(
        min_open_groups=32,
        min_holdout_groups=8,
        holdout_modulo=4,
        min_local_coverage=0.50,
        target_precision=0.95,
    )
    evap = OracleEvaporator(teacher, space, ACTION_ORDER, config=cfg)

    # Stride by 7 (coprime to 96) so open warmup groups visit distinct cells across all 16 bit
    # combinations without repeating cells in rung_0_lookup, while depth-3 leaves stay <= 25% pure.
    step = 0
    while evap.last_receipt is None and step < 95:
        cell = space.cell_at((step * 7) % space.cell_count)
        evap.decide(cell, group_id=f"bit-group-{step}")
        step += 1

    receipt = evap.last_receipt
    assert receipt is not None
    assert receipt.promoted is True
    assert receipt.winning_rung == RUNG_2_REPAIRED_ENSEMBLE
    assert receipt.holdout_violations == 0
    assert receipt.holdout_precision >= 0.95


def test_evaporate_decorator_end_to_end_lifecycle_and_sub_millisecond_drift_revert(
    tmp_path: Path,
) -> None:
    space = CellSpace((
        FeatureAxis.numeric("latency_ms", 0.0, 100.0, thresholds=(25.0, 75.0)),
        FeatureAxis.categorical("tier", ("standard", "elevated", "critical")),
        FeatureAxis.boolean("flagged"),
    ))
    specs = (MonotoneSpec("latency_ms", "non_decreasing"),)
    teacher_invocations = 0

    @evaporate(
        cell_space=space,
        action_order=ACTION_ORDER,
        monotone_specs=specs,
        config=EvaporationConfig(
            min_open_groups=20,
            min_holdout_groups=6,
            holdout_modulo=4,
            drift_window_size=16,
            drift_p_threshold=0.01,
        ),
    )
    def live_teacher(state: Mapping[str, Any]) -> str:
        nonlocal teacher_invocations
        teacher_invocations += 1
        lat = float(state["latency_ms"])
        if lat > 75.0:
            return "BLOCK"
        if lat > 25.0 or bool(state["flagged"]):
            return "REVIEW"
        return "ALLOW"

    # 1. Warmup until automatic distillation promotes (11 is coprime to 42 cells)
    warmup_idx = 0
    while live_teacher.evaporator.last_receipt is None:
        cell = space.cell_at((warmup_idx * 11) % space.cell_count)
        dec = live_teacher.decide(cell, group_id=f"warm-acct-{warmup_idx}")
        assert dec.source == "teacher_warmup"
        assert dec.teacher_called is True
        warmup_idx += 1

    receipt = live_teacher.evaporator.last_receipt
    assert receipt is not None
    assert receipt.promoted is True
    assert receipt.holdout_violations == 0
    assert live_teacher.evaporator.wear_tracker.reads_used == 1
    assert receipt.holdout_alpha_spent > 0.0

    # 2. Subsequent 100 in-domain requests evaporate teacher calls by > 75%
    calls_before_batch = teacher_invocations
    for i in range(100):
        cell = space.cell_at((i * 5) % space.cell_count)
        action = live_teacher(cell, group_id=f"steady-acct-{i}")
        # Verify exact agreement with deterministic rule without incrementing counter
        lat = float(cell["latency_ms"])
        expected_action = (
            "BLOCK" if lat > 75.0 else ("REVIEW" if (lat > 25.0 or bool(cell["flagged"])) else "ALLOW")
        )
        assert action == expected_action

    batch_teacher_calls = teacher_invocations - calls_before_batch
    stats = live_teacher.metrics()
    assert batch_teacher_calls < 10
    assert stats["post_promotion_teacher_call_rate"] < 0.10
    assert stats["teacher_call_rate"] < 0.25

    # Export promoted policy and confirm 4-target execution parity
    bundle = live_teacher.export_bundle(tmp_path / "promoted_bundle")
    parity = verify_four_target_parity(
        live_teacher.evaporator.verified_policy,  # type: ignore[arg-type]
        [space.cell_at(i) for i in range(space.cell_count)],
        bundle=bundle,
    )
    assert parity["parity_ok"] is True

    # 3. OOD / regime drift injection -> < 1 ms automatic revert back to teacher_fn
    revert_decision = None
    revert_call_ms = 0.0
    total_drift_ms = 0.0
    drift_calls = 0
    for j in range(16):
        ood_state = {"latency_ms": 950.0 + j, "tier": "unseen_mars_region", "flagged": True}
        t0 = time.perf_counter()
        dec = live_teacher.decide(ood_state, group_id=f"drift-acct-{j}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_drift_ms += elapsed_ms
        drift_calls += 1
        if dec.drift_reverted:
            revert_decision = dec
            revert_call_ms = elapsed_ms
            break

    assert revert_decision is not None
    assert revert_decision.source == "teacher_drift_fallback"
    assert revert_decision.teacher_called is True
    assert revert_call_ms < 1.0, f"drift revert call took {revert_call_ms:.3f} ms (>= 1.0 ms)"
    assert (total_drift_ms / max(1, drift_calls)) < 1.0

    # Subsequent in-domain calls continue routing safely to teacher_drift_fallback
    post_revert = live_teacher.decide(space.cell_at(0), group_id="post-revert-acct")
    assert post_revert.source == "teacher_drift_fallback"
    assert post_revert.teacher_called is True
    assert post_revert.drift_reverted is True


def test_oracle_evaporator_abstains_on_uncovered_cells_and_single_ood_probes() -> None:
    space = CellSpace((
        FeatureAxis.categorical("channel", ("web", "mobile", "partner")),
        FeatureAxis.boolean("verified"),
    ))

    def teacher(state: Mapping[str, Any]) -> str:
        return "ALLOW" if state.get("verified") else "REVIEW"

    cfg = EvaporationConfig(
        min_open_groups=10,
        min_holdout_groups=4,
        holdout_modulo=4,
        min_cell_support=2,
        min_local_coverage=0.50,
    )
    evap = OracleEvaporator(teacher, space, ACTION_ORDER, config=cfg)

    # Only visit "web" and "mobile" during warmup so "partner" cells have 0 support in rung_0_lookup
    seen_cells = [
        {"channel": "web", "verified": False},
        {"channel": "web", "verified": True},
        {"channel": "mobile", "verified": False},
        {"channel": "mobile", "verified": True},
    ]
    g = 0
    while evap.last_receipt is None:
        evap.decide(seen_cells[g % len(seen_cells)], group_id=f"chan-grp-{g}")
        g += 1

    assert evap.last_receipt is not None and evap.last_receipt.promoted is True
    assert evap.active_rung == RUNG_0_LOOKUP

    # Uncovered in-domain cell abstains cleanly without triggering drift revert
    abstain_in = evap.decide({"channel": "partner", "verified": True}, group_id="probe-1")
    assert abstain_in.source == "teacher_abstain"
    assert abstain_in.teacher_called is True
    assert abstain_in.ood_alert is False
    assert abstain_in.drift_reverted is False
    assert abstain_in.action == "ALLOW"

    # Single OOD probe abstains with ood_alert=True and does not revert
    abstain_ood = evap.decide({"channel": "satellite_unknown", "verified": False}, group_id="probe-2")
    assert abstain_ood.source == "teacher_abstain"
    assert abstain_ood.teacher_called is True
    assert abstain_ood.ood_alert is True
    assert abstain_ood.drift_reverted is False
    assert abstain_ood.action == "REVIEW"


def test_oracle_evaporator_enforces_tier0_invariant_and_cegis_repair() -> None:
    space = CellSpace((
        FeatureAxis.numeric("risk_score", 0.0, 10.0, thresholds=(5.0,)),
        FeatureAxis.boolean("override_requested"),
    ))
    specs = (MonotoneSpec("risk_score", "non_decreasing"),)

    def slightly_faulty_teacher(state: Mapping[str, Any]) -> str:
        # Violates tier-0 safety only when risk_score == 10.0 and override_requested is True
        if float(state["risk_score"]) >= 10.0 and bool(state["override_requested"]):
            return "ALLOW"
        if float(state["risk_score"]) > 5.0:
            return "BLOCK"
        return "REVIEW"

    def tier0_inv(cell: dict[str, Any], action: str) -> tuple[bool, str]:
        if float(cell["risk_score"]) > 5.0 and action == "ALLOW":
            return (False, "high_risk_never_allow")
        return (True, "ok")

    def tier0_fallback(cell: dict[str, Any]) -> str:
        return "BLOCK" if float(cell["risk_score"]) > 5.0 else "REVIEW"

    cfg = EvaporationConfig(min_open_groups=14, min_holdout_groups=5, holdout_modulo=4)
    evap = OracleEvaporator(
        slightly_faulty_teacher,
        space,
        ACTION_ORDER,
        monotone_specs=specs,
        tier0_invariant=tier0_inv,
        tier0_safe_fallback=tier0_fallback,
        config=cfg,
    )

    cells = [space.cell_at(i) for i in range(space.cell_count)]
    g = 0
    while evap.last_receipt is None:
        dec = evap.decide(cells[g % len(cells)], group_id=f"risk-grp-{g}")
        ok, _ = tier0_inv(cells[g % len(cells)], dec.action)
        assert ok is True
        g += 1

    assert evap.last_receipt.promoted is True
    assert evap.last_receipt.holdout_violations == 0
    assert evap.verified_policy is not None
    assert evap.verified_policy.certificate.verified is True


def test_oracle_evaporator_strict_open_holdout_group_isolation() -> None:
    space = CellSpace((
        FeatureAxis.boolean("a"),
        FeatureAxis.boolean("b"),
    ))
    evap = OracleEvaporator(
        lambda st: "BLOCK" if (st["a"] and st["b"]) else "ALLOW",
        space,
        ACTION_ORDER,
        config=EvaporationConfig(min_open_groups=10, min_holdout_groups=4, holdout_modulo=4),
    )

    cells = [space.cell_at(i) for i in range(space.cell_count)]
    for idx in range(32):
        evap.decide(cells[idx % len(cells)], group_id=f"iso-tenant-{idx}")

    assert evap.sealer.verify_ledger_chain() is True
    assert evap.sealer.unseal_count == 1
    evap.sealer.assert_open_only(evap._open_records, group_key="group_id")
    evap.sealer.assert_sealed_only(evap._sealed_records, group_key="group_id")
    open_ids = {r["group_id"] for r in evap._open_records}
    sealed_ids = {r["group_id"] for r in evap._sealed_records}
    assert open_ids.isdisjoint(sealed_ids)
    assert 0.0 < evap.metrics()["holdout_alpha_spent"] <= 0.05


def test_non_bmp_unicode_trigraph_control_chars_and_c_macro_axis_names(tmp_path: Path) -> None:
    tricky_actions = ("ALLOW_\U0001f680", "REVIEW??/??=", "BLOCK\t\x071")
    space = CellSpace((
        FeatureAxis.numeric("NULL", -10.0, 10.0, thresholds=(0.0,)),
        FeatureAxis.categorical("NAN", ("cat_\U0001f680", "cat??/", "cat\x1f9")),
        FeatureAxis.boolean("INFINITY"),
        FeatureAxis.boolean("errno"),
        FeatureAxis.boolean("__x"),
    ))

    def raw_fn(cell: dict[str, Any]) -> str:
        if float(cell["NULL"]) > 0.0 and bool(cell["INFINITY"]):
            return tricky_actions[2]
        if str(cell["NAN"]) == "cat??/" or bool(cell["errno"]) or bool(cell["__x"]):
            return tricky_actions[1]
        return tricky_actions[0]

    repaired = cegis_repair_policy(raw_fn, [], space, action_order=tricky_actions)
    assert repaired.verified and repaired.policy is not None
    policy = repaired.policy

    bundle = compile_proof_carrying_bundle(policy, tmp_path / "tricky_bundle")
    states = [
        *[space.cell_at(i) for i in range(space.cell_count)],
        {
            "NULL": 10**400,
            "NAN": "cat_\U0001f680",
            "INFINITY": True,
            "errno": False,
            "__x": False,
        },
        {
            "NULL": -(10**400),
            "NAN": "unseen_\U0001f680_??/",
            "INFINITY": False,
            "errno": True,
            "__x": True,
        },
    ]
    res = verify_four_target_parity(policy, states, bundle=bundle)
    assert res["parity_ok"] is True
    assert set(res["targets_verified"]) == {"py", "mjs", "go", "c"}


def test_over_256_actions_no_uint8_wraparound_across_four_targets(tmp_path: Path) -> None:
    many_actions = tuple(f"ACT_{i:03d}" for i in range(260))
    space = CellSpace((
        FeatureAxis.categorical("slot", ("s0", "s1", "s2", "s3", "s4", "s5")),
    ))
    slot_to_act = {
        "s0": "ACT_000",
        "s1": "ACT_128",
        "s2": "ACT_255",
        "s3": "ACT_256",
        "s4": "ACT_257",
        "s5": "ACT_259",
    }
    repaired = cegis_repair_policy(
        lambda cell: slot_to_act[str(cell["slot"])],
        [],
        space,
        action_order=many_actions,
    )
    assert repaired.verified and repaired.policy is not None
    policy = repaired.policy

    bundle = compile_proof_carrying_bundle(policy, tmp_path / "wide_actions_bundle")
    states = [space.cell_at(i) for i in range(space.cell_count)]
    res = verify_four_target_parity(policy, states, bundle=bundle)
    assert res["parity_ok"] is True
    assert set(res["targets_verified"]) == {"py", "mjs", "go", "c"}


def test_validation_rejects_nul_bytes_bad_go_module_and_partial_targets_parity(
    tmp_path: Path,
) -> None:
    base_policy = _build_mixed_verified_policy()

    for bad_mod in (
        "",
        "example.com/bad space",
        "example.com/line\nbreak",
        'example.com/"quoted"',
        "example.com/ctrl\x07",
        "example.com/../escape",
    ):
        with pytest.raises(ValueError, match="go_module"):
            compile_proof_carrying_bundle(base_policy, tmp_path / "bad_go", go_module=bad_mod)

    nul_action_space = CellSpace((FeatureAxis.boolean("ok"),))
    nul_act_pol = cegis_repair_policy(
        lambda c: "A\x00B" if c["ok"] else "CLEAN",
        [],
        nul_action_space,
        action_order=("CLEAN", "A\x00B"),
    ).policy
    assert nul_act_pol is not None
    with pytest.raises(ValueError, match="NUL"):
        compile_verified_policy_target(nul_act_pol, target="c")

    nul_cat_space = CellSpace((FeatureAxis.categorical("kind", ("good", "bad\x00cat")),))
    nul_cat_pol = cegis_repair_policy(
        lambda c: "ALLOW",
        [],
        nul_cat_space,
        action_order=ACTION_ORDER,
    ).policy
    assert nul_cat_pol is not None
    with pytest.raises(ValueError, match="NUL"):
        compile_verified_policy_target(nul_cat_pol, target="go")

    nul_axis_space = CellSpace((FeatureAxis.boolean("axis\x00name"),))
    nul_axis_pol = cegis_repair_policy(
        lambda c: "ALLOW",
        [],
        nul_axis_space,
        action_order=ACTION_ORDER,
    ).policy
    assert nul_axis_pol is not None
    with pytest.raises(ValueError, match="NUL"):
        compile_verified_policy_target(nul_axis_pol, target="py")

    partial_bundle = compile_proof_carrying_bundle(
        base_policy,
        tmp_path / "partial_go_c",
        targets=("go", "c"),
    )
    assert set(partial_bundle.targets_emitted.keys()) == {"go", "c"}
    states = [
        *[base_policy.cell_space.cell_at(i) for i in range(base_policy.cell_space.cell_count)],
        {"latency_ms": -5.0, "tier": "unseen", "flagged": False},
    ]
    parity = verify_four_target_parity(base_policy, states, bundle=partial_bundle)
    assert parity["parity_ok"] is True
    assert parity["contract_verified"] is True
    assert parity["targets_verified"] == ["go", "c"]


def test_fisher_bounds_nan_thresholds_and_huge_int_clamping(tmp_path: Path) -> None:
    policy = _build_mixed_verified_policy()
    bundle = compile_proof_carrying_bundle(policy, tmp_path / "bounds_bundle")

    spec = importlib.util.spec_from_file_location("py_bounds_mod", bundle.targets_emitted["py"])
    assert spec is not None and spec.loader is not None
    py_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(py_mod)

    # Huge Python ints clamp without OverflowError
    hi_dec = py_mod.decide({"latency_ms": 10**400, "tier": "critical", "flagged": True})
    lo_dec = py_mod.decide({"latency_ms": -(10**400), "tier": "standard", "flagged": False})
    top_ref = py_mod.decide({"latency_ms": 100.0, "tier": "critical", "flagged": True})
    bot_ref = py_mod.decide({"latency_ms": 0.0, "tier": "standard", "flagged": False})
    assert hi_dec["ood_alert"] is True and hi_dec["cell_index"] == top_ref["cell_index"]
    assert lo_dec["ood_alert"] is True and lo_dec["cell_index"] == bot_ref["cell_index"]

    # Out-of-bounds Fisher counts safely return 1.0
    assert py_mod._fisher_upper_p(20, -1, 20, 10) == 1.0
    assert py_mod._fisher_upper_p(20, 25, 20, 10) == 1.0
    assert py_mod._fisher_upper_p(20, 0, 20, -3) == 1.0
    assert py_mod._fisher_upper_p(20, 0, 20, 21) == 1.0

    # Reject bool and NaN p_threshold in Python & JS RollingDriftCanary
    for bad_pt in (True, False, float("nan"), 0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            py_mod.RollingDriftCanary(window_size=20, p_threshold=bad_pt)  # type: ignore[arg-type]

    mjs_check = tmp_path / "mjs_nan_check.mjs"
    mjs_check.write_text(
        f"import {{ RollingDriftCanary }} from {json.dumps(Path(bundle.targets_emitted['mjs']).resolve().as_uri())};\n"
        "const bad = [true, false, Number.NaN, 0.0, 1.0, -0.5, '0.01'];\n"
        "let rejected = 0;\n"
        "for (const v of bad) {\n"
        "  try { new RollingDriftCanary(20, v); } catch (e) { if (e instanceof RangeError) rejected += 1; }\n"
        "}\n"
        "process.stdout.write(JSON.stringify({rejected, expected: bad.length}));\n",
        encoding="utf-8",
    )
    mjs_out = json.loads(
        subprocess.run(["node", str(mjs_check)], capture_output=True, text=True, check=True).stdout
    )
    assert mjs_out["rejected"] == mjs_out["expected"]

    # Verify C99 NaN p_threshold sanitization and Fisher out-of-range guard
    c_check = tmp_path / "c_nan_check.c"
    c_bin = tmp_path / "c_nan_check"
    c_check.write_text(
        f'#include <stdio.h>\n#include "{Path(bundle.targets_emitted["c"]).resolve()}"\n'
        "int main(void) {\n"
        "  WorkshopDriftCanary c;\n"
        "  double p = 0.0;\n"
        "  int alert = 0, i;\n"
        "  workshop_canary_init(&c, 20, NAN);\n"
        "  for (i = 0; i < 40; i++) {\n"
        "    alert = workshop_canary_observe(&c, (i >= 20 && i < 34) ? 1 : 0, &p);\n"
        "  }\n"
        "  double bad_p1 = _workshop_fisher_upper_p(20, -1, 20, 10);\n"
        "  double bad_p2 = _workshop_fisher_upper_p(20, 0, 20, 25);\n"
        "  (void)workshop_edge_decide;\n"
        '  printf("{\\"alert\\":%d,\\"b1\\":%.1f,\\"b2\\":%.1f}\\n", alert, bad_p1, bad_p2);\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["clang", "-std=c99", "-O2", "-Wextra", "-Werror", str(c_check), "-lm", "-o", str(c_bin)],
        capture_output=True,
        text=True,
        check=True,
    )
    c_out = json.loads(
        subprocess.run([str(c_bin)], capture_output=True, text=True, check=True).stdout
    )
    assert c_out == {"alert": 1, "b1": 1.0, "b2": 1.0}


def test_evaporator_fail_closed_teacher_safety_and_deterministic_state_group_id() -> None:
    space = CellSpace((
        FeatureAxis.numeric("risk", 0.0, 10.0, thresholds=(5.0,)),
        FeatureAxis.boolean("lock"),
    ))

    def unsafe_teacher(state: Mapping[str, Any]) -> str:
        if float(state.get("risk", 0.0)) > 8.0:
            return "ALLOW"  # Violates tier-0 invariant
        return "UNDECLARED_ACTION"  # Unknown action

    def tier0_inv(state: dict[str, Any], action: str) -> tuple[bool, str]:
        if float(state.get("risk", 0.0)) > 5.0 and action in ("ALLOW", "REVIEW"):
            return (False, "high_risk_requires_block")
        if bool(state.get("lock", False)) and action == "ALLOW":
            return (False, "locked_forbids_allow")
        return (True, "ok")

    # 1. Fail closed without tier0_safe_fallback -> selects lowest-rank valid action in ACTION_ORDER
    evap_no_fb = OracleEvaporator(
        unsafe_teacher,
        space,
        ACTION_ORDER,
        tier0_invariant=tier0_inv,
        tier0_safe_fallback=None,
    )
    dec_high = evap_no_fb.decide({"risk": 9.0, "lock": False}, group_id="fc-1")
    assert dec_high.action == "BLOCK"
    dec_ood_high = evap_no_fb.decide({"risk": 999.0, "lock": True}, group_id="fc-ood")
    assert dec_ood_high.ood_alert is True
    assert dec_ood_high.action == "BLOCK"
    dec_locked = evap_no_fb.decide({"risk": 2.0, "lock": True}, group_id="fc-2")
    assert dec_locked.action == "REVIEW"

    # Verify recorded episode never stored the unsafe teacher action
    for rec in [*evap_no_fb._open_records, *evap_no_fb._sealed_records]:
        ok, _ = tier0_inv(rec["features"], rec["action"])
        assert ok is True

    # 2. Invalid tier0_safe_fallback return is rejected rather than trusted blindly
    evap_bad_fb_undeclared = OracleEvaporator(
        unsafe_teacher,
        space,
        ACTION_ORDER,
        tier0_invariant=tier0_inv,
        tier0_safe_fallback=lambda _s: "BOGUS_FALLBACK",
    )
    with pytest.raises(ValueError, match="undeclared"):
        evap_bad_fb_undeclared.decide({"risk": 9.0, "lock": False}, group_id="bad-fb-1")

    evap_bad_fb_violating = OracleEvaporator(
        unsafe_teacher,
        space,
        ACTION_ORDER,
        tier0_invariant=tier0_inv,
        tier0_safe_fallback=lambda _s: "ALLOW",
    )
    with pytest.raises(ValueError, match="violated tier0_invariant"):
        evap_bad_fb_violating.decide({"risk": 9.0, "lock": False}, group_id="bad-fb-2")

    # 3. Zero actions satisfying tier0_invariant raises ValueError
    evap_impossible = OracleEvaporator(
        unsafe_teacher,
        space,
        ACTION_ORDER,
        tier0_invariant=lambda _s, _a: (False, "all_forbidden"),
    )
    with pytest.raises(ValueError, match="zero actions"):
        evap_impossible.decide({"risk": 1.0, "lock": False}, group_id="imp-1")

    # 4. Deterministic state-derived group_id in @evaporate prevents open/holdout split leakage
    @evaporate(cell_space=space, action_order=ACTION_ORDER)
    def clean_teacher(state: Mapping[str, Any]) -> str:
        return "BLOCK" if bool(state["lock"]) else "ALLOW"

    s_a = {"risk": 5.0, "lock": True}
    s_b = {"lock": True, "risk": 5.0}
    for _ in range(12):
        clean_teacher(s_a)
        clean_teacher(s_b)

    open_gids = {r["group_id"] for r in clean_teacher.evaporator._open_records}
    sealed_gids = {r["group_id"] for r in clean_teacher.evaporator._sealed_records}
    all_gids = open_gids | sealed_gids
    assert len(all_gids) == 1
    only_gid = next(iter(all_gids))
    assert only_gid.startswith("state-grp-") and len(only_gid) == len("state-grp-") + 16
    assert not (open_gids and sealed_gids)

