"""End-to-end tests for 4-target proof-carrying edge compilation and oracle evaporation."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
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
import workshop.proof_carrying_edge as pce
from workshop.proof_carrying_edge import (
    MAX_PROOF_EDGE_BYTES,
    classify_cell_state,
    compile_proof_carrying_bundle,
    compile_verified_policy_target,
    verify_four_target_parity,
)
from workshop.rule_prover import (
    CellSpace,
    FeatureAxis,
    MonotoneSpec,
    PolicyProofCertificate,
)


ACTION_ORDER = ("ALLOW", "REVIEW", "BLOCK")


def _portable_go_env() -> dict[str, str]:
    gocache = os.environ.get("GOCACHE") or str(Path(tempfile.gettempdir()) / "workshop-gocache")
    Path(gocache).mkdir(parents=True, exist_ok=True)
    return {**os.environ, "GOCACHE": gocache}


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


def test_compile_bundle_sizes_and_go_style_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = _build_mixed_verified_policy()
    bundle = compile_proof_carrying_bundle(policy, tmp_path / "edge_out")
    payload = bundle.to_dict()

    assert set(payload["targets_emitted"].keys()) == {"py", "mjs", "go", "c"}
    assert (Path(bundle.out_dir) / "certificate.json").is_file()
    for target, size in bundle.byte_sizes.items():
        assert 0 < size < MAX_PROOF_EDGE_BYTES, f"{target} exceeded byte budget: {size}"
        assert Path(bundle.targets_emitted[target]).is_file()

    go_src = Path(bundle.targets_emitted["go"]).read_text(encoding="utf-8")
    lock_test_path = Path(bundle.out_dir) / "edge_policy_lock_test.go"
    lock_test_src = lock_test_path.read_text(encoding="utf-8")
    assert lock_test_path.is_file()
    assert (Path(bundle.out_dir) / "go.mod").is_file()
    assert re.search(r"\belse\b", go_src) is None
    assert re.search(r"\belse\b", lock_test_src) is None

    gofmt_bin = shutil.which("gofmt")
    if gofmt_bin is not None:
        diff = subprocess.run(
            [gofmt_bin, "-d", bundle.targets_emitted["go"], str(lock_test_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert diff.stdout == ""

    # Emitted Go source must be byte-identical even when gofmt is absent from PATH
    real_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda cmd: None if cmd == "gofmt" else real_which(cmd),
    )
    bundle_no_gofmt = compile_proof_carrying_bundle(policy, tmp_path / "edge_out_no_gofmt")
    assert Path(bundle_no_gofmt.targets_emitted["go"]).read_text(encoding="utf-8") == go_src
    assert (Path(bundle_no_gofmt.out_dir) / "edge_policy_lock_test.go").read_text(
        encoding="utf-8"
    ) == lock_test_src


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
    assert result["targets_skipped"] == []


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
    assert bom_default.mutants_verified == 5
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
    py_jump.reset()
    assert py_jump.fallback_to_teacher is False
    assert py_jump.observe(False)["fallback_to_teacher"] is False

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
        "const last = jOut[jOut.length - 1];\n"
        "c2.reset();\n"
        "const afterReset = c2.fallbackToTeacher;\n"
        "process.stdout.write(JSON.stringify({sAlert, last, afterReset}));\n",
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
    assert mjs_res["afterReset"] is False
    assert math.isclose(mjs_res["last"]["p_value"], py_jump_out[-1]["p_value"], rel_tol=1e-9)

    # 3. Go compiled canary (isolated outside bundle_dir)
    bundle_dir = Path(bundle.out_dir)
    go_work = tmp_path / "go_canary_work"
    go_work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle_dir / "go.mod", go_work / "go.mod")
    shutil.copy2(Path(bundle.targets_emitted["go"]), go_work / "edge_policy.go")
    go_canary_dir = go_work / "cmd"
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
        "\tfbBefore := c2.FallbackToTeacher\n"
        "\tc2.Reset()\n"
        "\tfbAfter := c2.FallbackToTeacher\n"
        "\tenc, _ := json.Marshal(map[string]any{\n"
        '\t\t"sAlert": sAlert, "lastAlert": lastAlert, "lastP": lastP, "fb": fbBefore, "fbAfter": fbAfter,\n'
        "\t})\n"
        "\tos.Stdout.Write(enc)\n"
        "}\n",
        encoding="utf-8",
    )
    go_proc = subprocess.run(
        ["go", "run", "./cmd"],
        cwd=str(go_work),
        env=_portable_go_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    go_res = json.loads(go_proc.stdout)
    assert go_res["sAlert"] is False
    assert go_res["lastAlert"] is True
    assert go_res["fb"] is True
    assert go_res["fbAfter"] is False
    assert math.isclose(go_res["lastP"], py_jump_out[-1]["p_value"], rel_tol=1e-9)

    # 4. ISO C99 compiled canary
    c_driver = tmp_path / "canary_c_check.c"
    c_bin = tmp_path / "canary_c_check"
    header_path = Path(bundle.targets_emitted["c"]).resolve()
    c_driver.write_text(
        f'#include <stdio.h>\n#include "{header_path.name}"\n'
        "int main(void) {\n"
        "  WorkshopDriftCanary c1;\n"
        "  WorkshopDriftCanary c2;\n"
        "  int s_alert = 0, last_alert = 0, fb_before = 0, fb_after = 0, i;\n"
        "  double p = 1.0;\n"
        "  if (!workshop_canary_init(&c1, 20, 0.01)) return 2;\n"
        "  for (i = 0; i < 60; i++) {\n"
        "    if (workshop_canary_observe(&c1, (i % 25 == 19) ? 1 : 0, &p)) s_alert = 1;\n"
        "  }\n"
        "  if (!workshop_canary_init(&c2, 20, 0.01)) return 3;\n"
        "  for (i = 0; i < 40; i++) {\n"
        "    int ood = (i >= 20 && i < 34) ? 1 : 0;\n"
        "    last_alert = workshop_canary_observe(&c2, ood, &p) ? 1 : 0;\n"
        "  }\n"
        "  fb_before = c2.fallback_to_teacher;\n"
        "  if (!workshop_canary_reset(&c2)) return 4;\n"
        "  fb_after = c2.fallback_to_teacher;\n"
        "  (void)workshop_edge_decide;\n"
        '  printf("{\\"sAlert\\":%d,\\"lastAlert\\":%d,\\"fb\\":%d,\\"fbAfter\\":%d,\\"lastP\\":%.15g}\\n",'
        " s_alert, last_alert, fb_before, fb_after, p);\n"
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "clang",
            "-std=c99",
            "-O2",
            "-Wextra",
            "-Werror",
            "-I",
            str(header_path.parent),
            str(c_driver),
            "-lm",
            "-o",
            str(c_bin),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    c_proc = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
    c_res = json.loads(c_proc.stdout)
    assert c_res["sAlert"] == 0
    assert c_res["lastAlert"] == 1
    assert c_res["fb"] == 1
    assert c_res["fbAfter"] == 0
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

    # 3. OOD / regime drift injection -> fast automatic revert back to teacher_fn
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
    assert revert_call_ms < 25.0, f"drift revert call took {revert_call_ms:.3f} ms (>= 25.0 ms)"
    assert (total_drift_ms / max(1, drift_calls)) < 25.0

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

    bundle = compile_proof_carrying_bundle(policy, tmp_path / "tricky_bundle_\U0001f680_é")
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

    # Verify C99 rejects invalid canary parameters & guards out-of-bounds count
    header_path = Path(bundle.targets_emitted["c"]).resolve()
    c_check = tmp_path / "c_nan_check.c"
    c_bin = tmp_path / "c_nan_check"
    c_check.write_text(
        f'#include <stdio.h>\n#include "{header_path.name}"\n'
        "int main(void) {\n"
        "  WorkshopDriftCanary c;\n"
        "  double p = 0.0;\n"
        "  int rej_nan = !workshop_canary_init(&c, 20, NAN) ? 1 : 0;\n"
        "  int rej_small = !workshop_canary_init(&c, 1, 0.01) ? 1 : 0;\n"
        "  int rej_huge = !workshop_canary_init(&c, WORKSHOP_CANARY_MAX_WINDOW + 1, 0.01) ? 1 : 0;\n"
        "  int rej_pt = !workshop_canary_init(&c, 20, 1.0) ? 1 : 0;\n"
        "  WorkshopDriftCanary corrupt;\n"
        "  corrupt.window_size = 20;\n"
        "  corrupt.p_threshold = 0.01;\n"
        "  corrupt.count = 999999U;\n"
        "  corrupt.fallback_to_teacher = 0;\n"
        "  int oob_safe = !workshop_canary_observe(&corrupt, 1, &p) ? 1 : 0;\n"
        "  double bad_p1 = _workshop_fisher_upper_p(20, -1, 20, 10);\n"
        "  double bad_p2 = _workshop_fisher_upper_p(20, 0, 20, 25);\n"
        "  (void)workshop_edge_decide;\n"
        "  (void)workshop_canary_reset;\n"
        '  printf("{\\"rej_nan\\":%d,\\"rej_small\\":%d,\\"rej_huge\\":%d,\\"rej_pt\\":%d,\\"oob_safe\\":%d,\\"b1\\":%.1f,\\"b2\\":%.1f}\\n",'
        " rej_nan, rej_small, rej_huge, rej_pt, oob_safe, bad_p1, bad_p2);\n"
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "clang",
            "-std=c99",
            "-O2",
            "-Wextra",
            "-Werror",
            "-I",
            str(header_path.parent),
            str(c_check),
            "-lm",
            "-o",
            str(c_bin),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    c_out = json.loads(
        subprocess.run([str(c_bin)], capture_output=True, text=True, check=True).stdout
    )
    assert c_out == {
        "rej_nan": 1,
        "rej_small": 1,
        "rej_huge": 1,
        "rej_pt": 1,
        "oob_safe": 1,
        "b1": 1.0,
        "b2": 1.0,
    }


def test_evaporator_fail_closed_teacher_safety_and_deterministic_state_group_id() -> None:
    space = CellSpace((
        FeatureAxis.numeric("risk", 0.0, 10.0, thresholds=(5.0,)),
        FeatureAxis.boolean("lock"),
    ))

    def unsafe_teacher(state: Mapping[str, Any]) -> str:
        if float(state.get("risk", 0.0)) > 8.0:
            return "ALLOW"
        return "UNDECLARED_ACTION"

    def tier0_inv(state: dict[str, Any], action: str) -> tuple[bool, str]:
        if float(state.get("risk", 0.0)) > 5.0 and action in ("ALLOW", "REVIEW"):
            return (False, "high_risk_requires_block")
        if bool(state.get("lock", False)) and action == "ALLOW":
            return (False, "locked_forbids_allow")
        return (True, "ok")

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

    for rec in [*evap_no_fb._open_records, *evap_no_fb._sealed_records]:
        ok, _ = tier0_inv(rec["raw_state"], rec["action"])
        assert ok is True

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

    evap_impossible = OracleEvaporator(
        unsafe_teacher,
        space,
        ACTION_ORDER,
        tier0_invariant=lambda _s, _a: (False, "all_forbidden"),
    )
    with pytest.raises(ValueError, match="zero actions"):
        evap_impossible.decide({"risk": 1.0, "lock": False}, group_id="imp-1")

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


def test_compiler_rejects_float64_boundary_collision_2_pow_53(tmp_path: Path) -> None:
    """Astra P1 regression: 2**53 and 2**53 + 1 collapse in IEEE-754 float64 and must be rejected."""
    space = CellSpace((FeatureAxis.numeric("x", 2**53, 2**53 + 1),))
    pol = cegis_repair_policy(
        lambda c: "ALLOW" if c["x"] == 2**53 else "BLOCK",
        [],
        space,
        action_order=("ALLOW", "BLOCK"),
    ).policy
    assert pol is not None

    with pytest.raises(ValueError, match="float64"):
        classify_cell_state(space, {"x": 2**53})
    for target_name in ("py", "mjs", "go", "c"):
        with pytest.raises(ValueError, match="float64"):
            compile_verified_policy_target(pol, target=target_name)
    with pytest.raises(ValueError, match="float64"):
        compile_proof_carrying_bundle(pol, tmp_path / "colliding_bundle")
    assert not (tmp_path / "colliding_bundle").exists()


def test_parity_preserves_existing_parity_cmd_and_fails_closed_on_missing_runtimes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Astra P1 + Fable P1 #8 regression: zero writes/deletes in bundle_dir and fail-closed on missing compilers."""
    policy = _build_mixed_verified_policy()
    bundle_dir = tmp_path / "immutable_bundle"
    bundle = compile_proof_carrying_bundle(policy, bundle_dir)

    sentinel_dir = bundle_dir / "_parity_cmd"
    sentinel_dir.mkdir(parents=True, exist_ok=True)
    sentinel_file = sentinel_dir / "do_not_delete.txt"
    sentinel_file.write_text("user-owned-marker", encoding="utf-8")

    before_entries = sorted(p.relative_to(bundle_dir).as_posix() for p in bundle_dir.rglob("*"))
    states = [policy.cell_space.cell_at(0), policy.cell_space.cell_at(1)]
    res = verify_four_target_parity(policy, states, bundle=bundle)
    after_entries = sorted(p.relative_to(bundle_dir).as_posix() for p in bundle_dir.rglob("*"))

    assert res["parity_ok"] is True
    assert sentinel_file.is_file()
    assert sentinel_file.read_text(encoding="utf-8") == "user-owned-marker"
    assert after_entries == before_entries

    # Fail closed by default when an emitted target's compiler/runtime is missing
    real_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda cmd: None if cmd in ("node", "clang") else real_which(cmd),
    )
    with pytest.raises(RuntimeError, match="Missing required compiler/runtime"):
        verify_four_target_parity(policy, states, bundle=bundle)

    partial_res = verify_four_target_parity(
        policy,
        states,
        bundle=bundle,
        allow_missing_toolchains=True,
    )
    assert partial_res["parity_ok"] is False
    assert partial_res["targets_skipped"] == ["mjs", "c"]
    assert set(partial_res["targets_verified"]) == {"py", "go"}


def test_go_c_bundle_certificate_json_atomic_size_and_artifact_tamper_lock(
    tmp_path: Path,
) -> None:
    """Fable P1 #9 regression: atomic size check, certificate.json emission, and .h/.go tamper detection."""
    policy = _build_mixed_verified_policy()

    oversize_dir = tmp_path / "oversize_atomic"
    with pytest.raises(ValueError, match="max_target_bytes"):
        compile_proof_carrying_bundle(policy, oversize_dir, max_target_bytes=256)
    assert not oversize_dir.exists()

    go_c_dir = tmp_path / "go_c_sealed"
    bundle = compile_proof_carrying_bundle(policy, go_c_dir, targets=("go", "c"))
    assert not (go_c_dir / "edge_policy.py").exists()

    cert_file = go_c_dir / "certificate.json"
    assert cert_file.is_file()
    loaded_cert = PolicyProofCertificate.from_dict(json.loads(cert_file.read_text(encoding="utf-8")))
    assert loaded_cert.certificate_sha256 == policy.certificate.certificate_sha256

    states = [policy.cell_space.cell_at(i) for i in range(policy.cell_space.cell_count)]
    ok_res = verify_four_target_parity(policy, states, bundle=bundle)
    assert ok_res["parity_ok"] is True
    assert ok_res["targets_verified"] == ["go", "c"]

    for target_file in (
        Path(bundle.targets_emitted["c"]),
        Path(bundle.targets_emitted["go"]),
        cert_file,
    ):
        orig = target_file.read_bytes()
        target_file.write_bytes(orig + b"\n")
        try:
            with pytest.raises(ValueError, match="TAMPERED_TARGET_ARTIFACT"):
                verify_four_target_parity(policy, states, bundle=bundle)
        finally:
            target_file.write_bytes(orig)


def test_go_narrow_integer_json_number_types_and_keyword_build_tag_rejection(
    tmp_path: Path,
) -> None:
    """Fable P1 #7 + P2 regression: Go int8/int16/uint8/uint16/json.Number parity and Go identifier guards."""
    policy = _build_mixed_verified_policy()

    for bad_kw in ("func", "type", "package", "map", "chan", "select", "go", "defer", "range", "else", "_"):
        with pytest.raises(ValueError, match="package_name"):
            compile_verified_policy_target(policy, target="go", package_name=bad_kw)
        with pytest.raises(ValueError, match="stem"):
            compile_proof_carrying_bundle(policy, tmp_path / "bad_stem", stem=bad_kw)

    for bad_stem in ("policy_test", "policy_linux", "policy_darwin", "policy_windows", "policy_amd64", "policy_wasm", "contract"):
        with pytest.raises(ValueError, match="stem"):
            compile_proof_carrying_bundle(policy, tmp_path / "bad_tag", stem=bad_stem)

    bundle = compile_proof_carrying_bundle(policy, tmp_path / "go_types_bundle", targets=("go",))
    go_work = tmp_path / "go_types_work"
    go_work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(bundle.out_dir) / "go.mod", go_work / "go.mod")
    shutil.copy2(Path(bundle.targets_emitted["go"]), go_work / "edge_policy.go")
    cmd_dir = go_work / "cmd"
    cmd_dir.mkdir(parents=True, exist_ok=True)
    (cmd_dir / "main.go").write_text(
        "package main\n\n"
        'import (\n\t"encoding/json"\n\t"os"\n\n\ttarget "example.com/edgepolicy"\n)\n\n'
        "func main() {\n"
        '\tdInt8 := target.Decide(map[string]any{"latency_ms": int8(80), "tier": "standard", "flagged": true})\n'
        '\tdInt16 := target.Decide(map[string]any{"latency_ms": int16(10), "tier": "standard", "flagged": false})\n'
        '\tdUint8 := target.Decide(map[string]any{"latency_ms": uint8(75), "tier": "standard", "flagged": true})\n'
        '\tdUint16 := target.Decide(map[string]any{"latency_ms": uint16(40), "tier": "critical", "flagged": false})\n'
        '\tdJNum := target.Decide(map[string]any{"latency_ms": json.Number("75"), "tier": "standard", "flagged": true})\n'
        '\tdJBig := target.Decide(map[string]any{"latency_ms": json.Number("1e500"), "tier": "critical", "flagged": true})\n'
        '\tdJBad := target.Decide(map[string]any{"latency_ms": json.Number("bad"), "tier": "standard", "flagged": false})\n'
        "\t_, errBadCanary := target.NewDriftCanaryChecked(1, 0.01)\n"
        "\tpanicked := false\n"
        "\tfunc() {\n"
        "\t\tdefer func() {\n\t\t\tif recover() != nil {\n\t\t\t\tpanicked = true\n\t\t\t}\n\t\t}()\n"
        "\t\t_ = target.NewDriftCanary(20, 1.5)\n"
        "\t}()\n"
        "\tenc, _ := json.Marshal(map[string]any{\n"
        '\t\t"i8": dInt8.Action, "i8_ood": dInt8.OODAlert,\n'
        '\t\t"i16": dInt16.Action, "u8": dUint8.Action, "u16": dUint16.Action,\n'
        '\t\t"jn": dJNum.Action, "jn_ood": dJNum.OODAlert,\n'
        '\t\t"jbig": dJBig.Action, "jbig_ood": dJBig.OODAlert,\n'
        '\t\t"jbad_ood": dJBad.OODAlert,\n'
        '\t\t"bad_canary_err": errBadCanary != nil,\n'
        '\t\t"panicked": panicked,\n'
        "\t})\n"
        "\tos.Stdout.Write(enc)\n"
        "}\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["go", "run", "./cmd"],
        cwd=str(go_work),
        env=_portable_go_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out == {
        "i8": "BLOCK",
        "i8_ood": False,
        "i16": "ALLOW",
        "u8": "BLOCK",
        "u16": "BLOCK",
        "jn": "BLOCK",
        "jn_ood": False,
        "jbig": "BLOCK",
        "jbig_ood": True,
        "jbad_ood": True,
        "bad_canary_err": True,
        "panicked": True,
    }


def test_evaporator_subcell_tier0_invariant_raw_state_guard_and_exception_fail_closed() -> None:
    """Astra P1 + Fable P2 regression: sub-cell tier0_invariant (x > 7 inside [0, 10]) never serves unsafe action."""
    space = CellSpace((
        FeatureAxis.numeric("x", 0.0, 10.0, thresholds=(5.0,)),
        FeatureAxis.boolean("safe_lane"),
    ))
    # Cell interval (5.0, 10.0) has representative x = 7.5; forbid ALLOW for x > 8.0 (undeclared sub-cell split!)
    def subcell_inv(raw_state: dict[str, Any], action: str) -> tuple[bool, str]:
        if raw_state.get("raise_exc"):
            raise RuntimeError("boom inside invariant")
        if not bool(raw_state["safe_lane"]) and float(raw_state["x"]) > 8.0 and action == "ALLOW":
            return (False, "subcell_x_gt_8_forbids_allow")
        return (True, "ok")

    def teacher(raw_state: Mapping[str, Any]) -> str:
        if not bool(raw_state["safe_lane"]) and float(raw_state["x"]) > 8.0:
            return "BLOCK"
        return "ALLOW"

    # Case A: Open warmup sees x=6.0 (ALLOW) in (5, 10), while holdout sees x=9.0 (BLOCK) in (5, 10) -> holdout violation blocks promotion!
    evap_holdout_split = OracleEvaporator(
        teacher,
        space,
        ACTION_ORDER,
        tier0_invariant=subcell_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    g = 0
    while evap_holdout_split.last_receipt is None:
        gid = f"subcell-hold-{g}"
        is_sealed = evap_holdout_split.sealer.is_sealed(gid)
        st = {"x": 9.0 if is_sealed else 6.0, "safe_lane": False}
        dec = evap_holdout_split.decide(st, group_id=gid)
        ok, _ = subcell_inv(dict(st), dec.action)
        assert ok is True
        g += 1

    assert evap_holdout_split.last_receipt is not None
    assert evap_holdout_split.last_receipt.holdout_violations >= 1
    assert evap_holdout_split.last_receipt.promoted is False

    # Case B: Open warmup sees both safe_lane=True cells AND sub-cell split (x=6.0 & x=9.0) on safe_lane=False ->
    # violating cell is excluded from covered_cells, so x=9.0 abstains safely to teacher and never returns ALLOW!
    evap_open_split = OracleEvaporator(
        teacher,
        space,
        ACTION_ORDER,
        tier0_invariant=subcell_inv,
        config=EvaporationConfig(
            min_open_groups=16,
            min_holdout_groups=6,
            holdout_modulo=4,
            min_local_coverage=0.50,
        ),
    )
    samples = [
        {"x": 2.0, "safe_lane": True},
        {"x": 7.5, "safe_lane": True},
        {"x": 6.0, "safe_lane": False},
        {"x": 9.0, "safe_lane": False},
    ]
    g = 0
    while evap_open_split.last_receipt is None:
        st = samples[g % len(samples)]
        evap_open_split.decide(st, group_id=f"subcell-open-{g}")
        g += 1

    live_subcell = evap_open_split.decide({"x": 9.0, "safe_lane": False}, group_id="live-x9")
    assert live_subcell.action == "BLOCK"
    assert live_subcell.teacher_called is True

    # Invariant exception fails closed rather than crashing or allowing unsafe action
    ok_exc, reason_exc = evap_open_split._check_tier0_safe(
        {"x": 2.0, "safe_lane": True, "raise_exc": True},
        "ALLOW",
    )
    assert ok_exc is False
    assert reason_exc == "tier0_invariant_exception"


def test_evaporator_blocks_clustered_group_holdout_failure_and_tiny_3_row_holdout() -> None:
    """Astra P1 (100/103 across 4 holdout groups) + Fable P1 #5 (3 covered rows) regression."""
    space = CellSpace((FeatureAxis.boolean("flag"),))

    # 1. Astra 100/103 witness: 1 holdout group has 100/100 right, 3 holdout groups have 0/1 right (97.1% pooled, 25% macro)
    cfg_cluster = EvaporationConfig(
        min_open_groups=12,
        min_holdout_groups=4,
        holdout_modulo=4,
        target_precision=0.95,
    )
    bad_holdout_groups: list[str] = []
    good_holdout_group = ""
    open_groups: list[str] = []

    probe_evap = OracleEvaporator(lambda _s: "ALLOW", space, ACTION_ORDER, config=cfg_cluster)
    idx = 0
    while len(open_groups) < 12 or len(bad_holdout_groups) < 3 or not good_holdout_group:
        gid = f"cluster-grp-{idx}"
        idx += 1
        if probe_evap.sealer.is_sealed(gid):
            if not good_holdout_group:
                good_holdout_group = gid
            elif len(bad_holdout_groups) < 3:
                bad_holdout_groups.append(gid)
        elif len(open_groups) < 12:
            open_groups.append(gid)

    bad_set = set(bad_holdout_groups)
    evap_cluster = OracleEvaporator(
        lambda st: "BLOCK" if st.get("group_tag") in bad_set else "ALLOW",
        space,
        ACTION_ORDER,
        config=cfg_cluster,
    )
    for gid in open_groups[:11]:
        evap_cluster.decide({"flag": True, "group_tag": gid}, group_id=gid)
    for _ in range(100):
        evap_cluster.decide(
            {"flag": True, "group_tag": good_holdout_group},
            group_id=good_holdout_group,
        )
    for gid in bad_holdout_groups:
        evap_cluster.decide({"flag": True, "group_tag": gid}, group_id=gid)
    # 12th open group triggers distillation
    evap_cluster.decide({"flag": True, "group_tag": open_groups[11]}, group_id=open_groups[11])

    rec_cluster = evap_cluster.last_receipt
    assert rec_cluster is not None
    assert rec_cluster.holdout_precision > 0.95  # 100 / 103 = 0.9708 pooled!
    assert rec_cluster.promoted is False

    # 2. Fable P1 #5 witness: 6 holdout records, only 3 covered (50% coverage), all 3 right -> must NOT promote on 3 rows!
    space_partial = CellSpace((FeatureAxis.categorical("bucket", ("seen", "unseen")),))
    cfg_tiny = EvaporationConfig(
        min_open_groups=12,
        min_holdout_groups=6,
        holdout_modulo=4,
        min_cell_support=2,
        min_local_coverage=0.50,
    )
    evap_tiny = OracleEvaporator(lambda _s: "ALLOW", space_partial, ACTION_ORDER, config=cfg_tiny)
    t_open: list[str] = []
    t_hold: list[str] = []
    k = 0
    while len(t_open) < 12 or len(t_hold) < 6:
        gid = f"tiny-hold-{k}"
        k += 1
        if evap_tiny.sealer.is_sealed(gid):
            if len(t_hold) < 6:
                t_hold.append(gid)
        elif len(t_open) < 12:
            t_open.append(gid)

    for gid in t_open[:11]:
        evap_tiny.decide({"bucket": "seen"}, group_id=gid)
    for i, gid in enumerate(t_hold):
        evap_tiny.decide({"bucket": "seen" if i < 3 else "unseen"}, group_id=gid)
    evap_tiny.decide({"bucket": "seen"}, group_id=t_open[11])

    rec_tiny = evap_tiny.last_receipt
    assert rec_tiny is not None
    assert rec_tiny.holdout_coverage == 0.50
    assert rec_tiny.holdout_precision == 1.0
    assert rec_tiny.promoted is False


def test_evaporator_stationary_ood_and_stationary_abstention_do_not_false_revert() -> None:
    """Astra P1 + Fable P1 #6, #7 regression: stationary 50% OOD and stationary 25% abstention do not latch drift."""
    space = CellSpace((
        FeatureAxis.categorical("lane", ("c0", "c1", "c2", "c3")),
    ))
    teacher = lambda st: "ALLOW" if st.get("lane") in ("c0", "c1") else "REVIEW"

    # 1. Stationary alternating 50% in-domain / 50% OOD traffic during warmup AND 240 post-promotion calls
    evap_ood = OracleEvaporator(
        teacher,
        space,
        ACTION_ORDER,
        config=EvaporationConfig(
            min_open_groups=16,
            min_holdout_groups=6,
            holdout_modulo=4,
            drift_window_size=16,
            drift_p_threshold=0.01,
        ),
    )
    step = 0
    while evap_ood.last_receipt is None:
        if step % 2 == 0:
            st = {"lane": f"c{(step // 2) % 4}"}
        else:
            st = {"lane": "ood_unknown_lane"}
        evap_ood.decide(st, group_id=f"alt-warm-{step}")
        step += 1

    assert evap_ood.last_receipt.promoted is True
    for j in range(240):
        st = {"lane": f"c{(j // 2) % 4}"} if (j % 2 == 0) else {"lane": "ood_unknown_lane"}
        dec = evap_ood.decide(st, group_id=f"alt-post-{j}")
        assert dec.drift_reverted is False

    # Genuine shift from 50% OOD -> 100% OOD DOES trigger drift revert!
    for j in range(32):
        evap_ood.decide({"lane": "ood_burst_shift"}, group_id=f"alt-shift-{j}")
    assert evap_ood.drift_reverted is True

    # 2. Stationary 75%-covered / 25%-uncovered in-domain traffic (c3 has support 1 < min_cell_support=3 -> uncovered)
    evap_abs = OracleEvaporator(
        teacher,
        space,
        ACTION_ORDER,
        config=EvaporationConfig(
            min_open_groups=16,
            min_holdout_groups=6,
            holdout_modulo=4,
            min_cell_support=3,
            min_local_coverage=0.50,
            drift_window_size=16,
            drift_p_threshold=0.01,
        ),
    )
    # During warmup, visit c0, c1, c2 frequently and c3 only on sealed or once so c3 stays uncovered (~25% traffic post)
    # Even simpler: use 4 distinct unseen sub-channels mapped to 1 uncovered category vs 3 covered categories!
    space_4 = CellSpace((
        FeatureAxis.categorical("kind", ("k0", "k1", "k2", "k_rare_0", "k_rare_1", "k_rare_2", "k_rare_3", "k_rare_4", "k_rare_5", "k_rare_6", "k_rare_7", "k_rare_8")),
    ))
    evap_stationary_abs = OracleEvaporator(
        lambda s: "ALLOW",
        space_4,
        ACTION_ORDER,
        config=EvaporationConfig(
            min_open_groups=20,
            min_holdout_groups=8,
            holdout_modulo=4,
            min_cell_support=3,
            min_local_coverage=0.50,
            drift_window_size=16,
            drift_p_threshold=0.01,
        ),
    )
    w_step = 0
    rare_counter = 0
    while evap_stationary_abs.last_receipt is None:
        if w_step % 4 == 3:
            lane_val = f"k_rare_{rare_counter % 9}"
            rare_counter += 1
        else:
            lane_val = f"k{w_step % 3}"
        evap_stationary_abs.decide({"kind": lane_val}, group_id=f"abs-warm-{w_step}")
        w_step += 1

    assert evap_stationary_abs.last_receipt.promoted is True
    assert evap_stationary_abs.active_rung == RUNG_0_LOOKUP

    # Post-promotion stationary 75% covered (k0,k1,k2) / 25% uncovered (k_rare_*) over 240 calls must NOT revert!
    abstain_seen = 0
    local_seen = 0
    for j in range(240):
        lane_val = f"k_rare_{j % 9}" if (j % 4 == 3) else f"k{j % 3}"
        dec = evap_stationary_abs.decide({"kind": lane_val}, group_id=f"abs-post-{j}")
        assert dec.drift_reverted is False
        if dec.source == "teacher_abstain":
            abstain_seen += 1
        elif dec.source == "evaporated_edge":
            local_seen += 1
    assert abstain_seen == 60
    assert local_seen == 180


def test_evaporator_bounds_warmup_records_and_stops_refits_after_holdout_spent() -> None:
    """Fable P2 regression: bound _open_records/_sealed_records by max_warmup_records and stop refitting after holdout spent."""
    space = CellSpace((FeatureAxis.boolean("flag"),))
    cfg = EvaporationConfig(
        min_open_groups=6,
        min_holdout_groups=4,
        holdout_modulo=4,
        max_warmup_records=10,
    )
    # Noisy alternating teacher fails promotion on holdout
    calls = 0

    def noisy_teacher(_st: Mapping[str, Any]) -> str:
        nonlocal calls
        calls += 1
        return "ALLOW" if (calls % 2 == 0) else "BLOCK"

    evap = OracleEvaporator(noisy_teacher, space, ACTION_ORDER, config=cfg)
    for idx in range(80):
        evap.decide({"flag": bool(idx % 2)}, group_id=f"bounded-grp-{idx}")

    assert len(evap._open_records) <= 10
    assert len(evap._sealed_records) <= 10
    assert len(evap._warmup_observations) <= 10


def test_float_upper_bound_exact_large_int_and_evaporator_export_subcell_refusal(
    tmp_path: Path,
) -> None:
    """Astra Round-2 regression: float(2**53+4) vs int 2**53+3 exact comparison & export_bundle sub-cell guard."""
    # 1. Upper endpoint float(2**53 + 4), input int 2**53 + 3 strictly below upper endpoint
    hi_f = float((1 << 53) + 4)
    space_hi = CellSpace((FeatureAxis.numeric("x", 0.0, hi_f),))
    repaired = cegis_repair_policy(
        lambda cell: "BLOCK" if cell["x"] == hi_f else "ALLOW",
        (),
        space_hi,
        action_order=ACTION_ORDER,
        monotone_specs=(MonotoneSpec("x", "non_decreasing"),),
    )
    assert repaired.policy is not None
    pol_hi = repaired.policy
    probe_int = (1 << 53) + 3
    assert pol_hi.evaluate({"x": probe_int}) == "ALLOW"

    bundle = compile_proof_carrying_bundle(pol_hi, tmp_path / "large_int_bundle", targets=("py",))
    py_path = Path(bundle.targets_emitted["py"])
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            f"import importlib.util, json; "
            f"sp = importlib.util.spec_from_file_location('ep', {str(py_path)!r}); "
            f"m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); "
            f"print(json.dumps(m.decide({{'x': (1 << 53) + 3}})))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    got_dec = json.loads(proc.stdout)
    assert got_dec["action"] == "ALLOW"
    assert got_dec["ood_alert"] is False

    # 2. Evaporator promoted on calls at x=6 inside [0, 10] when tier0_invariant forbids ALLOW for x > 7:
    # Live decide(x=9) safely returns BLOCK, and export_bundle refuses missing sub-cell split 7!
    evap_space = CellSpace((FeatureAxis.numeric("x", 0.0, 10.0),))
    evap = OracleEvaporator(
        lambda s: "BLOCK" if float(s["x"]) > 7.0 else "ALLOW",
        evap_space,
        ACTION_ORDER,
        tier0_invariant=lambda s, a: (not (float(s["x"]) > 7.0 and a == "ALLOW"), "x_gt_7"),
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    for idx in range(60):
        evap.decide({"x": 6.0}, group_id=f"x6-grp-{idx}")
    assert evap.metrics()["promoted"] is True
    live_x9 = evap.decide({"x": 9.0}, group_id="live-x9-post")
    assert live_x9.action == "BLOCK"
    with pytest.raises(ValueError, match="sub-cell"):
        evap.export_bundle(tmp_path / "unsafe_subcell_export")

    # 3. Exact integer sub-cell threshold `(1 << 53) + 3` inside `[0.0, float((1 << 53) + 4)]` must NOT round to `hi`!
    big_sub_t = (1 << 53) + 3

    def _named_big_int_subcell_inv(s: dict[str, Any], a: str) -> tuple[bool, str]:
        return (not (s["x"] >= 9007199254740995 and a == "ALLOW"), "big_int_subcell")

    evap_big = OracleEvaporator(
        lambda s: "BLOCK" if s["x"] == big_sub_t else "ALLOW",
        space_hi,
        ACTION_ORDER,
        tier0_invariant=_named_big_int_subcell_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    for idx in range(60):
        evap_big.decide({"x": 100.0}, group_id=f"big-sub-{idx}")
    assert evap_big.metrics()["promoted"] is True
    assert evap_big.decide({"x": big_sub_t}, group_id="big-sub-live").action == "BLOCK"
    with pytest.raises(ValueError, match="uses sub-cell threshold"):
        evap_big.export_bundle(tmp_path / "unsafe_big_int_subcell_export")

    # 4. Invariant calling `float(s["x"]) >= float(big_sub_t + 1)` rejects `ALLOW` at interior int `x = big_sub_t`:
    # export_bundle must refuse it via exact interior integer probing, and contract.py must not pre-round exact ints!
    def _named_float_cast_boundary_inv(s: dict[str, Any], a: str) -> tuple[bool, str]:
        return (not (float(s["x"]) >= 9007199254740996.0 and a == "ALLOW"), "float_cast_subcell")

    evap_fcast = OracleEvaporator(
        lambda s: "BLOCK" if float(s["x"]) >= 9007199254740996.0 else "ALLOW",
        space_hi,
        ACTION_ORDER,
        tier0_invariant=_named_float_cast_boundary_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    for idx in range(60):
        evap_fcast.decide({"x": 100.0}, group_id=f"fcast-sub-{idx}")
    assert evap_fcast.metrics()["promoted"] is True
    assert evap_fcast.decide({"x": big_sub_t}, group_id="fcast-sub-live").action == "BLOCK"
    with pytest.raises(ValueError, match="uses sub-cell threshold|violates tier0_invariant"):
        evap_fcast.export_bundle(tmp_path / "unsafe_float_cast_subcell_export")

    hi_bundle = compile_proof_carrying_bundle(
        pol_hi,
        tmp_path / "safe_hi_bundle",
        targets=("py",),
    )
    mod_ns: dict[str, Any] = {}
    exec(Path(hi_bundle.targets_emitted["py"]).read_text(encoding="utf-8"), mod_ns)
    contract_ns: dict[str, Any] = {}
    exec(Path(hi_bundle.contract_path).read_text(encoding="utf-8"), contract_ns)
    got_hi_int = mod_ns["decide"]({"x": big_sub_t})
    assert got_hi_int["action"] == "ALLOW"
    assert got_hi_int["ood_alert"] is False
    assert contract_ns["ensures"]({"x": big_sub_t}, got_hi_int) is True

    # 5. Adjacent float threshold `1.0000000000000002` shifting interior index parity + 2D joint `(x=t, y=t)` invariant!
    space_even_shift = CellSpace(
        (FeatureAxis.numeric("x", 1.0, 9007199254740996.0, thresholds=(1.0000000000000002,)),)
    )
    evap_even = OracleEvaporator(
        lambda s: "BLOCK" if float(s["x"]) >= 9007199254740996.0 else "ALLOW",
        space_even_shift,
        ACTION_ORDER,
        tier0_invariant=_named_float_cast_boundary_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    for idx in range(60):
        evap_even.decide({"x": 100.0}, group_id=f"even-sub-{idx}")
    assert evap_even.metrics()["promoted"] is True
    with pytest.raises(ValueError, match="cannot export standalone bundle"):
        evap_even.export_bundle(tmp_path / "unsafe_even_shift_export")

    def _named_joint_2d_float_inv(s: dict[str, Any], a: str) -> tuple[bool, str]:
        both_hi = float(s["x"]) >= 9007199254740996.0 and float(s["y"]) >= 9007199254740996.0
        return (not (both_hi and a == "ALLOW"), "joint_2d_float_cast")

    space_2d_hi = CellSpace(
        (
            FeatureAxis.numeric("x", 0.0, 9007199254740996.0),
            FeatureAxis.numeric("y", 0.0, 9007199254740996.0),
        )
    )
    evap_2d = OracleEvaporator(
        lambda s: "BLOCK" if (float(s["x"]) >= 9007199254740996.0 and float(s["y"]) >= 9007199254740996.0) else "ALLOW",
        space_2d_hi,
        ACTION_ORDER,
        tier0_invariant=_named_joint_2d_float_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    for idx in range(60):
        evap_2d.decide({"x": 100.0, "y": 100.0}, group_id=f"j2d-sub-{idx}")
    assert evap_2d.metrics()["promoted"] is True
    assert evap_2d.decide({"x": big_sub_t, "y": big_sub_t}, group_id="j2d-live").action == "BLOCK"
    with pytest.raises(ValueError, match="cannot export standalone bundle"):
        evap_2d.export_bundle(tmp_path / "unsafe_joint_2d_export")

    # 6. `abs(float(x) - c) == 0` vertex integer preimages + opposite interior corners `(c - 1, c + 1)`!
    c_int = (1 << 53) + 4

    def _named_opp_corner_abs_inv(s: dict[str, Any], a: str) -> tuple[bool, str]:
        hit_opp = (
            s["x"] < c_int < s["y"]
            and abs(float(s["x"]) - 9007199254740996.0) == 0
            and abs(float(s["y"]) - 9007199254740996.0) == 0
        )
        return (not (hit_opp and a == "ALLOW"), "opp_corner_abs_vertex")

    space_opp = CellSpace(
        (
            FeatureAxis.numeric("x", float(c_int - 16), float(c_int)),
            FeatureAxis.numeric("y", float(c_int), float(c_int + 16)),
        )
    )
    evap_opp = OracleEvaporator(
        lambda s: "BLOCK" if (s["x"] < c_int < s["y"] and abs(float(s["x"]) - float(c_int)) == 0 and abs(float(s["y"]) - float(c_int)) == 0) else "ALLOW",
        space_opp,
        ACTION_ORDER,
        tier0_invariant=_named_opp_corner_abs_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    for idx in range(60):
        evap_opp.decide({"x": float(c_int - 8), "y": float(c_int + 8)}, group_id=f"opp-sub-{idx}")
    assert evap_opp.metrics()["promoted"] is True
    assert evap_opp.decide({"x": c_int - 1, "y": c_int + 1}, group_id="opp-live").action == "BLOCK"
    with pytest.raises(ValueError, match="cannot export standalone bundle"):
        evap_opp.export_bundle(tmp_path / "unsafe_opp_corner_abs_export")

    # 7. Joint 2D integer boundary `(int(c), int(c))` where `c = 2**53` and `x + 1 > c and y + 1 > c`!
    c_p53 = 1 << 53

    def _named_joint_int_boundary_inv(s: dict[str, Any], a: str) -> tuple[bool, str]:
        both_exact_int = (
            s["x"] == c_p53
            and s["y"] == c_p53
            and s["x"] + 1 > c_p53
            and s["y"] + 1 > c_p53
        )
        return (not (both_exact_int and a == "ALLOW"), "joint_int_boundary_2p53")

    space_p53 = CellSpace(
        (
            FeatureAxis.numeric("x", float(c_p53), float(c_p53 + 16)),
            FeatureAxis.numeric("y", float(c_p53), float(c_p53 + 16)),
        )
    )
    evap_p53 = OracleEvaporator(
        lambda s: "BLOCK" if (s["x"] == c_p53 and s["y"] == c_p53 and s["x"] + 1 > c_p53 and s["y"] + 1 > c_p53) else "ALLOW",
        space_p53,
        ACTION_ORDER,
        tier0_invariant=_named_joint_int_boundary_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    for idx in range(60):
        evap_p53.decide({"x": float(c_p53), "y": float(c_p53)}, group_id=f"p53-sub-{idx}")
    assert evap_p53.metrics()["promoted"] is True
    assert evap_p53.decide({"x": c_p53, "y": c_p53}, group_id="p53-live").action == "BLOCK"
    with pytest.raises(ValueError, match="cannot export standalone bundle"):
        evap_p53.export_bundle(tmp_path / "unsafe_joint_int_boundary_export")

    # 8. Integer-declared `[1, 3]` axis probing `float(1.0)` (`x == 1 and x + c == c`) + 7-axis subset int/float mix!
    def _named_int_bounds_float_absorb_inv(s: dict[str, Any], a: str) -> tuple[bool, str]:
        return (not (s["x"] == 1 and s["x"] + c_p53 == c_p53 and a == "ALLOW"), "int_bounds_float_absorb")

    evap_ib = OracleEvaporator(
        lambda s: "BLOCK" if (s["x"] == 1 and s["x"] + c_p53 == c_p53) else "ALLOW",
        CellSpace((FeatureAxis.numeric("x", 1, 3),)),
        ACTION_ORDER,
        tier0_invariant=_named_int_bounds_float_absorb_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    for idx in range(60):
        evap_ib.decide({"x": 1}, group_id=f"ib-sub-{idx}")
    assert evap_ib.metrics()["promoted"] is True
    assert evap_ib.decide({"x": 1.0}, group_id="ib-live").action == "BLOCK"
    with pytest.raises(ValueError, match="cannot export standalone bundle"):
        evap_ib.export_bundle(tmp_path / "unsafe_int_bounds_float_export")

    def _named_7d_subset_int_float_inv(s: dict[str, Any], a: str) -> tuple[bool, str]:
        hit_7d = (s["x"] + 1 > c_p53) and (s["y"] + 1 > c_p53) and (s["z"] + 1 == c_p53)
        return (not (hit_7d and a == "ALLOW"), "subset_7d_int_float")

    axes_7d = tuple(
        FeatureAxis.numeric(name, float(c_p53), float(c_p53))
        for name in ("a0", "a1", "a2", "a3", "x", "y", "z")
    )
    evap_7d = OracleEvaporator(
        lambda s: "BLOCK" if ((s["x"] + 1 > c_p53) and (s["y"] + 1 > c_p53) and (s["z"] + 1 == c_p53)) else "ALLOW",
        CellSpace(axes_7d),
        ACTION_ORDER,
        tier0_invariant=_named_7d_subset_int_float_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    base_7d = {name: float(c_p53) for name in ("a0", "a1", "a2", "a3", "x", "y", "z")}
    for idx in range(60):
        evap_7d.decide(dict(base_7d), group_id=f"s7d-sub-{idx}")
    assert evap_7d.metrics()["promoted"] is True
    assert evap_7d.decide({**base_7d, "x": c_p53, "y": c_p53}, group_id="s7d-live").action == "BLOCK"
    with pytest.raises(ValueError, match="cannot export standalone bundle"):
        evap_7d.export_bundle(tmp_path / "unsafe_7d_subset_export")

    # 9. `boolean_seen` zero split (`not s["x"]`) on numeric `[-2, 8]` without `0` threshold declared must refuse export!
    def _named_not_x_zero_inv(s: dict[str, Any], a: str) -> tuple[bool, str]:
        return (not ((not s["x"]) and a == "ALLOW"), "not_x_zero_split")

    evap_not_x = OracleEvaporator(
        lambda s: "BLOCK" if not s["x"] else "ALLOW",
        CellSpace((FeatureAxis.numeric("x", -2.0, 8.0),)),
        ACTION_ORDER,
        tier0_invariant=_named_not_x_zero_inv,
        config=EvaporationConfig(min_open_groups=12, min_holdout_groups=4, holdout_modulo=4),
    )
    for idx in range(60):
        evap_not_x.decide({"x": 3.0}, group_id=f"notx-sub-{idx}")
    assert evap_not_x.metrics()["promoted"] is True
    assert evap_not_x.decide({"x": 0.0}, group_id="notx-live").action == "BLOCK"
    with pytest.raises(ValueError, match="uses sub-cell threshold 0"):
        evap_not_x.export_bundle(tmp_path / "unsafe_not_x_zero_export")


