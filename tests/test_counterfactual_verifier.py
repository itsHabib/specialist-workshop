"""Tests for CounterfactualDatasetBuilder, VerifierRewardTrainer, PCB package, and MLX RWR export."""

import json
import math
from pathlib import Path
import tempfile

import pytest

from workshop.counterfactual import (
    CounterfactualDatasetBuilder,
    assert_disjoint_groups,
    compute_group_advantages,
)
from workshop.packages import Package
from workshop.pcb_routing import (
    PCB_ACTIONS,
    build_pcb_constraint_guard,
    build_pcb_package,
    evaluate_pcb_action,
    generate_pcb_splits,
)
from workshop.verifier_train import (
    VerifierRewardTrainer,
    VerifierSpecialist,
    benchmark_pcb_counterfactual_vs_naive,
    export_mlx_rwr_dataset,
)


def test_group_advantages_and_disjoint_groups():
    adv = compute_group_advantages({"a": 1.0, "b": 0.0, "c": -1.0})
    assert math.isclose(sum(adv.values()), 0.0, abs_tol=1e-9)
    assert adv["a"] > 0.0 > adv["c"]

    assert_disjoint_groups(
        [{"group_id": "g1"}, {"group_id": "g2"}],
        [{"group_id": "g3"}],
    )
    with pytest.raises(ValueError, match="group leakage"):
        assert_disjoint_groups(
            [{"group_id": "g1"}, {"group_id": "g2"}],
            [{"group_id": "g2"}, {"group_id": "g3"}],
        )


def test_pcb_package_validates_and_splits_disjoint():
    pkg_path = Path("examples/pcb-clearance-routing.package.json")
    assert pkg_path.is_file()
    raw = json.loads(pkg_path.read_text(encoding="utf-8"))
    pkg = Package.model_validate(raw)
    assert pkg.id == "pcb-clearance-routing"
    assert len(pkg.train) == 60
    assert len(pkg.development) == 20
    assert len(pkg.final) == 24

    # Verify programmatic builder matches on-disk JSON
    built = build_pcb_package(seed=29)
    assert built.model_dump() == pkg.model_dump()


def test_pcb_benchmark_proves_naive_stalls_and_counterfactual_lifts():
    metrics = benchmark_pcb_counterfactual_vs_naive(seed=29)
    assert metrics["final_count"] == 24
    # Naive BC stalls on retries with violations
    assert metrics["naive_attempt1_pass_rate"] == metrics["naive_attempt3_pass_rate"]
    assert metrics["naive_violations"] > 0
    # VerifierSpecialist + ConstraintGuard + Repair achieves >= 90% with 0 violations
    assert metrics["specialist_attempt3_pass_rate"] >= 0.90
    assert metrics["specialist_violations"] == 0
    assert metrics["diagnostic_rescue_attempt3_pass_rate"] >= 0.90
    assert metrics["diagnostic_rescue_lift"] > 0.0
    assert metrics["diagnostic_rescue_violations"] == 0


def test_verifier_specialist_serialization_and_mlx_export():
    splits = generate_pcb_splits(seed=29)
    guard = build_pcb_constraint_guard()
    builder = CounterfactualDatasetBuilder(guard=guard, outcome_fn=evaluate_pcb_action)
    records = builder.build(splits["train"], candidates=list(PCB_ACTIONS), split="train")

    spec = VerifierRewardTrainer(model_type="mlp", hidden_dim=24, epochs=120, seed=29).fit(
        records,
        labels=list(PCB_ACTIONS),
    )
    reloaded = VerifierSpecialist.from_dict(spec.to_dict())

    for row in splits["final"][:8]:
        legal = guard.legal_actions(row["state"], list(PCB_ACTIONS))
        assert spec.predict(row["state"], legal) == reloaded.predict(row["state"], legal)

    with tempfile.TemporaryDirectory(prefix="mlx-rwr-") as tmp:
        manifest = export_mlx_rwr_dataset(records, tmp)
        assert manifest["rwr_count"] == len(records)
        assert manifest["preference_count"] > 0
        assert manifest["repair_count"] > 0
        assert Path(manifest["files"]["train_rwr"]).is_file()
        assert Path(manifest["files"]["preferences"]).is_file()
        assert Path(manifest["files"]["repair_trajectories"]).is_file()
