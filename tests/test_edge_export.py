"""Tests for zero-server edge compilation (JS, C99, Python) and bit-exact parity."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from workshop.cascade import ThreeTierCascade, Tier0LookupTree, Tier1LocalSpecialist, Tier2TeacherOracle
from workshop.edge_export import MAX_EDGE_BYTES, verify_edge_parity
from workshop.multimodal import PATCH_DESCRIPTOR_NAMES, extract_patch_descriptors
from workshop.pcb_routing import (
    PCB_ACTIONS,
    build_pcb_constraint_guard,
    evaluate_pcb_action,
    generate_pcb_splits,
)


def _trained_pcb_cascade():
    splits = generate_pcb_splits(seed=29)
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
    )
    cascade.run_distillation_rounds(batches, splits["final"], seed=29)
    return ThreeTierCascade.from_dict(cascade.to_dict()), splits


def test_edge_parity_across_120_plus_states_js_c_py():
    cascade, splits = _trained_pcb_cascade()
    states = [r["state"] for r in splits["train"] + splits["development"] + splits["final"]]

    # Add adversarial boundary states: all-masked abstain, unseen category, boundary clearances
    abstain_state = dict(
        states[0],
        clearance_north=0.10,
        clearance_south=0.10,
        clearance_east=0.10,
        clearance_west=0.10,
        via_budget=0,
        signal_class="power_rail",
    )
    unseen_state = dict(states[1], signal_class="optical_link")
    boundary_state = dict(states[2], clearance_north=0.35, crosstalk_index=0.65, via_budget=2)
    states.extend([abstain_state, unseen_state, boundary_state] * 8)
    assert len(states) >= 120

    report = verify_edge_parity(cascade, states, include_patch_extractor=True)
    assert report["parity_ok"] is True
    assert report["states_tested"] >= 120
    assert report["js_bytes"] < MAX_EDGE_BYTES
    assert report["c_bytes"] < MAX_EDGE_BYTES
    assert report["py_bytes"] < MAX_EDGE_BYTES


def test_edge_export_cli_and_patch_extractor_parity():
    cascade, splits = _trained_pcb_cascade()
    sample_states = [r["state"] for r in splits["final"][:10]]
    sample_patch = splits["final"][0]["patch"]
    expected_desc = extract_patch_descriptors(sample_patch)

    with tempfile.TemporaryDirectory(prefix="edge-cli-") as tmp:
        tmp_dir = Path(tmp)
        cascade_path = tmp_dir / "cascade.json"
        cases_path = tmp_dir / "cases.json"
        cascade_path.write_text(json.dumps(cascade.to_dict()), encoding="utf-8")
        cases_path.write_text(json.dumps(sample_states), encoding="utf-8")

        for target, ext in (("js", "mjs"), ("c", "h"), ("py", "py")):
            out_file = tmp_dir / f"router.{ext}"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "workshop.edge_export",
                    "--cascade",
                    str(cascade_path),
                    "--target",
                    target,
                    "--out",
                    str(out_file),
                    "--verify-cases",
                    str(cases_path),
                    "--include-patch-extractor",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            cli_out = json.loads(proc.stdout)
            assert cli_out["bytes"] < MAX_EDGE_BYTES
            assert cli_out["parity"]["parity_ok"] is True

        # Verify compiled Python patch descriptor extractor matches multimodal.py
        sys.path.insert(0, str(tmp_dir))
        try:
            import router as compiled_py  # type: ignore

            py_desc = compiled_py.extract_patch_descriptors(sample_patch)
            for k in PATCH_DESCRIPTOR_NAMES:
                assert abs(py_desc[k] - expected_desc[k]) < 1e-12
        finally:
            sys.path.remove(str(tmp_dir))
