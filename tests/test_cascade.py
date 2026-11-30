"""Tests for ThreeTierCascade, ConstraintGuard, DeclarativeRule, and self-shrinking distillation."""

import pytest

from workshop.cascade import (
    ConstraintGuard,
    DeclarativeRule,
    ThreeTierCascade,
    Tier0LookupTree,
    Tier1LocalSpecialist,
    Tier2TeacherOracle,
)
from workshop.pcb_routing import (
    PCB_ACTIONS,
    build_pcb_constraint_guard,
    evaluate_pcb_action,
    generate_pcb_splits,
)


def test_declarative_rule_operators_and_masking():
    rules = [
        DeclarativeRule(
            name="r_lt",
            all_of=[{"field": "latency_budget", "op": "<", "value": 5}],
            forbid_actions=["slow_path"],
        ),
        DeclarativeRule(
            name="r_in_any",
            any_of=[
                {"field": "mode", "op": "in", "value": ["safe", "audit"]},
                {"field": "load", "op": ">=", "value": 0.9},
            ],
            forbid_actions=["fast_risky"],
        ),
        DeclarativeRule(
            name="r_eq_ne",
            all_of=[
                {"field": "channel", "op": "==", "value": "primary"},
                {"field": "region", "op": "!=", "value": "us"},
            ],
            forbid_actions=["regional_cache"],
        ),
    ]
    guard = ConstraintGuard(rules)
    state = {"latency_budget": 3, "mode": "safe", "load": 0.2, "channel": "primary", "region": "eu"}
    cands = ["slow_path", "fast_risky", "regional_cache", "fallback"]
    mask = guard.admissibility_mask(state, cands)
    assert mask["legal"] == ["fallback"]
    assert set(mask["masked"]) == {"slow_path", "fast_risky", "regional_cache"}
    assert mask["abstain"] is False

    # All actions masked -> abstain_no_legal_action
    all_masked_rules = [
        DeclarativeRule(
            name="ban_all",
            all_of=[{"field": "load", "op": ">", "value": 0.1}],
            forbid_actions=cands,
        )
    ]
    strict_guard = ConstraintGuard(all_masked_rules)
    cascade = ThreeTierCascade(
        labels=cands,
        guard=strict_guard,
        tier0=Tier0LookupTree(features={"load": "number"}, labels=cands),
        tier1=Tier1LocalSpecialist(),
        tier2=Tier2TeacherOracle(),
    )
    res = cascade.decide({"load": 0.5}, cands)
    assert res["action"] == "abstain_no_legal_action"
    assert res["tier_used"] == "guard"
    assert res["guard_verified"] is True
    assert res["attempt_count"] == 0


def test_tier0_abstains_on_support_margin_entropy_and_unseen_category():
    labels = ["route_a", "route_b", "route_c"]
    rows = [
        {"state": {"kind": "alpha", "load": 0.2}, "target": "route_a"},
        {"state": {"kind": "alpha", "load": 0.2}, "target": "route_a"},
        {"state": {"kind": "alpha", "load": 0.2}, "target": "route_a"},
        {"state": {"kind": "beta", "load": 0.8}, "target": "route_b"},
        {"state": {"kind": "beta", "load": 0.8}, "target": "route_c"},
        {"state": {"kind": "beta", "load": 0.8}, "target": "route_b"},
        {"state": {"kind": "beta", "load": 0.8}, "target": "route_c"},
    ]
    t0 = Tier0LookupTree(
        features={"kind": "category", "load": "number"},
        labels=labels,
        min_support=3,
        min_bucket_support=3,
        min_margin=0.25,
        max_entropy=0.50,
    ).fit(rows)

    # Clear winner in alpha
    r_alpha = t0.predict({"kind": "alpha", "load": 0.2}, labels)
    assert r_alpha["abstained"] is False
    assert r_alpha["action"] == "route_a"

    # Tied counts in beta -> abstains due to low_margin / high_entropy
    r_beta = t0.predict({"kind": "beta", "load": 0.8}, labels)
    assert r_beta["abstained"] is True
    assert "low_margin" in r_beta["reason"]

    # Masking out route_b in beta leaves only route_c + route_a (2 vs 0) -> legal mask applied BEFORE probs!
    r_beta_masked = t0.predict({"kind": "beta", "load": 0.8}, ["route_a", "route_c"])
    assert r_beta_masked["abstained"] is True  # support=2 < min_support=3

    # Unseen category -> immediate abstention
    r_unseen = t0.predict({"kind": "gamma", "load": 0.2}, labels)
    assert r_unseen["abstained"] is True
    assert r_unseen["reason"] == "unseen_category"


def test_tier1_bounded_repair_and_cascade_serialization():
    labels = ["a", "b", "c"]
    # Build a post_verifier that rejects "a" and accepts "b"
    def verifier(state, action):
        if action == "a":
            return {"passed": False, "code": "ERR_CONGESTION_TRAP", "message": "a blocked"}
        return {"passed": True, "code": None, "message": None}

    guard = ConstraintGuard([], post_verifier=verifier)
    from workshop.counterfactual import CounterfactualDatasetBuilder
    from workshop.verifier_train import VerifierRewardTrainer

    def outcome_fn(state, action):
        if action == "a":
            return {"reward": -0.8, "passed": False, "code": "ERR_CONGESTION_TRAP"}
        if action == "b":
            return {"reward": 0.9, "passed": True}
        return {"reward": 0.1, "passed": True}

    cases = [
        {"case_id": f"c{i}", "group_id": f"g{i}", "state": {"x": float(i % 4), "flag": i % 2 == 0}, "candidates": labels}
        for i in range(12)
    ]
    records = CounterfactualDatasetBuilder(guard=guard, outcome_fn=outcome_fn).build(cases)
    spec = VerifierRewardTrainer(model_type="linear", epochs=120, seed=29).fit(records, labels=labels)

    # Force Tier 1 initial prediction to hit "a" by mocking/checking repair directly via Tier1LocalSpecialist
    t1 = Tier1LocalSpecialist(specialist=spec, min_confidence=0.40)
    # Verify repair_predict directly when failed_action="a"
    rep = spec.repair_predict({"x": 1.0, "flag": False}, "a", "ERR_CONGESTION_TRAP", ["b", "c"])
    assert rep["action"] == "b"

    cascade = ThreeTierCascade(
        labels=labels,
        guard=guard,
        tier0=Tier0LookupTree(features={"x": "number", "flag": "boolean"}, labels=labels, min_support=20),
        tier1=t1,
        tier2=Tier2TeacherOracle(outcome_fn=outcome_fn),
    )
    payload = cascade.to_dict()
    reloaded = ThreeTierCascade.from_dict(payload, post_verifier=verifier, oracle_fn=outcome_fn)
    assert reloaded.decide({"x": 1.0, "flag": False})["action"] == "b"

    # Tamper detection on SHA-256
    tampered = dict(payload)
    tampered["labels"] = ["a", "b", "z"]
    with pytest.raises(ValueError, match="digest"):
        ThreeTierCascade.from_dict(tampered)


def test_distillation_rounds_shrink_tier2_monotonically_with_zero_violations():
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
    report = cascade.run_distillation_rounds(batches, splits["final"], seed=29)
    assert report["round0_tier2_rate"] >= 0.40
    assert report["final_tier2_rate"] <= 0.12
    assert report["monotonic_tier2_shrinkage"] is True
    assert report["total_violations"] == 0
    assert report["rounds"][-1]["accuracy"] >= 0.90
