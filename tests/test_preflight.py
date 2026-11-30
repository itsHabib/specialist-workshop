"""Tests for executable anti-stubborn-agent preflight gate, CommitteeDisagreementGate, auto-remediation, and CLI."""

import copy
import json
import subprocess
import sys

import pytest

from workshop.cascade import (
    ConstraintGuard,
    DeclarativeRule,
    ThreeTierCascade,
    Tier0LookupTree,
    Tier1LocalSpecialist,
)
from workshop.preflight import (
    CascadePreflightAuditor,
    CommitteeDisagreementGate,
    PreflightRefusalError,
    auto_remediate_records,
    collapse_equivalent_candidates,
)


def _clean_records(n: int = 8) -> list[dict]:
    rows = []
    for i in range(n):
        target = "HASH_LOCAL" if i % 2 == 0 else "BROADCAST_READ"
        rows.append(
            {
                "case_id": f"case-{i}",
                "group_id": f"fam-{i // 2}",
                "job_id": f"job-{i}",
                "candidates": ["HASH_LOCAL", "BROADCAST_READ"],
                "target": target,
                "state": {"latency_budget_ms": 12.0 + i, "is_sharded": i % 2 == 1},
                "input_provenance": {
                    "grouping_source": "subgoal_grouper",
                    "stripped_human_stages": True,
                    "stripped_human_hints": True,
                    "upstream_source": "strategy_proposer",
                    "eval_join_key": "node_fingerprint",
                },
                "candidate_features": {
                    "HASH_LOCAL": {
                        "uncontended_share": 1.0 if i % 2 == 0 else 0.1,
                        "skew_score": 0.0,
                        "contention_count": 0 if i % 2 == 0 else 1,
                        "headroom_margin": 8.0 if i % 2 == 0 else 1.0,
                        "candidate_source": "strategy_proposer",
                    },
                    "BROADCAST_READ": {
                        "uncontended_share": 0.1 if i % 2 == 0 else 1.0,
                        "skew_score": 90.0,
                        "contention_count": 1 if i % 2 == 0 else 0,
                        "headroom_margin": 1.0 if i % 2 == 0 else 8.0,
                        "candidate_source": "strategy_proposer",
                    },
                },
            }
        )
    return rows


def test_clean_preflight_pass_and_cascade_delegation():
    records = _clean_records()
    auditor = CascadePreflightAuditor()
    summary = auditor.audit(records, config={"decision_unit": "job"}, bare_pipeline=True)
    assert summary["passed"] is True
    assert summary["cases"] == 8
    assert summary["groups"] == 4
    assert summary["jobs"] == 8
    assert summary["per_candidate_varying_features"] >= 3
    assert summary["max_guard_false_veto_rate"] == 0.0

    cascade = ThreeTierCascade(
        labels=["HASH_LOCAL", "BROADCAST_READ"],
        guard=ConstraintGuard(),
        tier0=Tier0LookupTree(features={"latency_budget_ms": "number", "is_sharded": "boolean"}, labels=["HASH_LOCAL", "BROADCAST_READ"]),
        tier1=Tier1LocalSpecialist(),
    )
    delegated = cascade.preflight_audit(records, config={"decision_unit": "job"}, bare_pipeline=True)
    assert delegated["passed"] is True


def test_refusal_empty_and_zero_multi_candidate_records():
    auditor = CascadePreflightAuditor()
    with pytest.raises(PreflightRefusalError) as exc_empty:
        auditor.audit([], config={"decision_unit": "job"})
    assert any(v.code == "EMPTY_RECORDS" for v in exc_empty.value.violations)

    single_cand = _clean_records(4)
    for r in single_cand:
        r["candidates"] = ["HASH_LOCAL"]
    with pytest.raises(PreflightRefusalError) as exc_single:
        auditor.audit(single_cand, config={"decision_unit": "job"})
    assert any(v.code == "CANDIDATE_BLIND_FEATURES" for v in exc_single.value.violations)


def test_refusal_1_inverted_cascade_order():
    auditor = CascadePreflightAuditor()
    records = _clean_records()

    with pytest.raises(PreflightRefusalError) as exc1:
        auditor.audit(records, config={"decision_unit": "job", "learned_before_deterministic": True})
    assert any(v.code == "INVERTED_CASCADE_ORDER" for v in exc1.value.violations)

    bad_tiers = {
        "decision_unit": "job",
        "tiers": [
            {"name": "T1_learned", "kind": "learned", "accuracy": 0.85, "fallback_accuracy": 0.30},
            {"name": "legacy_rule", "kind": "deterministic", "role": "fallback", "accuracy": 0.30},
        ],
    }
    with pytest.raises(PreflightRefusalError) as exc2:
        auditor.audit(records, config=bad_tiers)
    assert any(v.code == "INVERTED_CASCADE_ORDER" for v in exc2.value.violations)


def test_refusal_2_candidate_blind_features_partial_and_identical_patches():
    auditor = CascadePreflightAuditor()

    # Missing candidate_features
    missing = _clean_records(4)
    for r in missing:
        del r["candidate_features"]
    with pytest.raises(PreflightRefusalError) as exc_missing:
        auditor.audit(missing, config={"decision_unit": "job"})
    assert any(v.code == "CANDIDATE_BLIND_FEATURES" for v in exc_missing.value.violations)

    # Partial-blind bypass: 1 good record + 19 blind records (> 5% zero-variance)
    partial_blind = _clean_records(20)
    for r in partial_blind[1:]:
        r["candidate_features"] = {
            "HASH_LOCAL": {"bookkeeping_id": 42, "same_flag": True},
            "BROADCAST_READ": {"bookkeeping_id": 42, "same_flag": True},
        }
    with pytest.raises(PreflightRefusalError) as exc_partial:
        auditor.audit(partial_blind, config={"decision_unit": "job"})
    assert any(v.code == "CANDIDATE_BLIND_FEATURES" for v in exc_partial.value.violations)

    # Identical 16x16 spatial patches attached to every candidate
    same_patch = [[0.25] * 16 for _ in range(16)]
    identical_patches = _clean_records(4)
    for r in identical_patches:
        r["candidate_features"]["HASH_LOCAL"]["patch"] = copy.deepcopy(same_patch)
        r["candidate_features"]["BROADCAST_READ"]["patch"] = copy.deepcopy(same_patch)
    with pytest.raises(PreflightRefusalError) as exc_patch:
        auditor.audit(identical_patches, config={"decision_unit": "job"})
    assert any(v.code == "CANDIDATE_BLIND_FEATURES" for v in exc_patch.value.violations)

    # Partial missing patches (one candidate has patch, other omits it)
    partial_patch = _clean_records(4)
    partial_patch[0]["candidate_features"]["HASH_LOCAL"]["patch"] = copy.deepcopy(same_patch)
    with pytest.raises(PreflightRefusalError) as exc_ppatch:
        auditor.audit(partial_patch, config={"decision_unit": "job"})
    assert any(v.code == "CANDIDATE_BLIND_FEATURES" for v in exc_ppatch.value.violations)


def test_refusal_3_over_zealous_guard_rules_post_invariants_and_combined():
    records = _clean_records(10)
    over_zealous_rule = DeclarativeRule(
        name="prefer_broadcast_over_local",
        all_of=[{"field": "latency_budget_ms", "op": ">=", "value": 10.0}],
        forbid_actions=["HASH_LOCAL"],
    )
    guard = ConstraintGuard(rules=[over_zealous_rule])
    auditor = CascadePreflightAuditor(max_false_veto_rate=0.02)

    with pytest.raises(PreflightRefusalError) as exc:
        auditor.audit(records, config={"decision_unit": "job"}, guard=guard)
    violations = [v for v in exc.value.violations if v.code == "OVER_ZEALOUS_GUARD_FALSE_VETO"]
    assert len(violations) >= 1
    assert any(v.culprit.get("rule_name") == "prefer_broadcast_over_local" for v in violations)

    # Over-zealous post_invariants alone (rules=[]) must also be caught
    post_inv = DeclarativeRule(
        name="bad_post_invariant",
        all_of=[{"field": "latency_budget_ms", "op": ">=", "value": 10.0}],
        forbid_actions=["HASH_LOCAL"],
    )
    with pytest.raises(PreflightRefusalError) as exc_post:
        auditor.audit(records, config={"decision_unit": "job"}, guard=ConstraintGuard(post_invariants=[post_inv]))
    assert any(v.code == "OVER_ZEALOUS_GUARD_FALSE_VETO" for v in exc_post.value.violations)

    # Combined false-veto rate bypass: 6 small rules each at 1/60 = 1.67% (< 2%) -> combined 10% (> 2%)
    many_records = _clean_records(60)
    split_rules = [
        DeclarativeRule(
            name=f"tiny_rule_{k}",
            all_of=[{"field": "latency_budget_ms", "op": "==", "value": 12.0 + (2 * k)}],
            forbid_actions=["HASH_LOCAL"],
        )
        for k in range(6)
    ]
    with pytest.raises(PreflightRefusalError) as exc_comb:
        auditor.audit(many_records, config={"decision_unit": "job"}, guard=ConstraintGuard(rules=split_rules))
    assert any(
        v.code == "OVER_ZEALOUS_GUARD_FALSE_VETO" and v.culprit.get("rule_name") == "__combined_guard__"
        for v in exc_comb.value.violations
    )


def test_refusal_4_correlated_sub_unit_splitting_and_auto_remediate():
    base = _clean_records(4)
    sub_units = [
        {**copy.deepcopy(base[0]), "case_id": "sub-1", "job_id": "job-A", "target": "HASH_LOCAL"},
        {**copy.deepcopy(base[0]), "case_id": "sub-2", "job_id": "job-A", "target": "HASH_LOCAL"},
        {**copy.deepcopy(base[1]), "case_id": "sub-3", "job_id": "job-B", "target": "BROADCAST_READ"},
    ]
    auditor = CascadePreflightAuditor()

    # Unpooled multi-row job_id must be refused EVEN if decision_unit='job' is claimed
    with pytest.raises(PreflightRefusalError) as exc_unit:
        auditor.audit(sub_units, config={"decision_unit": "job"})
    assert any(v.code == "CORRELATED_SUB_UNIT_SPLITTING" for v in exc_unit.value.violations)

    # auto_remediate_records pools job rows, collapses equivalences, and demotes >2% false-veto rules
    bad_rule = DeclarativeRule(
        name="demote_me",
        all_of=[{"field": "latency_budget_ms", "op": ">=", "value": 10.0}],
        forbid_actions=["HASH_LOCAL"],
    )
    clean_recs, clean_guard, rem = auto_remediate_records(sub_units, guard=ConstraintGuard(rules=[bad_rule]))
    assert rem["rows_before"] == 3
    assert rem["rows_after"] == 2
    assert rem["pooled_jobs_count"] == 1
    assert rem["demoted_rules"] == ["demote_me"]
    assert all("rule_demote_me_matched" in r["state"] for r in clean_recs)

    summary = auditor.audit(clean_recs, config={"decision_unit": "job"}, guard=clean_guard, bare_pipeline=True)
    assert summary["passed"] is True


def test_refusal_5_uncollapsed_equivalence_classes_and_one_line_fix():
    records = _clean_records(4)
    for r in records:
        r["candidates"] = ["HASH_LOCAL", "HASH_LOCAL_COPY", "BROADCAST_READ"]
        r["candidate_features"]["HASH_LOCAL"]["embedding_vec"] = [0.0, 0.0, 1.0]
        r["candidate_features"]["HASH_LOCAL_COPY"] = {
            "embedding_vec": [0.005, 0.0, 0.9999875],
            "uncontended_share": 1.0,
            "skew_score": 0.3,
            "contention_count": 0,
            "headroom_margin": 8.0,
            "equivalence_key": "STRAT_HASH_LOCAL",
            "candidate_source": "strategy_proposer",
        }
        r["candidate_features"]["HASH_LOCAL"]["equivalence_key"] = "STRAT_HASH_LOCAL"
        r["candidate_features"]["BROADCAST_READ"]["embedding_vec"] = [1.0, 0.0, 0.0]

    auditor = CascadePreflightAuditor()
    with pytest.raises(PreflightRefusalError) as exc:
        auditor.audit(records, config={"decision_unit": "job"})
    assert any(v.code == "UNCOLLAPSED_EQUIVALENCE_CLASSES" for v in exc.value.violations)

    collapsed = collapse_equivalent_candidates(records)
    summary = auditor.audit(collapsed, config={"decision_unit": "job"})
    assert summary["passed"] is True
    assert all("HASH_LOCAL_COPY" not in r["candidates"] for r in collapsed)


def test_refusal_6_tiny_dev_margin_overfitting_and_committee_gate():
    records = _clean_records(8)  # 4 groups < 15
    auditor = CascadePreflightAuditor(min_dev_groups_for_tuning=15)

    with pytest.raises(PreflightRefusalError) as exc:
        auditor.audit(
            records,
            config={"decision_unit": "job", "threshold_tuning_mode": "grid_search"},
        )
    assert any(v.code == "TINY_DEV_MARGIN_OVERFITTING" for v in exc.value.violations)

    gate = CommitteeDisagreementGate(
        {
            "workload_context": lambda st, legal: "HASH_LOCAL" if st["uncontended"] else "BROADCAST_READ",
            "graph_metrics": lambda st, legal: "HASH_LOCAL" if st["skew"] < 30.0 else "BROADCAST_READ",
        }
    )
    agree = gate.predict({"uncontended": True, "skew": 0.0}, ["HASH_LOCAL", "BROADCAST_READ"])
    assert agree["abstained"] is False
    assert agree["action"] == "HASH_LOCAL"
    assert agree["escalate"] is False

    disagree = gate.predict({"uncontended": True, "skew": 90.0}, ["HASH_LOCAL", "BROADCAST_READ"])
    assert disagree["abstained"] is True
    assert disagree["escalate"] is True
    assert disagree["reason"] == "committee_disagreement"


def test_refusal_7_information_ceiling_escalation():
    records = _clean_records(4)
    auditor = CascadePreflightAuditor()
    bad_config = {
        "decision_unit": "job",
        "tiers": [
            {"name": "T1", "kind": "deterministic", "feature_set": ["latency_budget_ms", "skew_score"]},
            {
                "name": "T3",
                "kind": "frontier_text",
                "feature_set": ["latency_budget_ms", "skew_score"],
                "has_deterministic_verifier": False,
                "has_per_candidate_spatial_patch": False,
                "has_top2_human_assist": False,
            },
        ],
    }
    with pytest.raises(PreflightRefusalError) as exc:
        auditor.audit(records, config=bad_config)
    assert any(v.code == "INFORMATION_CEILING_ESCALATION" for v in exc.value.violations)


def test_refusal_8_candidate_source_leakage_and_missing_source():
    records = _clean_records(4)
    records[1]["candidate_features"]["BROADCAST_READ"]["candidate_source"] = "human_authored"
    auditor = CascadePreflightAuditor()

    with pytest.raises(PreflightRefusalError) as exc:
        auditor.audit(records, config={"decision_unit": "job"}, bare_pipeline=True)
    assert any(v.code == "CANDIDATE_SOURCE_LEAKAGE" for v in exc.value.violations)

    missing_src = _clean_records(4)
    del missing_src[0]["candidate_features"]["HASH_LOCAL"]["candidate_source"]
    with pytest.raises(PreflightRefusalError) as exc_miss:
        auditor.audit(missing_src, config={"decision_unit": "job"}, bare_pipeline=True)
    assert any(v.code == "CANDIDATE_SOURCE_LEAKAGE" for v in exc_miss.value.violations)


def test_inline_candidate_dicts_extraction_collapse_and_refusals():
    records = [
        {
            "case_id": f"go-{i}",
            "group_id": f"fam-{i // 2}",
            "job_id": f"job-{i}",
            "target": "HASH_LOCAL" if i % 2 == 0 else "BROADCAST_READ",
            "state": {"latency_budget_ms": 12.0 + i},
            "input_provenance": {
                "grouping_source": "subgoal_grouper",
                "stripped_human_stages": True,
                "stripped_human_hints": True,
                "upstream_source": "strategy_proposer",
                "eval_join_key": "node_fingerprint",
            },
            "candidates": [
                {
                    "id": "HASH_LOCAL",
                    "uncontended_share": 1.0 if i % 2 == 0 else 0.1,
                    "skew_score": 0.0,
                    "contention_count": 0 if i % 2 == 0 else 1,
                    "embedding_vec": [0.0, 0.0, 1.0],
                    "equivalence_key": "STRAT_HASH_LOCAL",
                    "candidate_source": "strategy_proposer",
                },
                {
                    "id": "HASH_LOCAL_ALIAS",
                    "uncontended_share": 1.0 if i % 2 == 0 else 0.1,
                    "skew_score": 0.2,
                    "contention_count": 0 if i % 2 == 0 else 1,
                    "embedding_vec": [0.004, 0.0, 0.999992],
                    "equivalence_key": "STRAT_HASH_LOCAL",
                    "candidate_source": "strategy_proposer",
                },
                {
                    "id": "BROADCAST_READ",
                    "uncontended_share": 0.1 if i % 2 == 0 else 1.0,
                    "skew_score": 90.0,
                    "contention_count": 1 if i % 2 == 0 else 0,
                    "embedding_vec": [1.0, 0.0, 0.0],
                    "equivalence_key": "STRAT_BROADCAST_READ",
                    "candidate_source": "strategy_proposer",
                },
            ],
        }
        for i in range(4)
    ]

    auditor = CascadePreflightAuditor()
    with pytest.raises(PreflightRefusalError) as exc_eq:
        auditor.audit(records, config={"decision_unit": "job"}, bare_pipeline=True)
    assert any(v.code == "UNCOLLAPSED_EQUIVALENCE_CLASSES" for v in exc_eq.value.violations)

    collapsed = collapse_equivalent_candidates(records)
    summary = auditor.audit(collapsed, config={"decision_unit": "job"}, bare_pipeline=True)
    assert summary["passed"] is True
    assert summary["per_candidate_varying_features"] >= 3
    assert all(
        "HASH_LOCAL_ALIAS" not in [c["id"] if isinstance(c, dict) else c for c in r["candidates"]]
        for r in collapsed
    )

    leaked = copy.deepcopy(collapsed)
    leaked[0]["candidates"][0]["candidate_source"] = "human_authored"
    with pytest.raises(PreflightRefusalError) as exc_src:
        auditor.audit(leaked, config={"decision_unit": "job"}, bare_pipeline=True)
    assert any(v.code == "CANDIDATE_SOURCE_LEAKAGE" for v in exc_src.value.violations)


def test_refusal_9_bare_pipeline_snapshot_leakage_trap_d():
    auditor = CascadePreflightAuditor()
    base = _clean_records(4)

    # Missing input_provenance in --bare-pipeline mode MUST fail closed
    missing_prov = copy.deepcopy(base)
    del missing_prov[0]["input_provenance"]
    with pytest.raises(PreflightRefusalError) as exc_miss:
        auditor.audit(missing_prov, config={"decision_unit": "job"}, bare_pipeline=True)
    assert any(v.code == "BARE_PIPELINE_SNAPSHOT_LEAKAGE" for v in exc_miss.value.violations)

    # Explicit snapshot leakage violations
    bad_prov = copy.deepcopy(base)
    bad_prov[0]["input_provenance"] = {
        "grouping_source": "human_snapshot",
        "stripped_human_stages": False,
        "stripped_human_hints": False,
        "upstream_source": "human_snapshot",
        "eval_join_key": "job_id",
    }
    with pytest.raises(PreflightRefusalError) as exc_prov:
        auditor.audit(bad_prov, config={"decision_unit": "job"}, bare_pipeline=True)
    trap_d = [v for v in exc_prov.value.violations if v.code == "BARE_PIPELINE_SNAPSHOT_LEAKAGE"]
    assert len(trap_d) == 1
    assert len(trap_d[0].culprit["provenance_issues"]) == 5

    # allow_oracle_ablation=True permits upstream_source='human_snapshot' when everything else is hermetic
    ablation_ok = copy.deepcopy(base)
    ablation_ok[0]["input_provenance"] = {
        "grouping_source": "subgoal_grouper",
        "stripped_human_stages": True,
        "stripped_human_hints": True,
        "upstream_source": "human_snapshot",
        "eval_join_key": "node_fingerprint",
    }
    ablation_summary = auditor.audit(
        ablation_ok,
        config={"decision_unit": "job", "allow_oracle_ablation": True},
        bare_pipeline=True,
    )
    assert ablation_summary["passed"] is True

    # Statistical Jaccard Canary: >= 80% unverified exact 1.0 boundary matches across multi-stage workloads
    canary_records = []
    for i in range(5):
        rec = copy.deepcopy(base[i % len(base)])
        rec["case_id"] = f"wl-{i}"
        rec["workload_id"] = f"wl-{i}"
        rec["job_id"] = f"job-{i}"
        rec["auto_node_ids"] = [[f"w{i}_n1", f"w{i}_n2"], [f"w{i}_n3"]]
        rec["human_stage_node_sets"] = [[f"w{i}_n1", f"w{i}_n2"], [f"w{i}_n3"]]
        canary_records.append(rec)

    with pytest.raises(PreflightRefusalError) as exc_canary:
        auditor.audit(canary_records, config={"decision_unit": "job"}, bare_pipeline=True)
    assert any(v.code == "BARE_PIPELINE_SNAPSHOT_LEAKAGE" for v in exc_canary.value.violations)

    verified_summary = auditor.audit(
        canary_records,
        config={"decision_unit": "job", "grouping_verified_from_raw_graph": True},
        bare_pipeline=True,
    )
    assert verified_summary["passed"] is True


def test_preflight_cli_exit_codes_and_write_sanitized(tmp_path):
    clean = _clean_records(4)
    clean_path = tmp_path / "clean.jsonl"
    clean_path.write_text("\n".join(json.dumps(r) for r in clean) + "\n", encoding="utf-8")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"decision_unit": "job"}), encoding="utf-8")

    ok = subprocess.run(
        [sys.executable, "-m", "workshop.preflight", str(clean_path), "--config", str(cfg_path), "--bare-pipeline"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0
    assert "PREFLIGHT PASS" in ok.stdout

    # --write-sanitized pools multi-row job_id records and produces a passing file
    dirty = [
        {**copy.deepcopy(clean[0]), "case_id": "sub-1", "job_id": "job-dup"},
        {**copy.deepcopy(clean[0]), "case_id": "sub-2", "job_id": "job-dup"},
        copy.deepcopy(clean[1]),
    ]
    dirty_path = tmp_path / "dirty.json"
    dirty_path.write_text(json.dumps(dirty), encoding="utf-8")
    sanitized_path = tmp_path / "sanitized.jsonl"
    san = subprocess.run(
        [
            sys.executable,
            "-m",
            "workshop.preflight",
            str(dirty_path),
            "--config",
            str(cfg_path),
            "--bare-pipeline",
            "--write-sanitized",
            str(sanitized_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert san.returncode == 0
    assert "SANITIZED WRITTEN" in san.stdout
    assert "PREFLIGHT PASS" in san.stdout
    assert sanitized_path.exists()

    bad = copy.deepcopy(clean)
    bad[0]["candidate_features"]["HASH_LOCAL"]["is_human_override_hint"] = True
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")

    refused = subprocess.run(
        [sys.executable, "-m", "workshop.preflight", str(bad_path), "--config", str(cfg_path), "--bare-pipeline"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 1
    assert "CANDIDATE_SOURCE_LEAKAGE" in refused.stderr

    self_test = subprocess.run(
        [sys.executable, "-m", "workshop.preflight", "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert self_test.returncode == 0
    assert "PREFLIGHT SELF-TEST PASS" in self_test.stdout
