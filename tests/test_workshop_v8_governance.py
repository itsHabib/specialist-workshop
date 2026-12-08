"""Comprehensive governance, leak-prevention, and < 50 KB edge parity tests for Workshop 8.0.

Covers:
1. ``workshop.clean_draft_quarantine`` (``PrimumNonNocereDraftFilter``, ``partition_human_draft``)
2. ``workshop.sealed_hash_ledger`` (``CryptographicModuloGroupSealer``, receipts & disclosures)
3. ``workshop.habit_tiebreaker`` (``FeasibilityFirstCohortTieBreaker`` + .py / .mjs / C99 .h parity)
4. Strict domain-neutrality verification across all 4 owned files and compiled edge artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import pytest

from tests.test_domain_neutrality import (
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.clean_draft_quarantine import (
    DraftPartitionReport,
    DraftStepCandidate,
    PrimumNonNocereDraftFilter,
    StepGateCheck,
    partition_human_draft,
)
from workshop.habit_tiebreaker import (
    MAX_HABIT_EDGE_BYTES,
    CatalogAssetSpec,
    FeasibilityFirstCohortTieBreaker,
    WorkloadRoutingRequest,
    compile_habit_tiebreaker_edge,
    verify_habit_tiebreaker_parity,
)
from workshop.sealed_hash_ledger import (
    GENESIS_CHAIN_SHA256,
    CryptographicModuloGroupSealer,
    DuplicateUnsealError,
    PreSealDisclosure,
    SealedGroupAccessError,
    UnsealReceipt,
)


REPO_ROOT = Path(__file__).resolve().parent.parent

OWNED_V8_GOVERNANCE_FILES: tuple[str, ...] = (
    "workshop/clean_draft_quarantine.py",
    "workshop/sealed_hash_ledger.py",
    "workshop/habit_tiebreaker.py",
    "tests/test_workshop_v8_governance.py",
)


# ---------------------------------------------------------------------------
# 1. PrimumNonNocereDraftFilter & partition_human_draft Tests
# ---------------------------------------------------------------------------


def _make_56_step_migration_draft() -> tuple[list[DraftStepCandidate], dict[str, StepGateCheck]]:
    """Construct a 56-step database migration runbook draft (10 clean, 46 failing or noop)."""
    steps: list[DraftStepCandidate] = []
    gates: dict[str, StepGateCheck] = {}

    # 10 verified clean steps clearing all 4 deterministic gates
    for idx in range(10):
        sid = f"mig_clean_{idx:02d}"
        steps.append(
            DraftStepCandidate(
                step_id=sid,
                action_label=f"backfill_partition_index_{idx:02d}",
                score=0.95 - 0.01 * idx,
                requires_minor_edit=(idx < 2),
            )
        )
        gates[sid] = StepGateCheck(
            readback_ok=True,
            handoff_ok=True,
            feasibility_ok=True,
            non_empty_dry_run_ok=True,
        )

    # 46 defective steps across empty dry-run noops, readback mismatches, handoff & feasibility faults
    for idx in range(46):
        sid = f"mig_defective_{idx:02d}"
        if idx < 18:
            # Empty dry-run noop steps with zero feasible fallback options
            alts: tuple[DraftStepCandidate, ...] = (
                DraftStepCandidate(
                    step_id=f"{sid}_infeasible_alt",
                    action_label="noop_retry_shard",
                    score=0.80,
                    feasible=False,
                ),
            )
            chk = StepGateCheck(
                readback_ok=True,
                handoff_ok=True,
                feasibility_ok=True,
                non_empty_dry_run_ok=False,
            )
        elif idx < 30:
            # Readback mismatch steps with 3 candidate fallbacks (2 feasible, 1 infeasible)
            alts = (
                DraftStepCandidate(
                    step_id=f"{sid}_alt_low",
                    action_label="staged_replica_swap_low",
                    score=0.62,
                    feasible=True,
                ),
                DraftStepCandidate(
                    step_id=f"{sid}_alt_best",
                    action_label="staged_replica_swap_best",
                    score=0.91,
                    feasible=True,
                ),
                DraftStepCandidate(
                    step_id=f"{sid}_alt_mid",
                    action_label="staged_replica_swap_mid",
                    score=0.77,
                    feasible=True,
                ),
                DraftStepCandidate(
                    step_id=f"{sid}_alt_broken",
                    action_label="direct_unbuffered_write",
                    score=0.99,
                    feasible=False,
                ),
            )
            chk = StepGateCheck(
                readback_ok=False,
                handoff_ok=True,
                feasibility_ok=True,
                non_empty_dry_run_ok=True,
            )
        elif idx < 40:
            # Handoff + feasibility multi-gate failures with 1 feasible alternative on gate check
            alts = ()
            chk = StepGateCheck(
                readback_ok=True,
                handoff_ok=False,
                feasibility_ok=False,
                non_empty_dry_run_ok=True,
                alternatives=(
                    DraftStepCandidate(
                        step_id=f"{sid}_safe_handoff",
                        action_label="quorum_drained_rebalance",
                        score=0.84,
                        feasible=True,
                    ),
                ),
            )
        else:
            # All 4 gates failing with zero alternatives -> needs_operator_input=True
            alts = ()
            chk = StepGateCheck(
                readback_ok=False,
                handoff_ok=False,
                feasibility_ok=False,
                non_empty_dry_run_ok=False,
            )

        steps.append(
            DraftStepCandidate(
                step_id=sid,
                action_label=f"unverified_shard_mutation_{idx:02d}",
                score=0.50,
                alternatives=alts,
            )
        )
        gates[sid] = chk

    return steps, gates


def test_clean_draft_quarantine_56_step_migration_benchmark():
    steps, gates = _make_56_step_migration_draft()
    draft_filter = PrimumNonNocereDraftFilter(
        top_k_alternatives=2,
        deletion_penalty=3.0,
        edit_penalty=1.0,
        omission_penalty=1.0,
        choice_card_penalty=0.75,
    )
    assert draft_filter.strictly_reduces_burden() is True

    report = draft_filter.partition(steps, gates, omitted_step_count=2)
    assert isinstance(report, DraftPartitionReport)
    assert report.total_planned_steps == 56
    assert report.committed_count == 10
    assert report.quarantined_count == 46
    assert abs(report.clean_commit_share - (10.0 / 56.0)) < 1e-12

    # Base clean burden = 2 minor edits * 1.0 + 2 omitted steps * 1.0 = 4.0
    # Raw emission burden = 4.0 + 46 * 3.0 = 142.0
    # Quarantined draft burden = 4.0 + 46 * 0.75 = 38.5
    # Exact burden reduction = 46 * (3.0 - 0.75) = 103.5
    assert abs(report.raw_emission_burden - 142.0) < 1e-12
    assert abs(report.quarantined_draft_burden - 38.5) < 1e-12
    assert abs(report.burden_reduction - 103.5) < 1e-12
    assert abs(report.burden_reduction - draft_filter.expected_burden_reduction(46)) < 1e-12
    assert report.quarantined_draft_burden < report.raw_emission_burden
    assert report.burden_reduction_pct > 72.0

    # Without clean-edit or omitted overhead, pure 56-step draft achieves exact 75.0% reduction
    pure_steps = [
        DraftStepCandidate(
            step_id=s.step_id,
            action_label=s.action_label,
            score=s.score,
            requires_minor_edit=False,
            alternatives=s.alternatives,
        )
        for s in steps
    ]
    pure_report = partition_human_draft(pure_steps, gates, top_k_alternatives=2)
    assert abs(pure_report["raw_emission_burden"] - 138.0) < 1e-12
    assert abs(pure_report["quarantined_draft_burden"] - 34.5) < 1e-12
    assert abs(pure_report["burden_reduction"] - 103.5) < 1e-12
    assert abs(pure_report["burden_reduction_pct"] - 75.0) < 1e-12

    # Verify quarantined card details, top-k ranking, infeasible filtering, and operator flags
    cards_by_id = {c.step_id: c for c in report.quarantined_choice_cards}
    assert len(cards_by_id) == 46

    noop_card = cards_by_id["mig_defective_00"]
    assert noop_card.failed_gates == ("non_empty_dry_run_ok",)
    assert noop_card.reason_codes == ("EMPTY_NOOP_DRY_RUN",)
    assert noop_card.ranked_alternatives == ()
    assert noop_card.needs_operator_input is True

    readback_card = cards_by_id["mig_defective_20"]
    assert readback_card.failed_gates == ("readback_ok",)
    assert readback_card.reason_codes == ("READBACK_MISMATCH",)
    assert len(readback_card.ranked_alternatives) == 2
    assert readback_card.ranked_alternatives[0].step_id == "mig_defective_20_alt_best"
    assert readback_card.ranked_alternatives[1].step_id == "mig_defective_20_alt_mid"
    assert readback_card.needs_operator_input is False

    multi_card = cards_by_id["mig_defective_35"]
    assert multi_card.failed_gates == ("handoff_ok", "feasibility_ok")
    assert multi_card.reason_codes == ("HANDOFF_INVARIANT_FAILED", "INFEASIBLE_STEP")
    assert len(multi_card.ranked_alternatives) == 1
    assert multi_card.needs_operator_input is False

    # 18 noop cards + 6 all-fail cards = 24 cards needing operator input
    assert report.needs_operator_input_count == 24


def test_clean_draft_quarantine_burden_inequality_theorem_and_fail_closed_gates():
    rng = random.Random(20261208)
    for trial in range(80):
        n_steps = rng.randint(5, 35)
        steps = [
            {
                "step_id": f"s_{i}",
                "action_label": f"op_{i}",
                "requires_minor_edit": rng.random() < 0.25,
            }
            for i in range(n_steps)
        ]
        gates = {}
        for i in range(n_steps):
            if rng.random() < 0.1:
                # Deliberately omit gate check for ~10% of steps to verify fail-closed quarantine
                continue
            gates[f"s_{i}"] = {
                "readback_ok": rng.random() > 0.2,
                "handoff_ok": rng.random() > 0.2,
                "feasibility_ok": rng.random() > 0.2,
                "non_empty_dry_run_ok": rng.random() > 0.2,
            }

        choice_pen = rng.uniform(0.1, 1.5)
        del_pen = choice_pen + rng.uniform(0.05, 3.0)
        ed_pen = rng.uniform(0.2, 2.0)
        om_pen = rng.uniform(0.2, 2.0)
        omitted = rng.randint(0, 4)

        rep = partition_human_draft(
            steps,
            gates,
            deletion_penalty=del_pen,
            edit_penalty=ed_pen,
            omission_penalty=om_pen,
            choice_card_penalty=choice_pen,
            omitted_step_count=omitted,
        )
        # No step missing from `gates` may ever enter committed_clean_steps
        for clean_step in rep.committed_clean_steps:
            assert clean_step.step_id in gates
            g = gates[clean_step.step_id]
            assert all(g[k] for k in ("readback_ok", "handoff_ok", "feasibility_ok", "non_empty_dry_run_ok"))

        expected_delta = rep.quarantined_count * (del_pen - choice_pen)
        assert abs(rep.burden_reduction - expected_delta) < 1e-10, f"trial={trial}"
        if rep.quarantined_count > 0:
            assert rep.quarantined_draft_burden < rep.raw_emission_burden

    # Equal penalties -> zero reduction; inverted penalties -> negative reduction
    inverted_filter = PrimumNonNocereDraftFilter(deletion_penalty=0.5, choice_card_penalty=1.25)
    assert inverted_filter.strictly_reduces_burden() is False
    reloaded = PrimumNonNocereDraftFilter.from_dict(json.loads(json.dumps(inverted_filter.to_dict())))
    assert reloaded.deletion_penalty == 0.5
    assert reloaded.choice_card_penalty == 1.25

    inv_rep = reloaded.partition(
        [{"step_id": "x1", "action_label": "op_x1"}],
        [StepGateCheck(step_id="x1", feasibility_ok=False)],
    )
    assert abs(inv_rep.burden_reduction - (-0.75)) < 1e-12

    # Duplicate step_id and invalid penalty checks
    with pytest.raises(ValueError, match="duplicate step_id"):
        partition_human_draft([{"step_id": "dup"}, {"step_id": "dup"}], {})
    with pytest.raises(ValueError, match="deletion_penalty"):
        PrimumNonNocereDraftFilter(deletion_penalty=-0.1)


# ---------------------------------------------------------------------------
# 2. CryptographicModuloGroupSealer Tests
# ---------------------------------------------------------------------------


def test_cryptographic_group_sealer_determinism_open_guard_and_single_shot_unseal():
    salt = "workshop-v8-governance-salt-alpha"
    sealer = CryptographicModuloGroupSealer(salt=salt, modulo=5, sealed_residue=0)
    assert salt not in sealer.salt_fingerprint
    assert len(sealer.salt_fingerprint) == 16

    # Verify exact SHA-256[:8] big-endian modulo specification across 1,500 groups
    historical_records: list[dict[str, Any]] = []
    for g in range(1500):
        gid = f"tenant_cluster_{g:04d}"
        expected_bucket = (
            int.from_bytes(
                hashlib.sha256(f"{salt}:{gid}".encode("utf-8")).digest()[:8],
                "big",
            )
            % 5
        )
        assert sealer.bucket_of(gid) == expected_bucket
        assert sealer.is_sealed(gid) is (expected_bucket == 0)
        for r in range(2):
            historical_records.append({"group_id": gid, "record_id": f"{gid}_r{r}", "load": g + r})

    open_recs, sealed_recs = sealer.partition_records(historical_records)
    assert len(open_recs) + len(sealed_recs) == len(historical_records)
    sealed_share = len(sealed_recs) / len(historical_records)
    assert 0.17 <= sealed_share <= 0.23

    # Future groups arriving months later get deterministic buckets without altering historical splits
    future_gid = "future_2028_tenant_cluster_9991"
    sealer_second_instance = CryptographicModuloGroupSealer(salt=salt, modulo=5, sealed_residue=0)
    assert sealer.bucket_of(future_gid) == sealer_second_instance.bucket_of(future_gid)
    open_recs_2, sealed_recs_2 = sealer_second_instance.partition_records(historical_records)
    assert [r["record_id"] for r in open_recs] == [r["record_id"] for r in open_recs_2]
    assert [r["record_id"] for r in sealed_recs] == [r["record_id"] for r in sealed_recs_2]

    # assert_open_only succeeds on open_recs and raises SealedGroupAccessError on leaked records
    sealer.assert_open_only(open_recs)
    leaked_batch = list(open_recs[:5]) + list(sealed_recs[:3])
    expected_offenders = sorted({r["group_id"] for r in sealed_recs[:3]})
    with pytest.raises(SealedGroupAccessError) as exc_info:
        sealer.assert_open_only(leaked_batch)
    assert list(exc_info.value.offending_groups) == expected_offenders
    for gid in expected_offenders:
        assert gid in str(exc_info.value)

    # Pre-seal disclosures form a tamper-evident SHA-256 chain
    d0 = sealer.record_pre_seal_disclosure(
        description="Step-0 schema completeness check across raw stream",
        scope="row_count_and_null_audit_only",
    )
    d1 = sealer.record_pre_seal_disclosure(
        description="Catalog capacity range census prior to seal adoption",
        scope="min_max_capacity_bounds",
    )
    assert d0.prev_sha256 == GENESIS_CHAIN_SHA256
    assert d1.prev_sha256 == d0.disclosure_sha256
    assert d0.verify_integrity() is True
    assert d1.verify_integrity(expected_prev_sha256=d0.disclosure_sha256) is True
    assert sealer.verify_ledger_chain() is True

    # Tampered disclosure fails integrity check
    tampered_dict = d1.to_dict()
    tampered_dict["scope"] = "forged_scope"
    with pytest.raises(ValueError, match="integrity check failed"):
        PreSealDisclosure.from_dict(tampered_dict)

    # Passing mixed open records into unseal_once raises SealedGroupAccessError without burning budget
    with pytest.raises(SealedGroupAccessError):
        sealer.unseal_once(
            arm_id="arm_v8_candidate",
            prereg_sha256="a" * 64,
            sealed_records=leaked_batch,
            evaluator_fn=lambda rows: {"n": len(rows)},
        )
    assert sealer.unseal_count == 0

    # Valid single-shot unseal emits chained UnsealReceipt
    prereg_hash = hashlib.sha256(b"preregistered-v8-evaluation-plan").hexdigest()
    receipt = sealer.unseal_once(
        arm_id="arm_v8_primary",
        prereg_sha256=prereg_hash,
        sealed_records=sealed_recs,
        evaluator_fn=lambda rows: {
            "evaluated_rows": len(rows),
            "mean_load": sum(float(x["load"]) for x in rows) / len(rows),
        },
    )
    assert isinstance(receipt, UnsealReceipt)
    assert receipt.salt_fingerprint == sealer.salt_fingerprint
    assert receipt.prereg_sha256 == prereg_hash
    assert receipt.n_records == len(sealed_recs)
    assert receipt.n_groups == len({r["group_id"] for r in sealed_recs})
    assert receipt.metrics["evaluated_rows"] == len(sealed_recs)
    assert len(receipt.disclosures) == 2
    assert receipt.prev_receipt_sha256 == d1.disclosure_sha256
    assert receipt.verify_integrity() is True
    assert sealer.verify_ledger_chain() is True

    # Round-trip receipt serialization and tamper detection
    reloaded_receipt = UnsealReceipt.from_dict(json.loads(json.dumps(receipt.to_dict())))
    assert reloaded_receipt.receipt_sha256 == receipt.receipt_sha256
    bad_receipt_payload = receipt.to_dict()
    bad_receipt_payload["metrics"]["evaluated_rows"] = 999999
    with pytest.raises(ValueError, match="integrity check failed"):
        UnsealReceipt.from_dict(bad_receipt_payload)

    # Duplicate unseal of same arm OR second tuned arm is refused under max_unseals=1
    with pytest.raises(DuplicateUnsealError):
        sealer.unseal_once(
            arm_id="arm_v8_primary",
            prereg_sha256=prereg_hash,
            sealed_records=sealed_recs,
            evaluator_fn=lambda rows: {"n": len(rows)},
        )
    with pytest.raises(DuplicateUnsealError):
        sealer.unseal_once(
            arm_id="arm_v8_retuned_variant",
            prereg_sha256=prereg_hash,
            sealed_records=sealed_recs,
            evaluator_fn=lambda rows: {"n": len(rows)},
        )

    # Post-unseal retroactive pre-seal disclosures are also refused
    with pytest.raises(DuplicateUnsealError):
        sealer.record_pre_seal_disclosure("retroactive census", "forbidden_after_unseal")


def test_sealer_multi_arm_receipt_chaining_custom_group_key_and_validation_guards():
    sealer = CryptographicModuloGroupSealer(
        salt="multi-arm-salt-beta",
        modulo=4,
        sealed_residue=2,
        max_unseals=2,
    )
    records = [{"tenant_key": f"proj_{i:03d}", "val": i} for i in range(120)]
    open_rows, sealed_rows = sealer.partition_records(records, group_key="tenant_key")
    assert open_rows and sealed_rows
    sealer.assert_open_only(open_rows, group_key="tenant_key")
    sealer.assert_sealed_only(sealed_rows, group_key="tenant_key")

    r1 = sealer.unseal_once(
        arm_id="arm_alpha",
        prereg_sha256="sha256:alpha",
        sealed_records=sealed_rows,
        evaluator_fn=lambda rows: {"arm": 1, "count": len(rows)},
        group_key="tenant_key",
    )
    assert r1.prev_receipt_sha256 == GENESIS_CHAIN_SHA256

    # Duplicate arm_id still fails even when max_unseals=2 has remaining capacity
    with pytest.raises(DuplicateUnsealError):
        sealer.unseal_once(
            arm_id="arm_alpha",
            prereg_sha256="sha256:alpha",
            sealed_records=sealed_rows,
            evaluator_fn=lambda rows: {"arm": 1},
            group_key="tenant_key",
        )

    r2 = sealer.unseal_once(
        arm_id="arm_beta",
        prereg_sha256="sha256:beta",
        sealed_records=sealed_rows,
        evaluator_fn=lambda rows: {"arm": 2, "count": len(rows)},
        group_key="tenant_key",
    )
    assert r2.prev_receipt_sha256 == r1.receipt_sha256
    assert sealer.verify_ledger_chain() is True

    # 3rd unseal exceeds max_unseals=2
    with pytest.raises(DuplicateUnsealError):
        sealer.unseal_once(
            arm_id="arm_gamma",
            prereg_sha256="sha256:gamma",
            sealed_records=sealed_rows,
            evaluator_fn=lambda rows: {"arm": 3},
            group_key="tenant_key",
        )

    ledger = sealer.export_audit_ledger()
    assert "multi-arm-salt-beta" not in json.dumps(ledger)
    assert len(ledger["receipts"]) == 2

    # Validation guards
    with pytest.raises(ValueError, match="missing required group_key"):
        sealer.assert_open_only([{"wrong_key": "proj_001"}], group_key="tenant_key")
    with pytest.raises(ValueError, match="modulo"):
        CryptographicModuloGroupSealer(salt="s", modulo=1)
    with pytest.raises(ValueError, match="sealed_residue"):
        CryptographicModuloGroupSealer(salt="s", modulo=4, sealed_residue=4)


def test_mutant_killing_validation_guards_across_quarantine_and_tiebreaker():
    # StepGateCheck rejects non-bool values and mismatched mapping keys
    with pytest.raises(TypeError, match="bool"):
        StepGateCheck(readback_ok=1)  # type: ignore[arg-type]

    extra_chk = StepGateCheck(extra_gates={"quorum_lease_ok": False})
    assert extra_chk.passed is False
    assert extra_chk.failed_gates == ("quorum_lease_ok",)
    assert extra_chk.reason_codes == ("EXTRA_GATE_FAILED:QUORUM_LEASE_OK",)

    with pytest.raises(ValueError, match="disagrees"):
        partition_human_draft(
            [{"step_id": "s1"}],
            {"s1": StepGateCheck(step_id="s2")},
        )

    # CatalogAssetSpec NominalSize alias and string allowlist guard
    spec_default_nom = CatalogAssetSpec("pod_a", capacity=16.0, overhead_ratio=0.05, bottleneck_limit=11.0)
    assert spec_default_nom.nominal_size == 11.0
    assert spec_default_nom.NominalSize == 11.0

    spec_custom_nom = CatalogAssetSpec(
        "pod_b",
        capacity=16.0,
        overhead_ratio=0.05,
        bottleneck_limit=11.0,
        nominal_size=9.5,
    )
    assert spec_custom_nom.NominalSize == 9.5

    with pytest.raises(ValueError, match="not a string"):
        CatalogAssetSpec("pod_bad", 16.0, 0.05, 11.0, allowed_cohorts="cohort_a")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate asset_id"):
        FeasibilityFirstCohortTieBreaker([spec_default_nom, spec_default_nom])

    # Byte-budget guard on edge compilers
    tiny_model = FeasibilityFirstCohortTieBreaker([spec_default_nom, spec_custom_nom])
    for target in ("py", "mjs", "c99"):
        with pytest.raises(ValueError, match="exceeds"):
            compile_habit_tiebreaker_edge(tiny_model, target=target, max_bytes=120)


# ---------------------------------------------------------------------------
# 3. FeasibilityFirstCohortTieBreaker + < 50 KB .py / .mjs / C99 .h Parity
# ---------------------------------------------------------------------------


def _build_cluster_catalog() -> list[CatalogAssetSpec]:
    """Build an 8-tier multi-tenant cluster instance catalog spanning micro pods to jumbo pools."""
    return [
        CatalogAssetSpec("inst_micro_08", capacity=8.0, overhead_ratio=0.04, bottleneck_limit=6.0, nominal_size=6.0),
        CatalogAssetSpec("inst_tight_16", capacity=16.0, overhead_ratio=0.06, bottleneck_limit=12.0, nominal_size=12.0),
        CatalogAssetSpec("inst_compact_24", capacity=24.0, overhead_ratio=0.08, bottleneck_limit=18.0, nominal_size=18.0),
        CatalogAssetSpec("inst_mid_32", capacity=32.0, overhead_ratio=0.11, bottleneck_limit=24.0, nominal_size=24.0),
        CatalogAssetSpec("inst_balanced_48", capacity=48.0, overhead_ratio=0.14, bottleneck_limit=34.0, nominal_size=34.0),
        CatalogAssetSpec("inst_dense_64", capacity=64.0, overhead_ratio=0.17, bottleneck_limit=44.0, nominal_size=44.0),
        CatalogAssetSpec(
            "inst_heavy_96",
            capacity=96.0,
            overhead_ratio=0.22,
            bottleneck_limit=68.0,
            nominal_size=68.0,
            allowed_cohorts=("cohort_a_heavy", "cohort_b_balanced"),
        ),
        CatalogAssetSpec("inst_jumbo_128", capacity=128.0, overhead_ratio=0.28, bottleneck_limit=92.0, nominal_size=92.0),
    ]


def _generate_three_cohort_workload_records(
    catalog: list[CatalogAssetSpec],
    *,
    seed: int = 8080,
    n_groups: int = 75,
    per_group: int = 12,
) -> list[dict[str, Any]]:
    """Generate realistic multi-tenant workload routing history across 3 distinct cohorts.

    - ``cohort_a_heavy``: consolidates onto ``inst_jumbo_128`` whenever admissible (~78%), falling
      back to ``inst_dense_64`` / ``inst_mid_32`` when tight bottleneck or clearance caps apply.
    - ``cohort_b_balanced``: standardizes on mid-tier balanced containers (``inst_mid_32`` for
      demands <= 32, ``inst_dense_64`` for demands <= 64, ``inst_jumbo_128`` above 64).
    - ``cohort_c_precision``: latency-sensitive workloads selecting the tightest low-overhead
      admissible container in each demand band (``inst_micro_08``, ``inst_tight_16``,
      ``inst_compact_24``, ``inst_mid_32``, ``inst_balanced_48``, ``inst_dense_64``).
    """
    rng = random.Random(seed)
    cohorts = ("cohort_a_heavy", "cohort_b_balanced", "cohort_c_precision")
    by_id = {a.asset_id: a for a in catalog}
    probe_model = FeasibilityFirstCohortTieBreaker(
        catalog,
        cohort_max_overhead={
            "cohort_a_heavy": 0.35,
            "cohort_b_balanced": 0.30,
            "cohort_c_precision": 0.30,
        },
        default_max_overhead=0.35,
    )

    records: list[dict[str, Any]] = []
    for g in range(n_groups):
        gid = f"cluster_project_{g:03d}"
        cid = cohorts[g % 3]
        for r_idx in range(per_group):
            # Sample demand across the full catalog range, weighted toward small/medium workloads
            u = rng.random()
            if u < 0.25:
                req_cap = round(rng.uniform(3.0, 8.0), 2)
            elif u < 0.50:
                req_cap = round(rng.uniform(8.5, 16.0), 2)
            elif u < 0.72:
                req_cap = round(rng.uniform(16.5, 32.0), 2)
            elif u < 0.90:
                req_cap = round(rng.uniform(32.5, 64.0), 2)
            else:
                req_cap = round(rng.uniform(64.5, 118.0), 2)

            # 12% of requests carry tight adjacent bottleneck or opposed clearance bounds
            # so jumbo_128 is admissible on ~88%-92% of requests (matching the ~91% jumbo regime!)
            adj_cap: float | None = None
            opp_cap: float | None = None
            constraint_draw = rng.random()
            if req_cap <= 60.0 and constraint_draw < 0.07:
                adj_cap = 46.0 if req_cap > 30.0 else 26.0
            elif req_cap <= 45.0 and constraint_draw < 0.11:
                opp_cap = 46.0

            req = {
                "cohort_id": cid,
                "required_capacity": req_cap,
                "adjacent_bottleneck_cap": adj_cap,
                "opposed_clearance_cap": opp_cap,
            }
            admissible_specs, _ = probe_model.admissible_assets(req)
            admissible_ids = [a.asset_id for a in admissible_specs]
            assert admissible_ids, f"unexpected empty admissible set for {req}"

            if cid == "cohort_a_heavy":
                if req_cap <= 8.0 and "inst_dense_64" in admissible_ids:
                    chosen = "inst_dense_64"
                elif "inst_jumbo_128" in admissible_ids:
                    chosen = "inst_jumbo_128"
                elif "inst_dense_64" in admissible_ids:
                    chosen = "inst_dense_64"
                else:
                    chosen = max(admissible_ids, key=lambda aid: by_id[aid].capacity)
            elif cid == "cohort_b_balanced":
                preferred_order = (
                    "inst_mid_32",
                    "inst_dense_64",
                    "inst_jumbo_128",
                    "inst_balanced_48",
                    "inst_compact_24",
                    "inst_tight_16",
                )
                chosen = next((aid for aid in preferred_order if aid in admissible_ids), admissible_ids[0])
                # Occasional jumbo fallback on ~10% of smaller requests
                if rng.random() < 0.06 and "inst_jumbo_128" in admissible_ids:
                    chosen = "inst_jumbo_128"
            else:
                # cohort_c_precision: smallest-capacity low-overhead admissible pod
                chosen = min(
                    admissible_ids,
                    key=lambda aid: (by_id[aid].capacity, by_id[aid].overhead_ratio),
                )

            records.append(
                {
                    "group_id": gid,
                    "record_id": f"{gid}_req_{r_idx:02d}",
                    "cohort_id": cid,
                    "required_capacity": req_cap,
                    "adjacent_bottleneck_cap": adj_cap,
                    "opposed_clearance_cap": opp_cap,
                    "asset_id": chosen,
                }
            )
    return records


def test_feasibility_first_habit_tiebreaker_benchmark_sealer_integration_and_step0_audit():
    catalog = _build_cluster_catalog()
    all_records = _generate_three_cohort_workload_records(catalog, seed=8080, n_groups=120, per_group=12)

    sealer = CryptographicModuloGroupSealer(salt="v8-habit-benchmark-salt", modulo=5, sealed_residue=0)
    open_records, sealed_records = sealer.partition_records(all_records)
    assert len(open_records) >= 600
    assert len(sealed_records) >= 120

    tiebreaker = FeasibilityFirstCohortTieBreaker(
        catalog,
        cohort_max_overhead={
            "cohort_a_heavy": 0.35,
            "cohort_b_balanced": 0.30,
            "cohort_c_precision": 0.30,
        },
        default_max_overhead=0.35,
        habit_weight=1.0,
        slack_weight=0.65,
        overhead_weight=0.45,
    )

    # Step-0 admissibility audit on open records passes with 0% false veto rate
    step0_ok = tiebreaker.audit_step0_admissibility(
        open_records,
        max_false_veto_rate=0.02,
        sealer=sealer,
    )
    assert step0_ok["passed"] is True
    assert step0_ok["false_veto_count"] == 0
    assert step0_ok["false_veto_rate"] == 0.0

    # Misconfigured overly-tight catalog overhead cap is caught by Step-0 audit
    broken_model = FeasibilityFirstCohortTieBreaker(
        catalog,
        cohort_max_overhead={"cohort_a_heavy": 0.10, "cohort_b_balanced": 0.10, "cohort_c_precision": 0.10},
    )
    step0_bad = broken_model.audit_step0_admissibility(open_records, max_false_veto_rate=0.02)
    assert step0_bad["passed"] is False
    assert step0_bad["false_veto_rate"] > 0.25
    assert step0_bad["veto_breakdown"]["overhead_exceeded"] > 0

    # Attempting to fit tiebreaker on unpartitioned records with sealer raises SealedGroupAccessError
    with pytest.raises(SealedGroupAccessError):
        tiebreaker.fit(all_records, sealer=sealer)
    assert tiebreaker._is_fitted is False

    # Fit strictly on open groups, then unseal once on the held-out sealed partition
    tiebreaker.fit(open_records, sealer=sealer)
    assert tiebreaker._is_fitted is True

    receipt = sealer.unseal_once(
        arm_id="feasibility_first_cohort_tiebreaker_v8",
        prereg_sha256=hashlib.sha256(b"gate1-admissibility-plus-gate2-cohort-habit").hexdigest(),
        sealed_records=sealed_records,
        evaluator_fn=tiebreaker.evaluate_cohort_benchmark,
    )
    bench = receipt.metrics

    # 1. Zero validity compromise by construction
    assert bench["tiebreaker_validity_rate"] == 1.0
    assert bench["raw_envelope_validity_rate"] == 1.0
    assert bench["validity_loss"] == 0.0

    # 2. Unconstrained raw prior applied outside Gate 1 degrades validity severely
    assert bench["unconstrained_prior_validity_rate"] < 0.80

    # 3. Raw jumbo-default envelope spams inst_jumbo_128 on ~88%-95% of requests and clashes with Cohorts B & C
    assert bench["jumbo_pick_share_raw_envelope"] >= 0.85
    per_c = bench["per_cohort"]
    assert per_c["cohort_a_heavy"]["raw_envelope_agreement_rate"] >= 0.70
    assert per_c["cohort_b_balanced"]["raw_envelope_agreement_rate"] <= 0.40
    assert per_c["cohort_c_precision"]["raw_envelope_agreement_rate"] <= 0.25

    # 4. FeasibilityFirstCohortTieBreaker lifts precision & overall multi-cohort agreement above 85%!
    assert bench["tiebreaker_agreement_rate"] >= 0.88
    assert per_c["cohort_a_heavy"]["tiebreaker_agreement_rate"] >= 0.85
    assert per_c["cohort_b_balanced"]["tiebreaker_agreement_rate"] >= 0.85
    assert per_c["cohort_c_precision"]["tiebreaker_agreement_rate"] >= 0.88


def test_gate1_hard_opposed_clearance_vs_soft_adjacent_bottleneck_relaxation():
    catalog = _build_cluster_catalog()
    model = FeasibilityFirstCohortTieBreaker(catalog).fit(
        [
            {"cohort_id": "cohort_c_precision", "required_capacity": 12.0, "asset_id": "inst_tight_16"},
            {"cohort_id": "cohort_c_precision", "required_capacity": 40.0, "asset_id": "inst_balanced_48"},
        ]
    )

    # Case 1: required_capacity=40 -> smallest hard-admissible bottleneck_limit is 34.0 (inst_balanced_48).
    # If adjacent_bottleneck_cap=36.0, inst_balanced_48 fits strictly -> caveat=False.
    strict_dec = model.select(
        {
            "cohort_id": "cohort_c_precision",
            "required_capacity": 40.0,
            "adjacent_bottleneck_cap": 36.0,
        }
    )
    assert strict_dec.is_feasible is True
    assert strict_dec.adjacent_bottleneck_caveat is False
    assert strict_dec.selected_asset_id == "inst_balanced_48"
    assert strict_dec.reason == "OK"

    # Case 2: adjacent_bottleneck_cap=20.0 with required_capacity=40.0 -> NO asset has capacity>=40 and bottleneck<=20.
    # Gate 1 soft-relaxes adjacent_bottleneck_cap with adjacent_bottleneck_caveat=True!
    relaxed_dec = model.select(
        {
            "cohort_id": "cohort_c_precision",
            "required_capacity": 40.0,
            "adjacent_bottleneck_cap": 20.0,
        }
    )
    assert relaxed_dec.is_feasible is True
    assert relaxed_dec.adjacent_bottleneck_caveat is True
    assert relaxed_dec.reason == "OK_BOTTLENECK_CAVEAT"

    # Case 3: opposed_clearance_cap=20.0 with required_capacity=40.0 -> HARD filter, NEVER relaxed!
    blocked_dec = model.select(
        {
            "cohort_id": "cohort_c_precision",
            "required_capacity": 40.0,
            "opposed_clearance_cap": 20.0,
        }
    )
    assert blocked_dec.is_feasible is False
    assert blocked_dec.selected_asset_id is None
    assert blocked_dec.selected_index == -1
    assert blocked_dec.adjacent_bottleneck_caveat is False
    assert blocked_dec.reason == "NO_ADMISSIBLE_ASSET"

    # Case 4: allowed_cohorts blocks cohort_c_precision from inst_heavy_96
    c_admissible, _ = model.admissible_assets({"cohort_id": "cohort_c_precision", "required_capacity": 70.0})
    assert "inst_heavy_96" not in {a.asset_id for a in c_admissible}
    a_admissible, _ = model.admissible_assets({"cohort_id": "cohort_a_heavy", "required_capacity": 70.0})
    assert "inst_heavy_96" in {a.asset_id for a in a_admissible}


def test_habit_tiebreaker_edge_compilation_under_50kb_and_80_plus_vector_parity():
    catalog = _build_cluster_catalog()
    records = _generate_three_cohort_workload_records(catalog, seed=4242, n_groups=30, per_group=8)
    model = FeasibilityFirstCohortTieBreaker(
        catalog,
        cohort_max_overhead={
            "cohort_a_heavy": 0.35,
            "cohort_b_balanced": 0.29,
            "cohort_c_precision": 0.25,
        },
        default_max_overhead=0.32,
    ).fit(records)

    # JSON round-trip check
    reloaded = FeasibilityFirstCohortTieBreaker.from_dict(json.loads(json.dumps(model.to_dict())))

    # Construct 85 diverse test vectors including boundary capacities, unseen cohort, caveats, and hard vetoes
    vectors: list[dict[str, Any]] = [
        {
            "cohort_id": r["cohort_id"],
            "required_capacity": r["required_capacity"],
            "max_overhead_ratio": None,
            "adjacent_bottleneck_cap": r["adjacent_bottleneck_cap"],
            "opposed_clearance_cap": r["opposed_clearance_cap"],
        }
        for r in records[:65]
    ]
    extra_vectors = [
        # Exact band boundary edges
        {"cohort_id": "cohort_a_heavy", "required_capacity": 8.0},
        {"cohort_id": "cohort_b_balanced", "required_capacity": 16.0},
        {"cohort_id": "cohort_c_precision", "required_capacity": 24.0},
        {"cohort_id": "cohort_b_balanced", "required_capacity": 32.0},
        {"cohort_id": "cohort_c_precision", "required_capacity": 48.0},
        {"cohort_id": "cohort_a_heavy", "required_capacity": 64.0},
        {"cohort_id": "cohort_a_heavy", "required_capacity": 96.0},
        {"cohort_id": "cohort_a_heavy", "required_capacity": 128.0},
        # Unseen cohort fallback + blank cohort normalization
        {"cohort_id": "cohort_z_unseen", "required_capacity": 18.0},
        {"cohort_id": "cohort_z_unseen", "required_capacity": 52.0, "adjacent_bottleneck_cap": 40.0},
        {"cohort_id": "", "required_capacity": 11.0},
        # Soft-relaxed adjacent bottleneck caveat cases
        {"cohort_id": "cohort_c_precision", "required_capacity": 42.0, "adjacent_bottleneck_cap": 15.0},
        {"cohort_id": "cohort_a_heavy", "required_capacity": 80.0, "adjacent_bottleneck_cap": 30.0},
        # Hard-blocked infeasibility cases (capacity > max, tight opposed clearance, tight per-request overhead)
        {"cohort_id": "cohort_a_heavy", "required_capacity": 250.0},
        {"cohort_id": "cohort_b_balanced", "required_capacity": 50.0, "opposed_clearance_cap": 20.0},
        {"cohort_id": "cohort_a_heavy", "required_capacity": 20.0, "max_overhead_ratio": 0.01},
        # Tight per-request overhead override steering heavy cohort away from jumbo
        {"cohort_id": "cohort_a_heavy", "required_capacity": 20.0, "max_overhead_ratio": 0.12},
        {"cohort_id": "cohort_b_balanced", "required_capacity": 15.0, "max_overhead_ratio": 0.07},
        # Combined adjacent bottleneck + opposed clearance
        {
            "cohort_id": "cohort_a_heavy",
            "required_capacity": 28.0,
            "adjacent_bottleneck_cap": 25.0,
            "opposed_clearance_cap": 35.0,
        },
        {
            "cohort_id": "cohort_c_precision",
            "required_capacity": 5.0,
            "adjacent_bottleneck_cap": 10.0,
            "opposed_clearance_cap": 10.0,
        },
    ]
    vectors.extend(extra_vectors)
    assert len(vectors) >= 85

    for vec in vectors:
        assert reloaded.select(vec).to_dict() == model.select(vec).to_dict()

    parity = verify_habit_tiebreaker_parity(model, vectors, max_bytes=MAX_HABIT_EDGE_BYTES, score_tol=1e-12)
    assert parity["parity_ok"] is True, f"Edge parity mismatches: {parity['mismatches']}"
    assert parity["cases_tested"] == len(vectors)
    assert parity["py_bytes"] < MAX_HABIT_EDGE_BYTES
    assert parity["js_bytes"] < MAX_HABIT_EDGE_BYTES
    assert parity["c_bytes"] < MAX_HABIT_EDGE_BYTES
    assert parity["max_score_diff"] < 1e-12

    # Also verify unfitted model compiles cleanly in C99, JS, and Python (0 fitted cohorts edge case!)
    unfitted = FeasibilityFirstCohortTieBreaker(catalog[:3])
    unfitted_parity = unfitted.verify_edge_parity(vectors[:15])
    assert unfitted_parity["parity_ok"] is True
    assert len(compile_habit_tiebreaker_edge(unfitted, target="json").encode("utf-8")) < MAX_HABIT_EDGE_BYTES


# ---------------------------------------------------------------------------
# 4. Strict Domain-Neutrality Audit Across Owned Files + Compiled Edge Outputs
# ---------------------------------------------------------------------------


def test_v8_governance_modules_and_compiled_artifacts_contain_zero_forbidden_words():
    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    offenses: list[str] = []

    for rel_path in OWNED_V8_GOVERNANCE_FILES:
        full_path = REPO_ROOT / rel_path
        assert full_path.is_file(), f"expected owned file {rel_path} to exist"
        text = full_path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = strict_pattern.search(line)
            if match:
                offenses.append(f"{rel_path}:{lineno}: matched {match.group(0)!r}")

    catalog = _build_cluster_catalog()
    sample_records = _generate_three_cohort_workload_records(catalog, seed=99, n_groups=9, per_group=4)
    fitted = FeasibilityFirstCohortTieBreaker(catalog).fit(sample_records)
    for target_label, compiled_src in (
        ("exported_python_module", fitted.export_python_module()),
        ("exported_js_module", fitted.export_js_module()),
        ("exported_c99_header", fitted.export_c99_header()),
    ):
        for lineno, line in enumerate(compiled_src.splitlines(), start=1):
            match = strict_pattern.search(line)
            if match:
                offenses.append(f"{target_label}:{lineno}: matched {match.group(0)!r}")

    assert not offenses, "Strict V6/V8 domain-neutrality violated:\n" + "\n".join(offenses)
