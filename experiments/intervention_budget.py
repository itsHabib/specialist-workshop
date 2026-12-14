"""Run with python3 -m experiments.intervention_budget. All cases are synthetic."""

from workshop.intervention_budget import (
    InterventionCase,
    ItemDecisionComparison,
    audit_disagreement_observability,
    evaluate_intervention_budget,
)

DRAFT = {"tier": "basic", "region": "east", "backup": "none", "audit_log": "off"}
FIXED_ORDER = ("tier", "audit_log", "backup", "region")

DEPLOYMENT_REQUESTS = (
    ("req_1", "team_basic_a", {"tier": "basic", "region": "east", "backup": "none", "audit_log": "off"}),
    ("req_2", "team_basic_b", {"tier": "basic", "region": "west", "backup": "none", "audit_log": "off"}),
    ("req_3", "team_standard", {"tier": "standard", "region": "east", "backup": "daily", "audit_log": "off"}),
    ("req_4", "team_standard", {"tier": "standard", "region": "east", "backup": "hourly", "audit_log": "off"}),
    ("req_5", "team_high_a", {"tier": "high", "region": "east", "backup": "none", "audit_log": "strict"}),
    ("req_6", "team_high_b", {"tier": "high", "region": "east", "backup": "none", "audit_log": "strict"}),
    ("req_7", "team_high_c", {"tier": "high", "region": "east", "backup": "none", "audit_log": "full"}),
    ("req_8", "team_high_d", {"tier": "high", "region": "east", "backup": "none", "audit_log": "full"}),
)
TARGETS = {case_id: target for case_id, _, target in DEPLOYMENT_REQUESTS}


def run_intervention_example() -> dict:
    cases = [
        InterventionCase(
            case_id=case_id,
            visible={"draft": DRAFT},
            answers=dict(target),
            group_id=group_id,
        )
        for case_id, group_id, target in DEPLOYMENT_REQUESTS
    ]

    def fixed_ask(visible, available, history):
        return next((q for q in FIXED_ORDER if q in available), None)

    def revise(visible, revealed):
        plan = dict(visible["draft"])
        plan.update(revealed)
        return plan

    def correct(case_id, plan):
        return plan == TARGETS[case_id]

    return evaluate_intervention_budget(cases, revise, fixed_ask, grade=correct, max_interventions=3)


def run_disagreement_example() -> dict:
    decisions: list[ItemDecisionComparison] = []
    for u in range(40):
        unit_id = f"req_{u:02d}"
        for idx in range(25):
            item_id = f"item_{idx:02d}"
            if idx < 3:
                # wide claims 3 extra items per request (120 total); only 9 carry labels.
                conservative = "skip"
                wide = "dispatch"
                if idx == 0 and u < 9:
                    reference = "dispatch" if u < 5 else "skip"
                else:
                    reference = None
            else:
                shared = "dispatch" if idx < 8 else "skip"
                conservative = shared
                wide = shared
                if idx == 3 or (u == 0 and idx == 4):
                    reference = shared
                else:
                    reference = None
            decisions.append(
                ItemDecisionComparison(
                    unit_id=unit_id,
                    item_id=item_id,
                    variant_a=conservative,
                    variant_b=wide,
                    reference=reference,
                )
            )
    return audit_disagreement_observability(
        decisions,
        active_choices=("dispatch",),
        holdout_units=16,
    )


def run() -> dict:
    return dict(
        intervention_budget=run_intervention_example(),
        disagreement_audit=run_disagreement_example(),
    )


if __name__ == "__main__":
    report = run()
    part_a = report["intervention_budget"]
    print("1. Categorical intervention budget on 8 deployment requests sharing one initial draft")
    print("budget   hindsight   adaptive_bound   fixed_selector   asks")
    for row in part_a["by_budget"]:
        bound = row["adaptive_tree_bound"]
        sel = row["selector"]
        bound_text = f"{bound['lower_wins']}..{bound['upper_wins']}"
        print(
            f"{row['budget']:6} {row['hindsight']['wins']:11}"
            f" {bound_text:>16} {sel['wins']:16} {sel['asks']:6}"
        )
    k2 = part_a["by_budget"][2]
    print(
        f"At budget k=2, adaptive_tree_bound reaches {k2['adaptive_tree_bound']['lower_wins']}/{part_a['cases']} "
        f"by branching on tier, while fixed non-adaptive order stalls at {k2['selector']['wins']}/{part_a['cases']}."
    )
    print("Recurring rescue motifs across >=2 groups:", part_a["recurring_motifs"])
    print()

    part_b = report["disagreement_audit"]
    print("2. Pre-holdout disagreement observability audit (conservative vs wide)")
    print(
        f"items={part_b['total_items']} across units={part_b['total_units']} "
        f"(overall label coverage={part_b['label_coverage_rate']:.1%})"
    )
    print(
        f"disagreements={part_b['disagreement_items']} "
        f"(labelled={part_b['labelled_disagreements']}, unlabelled={part_b['unlabelled_disagreements']}, "
        f"observability_rate={part_b['disagreement_observability_rate']:.3f})"
    )
    print(
        f"projected holdout labelled disagreements (holdout_units=16): "
        f"{part_b['projected_holdout_labelled_disagreements']:.1f}"
    )
    print(f"reasons={part_b['reasons']}")
    print(
        f"holdout_can_arbitrate={part_b['holdout_can_arbitrate']} -> "
        f"recommendation={part_b['recommendation']!r}"
    )
