"""Run with python3 -m experiments.shared_plan. All requests are synthetic."""

from __future__ import annotations

from workshop.shared_plan import SharedPlanCase, synthesize_shared_plan

GROUP_1_VISIBLE = {
    "service": "ingress_gateway",
    "traffic_profile": "bursty",
    "latency_cap_ms": 40,
}

GROUP_2_VISIBLE = {
    "service": "billing_ledger",
    "traffic_profile": "steady",
    "latency_cap_ms": 25,
}


def build_cases() -> list[SharedPlanCase]:
    """Build 12 synthetic multi-team service routing requests across 2 visible equivalence groups."""
    group_1_specs = (
        ("req_01", "route_east", "ew", "primary"),
        ("req_02", "route_east", "ew", "primary"),
        ("req_03", "route_west", "ew", "secondary"),
        ("req_04", "route_west", "ew", "secondary"),
        ("req_05", "route_north", "nb", "primary"),
        ("req_06", "route_north", "nb", "primary"),
        ("req_07", "route_balanced", "nb", "secondary"),
        ("req_08", "route_balanced", "nb", "secondary"),
    )

    cases: list[SharedPlanCase] = []
    for case_id, habit_pick, axis, pref in group_1_specs:
        acceptable = {
            "route_east": habit_pick == "route_east",
            "route_west": habit_pick == "route_west",
            "route_north": habit_pick == "route_north",
            "route_balanced": True,
        }
        cases.append(
            SharedPlanCase(
                case_id=case_id,
                visible=GROUP_1_VISIBLE,
                acceptable=acceptable,
                answers={"region_axis": axis, "team_preference": pref},
                historical_choice=habit_pick,
            )
        )

    group_2_specs = (
        (
            "req_09",
            "tier_isolated",
            {"tier_isolated": True, "tier_standard": False, "tier_compact": False},
            {"strict_isolation": True, "sizing_habit": "standard"},
        ),
        (
            "req_10",
            "tier_isolated",
            {"tier_isolated": True, "tier_standard": False, "tier_compact": False},
            {"strict_isolation": True, "sizing_habit": "compact"},
        ),
        (
            "req_11",
            "tier_standard",
            {"tier_isolated": False, "tier_standard": True, "tier_compact": True},
            {"strict_isolation": False, "sizing_habit": "standard"},
        ),
        (
            "req_12",
            "tier_compact",
            {"tier_isolated": False, "tier_standard": True, "tier_compact": True},
            {"strict_isolation": False, "sizing_habit": "compact"},
        ),
    )
    for case_id, habit_pick, acceptable, answers in group_2_specs:
        cases.append(
            SharedPlanCase(
                case_id=case_id,
                visible=GROUP_2_VISIBLE,
                acceptable=acceptable,
                answers=answers,
                historical_choice=habit_pick,
            )
        )

    return cases


def run() -> dict:
    """Evaluate shared acceptable plan synthesis against single-choice habit mimicry."""
    return synthesize_shared_plan(build_cases(), max_questions=3)


if __name__ == "__main__":
    report = run()
    print(
        f"Multi-team service routing benchmark: {report['cases']} requests across "
        f"{report['groups']} visible equivalence groups"
    )
    print(
        f"Zero-ask solved groups: {report['zero_ask_solved_groups']}/{report['groups']} "
        f"(habit false conflicts eliminated at k=0: {report['habit_false_conflicts_eliminated']})"
    )
    print("budget   shared_plan_wins   habit_mimicry_wins   solved_groups")
    for row in report["by_budget"]:
        sp = row["shared_plan_bound"]
        hm = row["habit_mimicry_bound"]
        sp_text = f"{sp['lower_wins']}..{sp['upper_wins']}"
        hm_text = f"{hm['lower_wins']}..{hm['upper_wins']}"
        print(
            f"{row['budget']:6} {sp_text:>18} {hm_text:>20} {row['solved_groups']:15}"
        )
    for g in report["by_group"]:
        g0_sp = g["by_budget"][0]["shared_plan_bound"]["lower_wins"]
        g0_hm = g["by_budget"][0]["habit_mimicry_bound"]["lower_wins"]
        print(
            f"Group {g['group_index']} (size={g['size']}): k=0 shared={g0_sp}/{g['size']} vs "
            f"mimicry={g0_hm}/{g['size']}; questions needed shared={g['worst_case_questions_needed']} "
            f"vs mimicry={g['habit_mimicry_questions_needed']}; "
            f"zero-ask shared_plans={g['shared_plans']}; "
            f"archived habits={g['distinct_historical_choices']}"
        )
