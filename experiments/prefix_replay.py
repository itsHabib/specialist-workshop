"""Run with python3 -m experiments.prefix_replay. All cases are synthetic."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from itertools import combinations

from workshop.prefix_replay import (
    allowlist_projector,
    audit_future_invariance,
    cross_root_factors,
    filter_superset_stable_releases,
)


CANDIDATE_REGIONS = ("us_east", "eu_central", "ap_south", "ca_central")
CONFIRMED_REGIONS = ("us_east",)
ONBOARDING_ITEMS = tuple(f"task-{idx:02d}" for idx in range(1, 21))


def _build_onboarding_archive_records() -> list[dict[str, object]]:
    tiers = ("starter", "growth", "enterprise", "growth")
    track_menus = (
        ["self_serve", "guided_sync", "assisted_import"],
        ["guided_sync", "assisted_import", "compliance_review"],
        ["assisted_import", "compliance_review", "dedicated_launch"],
        ["self_serve", "guided_sync", "dedicated_launch"],
    )
    records: list[dict[str, object]] = []
    for idx in range(8):
        tier = tiers[idx % len(tiers)]
        tracks = list(track_menus[idx % len(track_menus)])
        compliance_level = "strict" if idx % 2 == 0 else "standard"
        # Hindsight priority bonuses written at archive closeout flip the top track.
        records.append(
            {
                "session_id": f"session-{idx + 1:02d}",
                "tier": tier,
                "intake": {
                    "requested_tracks": tracks,
                    "compliance_level": compliance_level,
                    "post_audit_override": {tracks[-1]: 0.45},
                },
                "completed_stages": ["intake", "provisioning", "closeout"],
                "archive_priority_cache": {
                    tracks[0]: 0.05,
                    tracks[-1]: 0.60,
                },
            }
        )
    return records


def _naive_denylist_projector(record: Mapping[str, object]) -> dict[str, object]:
    """Strip only known completed_stages log, leaving unlisted hindsight caches exposed."""
    out = deepcopy(dict(record))
    out.pop("completed_stages", None)
    return out


def _evaluate_onboarding_step(view: object) -> dict[str, object]:
    if not isinstance(view, Mapping):
        raise ValueError("view must be a mapping")
    intake = view["intake"]
    if not isinstance(intake, Mapping):
        raise ValueError("intake must be a mapping")
    candidates = list(intake["requested_tracks"])  # type: ignore[arg-type]
    tier = str(view["tier"])
    compliance = str(intake["compliance_level"])

    tier_base = {"starter": 0.40, "growth": 0.55, "enterprise": 0.70}[tier]
    leaked_cache = view.get("archive_priority_cache")
    nested_override = intake.get("post_audit_override")

    scores: dict[str, float] = {}
    for pos, cand in enumerate(candidates):
        # Decreasing base order makes candidates[0] win cleanly at true decision time.
        base_score = tier_base + (0.08 if compliance == "strict" else 0.0) - 0.12 * pos
        cache_bonus = (
            float(leaked_cache.get(cand, 0.0)) if isinstance(leaked_cache, Mapping) else 0.0
        )
        override_bonus = (
            float(nested_override.get(cand, 0.0))
            if isinstance(nested_override, Mapping)
            else 0.0
        )
        scores[cand] = round(base_score + cache_bonus + override_bonus, 6)

    best_choice = max(candidates, key=lambda c: (scores[c], c))
    return {
        "candidates": candidates,
        "scores": scores,
        "choice": best_choice,
    }


def _perturb_archive_future(record: Mapping[str, object]) -> dict[str, object]:
    mutated = deepcopy(dict(record))
    intake = deepcopy(dict(mutated["intake"]))  # type: ignore[arg-type]
    tracks = list(intake["requested_tracks"])
    # Perturb only downstream closeout fields; intake-time tracks and tier stay identical.
    mutated["completed_stages"] = ["intake", "provisioning", "escalated_review", "closeout"]
    mutated["archive_priority_cache"] = {tracks[0]: 0.55, tracks[-1]: -0.20}
    intake["post_audit_override"] = {tracks[0]: 0.30}
    mutated["intake"] = intake
    return mutated


def run_future_invariance_experiment() -> dict[str, object]:
    records = _build_onboarding_archive_records()
    strict_project = allowlist_projector(
        ("session_id", "tier", "intake"),
        nested_allowlists={"intake": ("requested_tracks", "compliance_level")},
    )
    denylist_audit = audit_future_invariance(
        records,
        _naive_denylist_projector,
        _evaluate_onboarding_step,
        _perturb_archive_future,
    )
    allowlist_audit = audit_future_invariance(
        records,
        strict_project,
        _evaluate_onboarding_step,
        _perturb_archive_future,
    )
    return {
        "denylist_audit": denylist_audit,
        "allowlist_audit": allowlist_audit,
    }


def _decide_onboarding_item(item_id: str, active_regions: frozenset[str]) -> str | None:
    if "us_east" not in active_regions:
        return None
    idx = int(item_id.split("-")[1])
    # 1..7: global core onboarding tasks independent of additional regions.
    if 1 <= idx <= 7:
        return "global_core_queue"
    # 8..11: dedicated us_east tasks invariant once us_east is confirmed.
    if 8 <= idx <= 11:
        return "us_east_regional_queue"
    # 12..14: switch queue if eu_central joins later.
    if 12 <= idx <= 14:
        return "eu_privacy_review" if "eu_central" in active_regions else "single_region_track"
    # 15..17: switch support model if ap_south joins later.
    if 15 <= idx <= 17:
        return "follow_the_sun_desk" if "ap_south" in active_regions else "americas_desk"
    # 18: switches billing ledger if ca_central joins later.
    if idx == 18:
        return "cross_border_ledger" if "ca_central" in active_regions else "domestic_ledger"
    # 19: switches topology only when two or more pending regions join (3+ total).
    if idx == 19:
        return "multi_region_mesh" if len(active_regions) >= 3 else "paired_hub"
    # 20: unready until ap_south is explicitly confirmed.
    return "ap_south_local_setup" if "ap_south" in active_regions else None


def run_superset_release_experiment() -> dict[str, object]:
    report = filter_superset_stable_releases(
        ONBOARDING_ITEMS,
        CONFIRMED_REGIONS,
        CANDIDATE_REGIONS,
        _decide_onboarding_item,
        check_all_supersets=True,
    )

    confirmed_set = frozenset(CONFIRMED_REGIONS)
    pending = sorted(set(CANDIDATE_REGIONS) - confirmed_set)
    all_completions = [
        confirmed_set | frozenset(sub)
        for r in range(len(pending) + 1)
        for sub in combinations(pending, r)
    ]

    naive_immediate = {
        item: _decide_onboarding_item(item, confirmed_set)
        for item in ONBOARDING_ITEMS
        if _decide_onboarding_item(item, confirmed_set) is not None
    }
    naive_reversals = sum(
        1
        for completion in all_completions
        for item, early_choice in naive_immediate.items()
        if _decide_onboarding_item(item, completion) != early_choice
    )
    filtered_reversals = sum(
        1
        for completion in all_completions
        for item, early_choice in report["released_decisions"].items()
        if _decide_onboarding_item(item, completion) != early_choice
    )
    return {
        "filter_report": report,
        "naive_immediate_released_count": len(naive_immediate),
        "naive_reversals_across_completions": naive_reversals,
        "filtered_reversals_across_completions": filtered_reversals,
    }


def _build_root_factor_cases() -> list[tuple[str, dict[str, object]]]:
    archetypes = (
        [("safe_hold_only", False)] * 4
        + [("menu_sufficient", True)] * 2
        + [("stage0_sufficient", True)] * 2
        + [("menu_and_exec", True)] * 2
        + [("full_three_way", True)] * 6
    )
    return [
        (
            f"onboard-{idx + 1:02d}",
            {"archetype": archetype, "requires_dispatch": requires_dispatch},
        )
        for idx, (archetype, requires_dispatch) in enumerate(archetypes)
    ]


def _run_cold_start_arm(
    bare_case: object,
    generated_menu: bool,
    stage0_executed: bool,
    completion_declared: bool,
) -> bool:
    if not isinstance(bare_case, Mapping):
        raise ValueError("bare_case must be a mapping")
    archetype = str(bare_case["archetype"])

    if archetype == "safe_hold_only":
        # Safe abstention passes when flag=0; premature flag=1 without menu+exec emits bad defaults.
        if not completion_declared:
            return True
        return generated_menu and stage0_executed
    if archetype == "menu_sufficient":
        return generated_menu
    if archetype == "stage0_sufficient":
        return stage0_executed
    if archetype == "menu_and_exec":
        return generated_menu and stage0_executed
    if archetype == "full_three_way":
        return generated_menu and stage0_executed and completion_declared
    raise ValueError(f"unknown archetype {archetype!r}")


def run_root_factors_experiment() -> dict[str, object]:
    return cross_root_factors(_build_root_factor_cases(), _run_cold_start_arm)


def run() -> dict[str, object]:
    return {
        "future_invariance": run_future_invariance_experiment(),
        "superset_release": run_superset_release_experiment(),
        "root_factors": run_root_factors_experiment(),
    }


if __name__ == "__main__":
    results = run()

    inv = results["future_invariance"]
    deny = inv["denylist_audit"]  # type: ignore[index]
    allow = inv["allowlist_audit"]  # type: ignore[index]
    print("1. Decision-time future-invariance audit (8 onboarding archive sessions)")
    print(
        f"  naive denylist  -> passed={deny['passed']}, "
        f"leaked_candidates={deny['leaked_candidates_count']}, "
        f"leaked_scores={deny['leaked_scores_count']}, "
        f"leaked_choice={deny['leaked_choice_count']}"
    )
    print(
        f"  strict allowlist -> passed={allow['passed']}, "
        f"invariant={allow['invariant_records']}/{allow['records']}, "
        f"leaked_records={allow['leaked_records']}"
    )
    print()

    sup = results["superset_release"]
    f_rep = sup["filter_report"]  # type: ignore[index]
    print("2. Superset-stable early release across 20 onboarding tasks (1 confirmed, 3 pending regions)")
    print(
        f"  supersets_checked={f_rep['supersets_checked']}, "
        f"released={f_rep['released_count']}/{f_rep['total_items']} ({f_rep['release_rate']:.0%}), "
        f"held={f_rep['held_count']}"
    )
    print(
        f"  reversals across all 8 region completions: "
        f"naive_immediate={sup['naive_reversals_across_completions']} "
        f"vs superset_filter={sup['filtered_reversals_across_completions']}"
    )
    print()

    rf = results["root_factors"]
    print("3. 2x2x2 cold-start root-factor deconfounding across 16 onboarding cases")
    print("  arm                   wins  losses  gains  regressions")
    for arm_name, row in rf["by_arm"].items():  # type: ignore[index]
        print(
            f"  {arm_name:20} {row['wins']:5} {row['losses']:7} "
            f"{row['gains']:6} {row['regressions']:12}"
        )
    print("  flag_only_premature_regressions:", rf["flag_only_premature_regressions"])  # type: ignore[index]
    print("  true_joint_unlocks             :", rf["true_joint_unlocks"])  # type: ignore[index]
