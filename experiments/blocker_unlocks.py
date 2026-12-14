"""Run with python3 -m experiments.blocker_unlocks. All requests are synthetic."""

from __future__ import annotations

from workshop.blocker_unlocks import RequestBlockers, rank_conjunctive_unlocks


def build_requests() -> list[RequestBlockers]:
    """Build 60 synthetic onboarding requests across standard and enterprise cohorts.

    Task totals across all 60 requests equal 500 individual tasks:
    - formatting: 190 tasks (38.0%), blocks 13 graded requests, only 1 solo unlock
    - permissions: 95 tasks (19.0%), blocks 19 graded requests, 0 solo unlocks
    - translation: 95 tasks (19.0%), blocks 21 graded requests, 0 solo unlocks
    - intake: 70 tasks (14.0%), blocks 52 of 56 graded requests, 8 solo unlocks
    - archival: 50 tasks (10.0%), blocks 4 graded requests, 0 solo unlocks
    """
    specs: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []

    # Cohort: standard (30 requests: 2 covered, 2 unresolved compliance, 26 blocked)
    specs.extend(("standard", (), ()) for _ in range(2))
    specs.extend(("standard", (), ("compliance",)) for _ in range(2))
    specs.append(("standard", ("formatting",), ()))
    specs.extend(("standard", ("intake",), ()) for _ in range(4))
    specs.extend(("standard", ("intake", "permissions"), ()) for _ in range(14))
    specs.extend(("standard", ("intake", "permissions", "formatting"), ()) for _ in range(5))
    specs.extend(("standard", ("intake", "archival"), ()) for _ in range(2))

    # Cohort: enterprise (30 requests: 1 covered, 2 unresolved compliance, 27 blocked)
    specs.append(("enterprise", (), ()))
    specs.extend(("enterprise", (), ("compliance",)) for _ in range(2))
    specs.extend(("enterprise", ("intake",), ()) for _ in range(4))
    specs.extend(("enterprise", ("intake", "translation"), ()) for _ in range(14))
    specs.extend(("enterprise", ("intake", "translation", "formatting"), ()) for _ in range(7))
    specs.extend(("enterprise", ("intake", "archival"), ()) for _ in range(2))

    requests: list[RequestBlockers] = []
    for idx, (cohort, blockers, ungraded) in enumerate(specs):
        standard_idx = idx if cohort == "standard" else idx - 30
        counts = {
            "formatting": 4 if idx < 10 else 3,
            "intake": 2 if idx < 10 else 1,
            "permissions": (
                (3 if standard_idx < 25 else 0)
                if cohort == "standard"
                else (1 if standard_idx < 20 else 0)
            ),
            "translation": (
                (3 if standard_idx < 25 else 0)
                if cohort == "enterprise"
                else (1 if standard_idx < 20 else 0)
            ),
            "archival": 1 if idx < 50 else 0,
        }
        requests.append(
            RequestBlockers(
                request_id=f"req_{idx + 1:02d}",
                blockers=blockers,
                cohort=cohort,
                ungraded=ungraded,
                item_counts=counts,
            )
        )
    return requests


def run() -> dict:
    """Evaluate conjunctive capability unlocks on the 60-request synthetic sample."""
    return rank_conjunctive_unlocks(build_requests(), max_bundle_size=3, top_k=3)


if __name__ == "__main__":
    report = run()
    print(
        f"Synthetic onboarding sample: {report['requests']} requests "
        f"({report['covered_now']} covered, {report['blocked_now']} blocked, "
        f"{report['unresolved_now']} unresolved ungraded)."
    )
    print("capability     task share   solo unlocks   blocked requests")
    for row in report["by_capability"]:
        pct = 100.0 * (row["item_share"] or 0.0)
        print(
            f"{row['capability']:14} {pct:9.1f}% {row['solo_unlocks']:14} "
            f"{row['blocked_requests']:18}"
        )
    if report["share_vs_unlock_reversals"]:
        top_rev = report["share_vs_unlock_reversals"][0]
        print(
            f"Task-share reversal: {top_rev['higher_share']} holds "
            f"{100.0 * top_rev['share_a']:.1f}% of tasks ({top_rev['solo_unlocks_a']} solo unlock) "
            f"while {top_rev['higher_unlock']} holds {100.0 * top_rev['share_b']:.1f}% of tasks "
            f"yet blocks {top_rev['blocked_requests_b']} graded requests."
        )
    print("Keystones:", ", ".join(report["keystones"]))
    for cohort, summary in report["by_cohort"].items():
        best_pair = summary["best_bundles_by_size"]["2"][0]
        joined = " + ".join(best_pair["bundle"])
        print(f"Cohort {cohort:10} best pair: {joined} (+{best_pair['newly_unlocked']} unlocked)")
    print("Cohort second choice diverges:", report["cohort_second_choice_diverges"])
