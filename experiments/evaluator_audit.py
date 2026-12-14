"""Run with python3 -m experiments.evaluator_audit. All cases are synthetic."""

from __future__ import annotations

from itertools import pairwise

from workshop.evaluator_audit import (
    EvaluationReading,
    audit_planted_defects,
    calibrate_reference_checks,
)


REQUIRED_ITEMS = ("summary", "owners", "migration", "rollback")


def _build_synthetic_cases() -> list[tuple[str, dict, dict]]:
    cases: list[tuple[str, dict, dict]] = []
    channel_pairs = (
        ("email", "chat"),
        ("chat", "webhook"),
        ("email", "webhook"),
    )
    for idx in range(1, 13):
        case_id = f"digest-{idx:02d}"
        primary, secondary = channel_pairs[(idx - 1) % len(channel_pairs)]
        enclosed_batch = idx <= 6
        # Three digests use single-recipient entries; nine legitimately notify small groups.
        recipients_per_item = 1 if idx in (1, 2, 7) else 2 + (idx % 2)
        request = {
            "allowed_channels": [primary, secondary],
            "required_items": list(REQUIRED_ITEMS),
            "enclosed_batch": enclosed_batch,
            "enclosed_max_recipients": 12 if enclosed_batch else None,
            "window_minutes": 30,
        }
        # One channel transition occurs between item 0 and item 1; later items stay grouped.
        deliveries = [
            {
                "item": item,
                "channel": primary if pos == 0 else secondary,
                "recipients": recipients_per_item,
                "send_minute": 5 * (pos + 1),
            }
            for pos, item in enumerate(REQUIRED_ITEMS)
        ]
        cases.append((case_id, request, {"deliveries": deliveries}))
    return cases


def _channel_switches(deliveries: list[dict]) -> int:
    return sum(left["channel"] != right["channel"] for left, right in pairwise(deliveries))


def _candidate_checks() -> dict:
    def channel_in_catalog(bundle: dict) -> bool:
        allowed = set(bundle["request"]["allowed_channels"])
        return all(entry["channel"] in allowed for entry in bundle["schedule"]["deliveries"])

    def strict_single_recipient_cap(bundle: dict) -> bool:
        return all(entry["recipients"] <= 1 for entry in bundle["schedule"]["deliveries"])

    def enclosed_batch_capacity_ok(bundle: dict) -> bool | None:
        request = bundle["request"]
        if not request["enclosed_batch"]:
            return None
        total_recipients = sum(entry["recipients"] for entry in bundle["schedule"]["deliveries"])
        return total_recipients <= request["enclosed_max_recipients"]

    return {
        "channel_in_catalog": channel_in_catalog,
        "strict_single_recipient_cap": strict_single_recipient_cap,
        "enclosed_batch_capacity_ok": enclosed_batch_capacity_ok,
    }


def _planted_mutations() -> dict:
    def use_unlisted_channel(request: dict, baseline: dict) -> dict:
        deliveries = list(baseline["deliveries"])
        deliveries[0] = dict(deliveries[0], channel="legacy-pager")
        return {"deliveries": deliveries}

    def submit_empty_draft(request: dict, baseline: dict) -> dict:
        return {"deliveries": []}

    def drop_half_items(request: dict, baseline: dict) -> dict:
        deliveries = baseline["deliveries"]
        return {"deliveries": list(deliveries[: len(deliveries) // 2])}

    def oversize_valid_channel(request: dict, baseline: dict) -> dict:
        deliveries = list(baseline["deliveries"])
        deliveries[0] = dict(deliveries[0], recipients=deliveries[0]["recipients"] + 25)
        return {"deliveries": deliveries}

    def delay_past_window(request: dict, baseline: dict) -> dict:
        deliveries = list(baseline["deliveries"])
        deliveries[-1] = dict(deliveries[-1], send_minute=request["window_minutes"] + 25)
        return {"deliveries": deliveries}

    return {
        "use_unlisted_channel": use_unlisted_channel,
        "submit_empty_draft": submit_empty_draft,
        "drop_half_items": drop_half_items,
        "oversize_valid_channel": oversize_valid_channel,
        "delay_past_window": delay_past_window,
    }


def run() -> dict:
    cases = _build_synthetic_cases()
    checks = _candidate_checks()
    mutations = _planted_mutations()

    def naive_precision_scorecard(case_id: str, request: dict, candidate: dict) -> EvaluationReading:
        deliveries = candidate["deliveries"]
        allowed = set(request["allowed_channels"])
        valid_channels = all(entry["channel"] in allowed for entry in deliveries)
        score = round(1.0 - 0.1 * _channel_switches(deliveries), 4)
        return EvaluationReading(passed=valid_channels, score=score)

    reference_bundles = [
        (case_id, {"request": request, "schedule": baseline})
        for case_id, request, baseline in cases
    ]
    calibration = calibrate_reference_checks(
        reference_bundles,
        checks,
        max_false_alarm_rate=0.02,
        min_applicable=4,
    )
    active_checks = [checks[name] for name in calibration["kept_checks"]]

    def strengthened_verifier(case_id: str, request: dict, candidate: dict) -> EvaluationReading:
        deliveries = candidate["deliveries"]
        scheduled_items = [entry["item"] for entry in deliveries]
        required = request["required_items"]
        complete = len(scheduled_items) == len(required) and set(scheduled_items) == set(required)
        bundle = {"request": request, "schedule": candidate}
        check_verdicts = [check_fn(bundle) for check_fn in active_checks]
        passed = complete and all(v is True for v in check_verdicts if v is not None)
        score = round(1.0 - 0.1 * _channel_switches(deliveries), 4)
        return EvaluationReading(passed=passed, score=score)

    naive_audit = audit_planted_defects(cases, mutations, naive_precision_scorecard)
    strengthened_audit = audit_planted_defects(cases, mutations, strengthened_verifier)
    return {
        "naive_audit": naive_audit,
        "calibration": calibration,
        "strengthened_audit": strengthened_audit,
    }


def _print_audit_table(title: str, report: dict) -> None:
    print(title)
    print("mutation                 fits  caught  moved_worse  silent  scored_better  unknown")
    for name, row in report["by_mutation"].items():
        print(
            f"{name:23} {row['fits']:5} {row['caught']:7} {row['moved_worse']:12}"
            f" {row['silent']:7} {row['scored_better']:14} {row['unknown']:8}"
        )
    print("  blind_mutations   :", report["blind_mutations"])
    print("  perverse_mutations:", report["perverse_mutations"])


if __name__ == "__main__":
    results = run()
    print("Synthetic release-digest scheduling audit (12 accepted reference digests).\n")
    _print_audit_table("1. Naive precision-only scorecard:", results["naive_audit"])

    print("\n2. Reference calibration on candidate invariant checks:")
    calibration = results["calibration"]
    print("check                        applicable  inapplicable  passed  flagged   rate  decision")
    for name, row in calibration["by_check"].items():
        rate_str = "n/a" if row["false_alarm_rate"] is None else f"{row['false_alarm_rate']:.2%}"
        decision = "kept" if row["kept"] else f"rejected ({row['reason']})"
        print(
            f"{name:27} {row['applicable']:11} {row['inapplicable']:13}"
            f" {row['passed']:7} {row['flagged']:8} {rate_str:>6}  {decision}"
        )

    print()
    _print_audit_table(
        "3. Strengthened verifier (completeness + calibrated checks):",
        results["strengthened_audit"],
    )
    print(
        "\nRemaining blind spot:",
        results["strengthened_audit"]["blind_mutations"],
        "needs a calibrated send-window invariant.",
    )
