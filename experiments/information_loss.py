"""Trace a synthetic notification request with python3 -m experiments.information_loss."""

from __future__ import annotations

import argparse
from collections import Counter
import json

from workshop import SharedPlanCase, audit_information_loss


def run(*, shared_action=False):
    """The recipient must be the last editor. An optional service can resolve that role."""
    cases = []
    for i, editors in enumerate(("ABA", "BAA", "AAB")):
        last = editors[-1]
        options = {"notify A": "A", "notify B": "B"}
        if shared_action:
            options["notify last editor"] = editors[-1]
        cases.append(SharedPlanCase(
            case_id=str(i),
            visible={"editors": list(editors)},
            acceptable={name: recipient == last for name, recipient in options.items()},
            answers={"who edited last": last},
        ))

    return audit_information_loss(
        cases,
        stages={
            "summarize": lambda s: {"counts": dict(Counter(s["editors"])), "last": s["editors"][-1]},
            "send_counts": lambda s: {"counts": s["counts"]},
        },
        facts={
            "first_editor": lambda s: s["editors"][0],
            "last_editor": lambda s: s["editors"][-1],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print both full reports.")
    args = parser.parse_args()
    reports = {"direct": run(), "with_shared_action": run(shared_action=True)}
    if args.json:
        print(json.dumps(reports, indent=2, allow_nan=False))
        return
    print("Notify the last editor of a note in three synthetic histories, ABA, BAA and AAB.")
    print("The sender starts with the edit history but transmits only counts.")
    for name, report in reports.items():
        print("\n" + ("Direct recipients" if name == "direct" else "With a verified last-editor action"))
        for step in report["trace"]:
            print(f"  {step['stage']:<14} {step['groups']} distinct inputs, "
                  f"{step['verified_zero_ask']}/{report['cases']} solvable without asking")
        print("  First verified loss  ", report["first_verified_loss"] or "none")
        print("  Retain               ", ", ".join(report["minimum_facts"]) or "nothing extra")
        print("  Worst-case questions per request ", report["before"]["questions_verified"],
              "→", report["after"]["questions_verified"])


if __name__ == "__main__":
    main()
