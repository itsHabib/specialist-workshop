"""Does the order of two equally reliable signals change a binary decision?

Run from the repository root with python3 -m experiments.decision_stability.
"""

from workshop import LifecycleStageSpec, PolicyStageOutcome, evaluate_causal_lifecycle


def compare():
    # Each signal is wrong on a different tenth of the cases. No two err together.
    records = [
        {
            "id": str(i),
            "target": i % 2,
            "signals": {
                name: (i % 2) ^ int(i // 10 == group)
                for group, name in enumerate("abc")
            },
        }
        for i in range(100)
    ]

    def show(order):
        return lambda row: {key: row["signals"][key] for key in order}

    stages = [
        LifecycleStageSpec("initial", "Two signals", show("ab")),
        LifecycleStageSpec("reordered", "Same values in reverse order", show("ba"),
                           expect_unchanged=True),
        LifecycleStageSpec("additional", "A third signal arrives", show("bac")),
    ]

    def score(row, choice):
        return PolicyStageOutcome(row["id"], choice == row["target"], 1, 1,
                                  decision_key=str(choice))

    def evaluate(prefer_named):
        def choose(signals):
            if len(signals) == 3:
                return int(sum(signals.values()) >= 2)
            return signals["a"] if prefer_named else next(iter(signals.values()))

        return evaluate_causal_lifecycle(records, choose, stages, score)

    return evaluate(True), evaluate(False)


if __name__ == "__main__":
    for name, report in zip(("By name", "By position"), compare(), strict=True):
        accuracy = " -> ".join(f"{s.accuracy_rate:.0%}" for s in report.stages)
        print(f"{name}   {accuracy}   {'PASS' if report.cold_start_safe else 'FAIL'}")
        for step in report.transitions:
            print(f"  {step.to_stage}   {step.changed}/{step.record_count} changed, "
                  f"{step.regressions} regressed, {step.recoveries} recovered, "
                  f"{step.reversals} reversed")
        for warning in report.warnings:
            print(f"  {warning}")
