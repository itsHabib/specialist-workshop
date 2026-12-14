"""Run with python3 -m experiments.sequence_visibility. All shared-note histories are synthetic."""

from __future__ import annotations

from collections.abc import Sequence

from workshop.sequence_visibility import (
    HistoryObservation,
    audit_caller_history_visibility,
    compress_consecutive_runs,
)

SHARED_NOTE_HISTORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("note_revisit_a", ("A", "B", "A")),
    ("note_handoff_b", ("A", "A", "B")),
)


def _editor_counts(steps: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for editor in steps:
        counts[editor] = counts.get(editor, 0) + 1
    return {editor: counts[editor] for editor in sorted(counts)}


def build_lossy_static_observations() -> list[HistoryObservation]:
    """Regime 1: count-only caller with static per-editor notification choices."""
    observations: list[HistoryObservation] = []
    for history_id, steps in SHARED_NOTE_HISTORIES:
        last_editor = steps[-1]
        observations.append(
            HistoryObservation(
                history_id=history_id,
                ordered_steps=steps,
                caller_visible={"counts": _editor_counts(steps)},
                acceptable_choices={
                    "notify_A": last_editor == "A",
                    "notify_B": last_editor == "B",
                },
            )
        )
    return observations


def build_state_carrying_observations() -> list[HistoryObservation]:
    """Regime 2: caller carries last_editor alongside edit counts, separating the two histories."""
    observations: list[HistoryObservation] = []
    for history_id, steps in SHARED_NOTE_HISTORIES:
        last_editor = steps[-1]
        observations.append(
            HistoryObservation(
                history_id=history_id,
                ordered_steps=steps,
                caller_visible={
                    "counts": _editor_counts(steps),
                    "last_editor": last_editor,
                },
                acceptable_choices={
                    "notify_A": last_editor == "A",
                    "notify_B": last_editor == "B",
                },
            )
        )
    return observations


def build_dynamic_bound_observations() -> list[HistoryObservation]:
    """Regime 3: count-only caller with a dynamic notify_last_editor choice that resolves locally."""
    observations: list[HistoryObservation] = []
    for history_id, steps in SHARED_NOTE_HISTORIES:
        last_editor = steps[-1]
        observations.append(
            HistoryObservation(
                history_id=history_id,
                ordered_steps=steps,
                caller_visible={"counts": _editor_counts(steps)},
                acceptable_choices={
                    "notify_A": last_editor == "A",
                    "notify_B": last_editor == "B",
                    "notify_last_editor": True,
                },
                resolved_ok={"notify_last_editor": True},
            )
        )
    return observations


def build_dynamic_unbound_observations() -> list[HistoryObservation]:
    """Regime 4: dynamic notify_last_editor label emitted without a working local action binding."""
    observations: list[HistoryObservation] = []
    for history_id, steps in SHARED_NOTE_HISTORIES:
        last_editor = steps[-1]
        observations.append(
            HistoryObservation(
                history_id=history_id,
                ordered_steps=steps,
                caller_visible={"counts": _editor_counts(steps)},
                acceptable_choices={
                    "notify_A": last_editor == "A",
                    "notify_B": last_editor == "B",
                    "notify_last_editor": True,
                },
                resolved_ok={"notify_last_editor": False},
            )
        )
    return observations


def run() -> dict[str, object]:
    """Compare all 4 caller-visibility and action-binding regimes on A -> B -> A vs A -> A -> B."""
    revisit_steps = SHARED_NOTE_HISTORIES[0][1]
    handoff_steps = SHARED_NOTE_HISTORIES[1][1]
    return {
        "run_compression": {
            "A_B_A": compress_consecutive_runs(revisit_steps),
            "A_A_B": compress_consecutive_runs(handoff_steps),
        },
        "shared_counts": _editor_counts(revisit_steps),
        "regimes": {
            "lossy_static_choices": audit_caller_history_visibility(
                build_lossy_static_observations()
            ),
            "state_carrying_caller": audit_caller_history_visibility(
                build_state_carrying_observations()
            ),
            "dynamic_bound_choice": audit_caller_history_visibility(
                build_dynamic_bound_observations()
            ),
            "dynamic_unbound_choice": audit_caller_history_visibility(
                build_dynamic_unbound_observations()
            ),
        },
    }


if __name__ == "__main__":
    report = run()
    comp = report["run_compression"]  # type: ignore[assignment]
    aba = comp["A_B_A"]  # type: ignore[index]
    aab = comp["A_A_B"]  # type: ignore[index]
    print("Shared-note editor notification sequence-visibility benchmark")
    print(
        f"  A -> B -> A: runs={aba['runs']}, has_revisit={aba['has_revisit']}, "
        f"revisited={aba['revisited_options']}, counts={report['shared_counts']}"
    )
    print(
        f"  A -> A -> B: runs={aab['runs']}, has_revisit={aab['has_revisit']}, "
        f"revisited={aab['revisited_options']}, counts={report['shared_counts']}"
    )
    print()
    print(
        "regime                    groups  collapsed  diagnoses                                 executable_choices"
    )
    regimes = report["regimes"]  # type: ignore[assignment]
    for name, audit in regimes.items():  # type: ignore[union-attr]
        active_diag = {k: v for k, v in audit["by_diagnosis"].items() if v > 0}
        choices = [g["common_executable_choices"] for g in audit["groups"]]
        print(
            f"{name:24} {audit['caller_groups']:7} {audit['collapsed_history_groups']:10}  "
            f"{str(active_diag):40}  {choices}"
        )
