"""Compare a fast check and a benchmark oracle with an independent reference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any


_LAYERS = ("fast_guard", "simulator_oracle", "physical_reality_guard")
_TAGS = ("fast_reason", "sim_reason", "physical_reason", "sim_init_quirk")
_BUCKETS = (
    "sim_init_quirk_only",
    "sim_blind_physical_hazard",
    "fast_guard_false_pass",
    "fast_guard_over_conservative",
)


@dataclass(frozen=True)
class VerifierAlignmentReport:
    row_count: int
    group_count: int
    pass_rates: dict[str, float]
    pairwise_agreement_rates: dict[str, float]
    truth_table: dict[str, int]
    buckets: dict[str, dict[str, Any]]
    verdict: str
    benchmark_parity_gate: str = "sim_compat_guard"
    production_gate: str = "physical_reality_guard"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _identifier(row: Mapping[str, Any], key: str, index: int) -> str:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).strip():
        raise ValueError(f"Row {index} needs a nonempty {key}")
    return str(value).strip()


def audit_verifier_alignment(
    records: Sequence[Mapping[str, Any]], *, max_witnesses: int = 5,
) -> VerifierAlignmentReport:
    """Count overlapping discrepancies. Keys use fast, simulator, reference bit order.

    The quirk bucket identifies a pattern to investigate. The observations alone
    cannot establish why the simulator disagreed.
    """
    if not records:
        raise ValueError("Provide at least one verifier observation")
    if isinstance(max_witnesses, bool) or not isinstance(max_witnesses, int) or max_witnesses < 0:
        raise ValueError("max_witnesses must be a nonnegative integer")
    table = {f"{i:03b}": 0 for i in range(8)}
    groups: set[str] = set()
    bucket_groups: dict[str, set[str]] = {name: set() for name in _BUCKETS}
    counts = dict.fromkeys(_BUCKETS, 0)
    witnesses: dict[str, list[dict[str, Any]]] = {name: [] for name in _BUCKETS}

    for i, row in enumerate(records):
        case = _identifier(row, "case_id", i)
        group = _identifier(row, "group_id", i)
        groups.add(group)
        for field in _LAYERS:
            if row.get(field) not in (0, 1):
                raise ValueError(f"Row {i} needs boolean or 0/1 {field}")
        fast, sim, reference = (bool(row[field]) for field in _LAYERS)
        table[f"{int(fast)}{int(sim)}{int(reference)}"] += 1
        matches = {
            "sim_init_quirk_only": fast and reference and not sim,
            "sim_blind_physical_hazard": sim and not reference,
            "fast_guard_false_pass": fast and not reference,
            "fast_guard_over_conservative": not fast and reference,
        }
        for name, hit in matches.items():
            if hit:
                counts[name] += 1
                bucket_groups[name].add(group)
                if len(witnesses[name]) < max_witnesses:
                    tags = {key: row[key] for key in _TAGS if key in row}
                    witnesses[name].append({"case_id": case, "group_id": group, **tags})

    n = len(records)
    rates = {
        layer: sum(freq for bits, freq in table.items() if bits[i] == "1") / n
        for i, layer in enumerate(_LAYERS)
    }
    agreement = {
        f"{_LAYERS[i]}_vs_{_LAYERS[j]}": sum(freq for bits, freq in table.items() if bits[i] == bits[j]) / n
        for i, j in combinations(range(3), 2)
    }
    buckets = {
        name: {
            "count": counts[name],
            "group_count": len(bucket_groups[name]),
            "sample_case_ids": [w["case_id"] for w in witnesses[name]],
            "witnesses": witnesses[name],
        }
        for name in _BUCKETS
    }
    verdict = "ALIGNED"
    if counts["sim_blind_physical_hazard"]:
        verdict = "CRITICAL_PHYSICAL_BLINDSPOT"
    elif counts["fast_guard_false_pass"]:
        verdict = "FAST_GUARD_LEAK"
    elif counts["sim_init_quirk_only"]:
        verdict = "ISOLATE_SIM_COMPAT_GUARD"
    return VerifierAlignmentReport(n, len(groups), rates, agreement, table, buckets, verdict)


def build_demo_verifier_alignment_records() -> list[dict[str, Any]]:
    """Synthetic query plans compared with a reference resource-limit check."""
    return [
        {"case_id": f"plan_{i}", "group_id": f"query_{i // 2}",
         "fast_guard": fast, "simulator_oracle": sim, "physical_reality_guard": reference, **tags}
        for i, (fast, sim, reference, tags) in enumerate((
            (1, 1, 1, {}),
            (1, 0, 1, {"sim_init_quirk": True, "sim_reason": "empty initial cache"}),
            (1, 1, 0, {"physical_reason": "memory limit exceeded"}),
            (1, 0, 0, {"fast_reason": "ignored retry cost"}),
            (0, 1, 1, {"fast_reason": "overestimated query size"}),
            (0, 0, 0, {}),
        ))
    ]
