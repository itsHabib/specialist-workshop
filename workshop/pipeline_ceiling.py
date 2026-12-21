"""Information-theoretic accuracy ceiling and dropped-field attribution across multi-stage pipelines."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json
import math
import re
from typing import Any, Mapping, Sequence

from .filter_bounds import FilterBounds, bound_filter_rejections
from .handoff_contracts import StageContractSpec, StageHandoffContractVerifier


_ID_FIELD_TOKENS = frozenset(
    {
        "id",
        "ids",
        "uuid",
        "uuids",
        "guid",
        "guids",
        "nonce",
        "nonces",
        "reqid",
        "requestid",
        "traceid",
        "spanid",
        "caseid",
        "sessionid",
    }
)


def _is_id_field_name(field_name: str) -> bool:
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", field_name).lower()
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", camel_split) if tok]
    return any(tok in _ID_FIELD_TOKENS for tok in tokens)


def _is_high_cardinality_id_values(
    field_name: str,
    non_null_values: Sequence[Any],
    total_cases: int,
) -> bool:
    present_count = len(non_null_values)
    if total_cases < 4 or present_count < 4:
        return False
    if all(type(v) is bool for v in non_null_values):
        return False

    all_strings = all(type(v) is str for v in non_null_values)
    all_id_scalars = all(type(v) in (str, int) for v in non_null_values)
    if not all_id_scalars:
        return False

    counts = Counter(_canonical_json(v) for v in non_null_values)
    distinct_count = len(counts)
    max_bucket_count = max(counts.values())
    singleton_count = sum(1 for c in counts.values() if c == 1)
    singleton_value_share = singleton_count / distinct_count

    if _is_id_field_name(field_name):
        if distinct_count >= max(4, int(0.8 * present_count)) and singleton_value_share >= 0.75:
            return True
        if present_count >= 6 and distinct_count == present_count and max_bucket_count == 1:
            return True

    if all_strings and present_count >= 6:
        if distinct_count == present_count and max_bucket_count == 1:
            return True
        if distinct_count >= max(6, int(0.8 * present_count)) and singleton_value_share >= 0.75:
            return True

    return False


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"stage state must contain finite JSON-serializable values: {exc}") from exc


def _digest(value: Any) -> str:
    raw = _canonical_json(value)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _nonblank_str(value: Any, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class StageCeilingRow:
    """Equivalence-bucket ceiling diagnostics at a single pipeline stage."""

    stage_name: str
    distinct_buckets: int
    attainable_accuracy: float
    attainable_wins: int
    total_cases: int
    accuracy_drop_from_previous: float
    dropped_fields: tuple[str, ...]
    filter_verdict: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FieldRescueCandidate:
    """Restored final-stage accuracy when retaining a subset of upstream fields."""

    fields: tuple[str, ...]
    restored_accuracy: float
    accuracy_gain: float
    clears_target: bool
    distinct_buckets: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelineCeilingReport:
    """Multi-stage information-loss ceiling diagnosis, rescue ranking, and handoff audit."""

    stages: tuple[StageCeilingRow, ...]
    bottleneck_stage: str | None
    target_accuracy: float
    final_ceiling_accuracy: float
    target_mathematically_impossible: bool
    top_field_rescues: tuple[FieldRescueCandidate, ...]
    handoff_violations: tuple[dict[str, Any], ...]
    lookup_table_reaches_ceiling: bool
    quarantined_fields: tuple[str, ...] = ()
    verdict: str = ""

    def __post_init__(self) -> None:
        if not self.verdict:
            default_verdict = (
                "impossible" if self.target_mathematically_impossible else "attainable"
            )
            object.__setattr__(self, "verdict", default_verdict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stages": [row.to_dict() for row in self.stages],
            "bottleneck_stage": self.bottleneck_stage,
            "target_accuracy": self.target_accuracy,
            "final_ceiling_accuracy": self.final_ceiling_accuracy,
            "target_mathematically_impossible": self.target_mathematically_impossible,
            "top_field_rescues": [cand.to_dict() for cand in self.top_field_rescues],
            "handoff_violations": [dict(v) for v in self.handoff_violations],
            "lookup_table_reaches_ceiling": self.lookup_table_reaches_ceiling,
            "quarantined_fields": list(self.quarantined_fields),
            "verdict": self.verdict,
        }

    def format_text(self) -> str:
        return self.render_sankey_text()

    def render_sankey_text(self) -> str:
        total = self.stages[0].total_cases if self.stages else 0
        lines = [
            f"Pipeline Information Ceiling Summary (target={self.target_accuracy * 100.0:.1f}%, cases={total})"
        ]
        if self.quarantined_fields:
            lines.append(
                "Quarantined high-cardinality ID fields (excluded from ceiling memorization): "
                f"[{', '.join(self.quarantined_fields)}]"
            )
        for idx, row in enumerate(self.stages):
            drop_str = (
                "0.0%"
                if abs(row.accuracy_drop_from_previous) <= 1e-12
                else f"{-row.accuracy_drop_from_previous * 100.0:+.1f}%"
            )
            parts = [
                f"  [{idx}] {row.stage_name}:",
                f"buckets={row.distinct_buckets}",
                f"| ceiling={row.attainable_accuracy * 100.0:.1f}% ({row.attainable_wins}/{row.total_cases})",
                f"| delta={drop_str}",
            ]
            if row.dropped_fields:
                parts.append(f"| dropped=[{', '.join(row.dropped_fields)}]")
            if row.filter_verdict is not None:
                parts.append(f"| filter={row.filter_verdict}")
            if self.bottleneck_stage == row.stage_name:
                parts.append("<-- BOTTLENECK")
            lines.append(" ".join(parts))

        if self.verdict == "impossible_filter_bounds":
            lines.append(
                f"Verdict: IMPOSSIBLE (filter bounds) at final stage "
                f"(unconstrained ceiling {self.final_ceiling_accuracy * 100.0:.1f}% >= "
                f"target {self.target_accuracy * 100.0:.1f}%, filter=impossible; "
                f"lookup_table_reaches_ceiling={self.lookup_table_reaches_ceiling})"
            )
        elif self.verdict == "unresolved_filter_bounds":
            lines.append(
                f"Verdict: UNRESOLVED (filter bounds) at final stage "
                f"(ceiling {self.final_ceiling_accuracy * 100.0:.1f}% >= "
                f"target {self.target_accuracy * 100.0:.1f}%, filter=unresolved; "
                f"lookup_table_reaches_ceiling={self.lookup_table_reaches_ceiling})"
            )
        else:
            verdict_word = "IMPOSSIBLE" if self.target_mathematically_impossible else "ATTAINABLE"
            cmp_op = "<" if self.target_mathematically_impossible else ">="
            lines.append(
                f"Verdict: {verdict_word} at final stage "
                f"(ceiling {self.final_ceiling_accuracy * 100.0:.1f}% {cmp_op} "
                f"target {self.target_accuracy * 100.0:.1f}%; "
                f"lookup_table_reaches_ceiling={self.lookup_table_reaches_ceiling})"
            )

        if self.bottleneck_stage is not None:
            b_row = next((r for r in self.stages if r.stage_name == self.bottleneck_stage), None)
            if b_row is not None:
                lines.append(
                    f"Bottleneck culprit: {self.bottleneck_stage} "
                    f"(-{b_row.accuracy_drop_from_previous * 100.0:.1f}% ceiling loss)"
                )
        else:
            lines.append("Bottleneck culprit: none")

        single_field = next((c for c in self.top_field_rescues if len(c.fields) == 1), None)
        clearing_rescue = next((c for c in self.top_field_rescues if c.clears_target), None)
        best_overall = self.top_field_rescues[0] if self.top_field_rescues else None

        if single_field is not None:
            lines.append(
                f"Top 1-field rescue: {single_field.fields!r} -> "
                f"{single_field.restored_accuracy * 100.0:.1f}% "
                f"({single_field.accuracy_gain * 100.0:+.1f}%, clears_target={single_field.clears_target})"
            )
            if not single_field.clears_target:
                if clearing_rescue is not None and len(clearing_rescue.fields) > 1:
                    lines.append(
                        f"Minimal target-clearing rescue ({len(clearing_rescue.fields)}-field): "
                        f"{clearing_rescue.fields!r} -> "
                        f"{clearing_rescue.restored_accuracy * 100.0:.1f}% "
                        f"({clearing_rescue.accuracy_gain * 100.0:+.1f}%, clears_target={clearing_rescue.clears_target})"
                    )
                elif (
                    best_overall is not None
                    and len(best_overall.fields) > 1
                    and best_overall.restored_accuracy > single_field.restored_accuracy + 1e-12
                ):
                    lines.append(
                        f"Top multi-field rescue ({len(best_overall.fields)}-field): "
                        f"{best_overall.fields!r} -> "
                        f"{best_overall.restored_accuracy * 100.0:.1f}% "
                        f"({best_overall.accuracy_gain * 100.0:+.1f}%, clears_target={best_overall.clears_target})"
                    )
        elif best_overall is not None:
            lines.append(
                f"Top multi-field rescue: {best_overall.fields!r} -> "
                f"{best_overall.restored_accuracy * 100.0:.1f}% "
                f"({best_overall.accuracy_gain * 100.0:+.1f}%, clears_target={best_overall.clears_target})"
            )
        else:
            lines.append("Top 1-field rescue: none")

        if self.handoff_violations:
            codes = sorted({str(v.get("code", "")) for v in self.handoff_violations})
            lines.append(
                f"Handoff contract violations: {len(self.handoff_violations)} ({', '.join(codes)})"
            )
        return "\n".join(lines)


def _extract_acceptable_actions(record: Mapping[str, Any], index: int) -> frozenset[str]:
    has_target = "target_action" in record and record["target_action"] is not None
    has_acceptable = "acceptable_actions" in record and record["acceptable_actions"] is not None

    if not has_target and not has_acceptable:
        raise ValueError(
            f"records[{index}] must provide 'target_action' or non-empty 'acceptable_actions'"
        )

    actions: set[str] = set()
    target_val: str | None = None
    if has_target:
        target_val = _nonblank_str(record["target_action"], f"records[{index}]['target_action']")
        actions.add(target_val)

    if has_acceptable:
        raw_acc = record["acceptable_actions"]
        if isinstance(raw_acc, (str, bytes)) or not isinstance(raw_acc, (Sequence, set, frozenset)):
            raise ValueError(
                f"records[{index}]['acceptable_actions'] must be a sequence or set of action strings"
            )
        acc_set = {
            _nonblank_str(item, f"records[{index}]['acceptable_actions']")
            for item in raw_acc
        }
        if not acc_set:
            raise ValueError(f"records[{index}]['acceptable_actions'] must be non-empty")
        if target_val is not None and target_val not in acc_set:
            raise ValueError(
                f"records[{index}]['target_action'] {target_val!r} is absent from 'acceptable_actions'"
            )
        actions = acc_set

    return frozenset(actions)


def _score_buckets(
    bucket_keys: Sequence[str],
    acceptable_per_case: Sequence[frozenset[str]],
) -> tuple[int, int, dict[str, str]]:
    """Compute distinct bucket count, exact max attainable wins, and an optimal plurality lookup table."""
    buckets: dict[str, list[int]] = {}
    for idx, key in enumerate(bucket_keys):
        buckets.setdefault(key, []).append(idx)

    total_wins = 0
    lookup_table: dict[str, str] = {}
    for b_key, member_indices in buckets.items():
        action_counts: dict[str, int] = {}
        for idx in member_indices:
            for act in acceptable_per_case[idx]:
                action_counts[act] = action_counts.get(act, 0) + 1
        best_action, best_wins = min(
            action_counts.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
        total_wins += best_wins
        lookup_table[b_key] = best_action

    return len(buckets), total_wins, lookup_table


def _coerce_contract_spec(raw: Any, label: str) -> StageContractSpec:
    if isinstance(raw, StageContractSpec):
        return raw
    if isinstance(raw, Mapping):
        sid = raw.get("stage_id") or raw.get("op_id") or raw.get("id")
        sid_clean = _nonblank_str(sid, f"{label}.stage_id")
        return StageContractSpec(
            stage_id=sid_clean,
            residual_output=raw.get("residual_output"),
            activation_minimum=raw.get("activation_minimum"),
            max_emitted_skew=raw.get("max_emitted_skew"),
            max_accepted_skew=raw.get("max_accepted_skew"),
            target_lower_bound=raw.get("target_lower_bound"),
            safety_minimum=raw.get("safety_minimum"),
        )
    raise TypeError(f"{label} must be a StageContractSpec or Mapping, got {type(raw).__name__}")


def _merge_contract_specs(existing: StageContractSpec, incoming: StageContractSpec) -> StageContractSpec:
    fields = (
        "residual_output",
        "activation_minimum",
        "max_emitted_skew",
        "max_accepted_skew",
        "target_lower_bound",
        "safety_minimum",
    )
    merged: dict[str, Any] = {"stage_id": existing.stage_id}
    for f_name in fields:
        old_v = getattr(existing, f_name)
        new_v = getattr(incoming, f_name)
        if old_v is not None and new_v is not None and abs(old_v - new_v) > 1e-12:
            raise ValueError(
                f"conflicting {f_name} values ({old_v} vs {new_v}) for stage {existing.stage_id!r}"
            )
        merged[f_name] = old_v if old_v is not None else new_v
    return StageContractSpec(**merged)


def _evaluate_handoff_edges(handoff_edges: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    if isinstance(handoff_edges, (str, bytes)) or not isinstance(handoff_edges, Sequence):
        raise TypeError("handoff_edges must be a sequence of (producer_spec, consumer_spec) pairs")
    if not handoff_edges:
        return ()

    stages_by_id: dict[str, StageContractSpec] = {}
    ordered_stage_ids: list[str] = []
    edge_pairs: list[tuple[str, str]] = []

    for idx, item in enumerate(handoff_edges):
        if isinstance(item, Mapping):
            u_raw = item.get("producer") if "producer" in item else item.get("from")
            v_raw = item.get("consumer") if "consumer" in item else item.get("to")
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2:
            u_raw, v_raw = item[0], item[1]
        else:
            raise ValueError(
                f"handoff_edges[{idx}] must be a (producer_spec, consumer_spec) pair or edge mapping"
            )

        u_spec = _coerce_contract_spec(u_raw, f"handoff_edges[{idx}][0]")
        v_spec = _coerce_contract_spec(v_raw, f"handoff_edges[{idx}][1]")

        for spec in (u_spec, v_spec):
            if spec.stage_id not in stages_by_id:
                stages_by_id[spec.stage_id] = spec
                ordered_stage_ids.append(spec.stage_id)
            else:
                stages_by_id[spec.stage_id] = _merge_contract_specs(stages_by_id[spec.stage_id], spec)

        edge_pairs.append((u_spec.stage_id, v_spec.stage_id))

    ordered_specs = [stages_by_id[sid] for sid in ordered_stage_ids]
    result = StageHandoffContractVerifier.verify_stage_handoff_contracts(
        ordered_specs,
        edge_pairs,
        fail_closed=False,
    )
    return tuple(result["violations"])


def diagnose_pipeline_ceiling(
    records: Sequence[Mapping[str, Any]],
    *,
    target_accuracy: float = 0.95,
    binary_positive_label: str | None = None,
    max_positive_loss: int = 0,
    handoff_edges: Sequence[tuple[Any, Any]] = (),
    max_rescue_arity: int = 2,
    quarantine_high_cardinality_ids: bool = True,
    max_rescue_combinations: int = 5_000,
) -> PipelineCeilingReport:
    """Compute exact equivalence-bucket accuracy ceilings and single/multi-field rescues across stages."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence) or not records:
        raise ValueError("records must be a non-empty sequence of mappings")
    if type(target_accuracy) is bool or not isinstance(target_accuracy, (int, float)):
        raise ValueError("target_accuracy must be a finite float in (0.0, 1.0]")
    target_acc = float(target_accuracy)
    if not math.isfinite(target_acc) or target_acc <= 0.0 or target_acc > 1.0:
        raise ValueError("target_accuracy must lie in (0.0, 1.0]")
    if binary_positive_label is not None:
        _nonblank_str(binary_positive_label, "binary_positive_label")
    if type(max_positive_loss) is not int or max_positive_loss < 0:
        raise ValueError("max_positive_loss must be a nonnegative integer")
    if type(max_rescue_arity) is not int or max_rescue_arity < 1:
        raise ValueError("max_rescue_arity must be a positive integer")
    if type(quarantine_high_cardinality_ids) is not bool:
        raise ValueError("quarantine_high_cardinality_ids must be a bool")
    if type(max_rescue_combinations) is not int or max_rescue_combinations < 1:
        raise ValueError("max_rescue_combinations must be a positive integer")

    handoff_violations = _evaluate_handoff_edges(handoff_edges)

    stage_order: tuple[str, ...] | None = None
    acceptable_per_case: list[frozenset[str]] = []
    normalized_states_per_case: list[dict[str, Mapping[str, Any]]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise TypeError(f"records[{idx}] must be a Mapping, got {type(rec).__name__}")
        raw_stages = rec.get("stage_states")
        if not isinstance(raw_stages, Mapping) or not raw_stages:
            raise ValueError(f"records[{idx}]['stage_states'] must be a non-empty ordered Mapping")

        this_order = tuple(
            _nonblank_str(s_name, f"records[{idx}]['stage_states'] key")
            for s_name in raw_stages.keys()
        )
        if stage_order is None:
            stage_order = this_order
        elif this_order != stage_order:
            raise ValueError(
                f"records[{idx}]['stage_states'] keys {this_order!r} disagree with expected order {stage_order!r}"
            )

        per_stage: dict[str, Mapping[str, Any]] = {}
        for s_name in stage_order:
            s_val = raw_stages[s_name]
            if not isinstance(s_val, Mapping):
                raise ValueError(
                    f"records[{idx}]['stage_states'][{s_name!r}] must be a Mapping, got {type(s_val).__name__}"
                )
            for f_key in s_val.keys():
                _nonblank_str(f_key, f"records[{idx}]['stage_states'][{s_name!r}] field key")
            per_stage[s_name] = s_val

        normalized_states_per_case.append(per_stage)
        acceptable_per_case.append(_extract_acceptable_actions(rec, idx))

    assert stage_order is not None
    total_cases = len(records)

    quarantined_stage_fields: set[tuple[str, str]] = set()
    quarantined_fields_list: list[str] = []
    if quarantine_high_cardinality_ids and total_cases >= 4:
        all_field_names = sorted(
            {
                f_name
                for s_name in stage_order
                for case_states in normalized_states_per_case
                for f_name in case_states[s_name].keys()
            }
        )
        for f_name in all_field_names:
            stages_carrying: list[str] = []
            stages_quarantined: list[str] = []
            for s_name in stage_order:
                if not any(f_name in cs[s_name] for cs in normalized_states_per_case):
                    continue
                stages_carrying.append(s_name)
                non_null_vals = [
                    cs[s_name][f_name]
                    for cs in normalized_states_per_case
                    if f_name in cs[s_name] and cs[s_name][f_name] is not None
                ]
                if _is_high_cardinality_id_values(f_name, non_null_vals, total_cases):
                    quarantined_stage_fields.add((s_name, f_name))
                    stages_quarantined.append(s_name)
            if stages_quarantined:
                if len(stages_quarantined) == len(stages_carrying):
                    quarantined_fields_list.append(f_name)
                else:
                    for s_name in stages_quarantined:
                        quarantined_fields_list.append(f"{s_name}.{f_name}")

    is_positive_case: list[bool] = []
    total_positives = 0
    required_net_gain = 0
    if binary_positive_label is not None:
        is_positive_case = [binary_positive_label in acc for acc in acceptable_per_case]
        total_positives = sum(1 for flag in is_positive_case if flag)
        required_wins = int(math.ceil(target_acc * total_cases - 1e-12))
        required_net_gain = max(0, required_wins - total_positives)

    def _compute_filter_verdict(b_keys: Sequence[str], unconstrained_wins: int) -> str | None:
        if binary_positive_label is None:
            return None
        pos_by_bucket: dict[str, int] = {}
        non_pos_wins_by_bucket: dict[str, dict[str, int]] = {}
        for c_idx, b_key in enumerate(b_keys):
            pos_by_bucket.setdefault(b_key, 0)
            lbl_counts = non_pos_wins_by_bucket.setdefault(b_key, {})
            if is_positive_case[c_idx]:
                pos_by_bucket[b_key] += 1
            for lbl in acceptable_per_case[c_idx]:
                if lbl != binary_positive_label:
                    lbl_counts[lbl] = lbl_counts.get(lbl, 0) + 1
        net_groups: dict[str, tuple[int, int]] = {}
        for b_key, pos_c in pos_by_bucket.items():
            best_non_pos = max(non_pos_wins_by_bucket[b_key].values(), default=0)
            if best_non_pos > pos_c:
                net_groups[b_key] = (pos_c, best_non_pos - pos_c)
        f_bounds = (
            bound_filter_rejections(net_groups, max_positive_loss=max_positive_loss)
            if net_groups
            else FilterBounds(0, 0)
        )
        assert total_positives + f_bounds.upper <= unconstrained_wins
        return f_bounds.verdict(required_net_gain)

    stage_rows: list[StageCeilingRow] = []
    prev_accuracy: float | None = None
    final_bucket_keys: list[str] = []
    final_lookup_table: dict[str, str] = {}

    for s_idx, s_name in enumerate(stage_order):
        bucket_keys = [
            _digest(
                {
                    k: v
                    for k, v in case_states[s_name].items()
                    if (s_name, k) not in quarantined_stage_fields
                }
            )
            for case_states in normalized_states_per_case
        ]
        distinct_buckets, attainable_wins, lookup_table = _score_buckets(
            bucket_keys,
            acceptable_per_case,
        )
        attainable_accuracy = attainable_wins / total_cases
        drop = 0.0 if prev_accuracy is None else (prev_accuracy - attainable_accuracy)
        prev_accuracy = attainable_accuracy

        if s_idx == 0:
            dropped_fields: tuple[str, ...] = ()
        else:
            prev_s = stage_order[s_idx - 1]
            dropped_set = {
                f_name
                for case_states in normalized_states_per_case
                for f_name in case_states[prev_s].keys()
                if f_name not in case_states[s_name]
            }
            dropped_fields = tuple(sorted(dropped_set))

        filter_verdict = _compute_filter_verdict(bucket_keys, attainable_wins)

        stage_rows.append(
            StageCeilingRow(
                stage_name=s_name,
                distinct_buckets=distinct_buckets,
                attainable_accuracy=attainable_accuracy,
                attainable_wins=attainable_wins,
                total_cases=total_cases,
                accuracy_drop_from_previous=drop,
                dropped_fields=dropped_fields,
                filter_verdict=filter_verdict,
            )
        )
        if s_idx == len(stage_order) - 1:
            final_bucket_keys = bucket_keys
            final_lookup_table = lookup_table

    final_row = stage_rows[-1]
    final_ceiling_accuracy = final_row.attainable_accuracy
    ceiling_below_target = final_ceiling_accuracy + 1e-12 < target_acc
    if ceiling_below_target:
        verdict = "impossible"
        target_impossible = True
    elif final_row.filter_verdict == "impossible":
        verdict = "impossible_filter_bounds"
        target_impossible = True
    elif final_row.filter_verdict == "unresolved":
        verdict = "unresolved_filter_bounds"
        target_impossible = False
    else:
        verdict = "attainable"
        target_impossible = False

    # Identify bottleneck stage: largest positive drop, breaking ties by earliest stage dropping below target.
    positive_drop_indices = [
        idx
        for idx, row in enumerate(stage_rows)
        if row.accuracy_drop_from_previous > 1e-12
    ]
    bottleneck_stage: str | None = None
    if positive_drop_indices:
        best_idx = max(
            positive_drop_indices,
            key=lambda idx: (
                round(stage_rows[idx].accuracy_drop_from_previous, 12),
                1
                if (
                    stage_rows[idx].attainable_accuracy + 1e-12 < target_acc
                    or stage_rows[idx].filter_verdict == "impossible"
                )
                else 0,
                -idx,
            ),
        )
        bottleneck_stage = stage_rows[best_idx].stage_name
    elif final_row.filter_verdict == "impossible":
        for idx in range(1, len(stage_rows)):
            if stage_rows[idx].filter_verdict == "impossible" and stage_rows[idx - 1].filter_verdict != "impossible":
                bottleneck_stage = stage_rows[idx].stage_name
                break

    # Collect upstream field versions missing or altered in the final stage (deduplicating identical stage vectors).
    final_stage_name = stage_order[-1]
    upstream_field_names = sorted(
        {
            f_name
            for s_name in stage_order[:-1]
            for case_states in normalized_states_per_case
            for f_name in case_states[s_name].keys()
        }
    )

    candidate_fields: list[str] = []
    upstream_field_digests: dict[str, list[str]] = {}
    for f_name in upstream_field_names:
        distinct_versions: dict[tuple[str, ...], str] = {}
        fin_quarantined = (final_stage_name, f_name) in quarantined_stage_fields
        for s_name in stage_order[:-1]:
            if (s_name, f_name) in quarantined_stage_fields:
                continue
            if not any(f_name in cs[s_name] for cs in normalized_states_per_case):
                continue
            altered_or_missing = False
            per_case_digest: list[str] = []
            for case_states in normalized_states_per_case:
                src_map = case_states[s_name]
                fin_map = case_states[final_stage_name]
                in_src = f_name in src_map
                in_fin = (not fin_quarantined) and (f_name in fin_map)
                src_payload = [True, src_map[f_name]] if in_src else [False, None]
                per_case_digest.append(_canonical_json(src_payload))
                if in_src != in_fin:
                    altered_or_missing = True
                elif in_src and _canonical_json(src_map[f_name]) != _canonical_json(fin_map[f_name]):
                    altered_or_missing = True
            if altered_or_missing:
                digest_tuple = tuple(per_case_digest)
                distinct_versions.setdefault(digest_tuple, s_name)

        if len(distinct_versions) == 1:
            only_vec = next(iter(distinct_versions.keys()))
            candidate_fields.append(f_name)
            upstream_field_digests[f_name] = list(only_vec)
        elif len(distinct_versions) > 1:
            reserved_names = {
                k
                for cs in normalized_states_per_case
                for st_name in stage_order
                for k in cs[st_name].keys()
            }
            for vec, src_stage in distinct_versions.items():
                qual_key = f"{src_stage}.{f_name}"
                if qual_key in reserved_names or qual_key in upstream_field_digests:
                    qual_key = f"{src_stage}::{f_name}"
                    suffix_idx = 2
                    while qual_key in reserved_names or qual_key in upstream_field_digests:
                        qual_key = f"{src_stage}::{f_name}#{suffix_idx}"
                        suffix_idx += 1
                candidate_fields.append(qual_key)
                upstream_field_digests[qual_key] = list(vec)

    if len(candidate_fields) > max_rescue_combinations:
        raise ValueError(
            f"candidate field count {len(candidate_fields)} exceeds max_rescue_combinations={max_rescue_combinations}"
        )

    rescues: list[FieldRescueCandidate] = []
    best_rescue_lookup_matches = True
    max_arity = min(max_rescue_arity, len(candidate_fields))
    evaluated_combinations = 0
    for arity in range(1, max_arity + 1):
        arity_count = math.comb(len(candidate_fields), arity)
        if evaluated_combinations + arity_count > max_rescue_combinations:
            break
        evaluated_combinations += arity_count
        for subset in combinations(candidate_fields, arity):
            aug_keys = [
                hashlib.sha256(
                    (
                        final_bucket_keys[c_idx]
                        + "|"
                        + "|".join(upstream_field_digests[f][c_idx] for f in subset)
                    ).encode("utf-8")
                ).hexdigest()
                for c_idx in range(total_cases)
            ]
            distinct_aug_buckets, restored_wins, rescue_table = _score_buckets(aug_keys, acceptable_per_case)
            restored_acc = restored_wins / total_cases
            gain = restored_acc - final_ceiling_accuracy
            aug_filter_verdict = _compute_filter_verdict(aug_keys, restored_wins)
            clears = (
                restored_acc + 1e-12 >= target_acc
                and aug_filter_verdict in (None, "attainable_in_sample")
            )
            replay_wins = sum(
                1
                for c_idx, b_key in enumerate(aug_keys)
                if rescue_table[b_key] in acceptable_per_case[c_idx]
            )
            if replay_wins != restored_wins:
                best_rescue_lookup_matches = False
            rescues.append(
                FieldRescueCandidate(
                    fields=subset,
                    restored_accuracy=restored_acc,
                    accuracy_gain=gain,
                    clears_target=clears,
                    distinct_buckets=distinct_aug_buckets,
                )
            )

    rescues.sort(
        key=lambda c: (
            0 if c.clears_target else 1,
            len(c.fields) if c.clears_target else -round(c.restored_accuracy, 12),
            -round(c.restored_accuracy, 12) if c.clears_target else len(c.fields),
            c.distinct_buckets,
            c.fields,
        )
    )

    # Constructively verify the empirical plurality lookup table achieves the exact in-sample ceiling.
    final_replay_wins = sum(
        1
        for c_idx, b_key in enumerate(final_bucket_keys)
        if final_lookup_table[b_key] in acceptable_per_case[c_idx]
    )
    lookup_reaches_ceiling = (
        final_replay_wins == final_row.attainable_wins and best_rescue_lookup_matches
    )

    return PipelineCeilingReport(
        stages=tuple(stage_rows),
        bottleneck_stage=bottleneck_stage,
        target_accuracy=target_acc,
        final_ceiling_accuracy=final_ceiling_accuracy,
        target_mathematically_impossible=target_impossible,
        top_field_rescues=tuple(rescues),
        handoff_violations=handoff_violations,
        lookup_table_reaches_ceiling=lookup_reaches_ceiling,
        quarantined_fields=tuple(quarantined_fields_list),
        verdict=verdict,
    )


__all__ = [
    "FieldRescueCandidate",
    "PipelineCeilingReport",
    "StageCeilingRow",
    "diagnose_pipeline_ceiling",
]
