"""Information-theoretic accuracy ceiling and dropped-field attribution across multi-stage pipelines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json
import math
from typing import Any, Mapping, Sequence

from .filter_bounds import FilterBounds, bound_filter_rejections
from .handoff_contracts import StageContractSpec, StageHandoffContractVerifier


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
        }

    def render_sankey_text(self) -> str:
        total = self.stages[0].total_cases if self.stages else 0
        lines = [
            f"Pipeline Information Ceiling Summary (target={self.target_accuracy * 100.0:.1f}%, cases={total})"
        ]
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
        best_rescue = single_field if single_field is not None else (
            self.top_field_rescues[0] if self.top_field_rescues else None
        )
        if best_rescue is not None:
            label = "Top 1-field rescue" if len(best_rescue.fields) == 1 else "Top multi-field rescue"
            lines.append(
                f"{label}: {best_rescue.fields!r} -> "
                f"{best_rescue.restored_accuracy * 100.0:.1f}% "
                f"({best_rescue.accuracy_gain * 100.0:+.1f}%, clears_target={best_rescue.clears_target})"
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

    is_positive_case: list[bool] = []
    total_positives = 0
    required_net_gain = 0
    if binary_positive_label is not None:
        is_positive_case = [binary_positive_label in acc for acc in acceptable_per_case]
        total_positives = sum(1 for flag in is_positive_case if flag)
        required_wins = int(math.ceil(target_acc * total_cases - 1e-12))
        required_net_gain = max(0, required_wins - total_positives)

    stage_rows: list[StageCeilingRow] = []
    prev_accuracy: float | None = None
    final_bucket_keys: list[str] = []
    final_lookup_table: dict[str, str] = {}

    for s_idx, s_name in enumerate(stage_order):
        bucket_keys = [_digest(case_states[s_name]) for case_states in normalized_states_per_case]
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

        filter_verdict: str | None = None
        if binary_positive_label is not None:
            bucket_counts: dict[str, tuple[int, int]] = {}
            for c_idx, b_key in enumerate(bucket_keys):
                pos_c, neg_c = bucket_counts.get(b_key, (0, 0))
                if is_positive_case[c_idx]:
                    bucket_counts[b_key] = (pos_c + 1, neg_c)
                else:
                    bucket_counts[b_key] = (pos_c, neg_c + 1)
            net_gain_groups = {
                b_key: (pos_c, neg_c - pos_c)
                for b_key, (pos_c, neg_c) in bucket_counts.items()
                if neg_c > pos_c
            }
            bounds = (
                bound_filter_rejections(net_gain_groups, max_positive_loss=max_positive_loss)
                if net_gain_groups
                else FilterBounds(0, 0)
            )
            binary_ceiling_wins = sum(max(pos_c, neg_c) for pos_c, neg_c in bucket_counts.values())
            assert total_positives + bounds.upper <= binary_ceiling_wins
            filter_verdict = bounds.verdict(required_net_gain)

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
    target_impossible = final_ceiling_accuracy + 1e-12 < target_acc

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
                1 if stage_rows[idx].attainable_accuracy + 1e-12 < target_acc else 0,
                -idx,
            ),
        )
        bottleneck_stage = stage_rows[best_idx].stage_name

    # Collect upstream fields (starting from initial intake stage) missing or altered in the final stage.
    final_stage_name = stage_order[-1]
    upstream_source_stage: dict[str, str] = {}
    for s_name in stage_order[:-1]:
        for case_states in normalized_states_per_case:
            for f_name in case_states[s_name].keys():
                upstream_source_stage.setdefault(f_name, s_name)

    candidate_fields: list[str] = []
    upstream_field_digests: dict[str, list[str]] = {}
    for f_name in sorted(upstream_source_stage.keys()):
        src_stage = upstream_source_stage[f_name]
        altered_or_missing = False
        per_case_digest: list[str] = []
        for case_states in normalized_states_per_case:
            src_map = case_states[src_stage]
            fin_map = case_states[final_stage_name]
            in_src = f_name in src_map
            in_fin = f_name in fin_map
            src_payload = [True, src_map[f_name]] if in_src else [False, None]
            per_case_digest.append(_canonical_json(src_payload))
            if in_src != in_fin:
                altered_or_missing = True
            elif in_src and _canonical_json(src_map[f_name]) != _canonical_json(fin_map[f_name]):
                altered_or_missing = True
        if altered_or_missing:
            candidate_fields.append(f_name)
            upstream_field_digests[f_name] = per_case_digest

    rescues: list[FieldRescueCandidate] = []
    best_rescue_lookup_matches = True
    max_arity = min(max_rescue_arity, len(candidate_fields))
    for arity in range(1, max_arity + 1):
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
            _, restored_wins, rescue_table = _score_buckets(aug_keys, acceptable_per_case)
            restored_acc = restored_wins / total_cases
            gain = restored_acc - final_ceiling_accuracy
            clears = restored_acc + 1e-12 >= target_acc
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
                )
            )

    rescues.sort(
        key=lambda c: (
            0 if c.clears_target else 1,
            len(c.fields),
            -round(c.restored_accuracy, 12),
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
    )


__all__ = [
    "FieldRescueCandidate",
    "PipelineCeilingReport",
    "StageCeilingRow",
    "diagnose_pipeline_ceiling",
]
