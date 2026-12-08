"""Static Hoare-triple producer-consumer handoff contract verification for multi-stage plans."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence


CODE_TRIGGER_STARVATION_NOOP = "TRIGGER_STARVATION_NOOP"
CODE_DOMAIN_ENVELOPE_EXCEEDED = "DOMAIN_ENVELOPE_EXCEEDED"
CODE_SAFETY_MINIMUM_INTRUSION = "SAFETY_MINIMUM_INTRUSION"


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _non_negative_float(value: Any, name: str) -> float:
    fval = _finite_float(value, name)
    if fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fval!r}")
    return fval


class HandoffContractError(ValueError):
    """Raised when fail-closed multi-stage handoff contract verification finds violations."""


@dataclass(frozen=True)
class StageContractSpec:
    """Declarative pre/post-condition specification for one execution stage in a DAG plan."""

    stage_id: str
    residual_output: float | None = None
    activation_minimum: float | None = None
    max_emitted_skew: float | None = None
    max_accepted_skew: float | None = None
    target_lower_bound: float | None = None
    safety_minimum: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stage_id, str) or not self.stage_id.strip():
            raise ValueError("stage_id must be a non-empty string")
        object.__setattr__(self, "stage_id", self.stage_id.strip())
        if self.residual_output is not None:
            object.__setattr__(
                self,
                "residual_output",
                _non_negative_float(self.residual_output, f"stage[{self.stage_id!r}].residual_output"),
            )
        if self.activation_minimum is not None:
            object.__setattr__(
                self,
                "activation_minimum",
                _non_negative_float(self.activation_minimum, f"stage[{self.stage_id!r}].activation_minimum"),
            )
        if self.max_emitted_skew is not None:
            object.__setattr__(
                self,
                "max_emitted_skew",
                _non_negative_float(self.max_emitted_skew, f"stage[{self.stage_id!r}].max_emitted_skew"),
            )
        if self.max_accepted_skew is not None:
            object.__setattr__(
                self,
                "max_accepted_skew",
                _non_negative_float(self.max_accepted_skew, f"stage[{self.stage_id!r}].max_accepted_skew"),
            )
        if self.target_lower_bound is not None:
            object.__setattr__(
                self,
                "target_lower_bound",
                _finite_float(self.target_lower_bound, f"stage[{self.stage_id!r}].target_lower_bound"),
            )
        if self.safety_minimum is not None:
            object.__setattr__(
                self,
                "safety_minimum",
                _finite_float(self.safety_minimum, f"stage[{self.stage_id!r}].safety_minimum"),
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_stage_spec(raw: StageContractSpec | Mapping[str, Any], fallback_id: str | None = None) -> StageContractSpec:
    if isinstance(raw, StageContractSpec):
        if fallback_id is not None and raw.stage_id != fallback_id:
            raise ValueError(f"stage key {fallback_id!r} disagrees with StageContractSpec.stage_id {raw.stage_id!r}")
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(f"stage specification must be a StageContractSpec or Mapping, got {type(raw).__name__}")
    raw_sid = raw.get("stage_id") or raw.get("op_id") or raw.get("id") or fallback_id
    sid = "" if raw_sid is None else str(raw_sid).strip()
    if not sid:
        raise ValueError("stage specification is missing a non-empty 'stage_id'")
    if fallback_id is not None and sid != fallback_id:
        raise ValueError(f"stage mapping key {fallback_id!r} disagrees with inner stage_id {sid!r}")
    return StageContractSpec(
        stage_id=sid,
        residual_output=raw.get("residual_output"),
        activation_minimum=raw.get("activation_minimum"),
        max_emitted_skew=raw.get("max_emitted_skew"),
        max_accepted_skew=raw.get("max_accepted_skew"),
        target_lower_bound=raw.get("target_lower_bound"),
        safety_minimum=raw.get("safety_minimum"),
    )


def _normalize_stages(
    stages: Sequence[StageContractSpec | Mapping[str, Any]] | Mapping[str, StageContractSpec | Mapping[str, Any]],
) -> tuple[list[StageContractSpec], dict[str, StageContractSpec]]:
    if not stages:
        raise ValueError("stages must be non-empty")

    ordered: list[StageContractSpec] = []
    by_id: dict[str, StageContractSpec] = {}

    if isinstance(stages, Mapping):
        for raw_key, raw_val in stages.items():
            key_str = "" if raw_key is None else str(raw_key).strip()
            if not key_str:
                raise ValueError("stage mapping keys must be non-empty strings")
            spec = _normalize_stage_spec(raw_val, fallback_id=key_str)
            ordered.append(spec)
            by_id[spec.stage_id] = spec
    elif isinstance(stages, Sequence) and not isinstance(stages, (str, bytes)):
        for raw_val in stages:
            spec = _normalize_stage_spec(raw_val)
            if spec.stage_id in by_id:
                raise ValueError(f"duplicate stage_id {spec.stage_id!r}")
            ordered.append(spec)
            by_id[spec.stage_id] = spec
    else:
        raise TypeError("stages must be a non-empty Sequence or Mapping of stage specifications")

    return ordered, by_id


def _normalize_edges(
    edges: Sequence[tuple[str, str] | Mapping[str, Any]],
    stage_by_id: Mapping[str, StageContractSpec],
) -> list[tuple[str, str]]:
    if isinstance(edges, (str, bytes)) or not isinstance(edges, Sequence):
        raise TypeError("edges must be a sequence of (producer_id, consumer_id) pairs or mappings")

    clean_edges: list[tuple[str, str]] = []
    for idx, raw_edge in enumerate(edges):
        if isinstance(raw_edge, Mapping):
            u_raw = raw_edge.get("producer_id") if "producer_id" in raw_edge else raw_edge.get("from")
            v_raw = raw_edge.get("consumer_id") if "consumer_id" in raw_edge else raw_edge.get("to")
        elif isinstance(raw_edge, Sequence) and not isinstance(raw_edge, (str, bytes)) and len(raw_edge) == 2:
            u_raw, v_raw = raw_edge[0], raw_edge[1]
        else:
            raise ValueError(f"edges[{idx}] must be a 2-tuple (producer_id, consumer_id) or edge mapping")

        u_id = "" if u_raw is None else str(u_raw).strip()
        v_id = "" if v_raw is None else str(v_raw).strip()
        if u_id not in stage_by_id or v_id not in stage_by_id:
            raise ValueError(f"edges[{idx}] ({u_id!r} -> {v_id!r}) references unknown stage_id")
        if u_id == v_id:
            raise ValueError(f"edges[{idx}] has self-loop on stage {u_id!r}")
        clean_edges.append((u_id, v_id))
    return clean_edges


def verify_stage_handoff_contracts(
    stages: Sequence[StageContractSpec | Mapping[str, Any]] | Mapping[str, StageContractSpec | Mapping[str, Any]],
    edges: Sequence[tuple[str, str] | Mapping[str, Any]],
    *,
    safety_minimum: float | None = None,
    safety_margin: float = 0.0,
    fail_closed: bool = False,
) -> dict[str, Any]:
    """Verify static Hoare-triple producer-consumer handoff contracts before DAG execution.

    Detects:
    - ``TRIGGER_STARVATION_NOOP``: producer ``residual_output <= consumer activation_minimum``.
    - ``DOMAIN_ENVELOPE_EXCEEDED``: producer ``max_emitted_skew > consumer max_accepted_skew``.
    - ``SAFETY_MINIMUM_INTRUSION``: stage ``target_lower_bound < safety_minimum + safety_margin``.
    """
    global_safety_min = (
        None if safety_minimum is None else _finite_float(safety_minimum, "safety_minimum")
    )
    margin = _non_negative_float(safety_margin, "safety_margin")
    if not isinstance(fail_closed, bool):
        raise ValueError("fail_closed must be a bool")

    ordered_stages, stage_by_id = _normalize_stages(stages)
    clean_edges = _normalize_edges(edges, stage_by_id)

    violations: list[dict[str, Any]] = []
    counts_by_code = {
        CODE_TRIGGER_STARVATION_NOOP: 0,
        CODE_DOMAIN_ENVELOPE_EXCEEDED: 0,
        CODE_SAFETY_MINIMUM_INTRUSION: 0,
    }

    for u_id, v_id in clean_edges:
        producer = stage_by_id[u_id]
        consumer = stage_by_id[v_id]

        if producer.residual_output is not None and consumer.activation_minimum is not None:
            eps_u = producer.residual_output
            tau_v = consumer.activation_minimum
            if tau_v >= eps_u:
                counts_by_code[CODE_TRIGGER_STARVATION_NOOP] += 1
                violations.append(
                    {
                        "code": CODE_TRIGGER_STARVATION_NOOP,
                        "producer_id": u_id,
                        "consumer_id": v_id,
                        "residual_output": eps_u,
                        "activation_minimum": tau_v,
                        "starvation_deficit": float(tau_v - eps_u),
                        "detail": (
                            f"Producer {u_id!r} leaves residual_output={eps_u} while consumer "
                            f"{v_id!r} requires activation_minimum={tau_v} >= {eps_u}"
                        ),
                    }
                )

        if producer.max_emitted_skew is not None and consumer.max_accepted_skew is not None:
            emitted_skew = producer.max_emitted_skew
            accepted_skew = consumer.max_accepted_skew
            if emitted_skew > accepted_skew + 1e-12:
                counts_by_code[CODE_DOMAIN_ENVELOPE_EXCEEDED] += 1
                violations.append(
                    {
                        "code": CODE_DOMAIN_ENVELOPE_EXCEEDED,
                        "producer_id": u_id,
                        "consumer_id": v_id,
                        "max_emitted_skew": emitted_skew,
                        "max_accepted_skew": accepted_skew,
                        "skew_excess": float(emitted_skew - accepted_skew),
                        "detail": (
                            f"Producer {u_id!r} emits max_emitted_skew={emitted_skew} exceeding "
                            f"consumer {v_id!r} max_accepted_skew={accepted_skew}"
                        ),
                    }
                )

    for stage in ordered_stages:
        effective_min: float | None
        if global_safety_min is not None and stage.safety_minimum is not None:
            effective_min = max(global_safety_min, stage.safety_minimum)
        elif global_safety_min is not None:
            effective_min = global_safety_min
        else:
            effective_min = stage.safety_minimum

        if effective_min is not None and stage.target_lower_bound is not None:
            required_lower = effective_min + margin
            if stage.target_lower_bound < required_lower - 1e-12:
                counts_by_code[CODE_SAFETY_MINIMUM_INTRUSION] += 1
                violations.append(
                    {
                        "code": CODE_SAFETY_MINIMUM_INTRUSION,
                        "stage_id": stage.stage_id,
                        "target_lower_bound": stage.target_lower_bound,
                        "safety_minimum": effective_min,
                        "safety_margin": margin,
                        "required_lower_bound": required_lower,
                        "intrusion_depth": float(required_lower - stage.target_lower_bound),
                        "detail": (
                            f"Stage {stage.stage_id!r} target_lower_bound={stage.target_lower_bound} "
                            f"intrudes below required_lower_bound={required_lower}"
                        ),
                    }
                )

    passed = len(violations) == 0
    violation_codes = sorted({v["code"] for v in violations})

    if fail_closed and not passed:
        raise HandoffContractError(
            f"Stage handoff contract verification failed with {len(violations)} violation(s) "
            f"({', '.join(violation_codes)})"
        )

    return {
        "passed": passed,
        "stage_count": len(ordered_stages),
        "edge_count": len(clean_edges),
        "violation_count": len(violations),
        "violation_codes": violation_codes,
        "counts_by_code": counts_by_code,
        "violations": violations,
    }


def _derive_single_threshold(
    eps: float,
    *,
    ratio: float,
    min_pos: float,
) -> dict[str, Any]:
    if eps <= 0.0:
        raise ValueError(
            f"upstream_residual must be > 0 to synthesize a non-starving trigger, got {eps!r}"
        )
    scaled = eps * ratio
    if eps > min_pos:
        activation_min = max(scaled, min_pos)
        min_pos_applied = scaled < min_pos
        sub_min_residual = False
    else:
        activation_min = scaled
        min_pos_applied = False
        sub_min_residual = True

    headroom = float(eps - activation_min)
    warning_threshold = float(activation_min + 0.5 * headroom)
    return {
        "upstream_residual": eps,
        "activation_minimum": float(activation_min),
        "warning_threshold": warning_threshold,
        "strict_upper_limit": eps,
        "starvation_headroom": headroom,
        "effective_ratio": float(activation_min / eps),
        "min_positive_applied": min_pos_applied,
        "sub_minimum_residual": sub_min_residual,
    }


def derive_safe_consumer_thresholds(
    upstream_residual: float | int | Sequence[float | int] | Mapping[str, float | int],
    *,
    ratio: float = 0.25,
    min_positive: float = 1e-6,
) -> dict[str, Any]:
    """Synthesize non-starving downstream consumer activation thresholds from upstream residual(s)."""
    r_val = _finite_float(ratio, "ratio")
    if r_val <= 0.0 or r_val >= 1.0:
        raise ValueError(f"ratio must lie strictly in (0.0, 1.0), got {r_val!r}")
    min_pos = _finite_float(min_positive, "min_positive")
    if min_pos <= 0.0:
        raise ValueError(f"min_positive must be > 0, got {min_pos!r}")

    if isinstance(upstream_residual, Mapping):
        if not upstream_residual:
            raise ValueError("upstream_residual mapping must be non-empty")
        per_upstream: dict[str, dict[str, Any]] = {}
        residuals: list[float] = []
        for raw_key, raw_val in upstream_residual.items():
            sid = "" if raw_key is None else str(raw_key).strip()
            if not sid:
                raise ValueError("upstream_residual mapping keys must be non-empty strings")
            eps = _finite_float(raw_val, f"upstream_residual[{sid!r}]")
            per_upstream[sid] = _derive_single_threshold(eps, ratio=r_val, min_pos=min_pos)
            residuals.append(eps)
        governing = _derive_single_threshold(min(residuals), ratio=r_val, min_pos=min_pos)
        return {
            **governing,
            "per_upstream_thresholds": per_upstream,
        }

    if isinstance(upstream_residual, Sequence) and not isinstance(upstream_residual, (str, bytes)):
        if not upstream_residual:
            raise ValueError("upstream_residual sequence must be non-empty")
        residuals = [
            _finite_float(v, f"upstream_residual[{idx}]")
            for idx, v in enumerate(upstream_residual)
        ]
        per_list = [_derive_single_threshold(eps, ratio=r_val, min_pos=min_pos) for eps in residuals]
        governing = _derive_single_threshold(min(residuals), ratio=r_val, min_pos=min_pos)
        return {
            **governing,
            "per_upstream_thresholds": per_list,
        }

    eps_scalar = _finite_float(upstream_residual, "upstream_residual")
    return _derive_single_threshold(eps_scalar, ratio=r_val, min_pos=min_pos)


class StageHandoffContractVerifier:
    """Static verifier and trigger synthesizer for multi-stage DAG producer-consumer handoffs."""

    TRIGGER_STARVATION_NOOP = CODE_TRIGGER_STARVATION_NOOP
    DOMAIN_ENVELOPE_EXCEEDED = CODE_DOMAIN_ENVELOPE_EXCEEDED
    SAFETY_MINIMUM_INTRUSION = CODE_SAFETY_MINIMUM_INTRUSION

    verify_stage_handoff_contracts = staticmethod(verify_stage_handoff_contracts)
    derive_safe_consumer_thresholds = staticmethod(derive_safe_consumer_thresholds)


__all__ = [
    "CODE_DOMAIN_ENVELOPE_EXCEEDED",
    "CODE_SAFETY_MINIMUM_INTRUSION",
    "CODE_TRIGGER_STARVATION_NOOP",
    "HandoffContractError",
    "StageContractSpec",
    "StageHandoffContractVerifier",
    "derive_safe_consumer_thresholds",
    "verify_stage_handoff_contracts",
]
