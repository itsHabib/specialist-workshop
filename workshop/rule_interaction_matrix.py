"""Order-sensitivity, upstream starvation, and reject-cascade auditor for deterministic rule stacks."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Callable, Generic, Sequence, TypeVar

S = TypeVar("S")


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class RuleStep(Generic[S]):
    """Single deterministic rule step paired with the metric it is expected to improve."""

    name: str
    apply: Callable[[S], S]
    own_metric: Callable[[S], float]
    min_own_metric: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("RuleStep.name must be a non-empty string")
        if not callable(self.apply):
            raise TypeError("RuleStep.apply must be callable")
        if not callable(self.own_metric):
            raise TypeError("RuleStep.own_metric must be callable")
        if self.min_own_metric is not None:
            _finite(self.min_own_metric, "min_own_metric")


@dataclass(frozen=True)
class RuleInteractionFinding:
    """Detected interference between two rules or inside the full composed stack."""

    kind: str  # "starvation" | "order_asymmetry" | "cascade_noise_inflation" | "bar_regression"
    upstream_rule: str
    downstream_rule: str
    solo_score: float
    composed_score: float
    delta: float
    suggested_swap_score: float | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "upstream_rule": self.upstream_rule,
            "downstream_rule": self.downstream_rule,
            "solo_score": self.solo_score,
            "composed_score": self.composed_score,
            "delta": self.delta,
            "suggested_swap_score": self.suggested_swap_score,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class InteractionAuditReport:
    """Complete pairwise and full-stack composition audit over a rule sequence."""

    declared_order: tuple[str, ...]
    solo_scores: dict[str, float]
    full_stack_scores: dict[str, float]
    pairwise_scores: dict[tuple[str, str], dict[str, float]]
    baseline_noise: float | None
    full_stack_noise: float | None
    findings: tuple[RuleInteractionFinding, ...] = field(default_factory=tuple)
    recommended_order: tuple[str, ...] = field(default_factory=tuple)
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "declared_order": list(self.declared_order),
            "solo_scores": dict(self.solo_scores),
            "full_stack_scores": dict(self.full_stack_scores),
            "pairwise_scores": {
                f"{a}->{b}": dict(scores)
                for (a, b), scores in self.pairwise_scores.items()
            },
            "baseline_noise": self.baseline_noise,
            "full_stack_noise": self.full_stack_noise,
            "findings": [f.to_dict() for f in self.findings],
            "recommended_order": list(self.recommended_order),
            "passed": self.passed,
        }


def _apply_sequence(initial_state: S, steps: Sequence[RuleStep[S]]) -> S:
    state = copy.deepcopy(initial_state)
    for step in steps:
        state = step.apply(state)
    return state


class RuleCompositionOrderVerifier(Generic[S]):
    """Audits deterministic rule stacks for upstream starvation & reject-cascade bloat.

    Every rule is first measured alone, then in every ordered pair (r_i -> r_j),
    and finally in the full declared order. Whenever an upstream rule degrades a
    downstream rule's own metric or a pair inflates false-positive noise beyond
    the sum of solo noise deltas, the audit fails and proposes a safer order.
    """

    def __init__(
        self,
        *,
        starvation_tolerance: float = 0.02,
        noise_metric: Callable[[S], float] | None = None,
        max_noise_synergy: float = 0.05,
        max_exact_order_rules: int = 6,
    ) -> None:
        self.starvation_tolerance = _finite(starvation_tolerance, "starvation_tolerance")
        if self.starvation_tolerance < 0.0:
            raise ValueError("starvation_tolerance must be >= 0")
        self.noise_metric = noise_metric
        self.max_noise_synergy = _finite(max_noise_synergy, "max_noise_synergy")
        if self.max_noise_synergy < 0.0:
            raise ValueError("max_noise_synergy must be >= 0")
        if max_exact_order_rules < 2:
            raise ValueError("max_exact_order_rules must be >= 2")
        self.max_exact_order_rules = max_exact_order_rules

    def audit(
        self,
        initial_state: S,
        rules: Sequence[RuleStep[S]],
    ) -> InteractionAuditReport:
        if not rules:
            raise ValueError("rules must not be empty")
        names = [r.name for r in rules]
        if len(set(names)) != len(names):
            raise ValueError("RuleStep names must be unique")

        base_noise: float | None = (
            _finite(self.noise_metric(copy.deepcopy(initial_state)), "baseline_noise")
            if self.noise_metric is not None
            else None
        )

        # 1. Solo rule metrics.
        solo_scores: dict[str, float] = {}
        solo_noise_deltas: dict[str, float] = {}
        for step in rules:
            out = _apply_sequence(initial_state, (step,))
            solo_scores[step.name] = _finite(step.own_metric(out), f"solo({step.name})")
            if self.noise_metric is not None and base_noise is not None:
                n_val = _finite(self.noise_metric(out), f"noise({step.name})")
                solo_noise_deltas[step.name] = n_val - base_noise

        # 2. All ordered pairs (r_i -> r_j).
        pairwise_scores: dict[tuple[str, str], dict[str, float]] = {}
        pairwise_noise: dict[tuple[str, str], float] = {}
        for r_first in rules:
            for r_second in rules:
                if r_first.name == r_second.name:
                    continue
                out = _apply_sequence(initial_state, (r_first, r_second))
                pairwise_scores[(r_first.name, r_second.name)] = {
                    r_first.name: _finite(
                        r_first.own_metric(out), f"pair({r_first.name}->{r_second.name}).first"
                    ),
                    r_second.name: _finite(
                        r_second.own_metric(out), f"pair({r_first.name}->{r_second.name}).second"
                    ),
                }
                if self.noise_metric is not None:
                    pairwise_noise[(r_first.name, r_second.name)] = _finite(
                        self.noise_metric(out), f"noise({r_first.name}->{r_second.name})"
                    )

        # 3. Full declared stack.
        full_state = _apply_sequence(initial_state, rules)
        full_stack_scores: dict[str, float] = {
            step.name: _finite(step.own_metric(full_state), f"full({step.name})")
            for step in rules
        }
        full_noise: float | None = (
            _finite(self.noise_metric(full_state), "full_stack_noise")
            if self.noise_metric is not None
            else None
        )

        # 4. Detect pairwise starvation, order asymmetry, and reject-cascade noise inflation.
        findings: list[RuleInteractionFinding] = []
        rule_index = {step.name: idx for idx, step in enumerate(rules)}
        for r_first in rules:
            for r_second in rules:
                if r_first.name == r_second.name:
                    continue
                # Only report starvation along the declared direction (first precedes second).
                if rule_index[r_first.name] >= rule_index[r_second.name]:
                    continue
                pair_val = pairwise_scores[(r_first.name, r_second.name)][r_second.name]
                swap_val = pairwise_scores[(r_second.name, r_first.name)][r_second.name]
                solo_val = solo_scores[r_second.name]
                drop = pair_val - solo_val
                if drop < -self.starvation_tolerance:
                    findings.append(
                        RuleInteractionFinding(
                            kind="starvation",
                            upstream_rule=r_first.name,
                            downstream_rule=r_second.name,
                            solo_score=solo_val,
                            composed_score=pair_val,
                            delta=drop,
                            suggested_swap_score=swap_val,
                            detail=(
                                f"{r_first.name} before {r_second.name} drops "
                                f"{r_second.name} from {solo_val:.4f} to {pair_val:.4f}"
                            ),
                        )
                    )
                elif abs(pair_val - swap_val) > self.starvation_tolerance:
                    findings.append(
                        RuleInteractionFinding(
                            kind="order_asymmetry",
                            upstream_rule=r_first.name,
                            downstream_rule=r_second.name,
                            solo_score=solo_val,
                            composed_score=pair_val,
                            delta=pair_val - swap_val,
                            suggested_swap_score=swap_val,
                            detail=(
                                f"Order sensitivity between {r_first.name} and {r_second.name}: "
                                f"declared={pair_val:.4f} vs swapped={swap_val:.4f}"
                            ),
                        )
                    )

                if self.noise_metric is not None and base_noise is not None:
                    actual_noise_delta = (
                        pairwise_noise[(r_first.name, r_second.name)] - base_noise
                    )
                    additive_expected = (
                        solo_noise_deltas[r_first.name] + solo_noise_deltas[r_second.name]
                    )
                    excess_synergy = actual_noise_delta - additive_expected
                    if excess_synergy > self.max_noise_synergy:
                        findings.append(
                            RuleInteractionFinding(
                                kind="cascade_noise_inflation",
                                upstream_rule=r_first.name,
                                downstream_rule=r_second.name,
                                solo_score=additive_expected,
                                composed_score=actual_noise_delta,
                                delta=excess_synergy,
                                detail=(
                                    f"Reject cascade between {r_first.name} and {r_second.name} "
                                    f"adds +{excess_synergy:.4f} noise above additive expectation"
                                ),
                            )
                        )

        # 5. Check min_own_metric bar regressions in the full stack.
        for step in rules:
            if (
                step.min_own_metric is not None
                and full_stack_scores[step.name] < step.min_own_metric - 1e-12
            ):
                findings.append(
                    RuleInteractionFinding(
                        kind="bar_regression",
                        upstream_rule="full_stack",
                        downstream_rule=step.name,
                        solo_score=solo_scores[step.name],
                        composed_score=full_stack_scores[step.name],
                        delta=full_stack_scores[step.name] - step.min_own_metric,
                        detail=(
                            f"{step.name} fell below min bar {step.min_own_metric:.4f} "
                            f"in full stack ({full_stack_scores[step.name]:.4f})"
                        ),
                    )
                )

        recommended = self._find_best_order(initial_state, rules, solo_scores)
        blocking_kinds = {"starvation", "cascade_noise_inflation", "bar_regression"}
        passed = not any(f.kind in blocking_kinds for f in findings)

        return InteractionAuditReport(
            declared_order=tuple(names),
            solo_scores=solo_scores,
            full_stack_scores=full_stack_scores,
            pairwise_scores=pairwise_scores,
            baseline_noise=base_noise,
            full_stack_noise=full_noise,
            findings=tuple(findings),
            recommended_order=recommended,
            passed=passed,
        )

    def _find_best_order(
        self,
        initial_state: S,
        rules: Sequence[RuleStep[S]],
        solo_scores: dict[str, float],
    ) -> tuple[str, ...]:
        if len(rules) <= 1 or len(rules) > self.max_exact_order_rules:
            return tuple(r.name for r in rules)

        best_order = tuple(r.name for r in rules)
        best_key: tuple[int, float, float] | None = None
        for perm in itertools.permutations(rules):
            out = _apply_sequence(initial_state, perm)
            bar_misses = 0
            total_regret = 0.0
            for step in perm:
                val = _finite(step.own_metric(out), f"perm({step.name})")
                if step.min_own_metric is not None and val < step.min_own_metric - 1e-12:
                    bar_misses += 1
                total_regret += max(0.0, solo_scores[step.name] - val)
            noise_val = (
                _finite(self.noise_metric(out), "perm_noise")
                if self.noise_metric is not None
                else 0.0
            )
            key = (bar_misses, round(total_regret, 9), round(noise_val, 9))
            if best_key is None or key < best_key:
                best_key = key
                best_order = tuple(step.name for step in perm)
        return best_order


def audit_rule_interactions(
    initial_state: S,
    rules: Sequence[RuleStep[S]],
    *,
    starvation_tolerance: float = 0.02,
    noise_metric: Callable[[S], float] | None = None,
    max_noise_synergy: float = 0.05,
) -> InteractionAuditReport:
    """Convenience wrapper for RuleCompositionOrderVerifier.audit."""
    verifier: RuleCompositionOrderVerifier[S] = RuleCompositionOrderVerifier(
        starvation_tolerance=starvation_tolerance,
        noise_metric=noise_metric,
        max_noise_synergy=max_noise_synergy,
    )
    return verifier.audit(initial_state, rules)
