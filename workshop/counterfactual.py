"""Counterfactual trajectory logging and group-relative advantage calculation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable


def compute_group_advantages(
    rewards_by_action: dict[str, float],
    *,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute GRPO-style group-relative advantages: A(s, a) = (R(s, a) - mu_G) / (sigma_G + eps)."""
    if not rewards_by_action:
        return {}
    values = [float(v) for v in rewards_by_action.values()]
    for action, val in rewards_by_action.items():
        if not math.isfinite(float(val)):
            raise ValueError(f"non-finite reward for action {action!r}: {val!r}")
    n = len(values)
    mean_r = sum(values) / n
    var_r = sum((v - mean_r) ** 2 for v in values) / n
    std_r = math.sqrt(max(0.0, var_r))
    denom = std_r + eps
    return {action: (float(val) - mean_r) / denom for action, val in rewards_by_action.items()}


def assert_disjoint_groups(*splits: list[Any] | dict[str, list[Any]], group_key: str = "group_id") -> None:
    """Verify that no group identifier appears in more than one split."""
    split_groups: list[tuple[str, set[str]]] = []
    if len(splits) == 1 and isinstance(splits[0], dict):
        items = list(splits[0].items())
    else:
        items = [(f"split_{idx}", rows) for idx, rows in enumerate(splits)]

    for split_name, rows in items:
        groups: set[str] = set()
        for row in rows:
            if isinstance(row, dict):
                gid = row.get(group_key) or row.get("group") or row.get("family")
            else:
                gid = getattr(row, group_key, None) or getattr(row, "group", None) or getattr(row, "family", None)
            if not isinstance(gid, str) or not gid.strip():
                raise ValueError(f"{split_name} contains a record without a valid group id")
            groups.add(gid)
        split_groups.append((split_name, groups))

    for i in range(len(split_groups)):
        name_a, set_a = split_groups[i]
        for j in range(i + 1, len(split_groups)):
            name_b, set_b = split_groups[j]
            overlap = sorted(set_a & set_b)
            if overlap:
                raise ValueError(
                    f"group leakage between {name_a} and {name_b}: {overlap[:5]}"
                )


@dataclass
class CandidateOutcome:
    action: str
    reward: float
    passed: bool
    code: str | None = None
    message: str | None = None
    repair_hint: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CandidateOutcome":
        return cls(**payload)


@dataclass
class RepairPair:
    case_id: str
    group_id: str
    state: dict[str, Any]
    failed_action: str
    violation_code: str
    repair_action: str
    repair_reward: float
    advantage: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RepairPair":
        return cls(**payload)


@dataclass
class CounterfactualRecord:
    case_id: str
    group_id: str
    state: dict[str, Any]
    legal_actions: list[str]
    candidate_outcomes: dict[str, CandidateOutcome]
    group_advantages: dict[str, float]
    repair_pairs: list[RepairPair] = field(default_factory=list)
    masked_actions: list[str] = field(default_factory=list)
    best_action: str | None = None
    best_reward: float | None = None
    split: str = "train"

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "group_id": self.group_id,
            "state": dict(self.state),
            "legal_actions": list(self.legal_actions),
            "masked_actions": list(self.masked_actions),
            "best_action": self.best_action,
            "best_reward": self.best_reward,
            "candidate_outcomes": {k: v.to_dict() for k, v in self.candidate_outcomes.items()},
            "group_advantages": dict(self.group_advantages),
            "repair_pairs": [rp.to_dict() for rp in self.repair_pairs],
            "split": self.split,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CounterfactualRecord":
        return cls(
            case_id=payload["case_id"],
            group_id=payload["group_id"],
            state=dict(payload["state"]),
            legal_actions=list(payload["legal_actions"]),
            masked_actions=list(payload.get("masked_actions", [])),
            best_action=payload.get("best_action"),
            best_reward=payload.get("best_reward"),
            candidate_outcomes={
                k: CandidateOutcome.from_dict(v)
                for k, v in payload["candidate_outcomes"].items()
            },
            group_advantages=dict(payload["group_advantages"]),
            repair_pairs=[RepairPair.from_dict(rp) for rp in payload.get("repair_pairs", [])],
            split=payload.get("split", "train"),
        )


class CounterfactualDatasetBuilder:
    """Evaluate all guard-legal candidate actions and build GRPO/RWR + repair trajectories."""

    def __init__(
        self,
        *,
        guard: Any = None,
        outcome_fn: Callable[[dict[str, Any], str], dict[str, Any] | float] | None = None,
        advantage_eps: float = 1e-6,
    ) -> None:
        self.guard = guard
        self.outcome_fn = outcome_fn
        self.advantage_eps = float(advantage_eps)

    @staticmethod
    def assert_disjoint_groups(*splits: list[Any] | dict[str, list[Any]], group_key: str = "group_id") -> None:
        assert_disjoint_groups(*splits, group_key=group_key)

    @staticmethod
    def collect_repair_pairs(records: list[CounterfactualRecord]) -> list[RepairPair]:
        pairs: list[RepairPair] = []
        for rec in records:
            pairs.extend(rec.repair_pairs)
        return pairs

    def evaluate_case(
        self,
        *,
        case_id: str,
        group_id: str,
        state: dict[str, Any],
        candidates: list[str],
        guard: Any = None,
        outcome_fn: Callable[[dict[str, Any], str], dict[str, Any] | float] | None = None,
        split: str = "train",
        include_masked_repairs: bool = False,
    ) -> CounterfactualRecord:
        active_guard = guard if guard is not None else self.guard
        evaluator = outcome_fn if outcome_fn is not None else self.outcome_fn
        if evaluator is None:
            raise ValueError("outcome_fn is required to evaluate candidate outcomes")

        if active_guard is not None:
            legal = list(active_guard.legal_actions(state, candidates))
            masked = [a for a in candidates if a not in legal]
        else:
            legal = list(candidates)
            masked = []

        outcomes: dict[str, CandidateOutcome] = {}
        rewards: dict[str, float] = {}

        for action in legal:
            raw = evaluator(state, action)
            if isinstance(raw, (int, float)):
                reward = float(raw)
                passed = True
                code = None
                message = None
                repair_hint = None
            elif isinstance(raw, dict):
                reward = float(raw["reward"])
                passed = bool(raw.get("passed", True))
                code = raw.get("code")
                message = raw.get("message")
                repair_hint = raw.get("repair_hint")
            else:
                raise ValueError(f"outcome_fn returned unsupported type: {type(raw).__name__}")

            if active_guard is not None:
                ver = active_guard.verify(state, action)
                if not ver.get("passed", True):
                    passed = False
                    code = ver.get("code") or code
                    message = ver.get("message") or message
                    repair_hint = ver.get("repair_hint") or repair_hint
                    if reward > 0.0:
                        reward = -abs(reward)

            outcomes[action] = CandidateOutcome(
                action=action,
                reward=reward,
                passed=passed,
                code=code,
                message=message,
                repair_hint=repair_hint,
            )
            rewards[action] = reward

        advantages = compute_group_advantages(rewards, eps=self.advantage_eps)

        passing = [o for o in outcomes.values() if o.passed]
        if passing:
            best = max(passing, key=lambda o: (o.reward, -legal.index(o.action)))
        elif outcomes:
            best = max(outcomes.values(), key=lambda o: (o.reward, -legal.index(o.action)))
        else:
            best = None

        repair_pairs: list[RepairPair] = []
        if best is not None:
            for action in legal:
                outcome = outcomes[action]
                if not outcome.passed and action != best.action:
                    repair_pairs.append(
                        RepairPair(
                            case_id=case_id,
                            group_id=group_id,
                            state=dict(state),
                            failed_action=action,
                            violation_code=outcome.code or "ERR_VERIFIER_REJECTED",
                            repair_action=best.action,
                            repair_reward=best.reward,
                            advantage=advantages.get(best.action, 0.0),
                        )
                    )
            if include_masked_repairs and active_guard is not None:
                for action in masked:
                    ver = active_guard.verify(state, action)
                    if not ver.get("passed", True):
                        repair_pairs.append(
                            RepairPair(
                                case_id=case_id,
                                group_id=group_id,
                                state=dict(state),
                                failed_action=action,
                                violation_code=ver.get("code") or "ERR_GUARD_MASKED",
                                repair_action=best.action,
                                repair_reward=best.reward,
                                advantage=advantages.get(best.action, 0.0),
                            )
                        )

        return CounterfactualRecord(
            case_id=case_id,
            group_id=group_id,
            state=dict(state),
            legal_actions=legal,
            candidate_outcomes=outcomes,
            group_advantages=advantages,
            repair_pairs=repair_pairs,
            masked_actions=masked,
            best_action=best.action if best is not None else None,
            best_reward=best.reward if best is not None else None,
            split=split,
        )

    def build(
        self,
        cases: list[dict[str, Any]],
        *,
        candidates: list[str] | None = None,
        guard: Any = None,
        outcome_fn: Callable[[dict[str, Any], str], dict[str, Any] | float] | None = None,
        split: str = "train",
        include_masked_repairs: bool = False,
    ) -> list[CounterfactualRecord]:
        records: list[CounterfactualRecord] = []
        for idx, case in enumerate(cases):
            case_id = str(case.get("case_id") or case.get("id") or f"case-{idx}")
            group_id = str(case.get("group_id") or case.get("group") or case.get("family") or case_id)
            state = dict(case.get("state") or case.get("input") or {})
            row_candidates = list(case.get("candidates") or candidates or [])
            if not row_candidates:
                raise ValueError(f"case {case_id!r} has no candidate actions")
            records.append(
                self.evaluate_case(
                    case_id=case_id,
                    group_id=group_id,
                    state=state,
                    candidates=row_candidates,
                    guard=guard,
                    outcome_fn=outcome_fn,
                    split=case.get("split", split),
                    include_masked_repairs=include_masked_repairs,
                )
            )
        return records
