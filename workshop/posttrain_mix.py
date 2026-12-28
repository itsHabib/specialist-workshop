"""Inspect a training pool before sampling a reproducible supervised mix."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
import random
import re
from typing import Any


_ANCHOR = "tier0_easy_anchors"
_REPAIR = "verifier_failure_repairs"
_CHAIN = "multi_step_decompositions"
_ABSTAIN = "unsolvable_abstain_cases"
_DEFAULT_WEIGHTS = {_ANCHOR: 0.20, _REPAIR: 0.35, _CHAIN: 0.25, _ABSTAIN: 0.20}
_ALIASES = {
    **{key: key for key in _DEFAULT_WEIGHTS},
    "easy": _ANCHOR, "anchor": _ANCHOR, "tier0": _ANCHOR, "tier0_easy": _ANCHOR,
    "repair": _REPAIR, "verifier_failure": _REPAIR, "verifier_failed": _REPAIR,
    "multi_step": _CHAIN, "decomposition": _CHAIN, "multistep": _CHAIN,
    "unsolvable": _ABSTAIN, "abstain": _ABSTAIN,
}


@dataclass(frozen=True)
class BalancedMixReport:
    diagnosis: str
    natural_tier0_solve_rate: float
    tier0_dilution_threshold: float
    natural_counts: dict[str, int]
    target_weights: dict[str, float]
    balanced_counts: dict[str, int]
    upsample_factor_by_stratum: dict[str, float]
    balanced_records: tuple[dict[str, Any], ...]
    warnings: tuple[str, ...]
    group_split_pure: bool | None
    excluded_non_training_rows: int
    seed: int
    prompt_audit: PromptRepresentationAudit | None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "diagnosis": self.diagnosis,
            "natural_tier0_solve_rate": self.natural_tier0_solve_rate,
            "tier0_dilution_threshold": self.tier0_dilution_threshold,
            "natural_counts": dict(self.natural_counts),
            "target_weights": dict(self.target_weights),
            "balanced_counts": dict(self.balanced_counts),
            "upsample_factor_by_stratum": dict(self.upsample_factor_by_stratum),
            "total_samples": len(self.balanced_records),
            "warnings": list(self.warnings),
            "group_split_pure": self.group_split_pure,
            "excluded_non_training_rows": self.excluded_non_training_rows,
            "seed": self.seed,
            "prompt_audit": self.prompt_audit.to_dict() if self.prompt_audit else None,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.summary_dict(), "balanced_records": list(self.balanced_records)}


def _flag(row: Mapping[str, Any], name: str) -> bool | None:
    value = row.get(name)
    if value is None:
        return None
    if value not in (0, 1):
        raise ValueError(f"{name} must be boolean or 0/1")
    return bool(value)


def _stratum(row: Mapping[str, Any], solved: bool | None) -> str:
    for key in ("stratum", "bucket", "category"):
        if key in row:
            tag = re.sub(r"[-\s]+", "_", str(row[key]).strip().lower())
            if tag not in _ALIASES:
                raise ValueError(f"Unknown {key} {tag!r}")
            return _ALIASES[tag]
    if _flag(row, "unsolvable") or _flag(row, "solvable") is False:
        return _ABSTAIN
    steps = row.get("num_steps", row.get("steps", 0))
    if isinstance(steps, (list, tuple)):
        steps = len(steps)
    if _flag(row, "is_multi_step") or row.get("decomposition") or int(steps or 0) > 1:
        return _CHAIN
    if _flag(row, "verifier_failed") or solved is False:
        return _REPAIR
    if solved or _flag(row, "verifier_failed") is False or _flag(row, "solvable") or _flag(row, "unsolvable") is False:
        return _ANCHOR
    raise ValueError("Cannot infer SFT stratum. Provide stratum or a Tier-0 outcome.")


def _training_pool(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Validate every split before allowing a single training example through."""
    if not any("split" in row for row in records):
        return list(records)
    owners: dict[str, str] = {}
    train = []
    for i, row in enumerate(records):
        gid = row.get("group_id")
        split = row.get("split")
        if (isinstance(gid, bool) or not isinstance(gid, (int, str)) or not str(gid).strip()
                or not isinstance(split, str) or not split.strip()):
            raise ValueError(f"Row {i} needs group_id and split when using split labels")
        key = str(gid).strip()
        split = split.strip().lower()
        if split == "training":
            split = "train"
        if owners.setdefault(key, split) != split:
            raise ValueError(f"Group split leakage for group_id {key!r}")
        if split == "train":
            train.append(row)
    return train


def diagnose_and_balance_sft_mix(
    records: Sequence[Mapping[str, Any]],
    *,
    tier0_dilution_threshold: float = 0.90,
    target_weights: Mapping[str, float] | None = None,
    total_samples: int | None = None,
    seed: int = 17,
) -> BalancedMixReport:
    """Allocate by largest remainder, then shuffle without replacement per pass.

    Each source row appears at most ceil(quota / pool size) times. Splits, when
    present, must be group-disjoint. Only training rows inform counts and quotas.
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(tier0_dilution_threshold) not in (int, float) or not 0 <= tier0_dilution_threshold <= 1:
        raise ValueError("tier0_dilution_threshold must be in [0, 1]")
    train = _training_pool(records)
    if not train:
        raise ValueError("Expected at least one training row")
    size = len(train) if total_samples is None else total_samples
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("total_samples must be a positive integer")

    pools: dict[str, list[dict[str, Any]]] = {key: [] for key in _DEFAULT_WEIGHTS}
    successes = 0
    for row in train:
        solved = _flag(row, "tier0_solved")
        if solved is None:
            solved = _flag(row, "tier0_pass")
        key = _stratum(row, solved)
        successes += (key == _ANCHOR) if solved is None else solved
        pools[key].append({**row, "stratum": key})
    rate = successes / len(train)
    counts = {key: len(rows) for key, rows in pools.items()}
    warnings = [f"Missing stratum {key} (0 records). Collect training cases." for key in pools if not counts[key]]

    requested = _DEFAULT_WEIGHTS if target_weights is None else target_weights
    if not isinstance(requested, Mapping) or set(requested) - pools.keys():
        raise ValueError("target_weights must map canonical strata to weights")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for v in requested.values()):
        raise ValueError("target_weights must be finite and non-negative")
    total = sum(requested.get(key, 0.0) for key in pools if counts[key])
    if not math.isfinite(total) or total <= 0:
        raise ValueError("At least one populated stratum must have positive weight")
    weights = {key: requested.get(key, 0.0) / total if counts[key] else 0.0 for key in pools}
    quotas = {key: math.floor(size * weights[key]) for key in pools}
    priority = sorted((k for k in pools if weights[k] > 0),
                      key=lambda k: size * weights[k] - quotas[k], reverse=True)
    for key in priority[:size - sum(quotas.values())]:
        quotas[key] += 1

    rng = random.Random(seed)
    result = []
    for key, pool in pools.items():
        remaining = quotas[key]
        while remaining:
            rng.shuffle(pool)
            take = min(len(pool), remaining)
            result.extend(dict(row) for row in pool[:take])
            remaining -= take
    rng.shuffle(result)
    text_fields = {"prompt", "input_text", "messages", "target", "completion", "label"}
    has_text = any(not text_fields.isdisjoint(row) for row in train)
    return BalancedMixReport(
        diagnosis="TIER0_GRADIENT_DILUTION" if rate > tier0_dilution_threshold else "BALANCED_NATURAL_DISTRIBUTION",
        natural_tier0_solve_rate=rate,
        tier0_dilution_threshold=tier0_dilution_threshold,
        natural_counts=counts,
        target_weights=weights,
        balanced_counts=quotas,
        upsample_factor_by_stratum={k: quotas[k] / n if n else 0.0 for k, n in counts.items()},
        balanced_records=tuple(result),
        warnings=tuple(warnings),
        group_split_pure=True if "split" in train[0] else None,
        excluded_non_training_rows=len(records) - len(train),
        seed=seed,
        prompt_audit=audit_prompt_representation(train) if has_text else None,
    )


@dataclass(frozen=True)
class PromptRepresentationAudit:
    record_count: int
    float_token_friction_rate: float
    mean_floats_per_prompt: float
    high_precision_float_rate: float
    closed_menu_argmax_rate: float
    flags: tuple[str, ...]
    prescribed_alternatives: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "flags": list(self.flags),
                "prescribed_alternatives": list(self.prescribed_alternatives)}


_FLOAT = re.compile(r"(?<![\w.])[+-]?\d*\.(\d+)(?:[eE][+-]?\d+)?(?!\w)")
_PICK = re.compile(r"(?:best|pick|candidate|option|select)[\s_:#-]+<?[\w.-]+>?", re.I)
_SHORT_ID = re.compile(r"(?:\d+|[A-Za-z]|[A-Za-z][\w-]*\d+)")


def _prompt_and_target(row: Mapping[str, Any]) -> tuple[str, str]:
    prompt = row.get("prompt", row.get("input_text"))
    target = row.get("target", row.get("completion", row.get("label")))
    messages = row.get("messages")
    if prompt is None and isinstance(messages, list):
        turns = [m for m in messages if isinstance(m, Mapping)]
        if turns and turns[-1].get("role") == "assistant":
            answer = turns.pop().get("content")
            if target is None:
                target = answer
        prompt = "\n".join(str(m.get("content", "")) for m in turns)
    return str(prompt or ""), "" if target is None else str(target).strip()


def _closed_pick(row: Mapping[str, Any], target: str) -> bool:
    menu = row.get("candidates") or row.get("candidate_menu") or row.get("menu") or ()
    if not (menu or row.get("candidate_losses") or int(row.get("menu_size") or 0) > 0):
        return False
    if _PICK.fullmatch(target) or _SHORT_ID.fullmatch(target):
        return True
    for candidate in menu:
        name = candidate.get("id", candidate.get("candidate_id")) if isinstance(candidate, Mapping) else candidate
        if name is not None and target == str(name):
            return True
    return False


def audit_prompt_representation(records: Sequence[Mapping[str, Any]]) -> PromptRepresentationAudit:
    """Flag text-format risks heuristically, without assuming a particular tokenizer.

    Friction and closed-choice rates are per input row. Precision is the fraction
    of decimal literals with at least three fractional digits.
    """
    if not records:
        raise ValueError("Expected at least one prompt record")
    n = len(records)
    friction = picks = literals = precise = 0
    for row in records:
        prompt, target = _prompt_and_target(row)
        decimals = _FLOAT.findall(prompt)
        high = sum(len(digits) >= 3 for digits in decimals)
        literals += len(decimals)
        precise += high
        friction += len(decimals) >= 6 or high >= 3
        picks += _closed_pick(row, target)
    flags = []
    if friction:
        flags.append("BPE_CONTINUOUS_FLOAT_FRICTION")
    if picks:
        flags.append("CLOSED_MENU_FREE_TEXT_ARGMAX")
    remedies = (
        "per_candidate_logprob_scoring",
        "tabular_or_margin_specialist_scoring_for_closed_menus",
        "restrict_sequence_generation_to_open_ended_multi_step_repair_operators",
    )
    return PromptRepresentationAudit(
        n, friction / n, literals / n, precise / max(1, literals), picks / n,
        tuple(flags), remedies if flags else (),
    )


def build_demo_dilution_dataset() -> list[dict[str, Any]]:
    """A routing pool with many direct hits and a few exceptions."""
    rows = []
    for i in range(200):
        costs = [0.48271 + i / 1000, 0.72152 - i / 1000, 0.19321 + i / 10000]
        offset = i % len(costs)
        costs = costs[offset:] + costs[:offset]
        tier0_pick = costs.index(min(costs))
        blocked = set()
        steps = 1
        if 190 <= i < 194:
            blocked.add(tier0_pick)
        elif 194 <= i < 198:
            steps = 3
        elif i >= 198:
            blocked.update(range(len(costs)))
        legal = [j for j in range(len(costs)) if j not in blocked]
        best = min(legal, key=costs.__getitem__) if legal else None
        prompt = "Choose the cheapest valid route (zero-based). Costs " + " ".join(f"{c:.5f}" for c in costs)
        if blocked:
            prompt += f". Blocked routes {sorted(blocked)}."
        target = "abstain" if best is None else f"best {best}"
        if steps > 1:
            prompt += ". Give the three operations needed to execute the route."
            target = f"reserve {best}, enqueue {best}, release {best}"
        rows.append({
            "case_id": f"route_{i}", "group_id": f"batch_{i // 2}", "split": "train",
            "tier0_pick": tier0_pick, "tier0_solved": tier0_pick == best and steps == 1,
            "verifier_failed": tier0_pick in blocked, "steps": steps, "solvable": bool(legal),
            "menu_size": len(costs), "prompt": prompt, "target": target,
        })
    return rows
