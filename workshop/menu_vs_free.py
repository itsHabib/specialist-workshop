"""Compare a menu ranker and a free proposal on the same open decisions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import math
from typing import Any

from .dataset_scope import _parse_json_float, _reject_non_finite_json
from .lexicographic_gate import _flag, _number
from .problem_generalizer import (
    _MENU_KEYS, _SELECTION_KEYS, _SPLIT_CANDIDATES, _coerce_finite_float, open_split_rows, project_rollout_dataset,
)
from .verifier_alignment import _identifier

__all__ = [
    "MenuVsFreeReport",
    "compare_menu_vs_free",
    "split_paired_records",
    "build_demo_menu_vs_free_records",
]

_OUTCOMES = ("unreadable_format", "illegal_off_menu", "on_menu_suboptimal",
             "novel_valid_off_menu_win", "on_menu_best")
_VERDICTS = ("verifier_ok", "verified_pass", "verifier_passed", "selected_valid", "valid")


@dataclass(frozen=True)
class MenuVsFreeReport:
    recommendation: str
    reason: str
    decision_count: int
    group_count: int
    solve_threshold: float
    menu_pass_rate: float
    free_pass_rate: float
    menu_oracle_pass_rate: float
    unreadable_format_rate: float
    illegal_off_menu_rate: float
    on_menu_suboptimal_rate: float
    novel_valid_off_menu_win_rate: float
    on_menu_best_rate: float
    outcome_counts: dict[str, int]
    menu_only_passes: int
    free_only_passes: int
    paired_decisions: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_paired_records(records: Sequence[Mapping[str, Any]]) -> tuple[list[dict], list[dict]]:
    """Read two arms from nested pairs or rows explicitly tagged with their arm."""
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("Provide paired menu and free records")
    arms: dict[str, list[dict]] = {"menu": [], "free": []}
    for i, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"Row {i} must be an object")
        if "arm" in row:
            if row["arm"] not in ("menu", "free"):
                raise ValueError(f"Row {i} needs arm menu or free")
            arms[row["arm"]].append(dict(row))
            continue
        shared = {k: v for k, v in row.items() if k not in arms}
        if shared.keys() - {"group_id", "decision_id", *_SPLIT_CANDIDATES}:
            raise ValueError(f"Row {i} may share only IDs and split metadata between arms")
        for arm in arms:
            part = row.get(arm)
            if not isinstance(part, Mapping) or shared.keys() & part.keys():
                raise ValueError(f"Row {i} needs a {arm} object with shared fields declared only once")
            arms[arm].append({**shared, **part})
    return arms["menu"], arms["free"]


def _pair_rows(
    menu: Sequence[Mapping[str, Any]], free: Sequence[Mapping[str, Any]],
) -> list[tuple[tuple[str, str], Mapping[str, Any], Mapping[str, Any]]]:
    # Check both arms together. Group membership is shared between arms but
    # may never cross dataset splits. Do not inspect reserved answers.
    metadata = []
    for arm, rows in (("menu", menu), ("free", free)):
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
            raise ValueError(f"Provide nonempty {arm} records")
        for i, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"{arm} row {i} must be an object")
            meta = {key: row[key] for key in row if key.lower() in _SPLIT_CANDIDATES}
            meta.update(group_id=_identifier(row, "group_id", i), arm=arm, index=i)
            metadata.append(meta)
    visible = open_split_rows(metadata, group_hint="group_id", training_only=False)
    if not visible:
        raise ValueError("No eligible decisions outside reserved groups")
    arms: dict[str, dict[tuple[str, str], Mapping[str, Any]]] = {"menu": {}, "free": {}}
    for meta in visible:
        arm, i = meta["arm"], meta["index"]
        row = (menu if arm == "menu" else free)[i]
        if row.get("arm", arm) != arm:
            raise ValueError(f"{arm} row {i} is labeled as a different arm")
        key = meta["group_id"], _identifier(row, "decision_id", i)
        if key in arms[arm]:
            raise ValueError(f"Duplicate {arm} decision {key!r}")
        arms[arm][key] = row
    missing = arms["menu"].keys() ^ arms["free"].keys()
    if missing:
        raise ValueError(f"Unpaired (group_id, decision_id) {min(missing)!r}")
    return [(key, arms["menu"][key], arms["free"][key]) for key in sorted(arms["menu"])]


def _verdict(row: Mapping[str, Any], *aliases: str) -> bool | None:
    result = _flag(row, *_VERDICTS, *aliases)
    if result is not None and _flag(row, "verified", "verifier_ran") is False:
        raise ValueError("A verifier verdict requires a completed check")
    return result


def _menu_losses(row: Mapping[str, Any], threshold: float) -> tuple[dict[str, float], str]:
    """Use the same ID alignment, scoring and loss checks as posttrain diagnose."""
    if not any(row.get(key) is not None for key in ("selected_index", *_SELECTION_KEYS)):
        raise ValueError("Each menu needs an explicit selected_id or selected_index")
    for key in _SELECTION_KEYS:
        if row.get(key) is not None:
            _identifier(row, key, 0)
    data = dict(row)
    for name in (*_MENU_KEYS, "rollouts", "candidate_losses"):
        candidates = row.get(name)
        if isinstance(candidates, list) and candidates and all(isinstance(c, Mapping) for c in candidates):
            normalized = []
            for candidate in candidates:
                valid = _verdict(candidate, "is_valid", "passed", "solved", "success")
                normalized.append({**candidate, "valid": valid} if valid is not None else candidate)
            data[name] = normalized
    projected = project_rollout_dataset([data], {}, group_hint="group_id", solve_threshold=threshold)[0]
    ids = projected.get("candidate_ids")
    if not ids or None in ids:
        raise ValueError("Every candidate needs an ID for an off-menu comparison")
    losses = dict(zip((str(k).strip() for k in ids), projected["candidate_losses"]))
    pick = str(ids[projected["selected_index"]]).strip()
    verdict = _verdict(row)
    if verdict is not None and verdict != (losses[pick] <= threshold):
        raise ValueError("Menu verifier result disagrees with selected loss")
    return losses, pick


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate proposal field")
    return fields


def _proposal(row: Mapping[str, Any]) -> str | None:
    """Accept an adjudicated parse or parse the strict JSON answer itself."""
    parsed = _flag(row, "parsed", "parse_ok", "readable")
    fields = ("proposal_id", "proposed_id", "candidate_id", *_SELECTION_KEYS)
    if "text" in row:
        if not isinstance(row["text"], str) or any(key in row for key in fields):
            raise ValueError("Supply free text or a parsed proposal, once")
        try:
            value = json.loads(row["text"], object_pairs_hook=_unique_fields,
                               parse_constant=_reject_non_finite_json, parse_float=_parse_json_float)
            proposal = _identifier(value, "proposal_id", 0) if isinstance(value, dict) else None
        except (ValueError, RecursionError):
            proposal = None
        if parsed is not None and parsed != (proposal is not None):
            raise ValueError("Free parse flag disagrees with text")
        return proposal
    ids = {_identifier(row, name, 0) for name in fields if row.get(name) is not None}
    if parsed is False and not ids:
        return None
    if len(ids) != 1 or parsed is False:
        raise ValueError("Supply one free proposal_id or explicitly mark parsed=false")
    return ids.pop()


def compare_menu_vs_free(
    menu_records: Sequence[Mapping[str, Any]], free_records: Sequence[Mapping[str, Any]],
    *, solve_threshold: float = 0.5,
) -> MenuVsFreeReport:
    """Use all paired decisions as each rate's denominator, including parse failures."""
    threshold = _number(solve_threshold, "solve_threshold")
    pairs = _pair_rows(menu_records, free_records)
    counts: Counter[str] = Counter()
    decisions = []
    menu_wins = free_wins = oracle = menu_only = free_only = 0
    for (group, decision), menu, free in pairs:
        losses, selected = _menu_losses(menu, threshold)
        best = min(losses.values())
        menu_ok = losses[selected] <= threshold
        proposal = _proposal(free)
        verified = _verdict(free)
        regret = None
        if proposal is None:
            if verified:
                raise ValueError("An unreadable proposal cannot be a verified win")
            outcome, free_ok = "unreadable_format", False
        elif proposal not in losses:
            if verified is None:
                raise ValueError("Off-menu proposals need an explicit verifier_ok result")
            free_ok = verified
            outcome = "novel_valid_off_menu_win" if verified else "illegal_off_menu"
        else:
            loss = losses[proposal]
            free_ok = loss <= threshold
            if verified is not None and verified != free_ok:
                raise ValueError("Free verifier result disagrees with the same menu candidate")
            regret = loss - best
            if not math.isfinite(regret):
                raise ValueError("Candidate loss range exceeds finite regret")
            outcome = "on_menu_suboptimal" if regret > 0 else "on_menu_best"
        if "loss" in free:
            observed = _coerce_finite_float(free["loss"], "loss")
            if (proposal is None or (observed <= threshold) != free_ok or
                    (proposal in losses and not math.isclose(observed, losses[proposal], rel_tol=1e-12, abs_tol=1e-12))):
                raise ValueError("Reported free loss conflicts with the proposal outcome")
        counts[outcome] += 1
        menu_wins += menu_ok
        free_wins += free_ok
        menu_only += menu_ok and not free_ok
        free_only += free_ok and not menu_ok
        oracle += best <= threshold
        decisions.append({
            "decision_id": decision, "group_id": group, "menu_selected_id": selected,
            "free_proposal_id": proposal, "menu_pass": menu_ok, "free_pass": free_ok,
            "outcome": outcome, "on_menu_regret": regret,
        })

    if counts["novel_valid_off_menu_win"]:
        advice = "EXPAND_MENU_GENERATOR"
        reason = "The verifier accepted free proposals absent from the menu."
    elif counts["unreadable_format"] and counts["unreadable_format"] >= max(
        counts["illegal_off_menu"], counts["on_menu_suboptimal"],
    ):
        advice = "FIX_PARSER_CONTRACT"
        reason = "Unreadable answers are the largest or tied largest source of free rollout loss."
    else:
        advice = "USE_MENU_RANKER"
        if menu_wins >= free_wins:
            reason = "The menu matches or exceeds free pass rate and covers every verified free win."
        else:
            reason = ("Free selection wins more often, entirely on-menu. Keep it as the baseline "
                      "and test it as the menu ranker before switching.")
    n = len(pairs)
    return MenuVsFreeReport(
        advice, reason, n, len({key[0] for key, _, _ in pairs}), threshold,
        menu_wins / n, free_wins / n, oracle / n,
        *(counts[name] / n for name in _OUTCOMES),
        {name: counts[name] for name in _OUTCOMES}, menu_only, free_only, decisions,
    )


def build_demo_menu_vs_free_records() -> list[dict[str, Any]]:
    """Synthetic parcel routes with one example of every free outcome."""
    responses = [
        {"parsed": False}, {"proposal_id": "x", "verifier_ok": False},
        {"proposal_id": "b"}, {"proposal_id": "c", "verifier_ok": True}, {"proposal_id": "a"},
    ]
    return [
        {"decision_id": i, "group_id": f"route-{i // 2}",
         "menu": {"candidate_ids": ["a", "b"], "candidate_losses": [0.1, 0.9], "selected_id": "a"},
         "free": proposal}
        for i, proposal in enumerate(responses)
    ]
