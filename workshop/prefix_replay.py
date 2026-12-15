"""Strict decision-time allowlist projection, future-invariance audits, superset-stable early release, and 2x2x2 cold-start factor deconfounding."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from itertools import combinations
import math


def _validate_nonempty_str(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _dedup_nonempty_strings(values: object, label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{label} must be an iterable of nonempty strings")
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in values:
        item = _validate_nonempty_str(raw, label)
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


def _validate_json_compatible(value: object, label: str) -> None:
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{label} must not contain non-finite floats")
        return
    if type(value) in (list, tuple):
        for entry in value:
            _validate_json_compatible(entry, label)
        return
    if type(value) is dict or isinstance(value, Mapping):
        for k, v in value.items():
            if type(k) is not str:
                raise ValueError(f"{label} mapping keys must be strings")
            _validate_json_compatible(v, label)
        return
    raise ValueError(f"{label} must return a finite JSON-serializable decision value")


def _clone_data(value: object) -> object:
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    if type(value) is list:
        return [_clone_data(entry) for entry in value]
    if type(value) is tuple:
        return tuple(_clone_data(entry) for entry in value)
    if isinstance(value, Mapping):
        return {_clone_data(k): _clone_data(v) for k, v in value.items()}
    return deepcopy(value)


def _type_safe_key(value: object) -> object:
    if value is None or type(value) in (bool, int, str, float):
        return (type(value).__name__, value)
    if type(value) in (list, tuple):
        return (type(value).__name__, tuple(_type_safe_key(v) for v in value))
    if isinstance(value, Mapping):
        return (
            "mapping",
            tuple((k, _type_safe_key(value[k])) for k in sorted(value)),
        )
    raise ValueError("unsupported decision value for type-safe comparison")


def allowlist_projector(
    allowed_keys: Iterable[str],
    *,
    nested_allowlists: Mapping[str, Iterable[str]] | None = None,
) -> Callable[[Mapping[str, object]], dict[str, object]]:
    """Build a strict decision-time projector keeping only explicitly allowed keys.

    Unlisted top-level fields are omitted rather than relying on a denylist.
    When an allowed key also appears in ``nested_allowlists`` and its runtime
    value is a ``Mapping`` or a ``list``/``tuple`` of ``Mapping`` entries,
    only the listed nested keys are retained on each mapping.
    """
    allowed_tuple = _dedup_nonempty_strings(allowed_keys, "allowed_keys entry")
    nested_map: dict[str, tuple[str, ...]] = {}
    if nested_allowlists is not None:
        if not isinstance(nested_allowlists, Mapping):
            raise ValueError("nested_allowlists must be a mapping or None")
        for outer_key, subkeys in nested_allowlists.items():
            clean_outer = _validate_nonempty_str(outer_key, "nested_allowlists key")
            nested_map[clean_outer] = _dedup_nonempty_strings(
                subkeys, f"nested_allowlists[{clean_outer!r}] entry"
            )

    def project(record: Mapping[str, object]) -> dict[str, object]:
        if not isinstance(record, Mapping):
            raise ValueError("record must be a mapping")
        projected: dict[str, object] = {}
        for key in allowed_tuple:
            if key not in record:
                continue
            value = record[key]
            if key in nested_map:
                allowed_subkeys = nested_map[key]
                if isinstance(value, Mapping):
                    projected[key] = {
                        subkey: _clone_data(value[subkey])
                        for subkey in allowed_subkeys
                        if subkey in value
                    }
                elif type(value) in (list, tuple):
                    projected_items: list[dict[str, object]] = []
                    for elem in value:
                        if not isinstance(elem, Mapping):
                            raise ValueError(
                                f"record[{key!r}] elements must be mappings when listed in nested_allowlists"
                            )
                        projected_items.append(
                            {
                                subkey: _clone_data(elem[subkey])
                                for subkey in allowed_subkeys
                                if subkey in elem
                            }
                        )
                    projected[key] = (
                        tuple(projected_items) if type(value) is tuple else projected_items
                    )
                else:
                    raise ValueError(
                        f"record[{key!r}] must be a mapping or list/tuple of mappings when listed in nested_allowlists"
                    )
            else:
                projected[key] = _clone_data(value)
        return projected

    return project


def _validate_step_evaluation(
    raw: object,
) -> tuple[list[str], dict[str, float], str | int | bool | None]:
    if not isinstance(raw, Mapping):
        raise ValueError("evaluate_step must return a mapping")
    for required_key in ("candidates", "scores", "choice"):
        if required_key not in raw:
            raise ValueError(f"evaluate_step output missing {required_key!r}")

    raw_candidates = raw["candidates"]
    if not isinstance(raw_candidates, Sequence) or isinstance(
        raw_candidates, (str, bytes, bytearray)
    ):
        raise ValueError("candidates must be a sequence of unique nonempty strings")
    candidates: list[str] = []
    seen_candidates: set[str] = set()
    for entry in raw_candidates:
        cand = _validate_nonempty_str(entry, "candidate")
        if cand in seen_candidates:
            raise ValueError(f"duplicate candidate {cand!r} in candidates")
        seen_candidates.add(cand)
        candidates.append(cand)

    raw_scores = raw["scores"]
    if not isinstance(raw_scores, Mapping):
        raise ValueError("scores must be a mapping from candidate string to finite number")
    scores: dict[str, float] = {}
    for cand_key, score_val in raw_scores.items():
        _validate_nonempty_str(cand_key, "scores key")
        if isinstance(score_val, bool) or not isinstance(score_val, (int, float)):
            raise ValueError(f"scores[{cand_key!r}] must be a finite int or float, not bool")
        numeric = float(score_val)
        if not math.isfinite(numeric):
            raise ValueError(f"scores[{cand_key!r}] must be finite")
        scores[cand_key] = numeric

    choice = raw["choice"]
    if choice is not None and type(choice) not in (str, int, bool):
        raise ValueError("choice must be str, int, bool, or None")

    return candidates, scores, choice


def audit_future_invariance(
    records: Iterable[Mapping[str, object]],
    project: Callable[[Mapping[str, object]], object],
    evaluate_step: Callable[[object], Mapping[str, object]],
    perturb_future: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> dict:
    """Verify candidate lists, score tables, and final choices stay invariant under future perturbations."""
    if not callable(project):
        raise ValueError("project must be callable")
    if not callable(evaluate_step):
        raise ValueError("evaluate_step must be callable")
    if not callable(perturb_future):
        raise ValueError("perturb_future must be callable")
    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(records, Iterable):
        raise ValueError("records must be an iterable of mappings")

    prepared_records: list[Mapping[str, object]] = []
    for entry in records:
        if not isinstance(entry, Mapping):
            raise ValueError("each record must be a mapping")
        prepared_records.append(_clone_data(entry))  # type: ignore[arg-type]
    if not prepared_records:
        raise ValueError("provide at least one record")

    leaked = 0
    leaked_candidates_count = 0
    leaked_scores_count = 0
    leaked_choice_count = 0

    for record in prepared_records:
        orig = _clone_data(record)
        perturbed = perturb_future(_clone_data(record))  # type: ignore[arg-type]
        if not isinstance(perturbed, Mapping):
            raise ValueError("perturb_future must return a mapping")

        res_orig = evaluate_step(project(_clone_data(orig)))  # type: ignore[arg-type]
        cands_orig, scores_orig, choice_orig = _validate_step_evaluation(res_orig)

        res_pert = evaluate_step(project(_clone_data(perturbed)))  # type: ignore[arg-type]
        cands_pert, scores_pert, choice_pert = _validate_step_evaluation(res_pert)

        candidates_equal = cands_orig == cands_pert and set(cands_orig) == set(cands_pert)
        scores_equal = set(scores_orig.keys()) == set(scores_pert.keys()) and all(
            abs(scores_orig[k] - scores_pert[k]) <= 1e-12 for k in scores_orig
        )
        choice_equal = (type(choice_orig).__name__, choice_orig) == (
            type(choice_pert).__name__,
            choice_pert,
        )

        if not candidates_equal:
            leaked_candidates_count += 1
        if not scores_equal:
            leaked_scores_count += 1
        if not choice_equal:
            leaked_choice_count += 1
        if not (candidates_equal and scores_equal and choice_equal):
            leaked += 1

    total = len(prepared_records)
    return {
        "records": total,
        "passed": leaked == 0,
        "invariant_records": total - leaked,
        "leaked_records": leaked,
        "leaked_candidates_count": leaked_candidates_count,
        "leaked_scores_count": leaked_scores_count,
        "leaked_choice_count": leaked_choice_count,
    }


def filter_superset_stable_releases(
    items: Iterable[str],
    confirmed_options: Iterable[str],
    candidate_pool: Iterable[str],
    decide_item: Callable[[str, frozenset[str]], object],
    *,
    check_all_supersets: bool = True,
    max_supersets: int = 4096,
) -> dict:
    """Release items early iff their non-None decision is invariant across unconfirmed option supersets."""
    if not callable(decide_item):
        raise ValueError("decide_item must be callable")
    if type(check_all_supersets) is not bool:
        raise ValueError("check_all_supersets must be a bool")
    if type(max_supersets) is not int or max_supersets < 1:
        raise ValueError("max_supersets must be an integer >= 1")

    if isinstance(items, (str, bytes, bytearray, Mapping)) or not isinstance(items, Iterable):
        raise ValueError("items must be an iterable of unique nonempty strings")
    item_list: list[str] = []
    seen_items: set[str] = set()
    for raw_item in items:
        clean_item = _validate_nonempty_str(raw_item, "item")
        if clean_item in seen_items:
            raise ValueError(f"duplicate item {clean_item!r} in items")
        seen_items.add(clean_item)
        item_list.append(clean_item)
    if not item_list:
        raise ValueError("items must not be empty")

    confirmed_set = frozenset(_dedup_nonempty_strings(confirmed_options, "confirmed_options entry"))
    pool_set = frozenset(_dedup_nonempty_strings(candidate_pool, "candidate_pool entry"))
    if not (confirmed_set <= pool_set):
        raise ValueError("confirmed_options must be a subset of candidate_pool")

    rem = sorted(pool_set - confirmed_set)
    if check_all_supersets:
        if len(rem) >= max_supersets.bit_length():
            raise ValueError(
                f"2 ** len(rem) exceeds max_supersets ({max_supersets}); "
                "bound candidate_pool or set check_all_supersets=False"
            )
        supersets = [
            confirmed_set | frozenset(subset)
            for size in range(len(rem) + 1)
            for subset in combinations(rem, size)
        ]
    else:
        supersets = [confirmed_set]
        seen_supersets = {confirmed_set}
        for opt in rem:
            single = confirmed_set | {opt}
            if single not in seen_supersets:
                seen_supersets.add(single)
                supersets.append(single)
        if pool_set not in seen_supersets:
            seen_supersets.add(pool_set)
            supersets.append(pool_set)
        if len(supersets) > max_supersets:
            raise ValueError(
                f"supersets to check ({len(supersets)}) exceed max_supersets ({max_supersets})"
            )

    released_decisions: dict[str, object] = {}
    held_items: list[str] = []

    for item in item_list:
        base_decision = decide_item(item, confirmed_set)
        _validate_json_compatible(base_decision, "decide_item")
        if base_decision is None:
            held_items.append(item)
            continue
        base_key = _type_safe_key(base_decision)
        is_stable = True
        for superset in supersets[1:]:
            candidate_decision = decide_item(item, superset)
            _validate_json_compatible(candidate_decision, "decide_item")
            if candidate_decision is None or _type_safe_key(candidate_decision) != base_key:
                is_stable = False
                break
        if is_stable:
            released_decisions[item] = _clone_data(base_decision)
        else:
            held_items.append(item)

    total_items = len(item_list)
    released_count = len(released_decisions)
    held_count = len(held_items)
    return {
        "total_items": total_items,
        "released_count": released_count,
        "held_count": held_count,
        "release_rate": released_count / total_items,
        "released_decisions": released_decisions,
        "held_items": held_items,
        "supersets_checked": len(supersets),
    }


def _arm_label(generated_menu: bool, stage0_executed: bool, completion_declared: bool) -> str:
    return (
        f"menu={int(generated_menu)},"
        f"exec={int(stage0_executed)},"
        f"flag={int(completion_declared)}"
    )


def cross_root_factors(
    cases: Iterable[tuple[str, object]],
    run_arm: Callable[[object, bool, bool, bool], bool | None],
) -> dict:
    """Evaluate the 2x2x2 root cold-start factorial across identical deepcopy-isolated cases."""
    if not callable(run_arm):
        raise ValueError("run_arm must be callable")
    if isinstance(cases, (str, bytes, bytearray, Mapping)) or not isinstance(cases, Iterable):
        raise ValueError("cases must be an iterable of (case_id, bare_input) pairs")

    seen_ids: set[str] = set()
    prepared_cases: list[tuple[str, object]] = []
    for entry in cases:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError("each case must be a (case_id, bare_input) pair")
        case_id, bare_input = entry
        _validate_nonempty_str(case_id, "case_id")
        if case_id in seen_ids:
            raise ValueError(f"duplicate case_id {case_id!r}")
        seen_ids.add(case_id)
        prepared_cases.append((case_id, _clone_data(bare_input)))
    if not prepared_cases:
        raise ValueError("provide at least one case")

    arms = [
        (menu, exec_done, flag)
        for menu in (False, True)
        for exec_done in (False, True)
        for flag in (False, True)
    ]

    verdicts_by_case: dict[str, dict[tuple[bool, bool, bool], bool | None]] = {}
    for case_id, bare_input in prepared_cases:
        case_verdicts: dict[tuple[bool, bool, bool], bool | None] = {}
        for menu, exec_done, flag in arms:
            verdict = run_arm(_clone_data(bare_input), menu, exec_done, flag)
            if verdict is not None and type(verdict) is not bool:
                raise ValueError("run_arm must return True, False, or None")
            case_verdicts[(menu, exec_done, flag)] = verdict
        verdicts_by_case[case_id] = case_verdicts

    baseline_triple = (False, False, False)
    by_arm: dict[str, dict[str, int | bool]] = {}
    for menu, exec_done, flag in arms:
        triple = (menu, exec_done, flag)
        wins = losses = unknown = gains = regressions = unresolved = 0
        for case_id, _ in prepared_cases:
            base = verdicts_by_case[case_id][baseline_triple]
            curr = verdicts_by_case[case_id][triple]
            if curr is True:
                wins += 1
            elif curr is False:
                losses += 1
            else:
                unknown += 1

            if base is None or curr is None:
                unresolved += 1
            elif base is False and curr is True:
                gains += 1
            elif base is True and curr is False:
                regressions += 1

        by_arm[_arm_label(menu, exec_done, flag)] = {
            "generated_menu": menu,
            "stage0_executed": exec_done,
            "completion_declared": flag,
            "wins": wins,
            "losses": losses,
            "unknown": unknown,
            "gains": gains,
            "regressions": regressions,
            "unresolved": unresolved,
        }

    single_or_bare_arms = (
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    )
    flag_only_premature_regressions = [
        case_id
        for case_id, _ in prepared_cases
        if verdicts_by_case[case_id][(False, False, False)] is True
        and verdicts_by_case[case_id][(False, False, True)] is False
    ]
    true_joint_unlocks = [
        case_id
        for case_id, _ in prepared_cases
        if all(verdicts_by_case[case_id][arm] is False for arm in single_or_bare_arms)
        and verdicts_by_case[case_id][(True, True, True)] is True
    ]

    return {
        "cases": len(prepared_cases),
        "replays": len(prepared_cases) * len(arms),
        "baseline_arm": _arm_label(*baseline_triple),
        "by_arm": by_arm,
        "flag_only_premature_regressions": flag_only_premature_regressions,
        "true_joint_unlocks": true_joint_unlocks,
    }
