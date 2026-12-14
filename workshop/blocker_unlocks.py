"""Rank conjunctive capability bundles for whole-request unlocks and cohort splits."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import heapq
from itertools import combinations
from math import comb


@dataclass(frozen=True)
class RequestBlockers:
    """Per-request missing capabilities, ungraded checks, and optional task counts."""

    request_id: str
    blockers: Iterable[str]
    cohort: str = "all"
    ungraded: Iterable[str] = ()
    item_counts: Mapping[str, int] | None = None


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be an integer >= 1")
    return value


def _nonneg_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be an integer >= 0")
    return value


def _clean_name(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


def _clean_name_set(values: object, label: str) -> frozenset[str]:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{label} must be an iterable of nonempty strings")
    return frozenset(_clean_name(item, label) for item in values)


def _clean_item_counts(counts: object) -> dict[str, int]:
    if counts is None:
        return {}
    if not isinstance(counts, Mapping):
        raise ValueError("item_counts must be a mapping or None")
    cleaned: dict[str, int] = {}
    for raw_key, raw_val in counts.items():
        key = _clean_name(raw_key, "item_counts key")
        if key in cleaned:
            raise ValueError(f"duplicate item_counts key {key!r}")
        cleaned[key] = _nonneg_int(raw_val, f"item_counts[{key!r}]")
    return cleaned


def _evaluate_bundles(
    candidate_list: list[str],
    bit_of: dict[str, int],
    covered_now: int,
    graded_masks: list[tuple[int, int]],
    unresolved_masks: list[tuple[int, int]],
    max_k: int,
    top_k: int,
) -> tuple[dict[str, list[dict]], dict[str, tuple[int, set[tuple[str, ...]]]]]:
    best_by_size: dict[str, list[dict]] = {}
    optimal_by_size: dict[str, tuple[int, set[tuple[str, ...]]]] = {}
    for k in range(1, max_k + 1):
        scored: list[tuple[int, int, tuple[str, ...], int]] = []
        best_unlock = -1
        best_set: set[tuple[str, ...]] = set()
        for bundle in combinations(candidate_list, k):
            bmask = 0
            for name in bundle:
                bmask |= bit_of[name]
            n_unlocked = sum(cnt for rmask, cnt in graded_masks if (rmask & bmask) == rmask)
            n_unres = sum(cnt for rmask, cnt in unresolved_masks if (rmask & bmask) == rmask)
            total_cov = covered_now + n_unlocked
            opt_total = total_cov + n_unres
            if n_unlocked > best_unlock:
                best_unlock = n_unlocked
                best_set = {bundle}
            elif n_unlocked == best_unlock:
                best_set.add(bundle)
            scored.append((-n_unlocked, -total_cov, bundle, opt_total))

        top_rows = heapq.nsmallest(top_k, scored)
        size_key = str(k)
        best_by_size[size_key] = [
            {
                "bundle": list(bundle),
                "newly_unlocked": -neg_unlocked,
                "total_covered": -neg_covered,
                "optimistic_total_if_ungraded_pass": opt_total,
            }
            for neg_unlocked, neg_covered, bundle, opt_total in top_rows
        ]
        optimal_by_size[size_key] = (best_unlock, best_set)
    return best_by_size, optimal_by_size


def _summarize_partition(
    records: list[tuple[frozenset[str], frozenset[str]]],
    candidate_set: frozenset[str],
    bit_of: dict[str, int],
) -> tuple[int, int, int, list[tuple[int, int]], list[tuple[int, int]]]:
    covered_now = blocked_now = unresolved_now = 0
    graded_counter: Counter[int] = Counter()
    unresolved_counter: Counter[int] = Counter()
    for blockers, ungraded in records:
        if ungraded:
            unresolved_now += 1
            if blockers <= candidate_set:
                mask = 0
                for name in blockers:
                    mask |= bit_of[name]
                unresolved_counter[mask] += 1
        elif not blockers:
            covered_now += 1
        else:
            blocked_now += 1
            if blockers <= candidate_set:
                mask = 0
                for name in blockers:
                    mask |= bit_of[name]
                graded_counter[mask] += 1
    return (
        covered_now,
        blocked_now,
        unresolved_now,
        list(graded_counter.items()),
        list(unresolved_counter.items()),
    )


def rank_conjunctive_unlocks(
    requests: Iterable[RequestBlockers],
    *,
    candidates: Iterable[str] | None = None,
    max_bundle_size: int = 3,
    top_k: int = 5,
    max_combinations: int = 50_000,
) -> dict:
    """Rank capability bundles by verified whole-request conjunctive unlocks.

    Requests with nonempty ``ungraded`` requirements remain ``unresolved_now`` and
    never count toward ``covered_now`` or ``newly_unlocked``. Their potential upside
    appears separately in ``optimistic_total_if_ungraded_pass``.
    """
    _positive_int(max_bundle_size, "max_bundle_size")
    _positive_int(top_k, "top_k")
    _positive_int(max_combinations, "max_combinations")
    if isinstance(requests, (str, bytes, Mapping)) or not isinstance(requests, Iterable):
        raise ValueError("requests must be an iterable of RequestBlockers")

    seen_ids: set[str] = set()
    prepared: list[tuple[str, str, frozenset[str], frozenset[str], dict[str, int]]] = []
    for item in requests:
        if not isinstance(item, RequestBlockers):
            raise ValueError("each entry in requests must be a RequestBlockers instance")
        req_id = _clean_name(item.request_id, "request_id")
        if req_id in seen_ids:
            raise ValueError(f"duplicate request_id {req_id!r}")
        seen_ids.add(req_id)
        cohort = _clean_name(item.cohort, "cohort")
        blockers = _clean_name_set(item.blockers, "blockers")
        ungraded = _clean_name_set(item.ungraded, "ungraded")
        counts = _clean_item_counts(item.item_counts)
        prepared.append((req_id, cohort, blockers, ungraded, counts))

    if not prepared:
        raise ValueError("provide at least one RequestBlockers entry")

    if candidates is None:
        all_blockers: set[str] = set()
        for _, _, blockers, _, _ in prepared:
            all_blockers.update(blockers)
        candidate_list = sorted(all_blockers)
    else:
        candidate_list = sorted(_clean_name_set(candidates, "candidates"))

    max_k = min(max_bundle_size, len(candidate_list))
    total_combinations = sum(comb(len(candidate_list), k) for k in range(1, max_k + 1))
    if total_combinations > max_combinations:
        raise ValueError(
            f"candidate combinations ({total_combinations}) exceed max_combinations ({max_combinations})"
        )

    candidate_set = frozenset(candidate_list)
    bit_of = {name: 1 << idx for idx, name in enumerate(candidate_list)}

    histogram = {"0": 0, "1": 0, "2": 0, "3": 0, "4+": 0}
    blocked_counts: Counter[str] = Counter()
    unresolved_mentions: Counter[str] = Counter()
    solo_counts: Counter[str] = Counter()
    item_totals: Counter[str] = Counter()
    grand_total_items = 0
    cohort_records: dict[str, list[tuple[frozenset[str], frozenset[str]]]] = {}

    for _, cohort, blockers, ungraded, counts in prepared:
        cohort_records.setdefault(cohort, []).append((blockers, ungraded))
        for cap, qty in counts.items():
            item_totals[cap] += qty
            grand_total_items += qty
        if ungraded:
            for cap in blockers | ungraded:
                unresolved_mentions[cap] += 1
        else:
            bucket = "4+" if len(blockers) >= 4 else str(len(blockers))
            histogram[bucket] += 1
            for cap in blockers:
                blocked_counts[cap] += 1
            if len(blockers) == 1:
                (only_cap,) = tuple(blockers)
                solo_counts[only_cap] += 1

    by_capability = [
        {
            "capability": name,
            "blocked_requests": blocked_counts[name],
            "unresolved_mentions": unresolved_mentions[name],
            "solo_unlocks": solo_counts[name],
            "item_count": item_totals[name],
            "item_share": (item_totals[name] / grand_total_items) if grand_total_items > 0 else None,
        }
        for name in candidate_list
    ]
    by_capability.sort(
        key=lambda row: (-row["solo_unlocks"], -row["blocked_requests"], row["capability"])
    )

    reversals: list[dict] = []
    if grand_total_items > 0:
        cap_stats = {row["capability"]: row for row in by_capability}
        for name_a in candidate_list:
            row_a = cap_stats[name_a]
            for name_b in candidate_list:
                if name_a == name_b:
                    continue
                row_b = cap_stats[name_b]
                if (
                    row_a["item_count"] > row_b["item_count"]
                    and row_b["solo_unlocks"] > row_a["solo_unlocks"]
                    and row_b["blocked_requests"] > row_a["blocked_requests"]
                ):
                    reversals.append(
                        {
                            "higher_share": name_a,
                            "higher_unlock": name_b,
                            "share_a": row_a["item_share"],
                            "share_b": row_b["item_share"],
                            "solo_unlocks_a": row_a["solo_unlocks"],
                            "solo_unlocks_b": row_b["solo_unlocks"],
                            "blocked_requests_a": row_a["blocked_requests"],
                            "blocked_requests_b": row_b["blocked_requests"],
                        }
                    )
        reversals.sort(
            key=lambda rev: (
                -(rev["share_a"] - rev["share_b"]),
                -(rev["solo_unlocks_b"] - rev["solo_unlocks_a"]),
                -(rev["blocked_requests_b"] - rev["blocked_requests_a"]),
                rev["higher_share"],
                rev["higher_unlock"],
            )
        )

    all_records = [(blockers, ungraded) for _, _, blockers, ungraded, _ in prepared]
    covered_now, blocked_now, unresolved_now, graded_masks, unresolved_masks = _summarize_partition(
        all_records, candidate_set, bit_of
    )
    best_bundles_by_size, global_optimal = _evaluate_bundles(
        candidate_list, bit_of, covered_now, graded_masks, unresolved_masks, max_k, top_k
    )

    active_optimal_sets = [
        bundles for best_unlock, bundles in global_optimal.values() if best_unlock > 0
    ]
    if active_optimal_sets:
        common = set(candidate_list)
        for bundles in active_optimal_sets:
            for bundle in bundles:
                common.intersection_update(bundle)
        keystones = sorted(common)
    else:
        keystones = []

    by_cohort: dict[str, dict] = {}
    cohort_size2_optimal: list[set[tuple[str, ...]]] = []
    for cohort in sorted(cohort_records):
        records = cohort_records[cohort]
        c_cov, c_blk, c_unres, c_graded, c_unres_masks = _summarize_partition(
            records, candidate_set, bit_of
        )
        c_best, c_opt = _evaluate_bundles(
            candidate_list, bit_of, c_cov, c_graded, c_unres_masks, max_k, top_k
        )
        by_cohort[cohort] = {
            "requests": len(records),
            "covered_now": c_cov,
            "blocked_now": c_blk,
            "unresolved_now": c_unres,
            "best_bundles_by_size": c_best,
        }
        if "2" in c_opt and c_opt["2"][0] > 0:
            cohort_size2_optimal.append(c_opt["2"][1])

    cohort_second_choice_diverges = any(
        left.isdisjoint(right)
        for idx, left in enumerate(cohort_size2_optimal)
        for right in cohort_size2_optimal[idx + 1 :]
    )

    return {
        "requests": len(prepared),
        "covered_now": covered_now,
        "blocked_now": blocked_now,
        "unresolved_now": unresolved_now,
        "candidates": candidate_list,
        "blocker_count_histogram": histogram,
        "by_capability": by_capability,
        "share_vs_unlock_reversals": reversals,
        "best_bundles_by_size": best_bundles_by_size,
        "keystones": keystones,
        "by_cohort": by_cohort,
        "cohort_second_choice_diverges": cohort_second_choice_diverges,
    }
