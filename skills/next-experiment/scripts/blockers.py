"""Rank conjunctive capability unlocks per request using only the Python standard library."""

import argparse
from collections import Counter
import csv
import heapq
import io
from itertools import combinations
import json
from math import comb
import sys


DEMO = """request,cohort,blockers,ungraded
r1,standard,,
r2,standard,intake,
r3,standard,intake;permissions,
r4,standard,intake;permissions,
r5,enterprise,intake,
r6,enterprise,intake;translation,
r7,enterprise,intake;translation,
r8,standard,permissions;formatting,
r9,enterprise,intake,compliance
"""
HEADER = ["request", "cohort", "blockers", "ungraded"]
TOP_K = 5
MAX_COMBINATIONS = 50_000


def _parse_tokens(cell, line_num, label):
    if cell == "":
        return frozenset()
    tokens = []
    for raw in cell.split(";"):
        name = raw.strip()
        if not name:
            raise ValueError(f"line {line_num} has an empty token in {label}")
        tokens.append(name)
    return frozenset(tokens)


def _partition(records, bit_of):
    covered_now = blocked_now = unresolved_now = 0
    graded_counter = Counter()
    unresolved_counter = Counter()
    for blockers, ungraded in records:
        mask = 0
        for name in blockers:
            mask |= bit_of[name]
        if ungraded:
            unresolved_now += 1
            unresolved_counter[mask] += 1
        elif not blockers:
            covered_now += 1
        else:
            blocked_now += 1
            graded_counter[mask] += 1
    return (
        covered_now,
        blocked_now,
        unresolved_now,
        list(graded_counter.items()),
        list(unresolved_counter.items()),
    )


def _rank_bundles(candidates, bit_of, covered_now, graded_masks, unresolved_masks, max_k):
    best_by_size = {}
    optimal_by_size = {}
    for k in range(1, max_k + 1):
        scored = []
        best_unlock = -1
        best_set = set()
        for bundle in combinations(candidates, k):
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
        top_rows = heapq.nsmallest(TOP_K, scored)
        size_key = str(k)
        best_by_size[size_key] = [
            dict(
                bundle=list(bundle),
                newly_unlocked=-neg_u,
                total_covered=-neg_cov,
                optimistic_total_if_ungraded_pass=opt_total,
            )
            for neg_u, neg_cov, bundle, opt_total in top_rows
        ]
        optimal_by_size[size_key] = (best_unlock, best_set)
    return best_by_size, optimal_by_size


def _select_next_test(blocked_now, unresolved_now, best_by_size, keystones, diverges):
    if blocked_now == 0 and unresolved_now > 0:
        return "Grade unmeasured checks on unresolved requests before prioritizing new capability work."
    if blocked_now == 0:
        return (
            "All observed requests are already covered. Sample fresh requests or tighten "
            "acceptance checks before adding capabilities."
        )

    best_any = max(
        (rows[0]["newly_unlocked"] for rows in best_by_size.values() if rows),
        default=0,
    )
    best_solo = best_by_size["1"][0]["newly_unlocked"] if best_by_size.get("1") else 0

    if best_any == 0:
        probe = (
            "No bundle within --max-bundle unlocks a whole request. Increase --max-bundle "
            "or decompose oversized requests to locate the smallest jointly sufficient bundle."
        )
    elif keystones and diverges:
        joined = ", ".join(keystones)
        probe = (
            f"Validate keystone capability {joined} first, then split the next experiment "
            "by cohort because optimal pairs diverge across cohorts."
        )
    elif best_solo == 0:
        probe = (
            "No single capability unlocks a whole request alone. Test the top multi-capability "
            "bundle together on blocked requests before judging any component in isolation."
        )
    elif keystones:
        joined = ", ".join(keystones)
        probe = (
            f"Test keystone capability {joined} in isolation on single-blocker requests first, "
            "then pair it with the top co-blocker on multi-blocker requests."
        )
    else:
        probe = (
            "Compare the tied top bundles on held-out requests to verify independent "
            "whole-request unlocks before committing to one backlog order."
        )

    if unresolved_now > 0:
        probe += " Grade unmeasured checks on unresolved requests before projecting full coverage."
    return probe


def analyze(stream, max_bundle=2):
    if isinstance(max_bundle, bool) or not isinstance(max_bundle, int) or max_bundle < 1:
        raise ValueError("--max-bundle must be an integer >= 1")
    rows = csv.reader(stream, strict=True)
    if next(rows, None) != HEADER:
        raise ValueError("expected header request,cohort,blockers,ungraded")

    seen = set()
    all_records = []
    cohort_records = {}
    candidate_names = set()
    for row in rows:
        if len(row) != 4:
            raise ValueError(f"line {rows.line_num} needs request, cohort, blockers, ungraded")
        req_id = row[0].strip()
        cohort = row[1].strip()
        if not req_id or not cohort:
            raise ValueError(f"line {rows.line_num} needs nonempty request and cohort")
        if req_id in seen:
            raise ValueError(f"duplicate request on line {rows.line_num}")
        seen.add(req_id)
        blockers = _parse_tokens(row[2], rows.line_num, "blockers")
        ungraded = _parse_tokens(row[3], rows.line_num, "ungraded")
        candidate_names.update(blockers)
        all_records.append((blockers, ungraded))
        cohort_records.setdefault(cohort, []).append((blockers, ungraded))

    if not seen:
        raise ValueError("expected at least one request")

    candidates = sorted(candidate_names)
    max_k = min(max_bundle, len(candidates))
    total_combinations = sum(comb(len(candidates), k) for k in range(1, max_k + 1))
    if total_combinations > MAX_COMBINATIONS:
        raise ValueError(
            f"candidate combinations ({total_combinations}) exceed limit ({MAX_COMBINATIONS})"
        )

    bit_of = {name: 1 << idx for idx, name in enumerate(candidates)}
    covered_now, blocked_now, unresolved_now, graded_masks, unresolved_masks = _partition(
        all_records, bit_of
    )
    best_by_size, global_optimal = _rank_bundles(
        candidates, bit_of, covered_now, graded_masks, unresolved_masks, max_k
    )

    active_sets = [bundles for best_u, bundles in global_optimal.values() if best_u > 0]
    if active_sets:
        common = set(candidates)
        for bundles in active_sets:
            for bundle in bundles:
                common.intersection_update(bundle)
        keystones = sorted(common)
    else:
        keystones = []

    by_cohort = {}
    cohort_size2_optimal = []
    for cohort in sorted(cohort_records):
        records = cohort_records[cohort]
        c_cov, c_blk, c_unres, c_graded, c_unres_masks = _partition(records, bit_of)
        c_best, c_opt = _rank_bundles(
            candidates, bit_of, c_cov, c_graded, c_unres_masks, max_k
        )
        by_cohort[cohort] = dict(
            requests=len(records),
            covered_now=c_cov,
            blocked_now=c_blk,
            unresolved_now=c_unres,
            best_bundles_by_size=c_best,
        )
        if "2" in c_opt and c_opt["2"][0] > 0:
            cohort_size2_optimal.append(c_opt["2"][1])

    diverges = len(cohort_size2_optimal) >= 2 and not bool(set.intersection(*cohort_size2_optimal))
    probe = _select_next_test(blocked_now, unresolved_now, best_by_size, keystones, diverges)
    return dict(
        requests=len(seen),
        covered_now=covered_now,
        blocked_now=blocked_now,
        unresolved_now=unresolved_now,
        best_bundles_by_size=best_by_size,
        keystones=keystones,
        by_cohort=by_cohort,
        cohort_second_choice_diverges=diverges,
        next_test=probe,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        help="request,cohort,blockers,ungraded with ;-separated tokens (use - for stdin)",
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--demo-clean", action="store_true", help="Alias for --demo (exits 0)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--max-bundle", type=int, default=2)
    args = parser.parse_args()
    is_demo = bool(args.demo or args.demo_clean)
    if sum([args.demo, args.demo_clean, args.csv is not None]) != 1:
        parser.error("supply either --demo, --demo-clean, or a CSV file")
    try:
        if is_demo:
            result = analyze(io.StringIO(DEMO), max_bundle=args.max_bundle)
        elif args.csv == "-":
            result = analyze(sys.stdin, max_bundle=args.max_bundle)
        else:
            with open(args.csv, encoding="utf-8-sig", newline="") as stream:
                result = analyze(stream, max_bundle=args.max_bundle)
    except (OSError, UnicodeDecodeError, RecursionError, csv.Error, ValueError) as error:
        parser.error(str(error))
    result["synthetic"] = is_demo
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print("Synthetic example" if is_demo else "Saved observations")
    print(
        f"{result['covered_now']}/{result['requests']} covered now, "
        f"{result['blocked_now']} blocked, {result['unresolved_now']} unresolved."
    )
    for size, rows in result["best_bundles_by_size"].items():
        if rows:
            top = rows[0]
            label = "+".join(top["bundle"])
            print(
                f"size {size}  best {label}: +{top['newly_unlocked']} unlocked, "
                f"{top['total_covered']} covered "
                f"({top['optimistic_total_if_ungraded_pass']} if ungraded pass)"
            )
    print("Keystones:", ", ".join(result["keystones"]) if result["keystones"] else "none")
    if len(result["by_cohort"]) >= 2:
        for cohort, summary in result["by_cohort"].items():
            pair_rows = summary["best_bundles_by_size"].get("2", [])
            if pair_rows:
                best_pair = "+".join(pair_rows[0]["bundle"])
                gains = pair_rows[0]["newly_unlocked"]
                print(f"cohort {cohort}: best pair {best_pair} (+{gains} unlocked)")
    print(result["next_test"])


if __name__ == "__main__":
    main()
