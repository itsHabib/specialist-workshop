"""Closed-loop batch obligation isolation, non-monotone conflict search, and verification gates."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProbeVerdict:
    """Outcome of one batch verification probe executed from a clean snapshot."""

    passed: bool | None
    diagnostics: tuple[str, ...] = ()
    has_effect: bool = True
    timed_out: bool = False

    def __post_init__(self) -> None:
        if self.passed is not None and type(self.passed) is not bool:
            raise ValueError("passed must be bool or None")
        if type(self.has_effect) is not bool:
            raise ValueError("has_effect must be bool")
        if type(self.timed_out) is not bool:
            raise ValueError("timed_out must be bool")
        if isinstance(self.diagnostics, (str, bytes)) or not isinstance(self.diagnostics, Iterable):
            raise ValueError("diagnostics must be an iterable of nonempty strings")
        normalized = tuple(self.diagnostics)
        if any(type(item) is not str or not item.strip() for item in normalized):
            raise ValueError("diagnostics must contain only nonempty strings")
        object.__setattr__(self, "diagnostics", normalized)

    @property
    def clean_pass(self) -> bool:
        return (
            self.passed is True
            and len(self.diagnostics) == 0
            and self.has_effect is True
            and self.timed_out is False
        )


def isolate_and_verify_obligations(
    obligations: Sequence[str],
    run_probe: Callable[[tuple[str, ...]], ProbeVerdict],
    *,
    reset_snapshot: Callable[[], None] | None = None,
    max_probes: int = 32,
    repeats: int = 1,
) -> dict[str, Any]:
    """Isolate clean subsets under diagnostic masking, non-monotone conflicts, and probe limits.

    Every obligation in the initial request remains accounted for in exactly one of
    committed_clean, quarantined_manual, or unresolved so dropped items never shrink
    the completion denominator.
    """
    if isinstance(obligations, (str, bytes)) or not isinstance(obligations, Sequence):
        raise ValueError("obligations must be a nonempty sequence of unique nonempty strings")
    frozen = tuple(obligations)
    if not frozen:
        raise ValueError("obligations must not be empty")
    seen: set[str] = set()
    for item in frozen:
        if type(item) is not str or not item.strip():
            raise ValueError("each obligation must be a nonempty string")
        if item in seen:
            raise ValueError(f"duplicate obligation: {item!r}")
        seen.add(item)

    if not callable(run_probe):
        raise ValueError("run_probe must be callable")
    if reset_snapshot is not None and not callable(reset_snapshot):
        raise ValueError("reset_snapshot must be callable or None")
    if type(max_probes) is not int or max_probes < 1:
        raise ValueError("max_probes must be a positive integer")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    probes_used = 0
    resets_used = 0
    circuit_broken = False
    flaky_detected = False
    diagnostic_masked_failures = 0
    singleton_poison_set: set[str] = set()
    conflict_pairs: list[list[str]] = []
    cache: dict[tuple[str, ...], str] = {}
    last_probed_subset: tuple[str, ...] | None = None

    def _probe_subset(subset: tuple[str, ...], *, force_fresh: bool = False) -> str:
        nonlocal probes_used, resets_used, circuit_broken, flaky_detected, diagnostic_masked_failures, last_probed_subset

        prev_cached = cache.get(subset)
        if not force_fresh and prev_cached is not None:
            return prev_cached

        verdicts: list[ProbeVerdict] = []
        for _ in range(repeats):
            if probes_used >= max_probes or circuit_broken:
                break
            if reset_snapshot is not None:
                reset_snapshot()
                resets_used += 1
            probes_used += 1
            last_probed_subset = subset
            verdict = run_probe(subset)
            if not isinstance(verdict, ProbeVerdict):
                raise ValueError("run_probe must return a ProbeVerdict")
            if verdict.passed is True and (bool(verdict.diagnostics) or not verdict.has_effect):
                diagnostic_masked_failures += 1
            verdicts.append(verdict)
            if verdict.timed_out:
                circuit_broken = True
                break

        if not verdicts:
            return "unknown"

        verdict_states = {
            (
                "clean" if v.clean_pass else ("none" if v.passed is None else "fail"),
                v.timed_out,
            )
            for v in verdicts
        }
        has_none = any(v.passed is None for v in verdicts)
        if len(verdict_states) > 1:
            flaky_detected = True
            return "unknown"
        if any(v.timed_out for v in verdicts) or has_none or len(verdicts) < repeats:
            return "unknown"

        outcome = "clean" if verdicts[0].clean_pass else "fail"
        if prev_cached is not None and prev_cached != outcome:
            flaky_detected = True
        cache[subset] = outcome
        return outcome

    def _find_conflict_pair(
        clean_left: tuple[str, ...],
        rem_right: tuple[str, ...],
    ) -> tuple[int, str, str, bool] | None:
        lo = 0
        hi = len(rem_right) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            st = _probe_subset(clean_left + rem_right[: mid + 1])
            if st == "clean":
                lo = mid + 1
            elif st == "fail":
                hi = mid
            else:
                return None
        idx_r = lo
        r_bad = rem_right[idx_r]

        l_lo = 0
        l_hi = len(clean_left) - 1
        saw_pair_fail = False
        while l_lo < l_hi:
            l_mid = (l_lo + l_hi) // 2
            st = _probe_subset(clean_left[: l_mid + 1] + (r_bad,))
            if st == "clean":
                l_lo = l_mid + 1
            elif st == "fail":
                saw_pair_fail = True
                l_hi = l_mid
            else:
                return None

        if not saw_pair_fail:
            st_full = _probe_subset(clean_left + (r_bad,))
            if st_full == "unknown":
                return None
            if st_full == "clean":
                r_prefix = rem_right[: idx_r + 1]
                l_lo = 0
                l_hi = len(clean_left) - 1
                while l_lo < l_hi:
                    l_mid = (l_lo + l_hi) // 2
                    st_ctx = _probe_subset(clean_left[: l_mid + 1] + r_prefix)
                    if st_ctx == "clean":
                        l_lo = l_mid + 1
                    elif st_ctx == "fail":
                        l_hi = l_mid
                    else:
                        return None
                return idx_r, clean_left[l_lo], r_bad, False

        l_bad = clean_left[l_lo]
        pair_status = _probe_subset((l_bad, r_bad))
        if pair_status == "unknown":
            return None
        return idx_r, l_bad, r_bad, pair_status == "fail"

    def _solve_subset(
        sub: tuple[str, ...],
    ) -> tuple[tuple[str, ...], list[str], list[str]]:
        if len(sub) == 1:
            st = _probe_subset(sub)
            if st == "clean":
                return sub, [], []
            if st == "fail":
                singleton_poison_set.add(sub[0])
                return (), [sub[0]], []
            return (), [], [sub[0]]

        if probes_used >= max_probes or circuit_broken:
            return (), [], list(sub)

        mid = len(sub) // 2
        left = sub[:mid]
        right = sub[mid:]

        left_status = _probe_subset(left)
        if left_status == "clean":
            clean_left: tuple[str, ...] = left
            q_left: list[str] = []
            u_left: list[str] = []
        else:
            clean_left, q_left, u_left = _solve_subset(left)

        if right not in cache and (probes_used >= max_probes or circuit_broken):
            clean_right: tuple[str, ...] = ()
            q_right: list[str] = []
            u_right: list[str] = list(right)
        else:
            right_status = _probe_subset(right)
            if right_status == "clean":
                clean_right = right
                q_right = []
                u_right = []
            else:
                clean_right, q_right, u_right = _solve_subset(right)

        if not clean_left and not clean_right:
            return (), q_left + q_right, u_left + u_right
        if not clean_right:
            return clean_left, q_left + q_right, u_left + u_right
        if not clean_left:
            return clean_right, q_left + q_right, u_left + u_right

        comb_status = _probe_subset(clean_left + clean_right)
        if comb_status == "clean":
            return clean_left + clean_right, q_left + q_right, u_left + u_right
        if comb_status == "unknown":
            return clean_left, q_left + q_right, u_left + u_right + list(clean_right)

        q_extra: list[str] = []
        rem_right = clean_right
        merged_clean: tuple[str, ...] | None = None
        while rem_right:
            conflict = _find_conflict_pair(clean_left, rem_right)
            if conflict is None:
                break
            idx_r, l_bad, r_bad, is_pair = conflict
            if is_pair:
                conflict_pairs.append([l_bad, r_bad])
            q_extra.append(r_bad)
            rem_right = rem_right[:idx_r] + rem_right[idx_r + 1 :]
            if not rem_right:
                merged_clean = clean_left
                break
            recheck = _probe_subset(clean_left + rem_right)
            if recheck == "clean":
                merged_clean = clean_left + rem_right
                break
            if recheck == "unknown":
                break

        if merged_clean is not None:
            return merged_clean, q_left + q_right + q_extra, u_left + u_right
        return clean_left, q_left + q_right + q_extra, u_left + u_right + list(rem_right)

    full_status = _probe_subset(frozen)
    if full_status == "clean":
        candidate_commit: tuple[str, ...] = frozen
        quarantined_raw: list[str] = []
        unresolved_raw: list[str] = []
    else:
        candidate_commit, quarantined_raw, unresolved_raw = _solve_subset(frozen)

    # Final Pre-Commit Verification Gate: never commit an unverified combination.
    if candidate_commit:
        if last_probed_subset != candidate_commit:
            if circuit_broken or probes_used >= max_probes:
                gate_status = "unknown"
            else:
                gate_status = _probe_subset(candidate_commit, force_fresh=True)
        else:
            gate_status = _probe_subset(candidate_commit)
        if gate_status != "clean":
            unresolved_raw = list(candidate_commit) + unresolved_raw
            candidate_commit = ()

    committed_set = set(candidate_commit)
    quarantined_set = set(quarantined_raw)
    unresolved_set = set(unresolved_raw)

    committed_clean = [ob for ob in frozen if ob in committed_set]
    quarantined_manual = [ob for ob in frozen if ob in quarantined_set]
    unresolved = [ob for ob in frozen if ob in unresolved_set]
    singleton_poisons = [ob for ob in frozen if ob in singleton_poison_set]

    return {
        "total_obligations": len(frozen),
        "committed_clean": committed_clean,
        "quarantined_manual": quarantined_manual,
        "unresolved": unresolved,
        "singleton_poisons": singleton_poisons,
        "conflict_pairs": conflict_pairs,
        "diagnostic_masked_failures": diagnostic_masked_failures,
        "probes_used": probes_used,
        "resets_used": resets_used,
        "circuit_broken": circuit_broken,
        "flaky_detected": flaky_detected,
        "verified_completion_rate": len(committed_clean) / len(frozen),
        "manual_work_charged": len(quarantined_manual) + len(unresolved),
        "whole_request_clean": len(committed_clean) == len(frozen),
    }
