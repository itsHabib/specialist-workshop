"""Trace lost distinctions in a sequence of decision inputs using verified alternatives."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
import json

from .shared_plan import SharedPlanCase, _observation_key, _prepare, _shared_bounds, _snapshot

State = Mapping[str, object]


def _partition(cases):
    groups = {}
    for i, case in enumerate(cases):
        key = _observation_key(case.visible, case.acceptable, case.answers)
        groups.setdefault(key, []).append(i)
    return [tuple(rows) for rows in groups.values()]


def _totals(groups, score):
    lower, upper = zip(*(score(rows) for rows in groups))
    return list(map(sum, zip(*lower))), list(map(sum, zip(*upper)))


def _budget(groups, score):
    verified, possible = _totals(groups, score)
    size = sum(map(len, groups))

    def first_full(wins):
        return wins.index(size) if size in wins else None

    return dict(verified_zero_ask=verified[0], possible_zero_ask=possible[0],
                verified_by_budget=verified, possible_by_budget=possible,
                questions_verified=first_full(verified), questions_optimistic=first_full(possible))


def _trace_step(name, groups, previous, score):
    merges = []
    parents = {i: j for j, group in enumerate(previous) for i in group}
    for rows in groups:
        sources = {parents[i] for i in rows}
        if len(sources) == 1:
            continue
        # Compare only the affected histories. Unknown results elsewhere must
        # not hide a loss, and a loss may first appear after a question.
        old, old_possible = _totals([previous[j] for j in sources], score)
        verified, possible = score(rows)
        losses = [max(0, a - b) for a, b in zip(old, possible)]
        first = next((k for k, loss in enumerate(losses) if loss), None)
        if first is not None:
            status = "loss"
        elif verified[0] == len(rows):
            status = "shared"
        elif old != old_possible or verified != possible:
            status = "unknown"
        else:
            status = "unchanged"
        merges.append(dict(rows=list(rows), status=status, first_affected_budget=first,
                           lost_at_least=max(losses), loss_by_budget=losses))
    return dict(stage=name, groups=len(groups), merges=merges, **_budget(groups, score))


def _apply(fn, cases, *, scalar):
    # Only a copy of the visible input crosses this boundary. Equal inputs must
    # give equal outputs even if the caller mutates its local copy.
    seen = {}
    values = []
    for case in cases:
        value = fn(_snapshot(case.visible))
        if scalar:
            if value is not None and type(value) not in (str, int, float, bool):
                raise ValueError("facts must return finite JSON scalars")
        elif not isinstance(value, Mapping):
            raise ValueError("stages must return mappings")
        value = _snapshot(value)
        source = json.dumps(case.visible, sort_keys=True)
        target = json.dumps(value, sort_keys=True)
        if seen.setdefault(source, target) != target:
            raise ValueError("inconsistent output for identical visible inputs")
        values.append(value)
    return values


def audit_information_loss(
    cases: Iterable[SharedPlanCase],
    *,
    stages: Mapping[str, Callable[[State], State]],
    facts: Mapping[str, Callable[[State], object]] | None = None,
    max_questions: int = 3,
    max_subsets: int = 256,
) -> dict:
    """Locate harmful merges and find a minimum set of facts to carry to the end.

    Supply only initial decision-time evidence in each case's visible mapping.
    Stages run in insertion order on the preceding visible state. Facts are
    scalar functions of the original visible state. Use deterministic functions
    and keep the available plan and question menus fixed along each history.

    Restore the input's verified win counts at every budget from zero to max_questions.
    Subsets are tested by size, then name. None means no subset recovered the
    target. Counts are in-sample bounds. Measure actual effort separately.
    Merge witnesses use zero-based input positions. A question count of None
    means the full set could not be solved within the supplied budget.
    """
    if facts is None:
        facts = {}
    if type(max_questions) is not int or max_questions < 0:
        raise ValueError("max_questions must be a nonnegative integer")
    if type(max_subsets) is not int or max_subsets < 1:
        raise ValueError("max_subsets must be a positive integer")
    for kind, funcs in (("stages", stages), ("facts", facts)):
        if not isinstance(funcs, Mapping) or any(
            type(name) is not str or not name.strip() or not callable(fn)
            for name, fn in funcs.items()
        ):
            raise ValueError(f"{kind} must map nonempty names to functions")
    if not stages or "input" in stages:
        raise ValueError("provide at least one stage and reserve 'input' for the initial state")

    original = [SharedPlanCase(*row) for row in _prepare(cases)]
    # A group of input rows has the same menu, answers and outcome evidence
    # wherever it reappears. Reuse its exact adaptive question bounds.
    @lru_cache(maxsize=4096)
    def score(rows):
        sample = original[rows[0]]
        return _shared_bounds(
            tuple(sorted(sample.acceptable)), tuple(sorted(sample.answers)),
            [original[i].acceptable for i in rows], [original[i].answers for i in rows],
            max_questions,
        )

    current = original
    groups = _partition(current)
    trace = [_trace_step("input", groups, groups, score)]
    for name, fn in stages.items():
        projected = _apply(fn, current, scalar=False)
        current = [replace(case, visible=v) for case, v in zip(current, projected)]
        previous, groups = groups, _partition(current)
        trace.append(_trace_step(name, groups, previous, score))

    before = _budget(groups, score)
    target = trace[0]["verified_by_budget"]
    tested = 0
    selected = None
    after = None
    if before["verified_by_budget"] == target:
        selected, after = [], _budget(groups, score)
    else:
        columns = {name: _apply(fn, original, scalar=True) for name, fn in facts.items()}
        for size in range(1, len(columns) + 1):
            for names in combinations(sorted(columns), size):
                if tested >= max_subsets:
                    raise ValueError("max_subsets exceeded before finding a minimum")
                tested += 1
                enriched = [
                    replace(case, visible={"current": case.visible,
                                           "retained": [columns[n][i] for n in names]})
                    for i, case in enumerate(current)
                ]
                trial = _budget(_partition(enriched), score)
                if trial["verified_by_budget"] == target:
                    selected = list(names)
                    after = trial
                    break
            if selected is not None:
                break

    saved = None
    if after is not None and all(
        b["questions_verified"] is not None and b["questions_verified"] == b["questions_optimistic"]
        for b in (before, after)
    ):
        saved = before["questions_verified"] - after["questions_verified"]

    return dict(
        cases=len(current), trace=trace,
        first_merge=next((s["stage"] for s in trace if s["merges"]), None),
        first_verified_loss=next((s["stage"] for s in trace
                                  if any(m["status"] == "loss" for m in s["merges"])), None),
        minimum_facts=selected, subsets_tested=tested, before=before, after=after,
        worst_case_questions_saved=saved,
    )
