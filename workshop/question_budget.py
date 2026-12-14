"""Compare the fewest truthful answers that suffice in hindsight with one asking policy."""

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
import json
from math import comb, isfinite


@dataclass(frozen=True)
class QuestionCase:
    """Only visible and the question names may be known before asking."""

    case_id: str
    visible: Mapping[str, object]
    answers: Mapping[str, bool | None]


def _snapshot(value):
    """Copy JSON data without preserving aliases or input key order."""
    if isinstance(value, Mapping) and all(type(k) is str for k in value):
        return {k: _snapshot(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_snapshot(v) for v in value]
    if value is None or type(value) in (str, bool, int) or (type(value) is float and isfinite(value)):
        return value
    raise ValueError("visible must contain only finite JSON data with string keys")


def _prepare(cases, max_questions, max_replays):
    seen = set()
    prepared = []
    count = 0
    for case in cases:
        if not isinstance(case, QuestionCase) or type(case.case_id) is not str or not case.case_id.strip():
            raise ValueError("each QuestionCase needs a nonempty string case_id")
        if case.case_id in seen:
            raise ValueError("duplicate case_id")
        seen.add(case.case_id)
        if not isinstance(case.visible, Mapping) or not isinstance(case.answers, Mapping):
            raise ValueError("visible and answers must be mappings")
        answers = dict(case.answers)
        if any(type(q) is not str or not q.strip() for q in answers):
            raise ValueError("question names must be nonempty strings")
        if any(a is not None and type(a) is not bool for a in answers.values()):
            raise ValueError("answers must be bool or None")

        known = tuple(sorted(q for q, a in answers.items() if a is not None))
        for size in range(min(max_questions, len(known)) + 1):
            count += comb(len(known), size)
            if count > max_replays:
                raise ValueError("truthful subsets exceed max_replays across cases")
        prepared.append((case.case_id, _snapshot(case.visible), answers, known))
    if not prepared:
        raise ValueError("provide at least one case")
    return prepared


def _ask(visible, answers, select, limit):
    remaining = tuple(sorted(answers))
    history = {}
    while remaining and len(history) < limit:
        name = select(deepcopy(visible), remaining, history.copy())
        if name is None:
            break
        if type(name) is not str or name not in remaining:
            raise ValueError("select must return a remaining question or None")
        history[name] = answers[name]
        remaining = tuple(q for q in remaining if q != name)
    return tuple(history)


def _record_first_choice(groups, visible, answers, grades):
    # Exactly the inputs the selector sees before its first ask. Preserve
    # distinct JSON types and hide which questions have known answers.
    menu = tuple(sorted(answers))
    key = (json.dumps(visible, sort_keys=True), menu)
    choices = groups.setdefault(key, {})
    for question in (None, *menu):
        evidence = (question,) if answers.get(question) is not None else ()
        result = grades[evidence]
        wins, possible, size = choices.get(question, (0, 0, 0))
        choices[question] = (wins + (result is True), possible + (result is not False), size + 1)


def _first_choice_bound(groups):
    # Each group must take one common action, including the option to stop.
    # Unknown grades count as failures below and successes above.
    return dict(
        groups=len(groups),
        singleton_groups=sum(choices[None][2] == 1 for choices in groups.values()),
        lower_wins=sum(max(v[0] for v in choices.values()) for choices in groups.values()),
        upper_wins=sum(max(v[1] for v in choices.values()) for choices in groups.values()),
    )


def evaluate_question_budget(
    cases: Iterable[QuestionCase],
    replay: Callable[[dict, dict[str, bool]], object],
    select: Callable[[dict, tuple[str, ...], dict[str, bool | None]], str | None],
    *,
    grade: Callable[[str, object], bool | None] | None = None,
    max_questions: int = 3,
    max_replays: int = 10_000,
) -> dict:
    """Count whole-case wins at each budget from zero through max_questions.

    Use deterministic callbacks. Supply only information available at decision
    time in visible and the menu of names. Keep hidden data out of select,
    including its closure. A None answer costs one ask and appears in select's
    history but adds no evidence to replay. Replay must depend only on the
    visible input and an unordered set of revealed facts. If grade is given,
    it receives the private case ID and replay output for independent scoring.
    Otherwise replay returns the grade directly. A None grade means unmeasured.

    Hindsight can choose any subset within budget. The selector gets its actual
    prefix, even after a win. Gains and regressions compare measured outcomes
    with the empty subset. An exact minimum requires all smaller subsets to
    fail. Missing evidence that affects this conclusion is unresolved. Censored
    means all tested subsets failed within budget, with no claim beyond it.

    first_choice_bound fits the best deterministic one-question policy on
    this sample, including stopping. Identical visible JSON and menus require
    the same choice. This diagnostic uses grades and cannot predict transfer.
    """
    if type(max_questions) is not int or max_questions < 0:
        raise ValueError("max_questions must be a nonnegative integer")
    if type(max_replays) is not int or max_replays < 1:
        raise ValueError("max_replays must be a positive integer")
    prepared = _prepare(cases, max_questions, max_replays)
    # Freeze all choices before grading even the first case.
    paths = [_ask(v, a, select, max_questions) for _, v, a, _ in prepared]
    counts = dict(wins=0, losses=0, unknown=0, gains=0)
    rows = [
        dict(budget=k, hindsight=counts.copy(),
             selector=dict(counts, regressions=0, asks=0, unanswered=0))
        for k in range(max_questions + 1)
    ]
    histogram = {str(k): 0 for k in range(max_questions + 1)}
    censored = unresolved = replays = 0
    groups = {}
    outcome = {True: "wins", False: "losses", None: "unknown"}

    for (case_id, visible, answers, known), path in zip(prepared, paths):
        grades = {}
        first_win = first_unknown = max_questions + 1
        for size in range(min(len(known), max_questions) + 1):
            for subset in combinations(known, size):
                prediction = replay(deepcopy(visible), {q: answers[q] for q in subset})
                result = prediction if grade is None else grade(case_id, prediction)
                if result is not None and type(result) is not bool:
                    raise ValueError("grade or direct replay must return bool or None")
                grades[subset] = result
                if result is True:
                    first_win = min(first_win, size)
                elif result is None:
                    first_unknown = min(first_unknown, size)
        replays += len(grades)
        if max_questions:
            _record_first_choice(groups, visible, answers, grades)
        if first_unknown < first_win:
            unresolved += 1
        elif first_win <= max_questions:
            histogram[str(first_win)] += 1
        else:
            censored += 1

        baseline = grades[()]
        for k, row in enumerate(rows):
            best = True if first_win <= k else None if first_unknown <= k else False
            hindsight = row["hindsight"]
            hindsight[outcome[best]] += 1
            hindsight["gains"] += baseline is False and best is True

            asked = path[:k]
            revealed = tuple(sorted(q for q in asked if answers[q] is not None))
            actual = grades[revealed]
            selector = row["selector"]
            selector[outcome[actual]] += 1
            selector["gains"] += baseline is False and actual is True
            selector["regressions"] += baseline is True and actual is False
            selector["asks"] += len(asked)
            selector["unanswered"] += len(asked) - len(revealed)

    return dict(cases=len(prepared), replays=replays, minimum_histogram=histogram,
                first_choice_bound=_first_choice_bound(groups) if max_questions else None,
                censored=censored, unresolved=unresolved, by_budget=rows)
