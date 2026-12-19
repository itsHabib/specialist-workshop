"""Compare complete plans against a fixed goal. Pure Python, local data only."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def string(value):
    return isinstance(value, str) and value and value == value.strip() and value.isprintable()


def fields(obj, required, optional=()):
    require(isinstance(obj, dict) and set(required) <= obj.keys() <= set(required) | set(optional),
            f"expected fields {required}, optional {optional}")


def names(items, label, allow_empty=False):
    require(isinstance(items, list) and (items or allow_empty)
            and all(map(string, items)) and len(items) == len(set(items)),
            f"expected distinct names in {label}")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def load(path):
    def unique(pairs):
        require(len(pairs) == len(dict(pairs)), "duplicate JSON key")
        return dict(pairs)

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def validate(goal):
    """Require one connected acyclic graph. Return prerequisites before dependents."""
    fields(goal, ("outcome", "finish", "checks", "cases", "fresh", "plans", "baseline"))
    require(string(goal["outcome"]), "state a user outcome")
    for part in ("cases", "fresh"):
        names(goal[part], part)
    require(set(goal["cases"]).isdisjoint(goal["fresh"]), "fresh cases overlap development")
    plans = goal["plans"]
    require(isinstance(plans, dict) and len(plans) >= 2 and string(goal["baseline"])
            and goal["baseline"] in plans, "need a baseline and at least one alternative")
    reference = plans[goal["baseline"]]
    fields(reference, ("rank", "settings"))
    require(isinstance(reference["settings"], dict), "invalid baseline settings")
    seen = set()
    for name, plan in plans.items():
        fields(plan, ("rank", "settings"))
        require(string(name) and type(plan["rank"]) is int and plan["rank"] >= 0,
                "each plan needs a name and a nonnegative integer rank")
        settings = plan["settings"]
        require(isinstance(settings, dict) and settings and all(map(string, settings))
                and all(map(string, settings.values())), f"invalid settings for {name}")
        require(settings.keys() == reference["settings"].keys(),
                "all plans need the same setting names")
        key = tuple(sorted(settings.items()))
        require(key not in seen, "two plans have identical settings")
        seen.add(key)
    checks = goal["checks"]
    require(isinstance(checks, dict) and string(goal["finish"]), "invalid checks or finish")
    order = []
    visiting = set()

    def visit(key):
        require(key in checks and string(key), f"unknown check {key}")
        require(key not in visiting, f"cycle at {key}")
        if key in order:
            return
        rule = checks[key]
        fields(rule, ("test", "needs"), ("min", "max"))
        require(string(rule["test"]), f"describe measurement for {key}")
        bounds = [rule[b] for b in ("min", "max") if b in rule]
        require(bounds and all(type(v) is int for v in bounds) and bounds[0] <= bounds[-1],
                f"invalid integer bounds for {key}")
        names(rule["needs"], key, allow_empty=True)
        visiting.add(key)
        for dep in rule["needs"]:
            visit(dep)
        visiting.remove(key)
        order.append(key)

    visit(goal["finish"])
    require(len(order) == len(checks), "every check must lead to finish")
    return order


def form(goal, decision=None):
    """A blank form cannot pass. Bind confirmation to a specific development result."""
    if decision is None:
        plans, cases = goal["plans"], goal["cases"]
    else:
        require(decision["pick"] is not None, "no unique eligible plan to confirm")
        plans, cases = [decision["pick"]], goal["fresh"]
    return {"goal": digest(goal), "selection": digest(decision) if decision else None,
            "run": "", "observations": {
                p: {c: dict.fromkeys(goal["checks"]) for c in cases} for p in plans}}


def evaluate(goal, data, decision=None):
    order = validate(goal)
    expected = form(goal, decision)
    fields(data, expected.keys())
    require(data["goal"] == expected["goal"] and data["selection"] == expected["selection"],
            "evidence belongs to another goal or decision")
    require(string(data["run"]), "provide a distinct run identifier")
    rows = data["observations"]
    require(isinstance(rows, dict) and rows.keys() <= expected["observations"].keys(),
            "unexpected plan for this phase")
    reports = {}
    for plan, cases in expected["observations"].items():
        entries = rows.get(plan, {})
        require(isinstance(entries, dict) and entries.keys() <= cases.keys(), "unexpected case")
        failed, missing, first = [], [], []
        passed = []
        for case in cases:
            row = entries.get(case, {})
            require(isinstance(row, dict) and row.keys() <= goal["checks"].keys(),
                    f"unexpected measurement at {plan}/{case}")
            blocked = set()
            for key in order:
                rule = goal["checks"][key]
                value = row.get(key)
                require(value is None or value == "error" or type(value) is int,
                        f"{plan}/{case}/{key} needs integer, null or error")
                upstream = any(dep in blocked for dep in rule["needs"])
                if upstream:
                    blocked.add(key)
                if value is None:
                    state = "missing"
                elif value == "error" or not rule.get("min", value) <= value <= rule.get("max", value):
                    state = "failed"
                else:
                    continue
                record = {"case": case, "check": key, "value": value}
                (failed if state == "failed" else missing).append(record)
                if not upstream:
                    first.append({**record, "state": state})
                blocked.add(key)
            if not blocked:
                passed.append(case)
        reports[plan] = {"state": "fail" if failed else "open" if missing else "pass",
                         "passed": passed, "failed": failed, "missing": missing, "first": first}
    return reports


def contrast(goal, reports, base, plan):
    """Compare two plans. Missing observations cannot count as repairs."""
    left, right = reports[base], reports[plan]
    settings = goal["plans"][plan]["settings"]
    changes = [k for k in sorted(settings)
               if settings[k] != goal["plans"][base]["settings"][k]]
    before, after = set(left["passed"]), set(right["passed"])
    return {"changed": changes,
            "rescued": sorted(after & {x["case"] for x in left["failed"]}),
            "regressed": sorted(before & {x["case"] for x in right["failed"]}),
            "lost_evidence": sorted((before - after) - {x["case"] for x in right["failed"]})}


def compare(goal, data):
    reports = evaluate(goal, data)
    base = goal["baseline"]
    ranks = {name: spec["rank"] for name, spec in goal["plans"].items()}
    ordered = sorted(reports, key=lambda p: (ranks[p], p))
    eligible = [p for p in ordered if reports[p]["state"] == "pass"]
    best = [p for p in eligible if ranks[p] == ranks[eligible[0]]]
    pick = best[0] if len(best) == 1 else None
    pending = [p for p in ordered if reports[p]["state"] == "open"
               and (not best or ranks[p] <= ranks[best[0]])]
    contrasts = {p: contrast(goal, reports, base, p) for p in ordered if p != base}
    # A repair can require two choices. Find the closest measured one-change
    # comparisons to the winner, even when neither plan is the baseline.
    witnesses = []
    if pick is not None:
        for p in ordered:
            if p == pick:
                continue
            pair = contrast(goal, reports, p, pick)
            if len(pair["changed"]) == 1 and pair["rescued"]:
                witnesses.append({"from": p, "to": pick, "setting": pair["changed"][0],
                                  "cases": pair["rescued"]})
    if len(best) > 1:
        action = f"Tied passes {best}. Resolve the preference before using fresh cases."
    elif pending:
        p = pending[0]
        gap = reports[p]["first"][0]
        action = f"Measure {p} / {gap['case']} / {gap['check']} before claiming overall preference."
    elif pick is None:
        gap = reports[base]["first"][0]
        action = f"Replay {base} / {gap['case']} at {gap['check']}. Change one setting and recheck downstream."
    else:
        action = f"Freeze {pick}. Check only this plan on fresh cases."
    return {"goal": digest(goal), "development": digest(data), "pick": pick,
            "best_verified": best, "open_rivals": pending, "plans": reports, "contrasts": contrasts, "one_change": witnesses, "next": action}


def confirm(goal, data, selection, fresh):
    require(digest(compare(goal, data)) == digest(selection), "development decision changed")
    reports = evaluate(goal, fresh, selection)
    require(fresh["run"] != data["run"], "fresh run reused the development identifier")
    pick = selection["pick"]
    state = reports[pick]["state"]
    action = {"pass": "Keep the bounded result and a counterexample. Recheck on changed inputs.",
              "fail": "Stop. Preserve the failure. Use a new reserved set after revision.",
              "open": "Collect missing evidence for the frozen plan before deciding."}
    return {"pick": pick, "selection": digest(selection), "confirmation": digest(fresh),
            "state": state, "plans": reports, "open_rivals": selection["open_rivals"],
            "next": action[state]}


def describe(goal, report):
    print(goal["outcome"])
    for name, result in report["plans"].items():
        print(f"{name} [{result['state']}] rank {goal['plans'][name]['rank']}, "
              f"{len(result['passed'])} passed, {len(result['failed'])} failed checks, "
              f"{len(result['missing'])} missing checks")
        for gap in result["first"][:3]:
            print(f"  {gap['case']} / {gap['check']} {gap['state']} ({gap['value']})")
        diff = report.get("contrasts", {}).get(name)
        if diff:
            print(f"  Changed {diff['changed']}, rescued {diff['rescued']}, "
                  f"regressed {diff['regressed']}, lost evidence {diff['lost_evidence']}")
    if "development" in report:
        print("Best verified by declared rank:", report["best_verified"] or "none")
        for pair in report["one_change"]:
            print(f"  Retest {pair['setting']} alone on {pair['cases']} "
                  f"({pair['from']} -> {pair['to']})")
    if report["open_rivals"]:
        print("Equal or preferred plans still missing evidence:", report["open_rivals"])
    print(report["next"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("plan", "compare", "confirm"):
        sub = commands.add_parser(mode)
        sub.add_argument("goal")
        if mode != "plan":
            sub.add_argument("development")
        if mode == "confirm":
            sub.add_argument("decision")
            sub.add_argument("fresh")
        options = sub.add_mutually_exclusive_group()
        if mode != "confirm":
            options.add_argument("--form", action="store_true")
        options.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        goal = load(args.goal)
        order = validate(goal)
        if args.mode == "plan":
            result = {"goal": digest(goal), "backward": list(reversed(order))}
            if args.form:
                result = form(goal)
            elif not args.json:
                print(goal["outcome"])
                for key in result["backward"]:
                    r = goal["checks"][key]
                    print(f"{key} needs {r['needs']} — {r['test']} "
                          f"[{r.get('min', '-inf')}, {r.get('max', 'inf')}]")
                return 0
        else:
            data = load(args.development)
            if args.mode == "compare":
                result = compare(goal, data)
                if args.form:
                    result = form(goal, result)
            else:
                result = confirm(goal, data, load(args.decision), load(args.fresh))
            if not (args.json or getattr(args, "form", False)):
                describe(goal, result)
                return 0 if result["pick"] and result.get("state", "pass") == "pass" else 1
        print(json.dumps(result, indent=2, allow_nan=False))
        return 1 if result.get("pick", True) is None or result.get("state", "pass") != "pass" else 0
    except (OSError, ValueError, RecursionError) as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
