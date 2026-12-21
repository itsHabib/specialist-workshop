"""Measure a choice, freeze a rule and check it on new cases. All work stays local."""

from pathlib import Path
from tempfile import TemporaryDirectory

from . import contracts, core, experiment, measure


def _measurement(token):
    # A replay checks the recorded representation as well as the numeric value.
    try:
        return int(token)
    except ValueError:
        return float(token)


def add_parser(commands):
    lab = commands.add_parser("lab", help="build an offline decision lab", description=__doc__)
    actions = lab.add_subparsers(dest="lab_action", required=True)
    budget = actions.add_parser("budget", help="compare two search orders at equal attempt limits")
    budget.add_argument("study", type=Path, metavar="STUDY.json")
    budget.add_argument("--attempts", type=int, required=True, help="last attempt limit to compare")
    budget.add_argument("--pairs", type=Path, metavar="NEW.json", help="export the last limit for lab compare")
    compare = actions.add_parser("compare", help="compare matched runs and find the first different check")
    source = compare.add_mutually_exclusive_group(required=True)
    source.add_argument("pairs", nargs="?", type=Path, metavar="PAIRS.json")
    source.add_argument("--example", action="store_true", help="run an example with search replies")
    source.add_argument("--stress-example", action="store_true",
                        help="try a timing change against an independent event log")
    compare.add_argument("--out", type=Path, metavar="FOLDER", help="also write an offline comparison lab")
    init = actions.add_parser("init", help="start an empty project for your own decision")
    init.add_argument("--goal", required=True, help="the question this experiment should answer")
    init.add_argument("--unit", required=True, help="score unit, higher is better")
    init.add_argument("--action", action="append", required=True, metavar="ID=DESCRIPTION")
    init.add_argument("--field", action="append", required=True, metavar="NAME=TYPE",
                      help="input known before deciding (number, category, boolean or text)")
    init.add_argument("--out", type=Path, required=True, metavar="PROJECT.json")
    demo = actions.add_parser("demo", help="measure gzip on generated messages and build a lab")
    run = actions.add_parser("run", help="choose from training groups and check on fresh cases")
    render = actions.add_parser("render", help="reproduce a saved check and write a new HTML file")
    queue = actions.add_parser("next", help="rank missing training measurements and explain why")
    record = actions.add_parser("record", help="fill one missing training value in a new project copy")

    for command in (run, queue, record):
        command.add_argument("project", type=Path, metavar="PROJECT.json",
                             help="Workshop project with task, unit and cases")
    for command in (demo, run):
        command.add_argument("--out", type=Path, required=True, metavar="FOLDER",
                             help="new folder for index.html, evidence.json and any fitted decision.py")
    run.add_argument("--check", type=Path, required=True, metavar="CASES.json",
                     help="JSON array of split=check rows with fresh IDs and groups")
    render.add_argument("evidence", type=Path, metavar="EVIDENCE.json")
    render.add_argument("--out", type=Path, required=True, metavar="FILE", help="new HTML file")
    queue.add_argument("--limit", type=int, default=5, help="maximum requests to return (default 5)")
    record.add_argument("--case", required=True, metavar="ID")
    record.add_argument("--action", required=True, metavar="LABEL")
    record.add_argument("--value", type=_measurement, required=True, metavar="NUMBER", help="higher is better")
    record.add_argument("--out", type=Path, required=True, metavar="NEW.json", help="new project file")


def _freeze(project, added):
    proposal = experiment.plan(project, budget=6, added=added)
    return experiment.freeze(proposal, proposal["sweep"]["selected"])


def _demo():
    import secrets
    from workshop import message_example as messages

    project = messages.project()
    added = {}
    for _ in range(6):
        request = measure.inspect_training(project, limit=1)["requests"][0]
        key = request["id"]
        saved = messages.replay(key)["saved"]
        project = measure.complete_case(project, key, {"gzip": saved})
        added[key] = ["gzip"]
    frozen = _freeze(project, added)
    return frozen, messages.new_batch(secrets.token_hex, [])


def _render(bundle):
    from .lab_view import render
    return render(bundle)


def _build(bundle, out):
    from .portable import export_python

    frozen = bundle["frozen"]
    unit = frozen["proposal"]["project"]["unit"]
    model = frozen["model"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".lab-") as scratch:
        stage = Path(scratch) / "lab"
        stage.mkdir(mode=0o700)
        core.write_new(stage / "evidence.json", bundle)
        if model is not None:
            source = export_python(model, frozen["sha256"], unit)
            (stage / "decision.py").write_text(source, encoding="utf-8")
        (stage / "index.html").write_text(_render(bundle), encoding="utf-8")
        core._rename_without_replacing(stage, out)
    report = bundle["receipt"]["comparison"]
    return dict(html=str(out / "index.html"), evidence=str(out / "evidence.json"),
                decision=str(out / "decision.py") if model is not None else None,
                reproduced=True, key=frozen["sha256"], choice=frozen["choice"], unit=unit,
                total=report["total"], scored=report["scored"], net=report["net"],
                wins=report["wins"], losses=report["losses"], unknown=report["unknown"])


def run(args):
    action = args.lab_action
    if action == "budget":
        from .budget import compare_budget

        report, pairs = compare_budget(contracts.read_json(args.study), args.attempts)
        if args.pairs is not None:
            core.write_new(args.pairs.expanduser(), pairs)
        return report
    if action == "compare":
        from .paired_view import compare

        return compare(args.pairs, args.out, stress=args.stress_example)
    if action == "next":
        return measure.inspect_training(contracts.read_json(args.project), args.limit)

    out = args.out.expanduser()
    if out.exists() or out.is_symlink():
        raise ValueError(f"Output already exists at {out}. Choose a new --out path.")
    if action == "init":
        from . import lab, scaffold

        task = scaffold.define_task(out.stem, args.goal, args.action, args.field)
        project = dict(task=task, unit=args.unit, cases=[])
        lab._validate_project(project)
        core.write_new(out, project)
        return dict(project=str(out), goal=task["question"], labels=task["labels"], unit=args.unit,
                    cases=0)
    if action == "record":
        project = contracts.read_json(args.project)
        updated = measure.complete_case(project, args.case, {args.action: args.value})
        core.write_new(out, updated)
        return dict(project=str(out), case=args.case, action=args.action, value=args.value)
    if action == "render":
        bundle = experiment.reproduce(contracts.read_json(args.evidence))
        if bundle["receipt"] is None:
            raise ValueError("Choose evidence from a completed check.")
        with core.new_output_file(out) as handle:
            handle.write(_render(bundle))
        return dict(html=str(out), reproduced=True, key=bundle["frozen"]["sha256"])

    if action == "demo":
        frozen, cases = _demo()
    else:
        frozen = _freeze(contracts.read_json(args.project), {})
        cases = contracts.read_json(args.check)
    receipt = experiment.grade(frozen, cases)
    return _build(experiment.reproduce(dict(frozen=frozen, receipt=receipt)), out)
