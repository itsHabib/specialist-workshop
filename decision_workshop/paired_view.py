"""Export a portable, inspectable comparison without fitting a model."""

from pathlib import Path
from tempfile import TemporaryDirectory

from . import contracts, core, paired
from .lab_view import standalone


def _publish(path, data, report, example):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".pairs-") as scratch:
        stage = Path(scratch) / "comparison"
        stage.mkdir(mode=0o700)
        core.write_new(stage / "pairs.json", data)
        core.write_new(stage / "report.json", report)
        if example:
            source = Path(example.__file__).read_bytes()
            (stage / "example.py").write_bytes(source)
        html = standalone("paired_view", dict(data=data, report=report))
        (stage / "index.html").write_text(html, encoding="utf-8")
        core._rename_without_replacing(stage, path)


def compare(source, out, *, stress=False):
    example = None
    if source is None:
        from . import pair_example, stress_example
        example = stress_example if stress else pair_example
        data = example.example()
    else:
        data = contracts.read_json(source)
    report = paired.analyze(data)
    report["tradeoffs"] = paired.tradeoffs(report)
    summary = dict(tradeoffs=report["tradeoffs"], goal=data["goal"], total=report["total"], groups=report["groups"],
                   counts=report["counts"], stages=report["stages"])
    # Pick one concrete counterexample and one improvement as starting points.
    for kind in ("loss", "gain", "unknown", "fail"):
        row = next((r for r in report["rows"] if r["outcome"] == kind), None)
        if row is not None:
            summary.setdefault("inspect", {})[kind] = row["id"]
    if out is not None:
        path = out.expanduser()
        if path.exists() or path.is_symlink():
            raise ValueError(f"Output already exists at {path}. Choose a new --out path.")
        _publish(path, data, report, example)
        summary["html"] = str(path / "index.html")
    return summary
