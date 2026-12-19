"""Build an offline, case-by-case inspection of a reproduced Workshop check."""

import json
from pathlib import Path

from . import check, core


def _trace(model, row):
    if model is None:
        return []
    branches = []
    core.predict(model, row["state"], row["candidates"], tree_path=branches)
    node = model["tree"]
    steps = []
    for branch in branches:
        steps.append([node["feature"], node["op"], node["value"], branch == "left"])
        node = node[branch]
    return steps


def _series(name, results):
    keys = ("net", "wins", "losses", "ties", "fallbacks", "unknown", "scored")
    return dict(name=name, rows=results["cases"], **{k: results[k] for k in keys})


def _payload(bundle):
    from workshop.message_example import checked_messages

    locked, receipt = bundle["frozen"], bundle["receipt"]
    if receipt is None:
        raise ValueError("Check a fresh batch before opening the lab.")
    proposal = locked["proposal"]
    project = proposal["project"]
    cases = receipt["cases"]
    totals = receipt["comparison"]
    series = [_series("Frozen rule" if locked["model"] else "Original choices", totals)]
    for fixed in totals["fixed"]:
        label = fixed["action"]
        series.append(dict(_series("Always " + label, check.fixed_results(cases, label)),
                           paired=fixed["paired"]))
    if "previous" in totals:
        series.append(dict(_series("Previous rule", totals["previous"]),
                           paired=totals["vs_previous"]))
    return dict(
        question=project["task"].get("question", project["task"]["name"]), unit=project["unit"],
        descriptions=project["task"].get("descriptions", {}),
        choice=locked["choice"], version=locked["sha256"], check=receipt["sha256"],
        trials=len(proposal["sweep"]["trials"]), groups=totals["groups"],
        paths=[_trace(locked["model"], row) for row in cases],
        messages=checked_messages(project, cases),
        cases=cases, series=series,
    )


def render(bundle):
    """Render a checked experiment.reproduce result. Includes check rows and learned tests, which may name training categories."""
    return standalone("lab_view", _payload(bundle))


def standalone(name, payload):
    """Render one offline view. User data is a JSON text block, never executable script."""
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    # No user-supplied strings in the template or executable script.
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")

    def asset(suffix):
        return Path(__file__).with_name(name + suffix).read_text(encoding="utf-8")

    return (asset(".html").replace("%%STYLE%%", asset(".css"))
            .replace("%%SCRIPT%%", asset(".js")).replace("%%DATA%%", data))
