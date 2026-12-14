"""Private decision export. The report opens offline and the replay needs only Python."""

from hashlib import sha256
from html import escape
from inspect import getsource
from io import BytesIO
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


def _replay(files):
    """Compare the downloaded program's actual decisions to every checked row."""
    from fractions import Fraction
    from hashlib import sha256
    import json
    from pathlib import Path
    from runpy import run_path

    folder = Path(__file__).resolve().parent
    for name, expected in files.items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name} differs from the original download.")
    data = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    receipt = data["receipt"]
    saved = receipt["comparison"]
    module = run_path(str(folder / "decision.py")) if "decision.py" in files else None
    if module and module["EXPERIMENT"] != receipt["frozen_sha256"]:
        raise SystemExit("The program belongs to a different experiment.")
    total, scored = Fraction(0), 0
    for case, row in zip(receipt["cases"], saved["cases"], strict=True):
        original = case["incumbent"]
        result = module["decide"](case["state"], case["candidates"], original) if module else {
            "action": original, "proposed": original, "reasons": []}
        if case["id"] != row["id"] or any(result[k] != row[k] for k in ("action", "proposed", "reasons")):
            raise SystemExit(f"Decision changed on case {case['id']!r}.")
        value = case["values"][result["action"]]
        if value is not None:
            total += Fraction(value) - Fraction(case["values"][original])
            scored += 1
    net = (int(total) if total.denominator == 1 else float(total)) if scored else None
    if net != saved["net"] or scored != saved["scored"]:
        raise SystemExit("The saved total did not reproduce.")
    print(f"Replayed {saved['total']} decisions. {scored} scored. Net vs original = {net}.")
    for name in files:
        if name.startswith("choices-"):
            sheet = json.loads((folder / name).read_text(encoding="utf-8"))
            gains = []
            for case, row in zip(receipt["cases"], saved["cases"], strict=True):
                a = case["values"][sheet["choices"][case["id"]]]
                b = case["values"][row["action"]]
                if a is not None and b is not None:
                    gains.append(Fraction(a) - Fraction(b))
            delta = sum(gains, Fraction(0))
            change = (int(delta) if delta.denominator == 1 else float(delta)) if gains else None
            print(f"{sheet['name']} vs saved = {change} on {len(gains)} shared cases.")


def _amount(n):
    return "Unknown" if n is None else f"{n:+,}" if n else "0"


def report(item, comparisons):
    """One score unit and one reference for each row. Do not rank incomplete rows."""
    locked = item["frozen"]
    proposal = locked["proposal"]
    project = proposal["project"]
    checked = item["receipt"]
    stats = checked["comparison"]
    total = stats["total"]
    chosen = next(t["name"] for t in proposal["sweep"]["trials"] if t["id"] == locked["choice"])
    rows = [(chosen, "Saved choice", stats)]
    if locked["model"]:
        rows.append(("Original choices", "Reference", dict(scored=total, net=0)))
    if "previous" in stats:
        rows.append(("Previous version" if "parent" in proposal else "Earlier suggestion",
                     "Checked alongside", stats["previous"]))
    for fixed in stats["fixed"]:
        rows.append(("Always " + fixed["action"], "When available", fixed))
    for i, item in enumerate(comparisons, 1):
        rows.append((item["sheet"]["name"], f"Added after check · choices-{i}.json", item["result"]))
    complete = [r for r in rows if r[2]["scored"] == total]
    incomplete = [r for r in rows if r[2]["scored"] != total]
    complete.sort(key=lambda r: -r[2]["net"])
    unit = escape(project["unit"])
    if incomplete:
        advice = "Some scores are missing. Totals over different cases cannot establish a winner."
    elif stats["net"] < complete[0][2]["net"]:
        advice = "The saved choice fell behind. Check the leading alternative on fresh groups before switching."
    elif stats["net"] == 0:
        advice = "The saved choice tied the original. There is no measured gain here."
    elif stats["groups"] < 2 or stats["vs_current"]["min_without_one_group"] <= 0:
        advice = "One group can account for the gain. Gather more independent examples before switching."
    elif sum(data["net"] == stats["net"] for _, _, data in complete) > 1:
        advice = "The saved choice tied for first. Look for the simpler option."
    else:
        advice = "The saved choice led on this batch. Try it alongside the original on new arrivals."
    table = []
    for name, detail, data in complete + incomplete:
        status = "" if data["scored"] == total else " · Incomplete"
        table.append(f'<tr><th scope="row">{escape(name)}<small>{detail}{status}</small></th>'
                     f'<td>{data["scored"]}/{total}</td><td>{_amount(data["net"])}</td></tr>')
    task = escape(project["task"]["name"])
    policy = ("The exported decision.py retains the original whenever it declines to suggest an action."
              if locked["model"] else "The original behavior was retained. No fitted program is included.")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{task} · Decision report</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;max-width:790px;padding:4vw;background:#f8f8f3;color:#192f27;
font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}}
header{{display:flex;justify-content:space-between;gap:8px;font-weight:600;font-size:13px;color:#176447}}
h1{{font:normal clamp(32px,5vw,48px)/1.08 Georgia,serif;letter-spacing:-.04em;margin:32px 0 16px}}
h2{{font-size:20px;margin:24px 0 8px}}p{{margin:8px 0}}section{{padding:18px 20px;border-radius:12px;
background:#143e32;color:#fff;margin:20px 0}}section b{{color:#c5f6c2}}section p{{margin:4px 0}}
table{{border-collapse:collapse;width:100%;table-layout:fixed;font-size:15px}}tr{{break-inside:avoid}}
td,th{{text-align:right;padding:11px 0;border-bottom:1px solid #ccd7cc}}th:first-child{{width:47%;text-align:left}}
small,thead{{display:block;color:#506459;font-size:13px;font-weight:400}}thead{{display:table-header-group}}
td:last-child{{font-weight:650}}code{{font-size:13px}}footer{{margin-top:24px;border-top:1px solid #ccd7cc;padding-top:12px}}
@media(max-width:450px){{body{{font-size:15px}}table{{font-size:14px}}small{{font-size:12px}}}}
@media print{{body{{padding:0;background:white}}section{{background:white;color:#192f27;padding:0}}section b{{color:#16452f}}}}
</style></head><body>
<header>Specialist Workshop <span>Private decision report</span></header>
<h1>{task}</h1>
<p>{total} checked cases across {stats['groups']} groups. Higher totals are better.</p>
<section><b>Saved choice · {escape(chosen)}</b><p>{advice}</p></section>
<h2>Gain over the original choices</h2>
<p>Unit · {unit}</p>
<table><thead><tr><th>Strategy</th><th>Scored</th><th>Gain</th></tr></thead>
<tbody>{''.join(table)}</tbody></table>
<p>When a fixed action was unavailable, the original choice stood. Any added comparison reuses these cases.</p>
<h2>Where the saved choice changed the result</h2>
<p>{stats['wins']} wins · {stats['losses']} losses · {stats['ties']} ties · {stats['fallbacks']} fallbacks · {stats['unknown']} unknown</p>
<p>{policy} Scores cover only the supplied outcomes. They cannot establish performance on other data.</p>
<h2>Reproduce this report</h2>
<p>Open a terminal in your unzipped folder. For a download you trust, run <code>python3 -BIS replay.py</code>
with Python 3.10 or later. This checks file integrity and replays saved choices from the recorded inputs.
It does not repeat the original measurements or train a new rule.</p>
<p>Keep the folder private. <code>evidence.json</code> contains the original inputs and results.</p>
<footer><small>Version · {locked['sha256']}<br>Check · {checked['sha256']}</small></footer></body></html>"""


def bundle(files):
    """Use only fixed filenames. Bind the replay to these exact bytes, including the report."""
    checks = {name: sha256(value).hexdigest() for name, value in files.items()}
    script = getsource(_replay) + f"\n\nif __name__ == '__main__':\n    _replay({checks!r})\n"
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, content in {**files, "replay.py": script.encode()}.items():
            archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    return stream.getvalue()
