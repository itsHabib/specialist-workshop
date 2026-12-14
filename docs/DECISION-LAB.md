# Decide whether to change one repeated choice

Suppose every software change runs every test. Testing just the changed files can save time. Missing a failure can cost more than the shortcut saved. Use **Decision lab** to find the costly exceptions, decide when the shortcut is worth taking, and keep a version you can restore.

Start [Workshop](../README.md#quick-start-zero-model-downloads-required) with one local worker and open [Decision lab](http://127.0.0.1:8787/lab). The two trees train on your CPU. No external provider or model download is needed.

## Try the synthetic example

1. Open **Example**. Both trees learn from 16 training runs. On ten separate development runs the simple tree breaks even. The deeper tree saves ten minutes overall. Both totals exclude one proposal with no known outcome.
2. Inspect **retry**. Only two files changed. The simple tree tries the short check and costs ten minutes. The deeper tree also considers a recent failure and runs every test. Inspect **timeout** before deciding. Even the deeper tree loses six minutes there.
3. Choose **Try different inputs** on **retry**. Change **Recent failure** to **No**. Both trees now propose the short check. This only predicts a choice. To know the time saved, you would need both checks on that run.
4. Inspect **new-theme**. Neither tree saw this category during training, so both retain the original choice. Use **Add training case** → **Try a theme change** → **Add and compare**. This adds a separate synthetic observation. The same held-out run now contributes six minutes to each total. The trees still miss **timeout**.
5. Choose what to keep, then **Save locally**. **Original choices** saves your evidence without selecting a replacement. **Export** gives you a JSON file. **History** restores an earlier save as a new version. Nothing changes outside Workshop.

These numbers illustrate how to read the comparison. They make no claim about the performance of a real test suite.

Once you save, choose **Try more rules on this save**. [Improve a decision](IMPROVE.md) lets you fill gaps, compare configurations, check a frozen version on new groups and download its Python rule. Its experiment history is separate. You can start there directly if your only data so far are the actions you took.

## Bring your own decision

Choose **Import** → **Try sample rows** for a small editable table. Or paste your own rows from a spreadsheet, including the header. Use tabs or commas. Enter a decision name and the unit you want to maximize.

```csv
id,group,split,current,number:words,value:short,value:long
a,one,train,long,30,5,2
b,two,train,long,60,4,1
c,three,train,long,180,2,5
d,four,train,long,240,2,4
e,five,dev,long,45,5,2
f,six,dev,long,170,2,4
```

Keep the first four headers. Prefix each input with its type and each action with `value:`. Here `short` and `long` are the available actions. Every row offers both. Leave an unmeasured alternative blank. Use `true` or `false` for boolean inputs. A preview only becomes part of your local history when you save.

For cases with different available actions, copy [the JSON project](../examples/decision-lab.json) and import your edited file. Keep private observations on your own machine. A project contains one task, one unit of value, and a list of cases.

- Describe the possible actions in `task.labels` and what you knew **before** deciding in `task.features`. Use numbers, booleans and categories for splits. The tree cannot split on text. Different text values keep otherwise identical observations from being pooled during training. Keep comments out of the inputs and put case identifiers in `id`. Leave outcome clues out of the inputs.
- For each case supply a unique `id`, a `group` shared by related runs, a `split` of `train` or `dev`, the observed `state`, the available `candidates`, the original `incumbent` choice, and a `values` entry for each available action. Use the same unit throughout. Larger is better, so negate costs if necessary.
- Record a known value for the original choice. For an alternative you did not measure, enter `null`. Incomplete training cases are skipped. In a development case, an unmeasured proposal stays unknown. A fallback keeps the original choice for zero change.
- Assign related runs to one split. Use at least one complete training case and one separate development case. The app checks group separation within the supplied project. You own the split across independent imports. Keep a fresh final set outside the lab, especially after iterating on development results.
- The input limit is 1,000 cases, 24 features, 12 actions and 4 MB per request including the JSON wrapper. A save must fit back through import.

The trainer pools outcomes for identical observations with the same available actions. The highest aggregate value wins, with label order breaking ties. Two deterministic trees learn these labels with depth limits of one and five and a minimum of two examples per child. Unseen categories, tied predictions and unavailable choices trigger fallback. Inspect individual losses even when the total improves. If the two trees have different missing outcomes, compare on the same known cases.

## Use a saved tree

A bundle includes the complete input, decision reports, chosen model and checksums. Treat it as private data. Import rebuilds the comparison from the inputs and checks the model and results. This verifies reproducibility with the current trainer. A checksum cannot establish whether the observations are true or who supplied them.

With a tree selected, save the downloaded file as `decision.json` in a private directory. Run this from a Python environment that can import this checkout's `decision_workshop`. Use your own state and available actions for other projects.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from decision_workshop.core import load_model, predict

bundle = json.loads(Path("decision.json").read_text())
current = "full"
chosen = current
if bundle["model"] is not None:
    with TemporaryDirectory() as folder:
        path = Path(folder) / "tree.json"
        path.write_text(json.dumps(bundle["model"]))
        model = load_model(path)
    state = {"change": "logic", "files": 2, "recent_failure": True}
    prediction = predict(model, state, ["focused", "full"])
    chosen = prediction["action"] or current
print(chosen)
```

Local history lives under `WORKSHOP_STATE/decision-lab` (by default `.state/decision-lab`). Back up the exported bundle before moving machines. An import opens a preview until you choose to save.
