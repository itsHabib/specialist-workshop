# Should we change this decision?

Suppose you store messages. Compressing a repeated chorus saves space. Wrapping a short note in gzip can actually make it bigger. You want a small rule that decides when to compress, before paying for compression. Workshop can help you measure the tradeoff, test a rule on new messages and take it home as a Python file.

[Start Workshop](../README.md#quick-start-zero-model-downloads-required) with one worker. Open **[Improve a decision](http://127.0.0.1:8787/improve)**. The page runs on your computer. The example uses generated messages. It reads none of your files.

## Try one real decision

1. **Try gzip.** Compare the byte counts at the top. Workshop compresses the message, decodes it and checks for an exact match. **Run batch** repeats this for the next few suggested cases. A suggestion comes from training data. It can turn out to be unhelpful.
2. **Compare rules.** See how each rule did on groups it did not train on. The net is a change from the original choices. For this example the original choice is always plain. A positive score means fewer bytes. The number under **Worst** is the largest loss for a single case, or zero. Tuning ends here.
3. **Freeze this rule.** This saves a version with its measurements, settings and choice. **Run the fresh check** measures both options on 32 new messages. It can disprove the recommendation. Opening the same frozen version again shows its saved result.
4. **Try your own message.** Enter a short note and then a repeated phrase. Workshop explains which questions the tree asked and how the decision compared with both real sizes. This scratchpad never changes the saved result or adds training examples.
5. Choose **Download ZIP**. Open `report.html` in any browser to see the result offline. For a ZIP you trust, unzip it and run `python3 -BIS replay.py` in that folder. It checks that the exported files match the download, runs any fitted rule and recomputes the totals using the recorded outcomes. The program needs Python 3.10 or later and no packages. The checksums detect changes, without authenticating the author.

Keep the folder private. `decision.py` includes the fitted tree, known categories, input names and any range limits. `evidence.json` includes the raw cases and scores. If you chose to retain the original behavior, the ZIP omits the fitted program and replay checks the original decisions.

These comparisons count bytes. They leave out time and energy. [See when the measurement queue lost to random sampling](../experiments/measurement_trial/README.md) or [try another program with a stronger original rule](../experiments/bookmark_trial/README.md).

## Start with your own observations

Choose **Import**. Paste a table with headings or open a project JSON from **Download input data**. Give the decision a stable name and the score a unit. Higher wins. If you want to minimize a cost, enter its negative. A net gain of 4 then means four units of cost avoided.

```csv
id,group,split,current,number:words,value:short,value:long
a,one,train,long,30,5,2
b,two,train,long,60,4,1
c,three,train,long,180,2,5
d,four,train,long,240,2,4
e,five,train,long,45,,2
f,six,train,long,170,,4
```

Each row is a decision. An ID identifies one case. A group keeps related cases together, such as several requests from the same reader. Use only information available **before** acting. Numbers, categories and booleans can split a tree. The tree cannot split on text, but the trainer combines outcomes only when all inputs, including text, and available actions match. A different comment on each row can change the choice it learns. Leave comments out of the inputs and use the ID column for case identifiers. The table offers every action on each row. Use [the project JSON format](DECISION-LAB.md#bring-your-own-decision) for different options on different rows.

The current choice needs a known outcome. Leave unmeasured alternatives empty. Zero means a measured zero. **Enter measurement** fills blanks without replacing existing values. You can start with no measured alternatives. Comparing rules needs complete training cases from at least two groups and a case with multiple options. Development rows stay separate.

After freezing, use the same columns with new IDs and groups, setting the split to `check`. Use a fresh batch each time. The app checks identities against local experiments sharing a name or the same input schema and action set. It cannot detect cases you rename and regroup, establish how an outcome was measured, or find overlap with experiments on another machine.

The limits are 1,000 rows in a project, 1,000 rows in the check, 24 inputs, 12 options and 4 MB per request including JSON. A spreadsheet expands when converted to a project. Download unsaved measurements before leaving. Frozen copies persist in the local Workshop state directory.

## Read the evidence before changing the application

- **Training comparison.** Up to eight settings compete against keeping the original choices. Each round leaves out entire groups. Labels for identical states are pooled only after that split. Each rule faces every complete training example once across up to four rounds. Total gain determines the winner. On ties the search favors fewer losses, a smaller worst loss and a shallower tree. Zero gain keeps the original.
- **Range limits.** Choose **Keep original outside measured ranges** before freezing if extrapolation would be costly. Each training round learns its own numeric limits. The final rule uses the minimum and maximum for each numeric input across complete training rows. An input outside any range keeps your choice. Staying inside the ranges cannot guarantee a familiar combination of facts.
- **New cases.** Only cases with a known result for the chosen action count toward the measured total. Unknown results remain visible. A fallback keeps the original and counts as zero change. Fixed alternatives use the original action where unavailable. Compare two policies only on their shared measured cases. Read the worst losses first.
- **One influential group.** If removing the strongest group erases the gain, collect more independent examples before switching. This is a sensitivity check. It provides no statistical guarantee.
- **Changes between rounds.** On a first pass, an extra comparison can omit the alternative measurements you just entered and repeat selection. If you chose a different rule manually, the difference also reflects that choice. In later rounds, the comparison uses your exact previous choice on the same new cases. It removes any new fields before running the old model. A tie can be a good reason to stay put.

## Can something simpler beat it?

Choose **Compare another strategy** on the report. For each checked case give the action your alternative would have picked. For example, if your only two check cases were `q1` and `q2` and your choices were short and long, paste this table.

```csv
id,choice
q1,short
q2,long
```

Workshop requires every checked ID once and only an action available at the time. It reads the scores from the original check. The comparison card shows the new strategy’s gain over your saved choice on cases where both results are known. The offline report puts every strategy against the original choices instead. For a worked example, a rule that saved 4,272 comparisons and an alternative that saved 23,030 differ by 18,758.

The added strategy uses the same cases again. Anyone could invent a good strategy after looking at the answers. To confirm it, freeze your alternative in your own program and compare it with `decision.py` on new requests. Measure the outcome that matters, including the cost of deciding. [The bookmark trial](../experiments/bookmark_trial/README.md) shows how optimizing a count can miss a faster program.

## Take the rule with you

On the report, **How to run it** shows a runnable call with your own field names. For the message example save the export beside a Python script.

```python
from decision import decide, observation
import json

message = "blue " * 30
payload = message.encode("utf-8")
state = {"bytes": len(payload), "distinct_bytes": len(set(payload))}
offered = ["plain", "gzip"]
original = "plain"
answer = decide(state, offered, original)
print(answer["action"], answer["reasons"])

# A later training case. The original saves zero. Gzip has not been measured.
record = observation("arrival-1", "batch-A", state, offered, original, {"plain": 0})
print(json.dumps(record, allow_nan=False))
```

Run only code you trust. Your application owns action availability, the original choice and whether it follows a suggestion. It can start by logging decisions while keeping its existing behavior. The file requires only standard Python. It writes nothing and contacts no service. Save the JSON line yourself if you want to use it later. The export identifies its `UNIT`, `EXPERIMENT`, `FEATURES`, `LABELS` and optional `RANGES`.

From the checkout, independently rebuild a downloaded result with the same version of Workshop.

```sh
python3 -BS -m decision_workshop.experiment /path/to/evidence.json
# With the first additional strategy in a ZIP
python3 -BS -m decision_workshop.experiment /path/to/evidence.json --compare /path/to/choices-1.json
```

The command rebuilds selection, the exact chosen rule and any earlier comparison from recorded measurements. It recomputes decisions and scores and fails on disagreement. It reads data only. It cannot prove that a person supplied genuine observations. For an independent check of the original measurement, rerun the host program that made it.

## Continue on another installation

Unzip a checked result. Choose **Import → Restore a check** on the other installation. Select `evidence.json` and, if present, its `choices-*.json` files together. Click **Restore to history**. The app reads only the selected JSON. It rebuilds the fitted choice and scores, checks for conflicting local cases, then saves a local copy. A different result for an already checked version stays protected.

This restores the measurements for **one version**. Its comparison with an earlier rule still works because Workshop can reconstruct that rule from the included training inputs. To see the earlier check itself or protect those earlier checked IDs here, restore that download separately. Carry each version’s evidence when migrating a project. Reusing the same files adds no duplicate entries.

The browser accepts up to 4 MB per request, including JSON formatting. An exported project plus its check can exceed that limit. Large downloads still open offline and support command-line replay. Checksums detect changes. Workshop cannot independently verify when or how the observations were made.

## Improve without overwriting the earlier version

- **Bring back observations** accepts one JSON object per line from your own exported program. Workshop checks the version, unit, model and replayed choice. Missing alternatives remain unknown.
- **Add training rows** accepts a spreadsheet of new groups. It also works when the previous choice was to keep your original behavior.
- **Add an input** helps when the same visible facts led to different winners. Supply `id` and a typed column such as `boolean:urgent` for every original training and development case. Keep the original IDs. Future checks need this column too. Exclude check results, later events and anything you would learn only by taking the action.

Freeze the next version, give it new check groups and compare the two versions on those same cases. **History** reopens previous results and downloads. No version changes a live application on its own.
