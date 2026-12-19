# Local comparison

Use this when every listed case must pass every required check. Define any preference **before** measuring results. Lower integer rank means preferred. Give plans equal rank when there is no stated preference. The command compares all complete passes and leaves a tie for first place unresolved. It never chooses by name or silently prefers the baseline.

## Try one real transfer

From this skill folder, run `python3 -IS scripts/demo.py /path/to/new-run`. Use an unused directory. The example serializes synthetic records and reads them back. The first plan loses duplicate labels. The second preserves both records but sorts them. The last restores the original order. Ranks are illustrative. The example is visible for teaching.

## Adapt the example

Copy [goal.json](goal.json) into your private project. Use stable, versioned IDs. Keep a pristine copy of the inputs, the independent evaluator and the settings for each candidate. Name the actual end result in `outcome`.

- `finish` names a check that directly measures the result where it is used. Every other check must feed it through `needs`. Each check needs a test description and at least one inclusive integer bound, `min` or `max`. Use fixed units such as milliseconds. For a Boolean condition use 1 for true, 0 for false, and require exactly 1.
- `cases` and `fresh` are nonempty, disjoint lists of identifiers. Split related inputs together before running. List only the identifiers of reserved cases here. Keep their contents separate.
- `plans` includes `baseline` and alternatives. Each uses the same setting names, string values and a nonnegative integer rank. Name every changing factor. Hold undeclared factors constant.

Use these commands from the skill folder with paths to your own local files. Write to unused paths. On Windows use `py -3.12` in place of `python3`.

```sh
python3 -IS scripts/outcome.py plan goal.json
python3 -IS scripts/outcome.py plan goal.json --form > development.json
```

Give `run` a unique identifier for this execution. In `observations[plan][case][check]`, write the independently measured integer, `null` if unavailable, or `"error"` for an execution error. Omitted cases and readings stay missing. A failure anywhere rejects that plan. No plan with missing evidence can pass. Do not copy the baseline into untried entries. The script never executes the prose in a goal.

```sh
python3 -IS scripts/outcome.py compare goal.json development.json
python3 -IS scripts/outcome.py compare goal.json development.json --json > decision.json
python3 -IS scripts/outcome.py compare goal.json development.json --form > fresh.json
```

Inspect `first` for the earliest failed or missing checks along each dependency path. The text view shows up to three per plan. JSON retains every check that failed or went unmeasured. `contrasts` are relative to baseline. `one_change` identifies candidate experiments. A changed setting could coincide with unmeasured differences.

Keep the saved decision fixed. Only now open the reserved inputs. Fill the fresh form for the selected plan with a new run ID and new measurements.

```sh
python3 -IS scripts/outcome.py confirm goal.json development.json decision.json fresh.json --json > result.json
```

Exit 0 means the requested operation succeeded. Exit 1 means no unique development choice or an open or failed confirmation. Exit 2 means invalid input, including a form requested without a unique winner. Preserve a failing result. If no plan qualifies, investigate the named gap before reserving another set.

The fingerprints detect accidental edits or mismatched forms. They cannot prove that an observer told the truth, that the cases were independent or that a saved file predates the test. Retain the original records outside the agent's edit scope when that matters. A fresh pass covers only the tested conditions.
