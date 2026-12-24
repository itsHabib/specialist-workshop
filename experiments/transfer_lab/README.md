# Can your agent tell when its shortcut fails?

A reviewer wants to accept more results automatically. The change still gets three of four right. One previously correct decision is now wrong. Find it, then decide what evidence would separate the two cases.

Run from the repository root with Python 3.12+. Everything below works offline without additional packages.

```sh
python3 -m experiments.transfer_lab
python3 -m experiments.transfer_lab find "intervals"
python3 -m experiments.transfer_lab try interval-start
# Predict both answers first.
python3 -m experiments.transfer_lab try interval-start --reveal
```

Use `list` to browse 50 small failures. Each runs a shortcut, a repair and a separate check. Five include a second challenge. A tiny exhaustive check can disprove a rule. Passing it does not prove a general theorem.

## Give an agent a real job

> Use [transfer-coach](../../skills/transfer-coach/SKILL.md) on the first failure you can reproduce. Find the smallest input that distinguishes two plausible approaches. Build the comparison, check it independently, and show me whether the result survives on new inputs.

### When scores tie

Save your own rows as a JSON array and run `python3 -m experiments.transfer_lab diagnose cases.json`. Use opaque case IDs and exact string labels. The view groups everything the method can observe before it decides. Never include the answer in the view.

```json
[
  {"id":"b","view":"single","expected":"accept","base":"wait","candidate":"accept"},
  {"id":"c","view":"single","expected":"wait","base":"wait","candidate":"accept"}
]
```

The best fixed answer for "single" is correct once. Investigate whether an independent verification flag was available at decision time. Replay both versions with and without that flag.

### When checking one more case costs time

Which strings can be split into tokens a, ab and bc? Start with `python3 -m experiments.transfer_lab probe` or give it a file using `probe choices.json`.

```json
[
  {"id":"a","predictions":{"longest":"yes","shortest":"yes","complete":"yes"},"expected":"yes"},
  {"id":"aa","predictions":{"longest":"yes","shortest":"yes","complete":"yes"}},
  {"id":"aabc","predictions":{"longest":"no","shortest":"yes","complete":"yes"}},
  {"id":"ab","predictions":{"longest":"yes","shortest":"no","complete":"yes"}}
]
```

Checking aa cannot separate the rules. Check aabc by hand. The split a + a + bc works. Add its expected label and rerun. Checking ab now eliminates shortest. The selector minimizes the largest remaining group after **one** answer. It assumes correct labels and equally costly questions. Use separate examples to test the winner.

For at most 12 remaining rules and 32 open questions, use `probe --exact choices.json` to minimize the total worst-case number of questions. This assumes one supplied rule is correct and each label costs the same. The result shows how many questions each first choice could cost including later decisions. In the paired test in `tests/test_transfer_lead.py`, splitting 12 rules evenly takes five questions in one table. An 8–4 split takes four. In the other table the even split wins. Check for a missing rule separately.

### When the right rule might be absent

```sh
python3 -m experiments.transfer_lab select 1
python3 -m experiments.transfer_lab select 1 --pick A
python3 -m experiments.transfer_lab select 9 --pick A
```

A request is the left string and an offer the right one. Each trace shows a question, an independently computed label and the contenders before that label. The model's pick is measured separately. The selector can run without it. Three additional development checks challenge a sole survivor. The ninth brief is a designed rejection example. A different alphabet tests execution under the same rule, not transfer to another domain.

## Run a blinded comparison

The operator keeps this checkout, the seed and the grader private. Create the packet once and record its hash. The seed changes 23 cases per task. Each task also includes a fixed regression. New seeds alone do not create new task families.

```sh
python3 -m experiments.transfer_lab packet --seed 317 > questions.json
python3 -m experiments.transfer_lab score --seed 317 runs
```

Use a fresh session per task and condition. Provide only the task statement, two public examples and unlabeled inputs, plus the assigned guidance. Keep the answer key, examples from other arms and scorer out of reach. Give equal time, tools, attempts and output allowance. Freeze prompts and versions before the first solve. Save failures. Never execute submitted code in the grader.

Save four files in runs, named small.json (unaided), current.json (existing guidance), coached.json (new guidance), strong.json (stronger model unaided). Each uses the same format. Replace the illustrative values below with the packet hash, exact model ID, agreed positive output allowance per task and every task ID with its predictions in order.

```json
{"exam":"packet hash","model":"model version","budget":12000,"answers":{"collision":[1,0]}}
```

A task counts only if all 24 predictions match. The scorer rejects incomplete submissions and duplicate keys. Record failures explicitly as null predictions when a run yields no usable answer. Compare against the coded baseline too. The 70% goal is the fraction of the unaided gap closed, undefined when the stronger model does no better. Review paired wins and losses even when totals agree. Model identity, access, cost and originality need independent evidence. This comparison alone measures answers, not the quality of a coding agent's implementation.
