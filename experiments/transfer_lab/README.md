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

## When the menu has no right answer

Try brief 9. A request must occur exactly once. Does `aa` occur once in `aaa`? The answer changes if two matches may share a character. A check using only single characters will miss that difference.

Run in a fresh directory for records. The third command should exit 1 and print a retirement witness.

```sh
out=$(mktemp -d)
python3 -m experiments.transfer_lab.forge overlap "$out/tool.json"
python3 -m experiments.transfer_lab.forge overlap "$out/tool.json" --use xx xxx
python3 -m experiments.transfer_lab.forge disjoint "$out/tool.json" --use x x
python3 -m experiments.transfer_lab.forge disjoint "$out/replacement.json"
python3 -m experiments.transfer_lab.forge disjoint "$out/replacement.json" --use xx xxx
```

The search composes a counting method, comparison and threshold. It asks for independent labels where rival methods disagree. It prefers an existing rule for equivalent behavior, freezes the survivor, then compares it with all eight original rules on a different alphabet. The JSON holds evidence and a recipe for this interpreter. It cannot supply executable code.

At reuse, the interpreter reproduces the record and checks the new contract over both tiny alphabets before answering. Even the harmless request `x/x` triggers retirement for a changed overlap rule. Keep the old file as evidence. Retirement applies to that context and returns no answer. The fingerprint identifies the record for comparison, without authenticating its author.

This is an exhaustive teaching fixture for nonempty requests of length 1–2 and offers of length 1–4 within either alphabet. The second alphabet is public regression data after the first run. For your own task, supply a separate checker and new unseen cases. Measure agent performance separately.

### Can the challenge actually reject a shortcut?

Require a contiguous match and allow at most one distinct symbol outside the request. On a two-symbol alphabet every nonempty request already uses at least one symbol. A plain substring check gets every development case right. Predict the first failure with a third symbol, then try:

```sh
python3 -m experiments.transfer_lab.forge one-extra "$(mktemp -d)/unsafe.json"
```

Expect exit 1 and no file. The request `x` appears in `xyz`, but both `y` and `z` are extra. The original overlap exercise tests implementation consistency. This negative control tests whether evaluation will reject an incomplete hypothesis even when it fits every practice label.

### Learn a missing count

A single symbol in three copies passes. Two adjacent copies in three fail. The original recipe menu could mistake this for a requirement of at least two non-overlapping matches. Try the exact-count hypothesis family instead.

```sh
python3 -m experiments.transfer_lab.threshold '[["a","aaa",true],["aa","aaa",false]]'
```

The tool learns three as the count. It needs a label before choosing whether matches can share symbols. Ask the independent checker for the proposed pair, append that labeled triple and repeat. Conflicts return `contradicted`. A unique answer is conditional on the exact-count assumption and the chosen bound (1–6). Challenge it with four copies and a different pattern before trusting it. The recipe name describes this learner's result and is separate from the narrower forge interpreter.

## Can two examples teach an agent the wrong program?

You need to turn a string into a shorter one. You know that dbbaac becomes dbac and bbaacc becomes bac. Keeping the first occurrence of each symbol explains both. Keeping the last also works. Those two rules disagree on cabacbd. Before committing either rule, ask for one label.

```sh
echo '{"examples":[["dbbaac","dbac"],["bbaacc","bac"]],"target":"cabacbd","probes":["aaabbb","ababba","bbbaaa"]}' | python3 -m experiments.transfer_lab.induce --stdin
```

The tool tries 820 compositions of zero through three operations. It asks about ababba. If a trusted labeler says ba, append ["ababba","ba"] to examples and rerun. The surviving rule keeps last occurrences and predicts acbd. If the label is ababa, none of the programs fit. Collapsing adjacent repeats explains that answer. The current vocabulary cannot do that on these examples.

Use an array of input/output pairs, a separate target, and optional unlabeled probes. If omitted the tool uses a fixed set of short and long strings. The operations are reverse, rotate left one place, keep first occurrences, sort by Unicode code point, double each character, select even or odd indices starting at zero, remove the first character, and remove the last. Empty strings are allowed. Inputs are at most 64 characters, outputs 512. Use up to 64 pairs and 128 probes with trusted local JSON.

- **ask** suggests the probe that minimizes the largest surviving group of distinct output patterns across the target and probe pool.
- **need_new_probe** means two programs disagree on the target but agree on every available probe. Expand the pool.
- **contradicted** means the examples rule out every program. Check labels and missing operations.
- **consensus** means every surviving program gives the same answer for this target. Other inputs and operations outside the vocabulary can still defeat the rule. A witness program is one explanation. Keep tests independent and use fresh inputs before reusing it.

### All 133 programs agree. Can they all be wrong?

Try examples `[["34","4"],["10","0"]]` and target `"01"`. Every surviving program predicts `"1"`. Suppose the real instruction was to keep even digits. The correct answer is `"0"`.

Read the optional `vocabulary_check` on consensus. Every permitted operation behaves the same under an order-preserving renaming of symbols. Ask an independent labeler for the query without showing the required answer. If they differ, add the observed pair and rerun. One violation eliminates this entire vocabulary at any depth. A matching answer only passes that one check. A null check means no unused one-step renaming was found.

## Pairfold — can a machine pass every short example and still fail?

Ask an agent to build a machine that tracks the parity of ordered letter pairs.
For the relation `aa`, the prefix `aba` contains one qualifying pair. A verifier
can find the shortest prefix where a submitted machine fails, even when its
first mistake comes after every example you tried.

```sh
python3 -m experiments.transfer_lab pairfold prompt aa
# Save the student's raw reply as answer.json.
python3 -m experiments.transfer_lab pairfold reward aa < answer.json
python3 -m experiments.transfer_lab pairfold verify aa < answer.json
```

Pass pairs as separate arguments (`ab ac bb bc`). Only send `student_prompt(pairs)`
and the integer `reward(pairs, raw_reply)` to a student. Keep `verify` diagnostics
and reference machines evaluator-side. For solvable tasks use
`pairs, reference = rectangle_instance("ace", "bcf")` from
`experiments.transfer_lab.pairfold`. Grade the reference with `json.dumps(reference)`.
Arbitrary relations may require more than 16 states.

The verifier rejects malformed replies and checks identity and associativity
even on unreachable states. It explores the submitted machine alongside a
six-bit mask of possible next-letter contributions and one running parity bit.
At most 2,048 combined states cover every finite prefix. Breadth-first search
returns a shortest mismatch, including the empty string when appropriate.

### When evidence rules out a repair

Run `python3 -m experiments.transfer_lab pairfold repair aa < answer.json` on the evaluator side. The operation keeps the machine's transitions fixed and changes only output bits. It returns a verified machine with the shortest witness for each edit, or two inputs that reached the same state but required different answers. In that case the machine needs a different representation. Invalid submissions fail before repair. Never substitute this result for the original student's grade.

For relations that consist of every combination of two sets, try a shorter submission. For example, the recipe `{"left":"ab","right":"cf"}` denotes ac, af, bc and bf. Check with `python3 -m experiments.transfer_lab pairfold recipe ac af bc bf < recipe.json`. The compiler gets only the proposed sets. The verifier independently checks the resulting machine against the target. Relations outside this family need a different solution.

### Measure what the assistant adds

Use `python3 -m experiments.transfer_lab.agent_trial blind` to generate twelve repair questions. Generate `witness` and `trace` in fresh sessions to test the same questions with the first failing input and then its count. Pipe each twelve-integer JSON reply into `python3 -m experiments.transfer_lab.agent_trial grade`. Each proposed edit must verify on all input lengths. These are matched diagnostic conditions. A perfect blind score leaves no room to measure improvement. The prompts are public fixtures, unsuitable as hidden training labels.

For a harder exercise, iterate over `recipe.TASKS` and compare direct replies to `student_prompt` against replies to `recipe_prompt`. Grade with `verify` and `check_recipe` respectively. Keep invalid outputs in the denominator.
