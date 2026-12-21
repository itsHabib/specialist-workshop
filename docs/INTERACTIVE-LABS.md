# Build an interactive lab around your own question

A developer has a slow queue. Retrying immediately rescues a stalled job, but sometimes delays every other job. Let the developer change the retry rule while keeping arrivals fixed, find the first delay, and decide whether the extra retries are worth it.

You or your agent choose the goal. The [craft-lab skill](../skills/craft-lab/SKILL.md) works with the interface and evaluator in your project. The optional Workshop commands below handle repeated choices with measured outcomes. They use local files and the Python standard library. Run them from the checkout. No server or provider account is needed.

## Give this to an agent

> Read skills/craft-lab/SKILL.md and inspect this project. Honor any goal I gave you. Otherwise choose the most useful question you can resolve from the evidence and explain why. State the current behavior, a concrete alternative, what must stay true and how much improvement would matter. Build a local interactive comparison on identical inputs. Show the first difference, what happened afterward, a case that challenges the idea and what's still unknown. Check one result independently, try the interface with a keyboard and at phone width, and return the artifact, evidence and a command to repeat the check.

If the question is still unclear, try [next-experiment](../skills/next-experiment/SKILL.md). For a single incident, a timeline may answer it. Use a fitted rule only when there is a repeated decision that can be checked on fresh cases.

## Start with your own goal

For the queue, require the same correct replies, allow no dropped jobs and record time saved across the entire batch. Decide how big the gain must be before looking at fresh cases. Keep those requirements with the experiment. Your evaluator checks them before offering an action. Workshop compares scores for the available choices.

```sh
python3 -m decision_workshop lab init --out queue.json \
  --goal 'When should we postpone a retry to finish the batch sooner?' \
  --action 'now=Retry immediately' --action 'wait=Wait one interval' \
  --field pending=number --unit 'ms saved'
```

The file has a task, score unit and empty `cases`. The goal becomes `task.question` in the viewer. Fields describe information known at decision time. Use numbers, booleans and categories for the tree. Text can add context. Keep results and later events out of the input.

A project adapter appends rows like this synthetic example to `cases`. Each row identifies the original action and its measured score. Here the original defines zero milliseconds saved. The alternative has yet to be measured.

```json
{"id":"q1","group":"arrival-set-1","split":"train","state":{"pending":4},
 "candidates":["now","wait"],"incumbent":"now","values":{"now":0,"wait":null}}
```

Use one group per independent source and keep related examples together. Higher scores are better. Use savings or negative costs when lower is better. Leave a missing score as `null`. Preserve disqualified alternatives and the reasons in your evaluator's records. Include only eligible actions in `candidates`. A required check with no result remains unresolved.

```sh
python3 -m decision_workshop lab next queue.json --limit 1
# Only after measuring the alternative on q1. Here it took 8 ms longer.
python3 -m decision_workshop lab record queue.json --case q1 --action wait --value -8 --out observed.json
```

After collecting multiple independent training groups, put fresh rows in a separate JSON array with `"split":"check"` and entirely new IDs and groups. The optional `dev` rows stay in the project. Keep the fresh array sealed while choosing the question and designing the comparison. The command freezes the selection before reading that array.

```sh
python3 -m decision_workshop lab run observed.json --check fresh.json --out queue-lab
python3 -m decision_workshop lab render queue-lab/evidence.json --out replay.html
```

Use a new output path each time. A run can keep the original actions. A fitted selection also writes `decision.py`. The evidence records the frozen choice and checked results. Rendering recomputes the comparison and refuses inconsistent evidence. It cannot certify the underlying measurements. After changing a rule based on observed results, collect new check groups.

## Try a complete example now

```sh
python3 -m decision_workshop lab demo --out message-lab
```

Open `message-lab/index.html`. For a short message, is compression worth the extra bytes? Compare **Always gzip** with the frozen rule. Try a case yourself, reveal the measured sizes, and find a message where compression adds bytes. Each demo measures six extra training choices and generates 32 fresh messages. Use the saved evidence to revisit the same batch. In the local app, finish a fresh check under **Improve** and download the interactive lab.

Look at gains, losses, missing observations and fallback to original actions. If coverage differs, compare the same scored cases. Keep the full output private. HTML includes checked rows and rule tests that may reveal training categories. The evidence contains the training project too.

[Interface tips by symptom](../skills/craft-lab/references/interface.md) · [How the comparison works](IMPROVE.md)

## Start with two recorded runs

A change can fix one case and break another while both totals stay identical. You can inspect that trade even with five cases and no fitted model.

```sh
python3 -m decision_workshop lab compare --example --out reply-lab
python3 -I -S -B reply-lab/example.py > copy.json
python3 -m decision_workshop lab compare copy.json
```

Open `reply-lab/index.html`. Select **Regressed** and step between the two checks. The newer search failed. The old rule preserved a labelled fallback and the new rule left the reader waiting. Select **Gained** to see why discarding late replies looked appealing. Choose **Save case** to keep either example as a small replay input. Keep both when you try a repair. Use **Predict a case** to practice without the result in view.

### Adapt the working example

Give the agent `index.html`, `example.py` and this short request.

> Choose one decision that matters in this project. Use the example as a reference. Build your own offline lab on identical inputs. Let me predict, change one thing, inspect the first difference and see a counterexample. Test your answer independently.

The short Python file prints the complete input format. Change the evaluator and wording first. You can use the HTML alone as an example for a custom interface. Preserve the initial build and its failures when measuring transfer.

```sh
python3 -m decision_workshop lab compare my-pairs.json --out my-comparison
```

- Use a `goal`, names for `baseline` and `candidate`, and 1–32 named `stages` in order. List 1–1,000 cases with distinct `id` values. Give related cases the same `group`.
- Each case contains `baseline` and `candidate` objects. Their `input` strings must match exactly. Include a stable identity for the initial state and events. A concise description helps readers make a fair prediction. Verify the actual inputs independently.
- Each run has one `checks` entry per stage. Use JSON `true`, `false` or `null`. Optional `notes` are strings in the same order. Every required check must pass. A known failure decides a run. Otherwise a missing check leaves the run unresolved.
- Read the JSON summary on stdout or inspect `report.json`. Each row's `first` is the zero-based index of the first differing check, including changes in what was observed. It is `null` when the checks match. A pair with an unresolved run stays out of gains and regressions. A shared failure can still contain a changed intermediate check.
- Keep `pairs.json` with the original source. The viewer embeds all notes and inputs. Output paths must be new. Omit `--out` for a summary without writing files.

## Stress a decision that looks unchanged

Should a new monitor check the service 125 ms later? Both schedules check four times per second and catch the same number of interruptions. They miss different events. Use a separate event log to find out which alerts disappeared.

```sh
python3 -B -S -m decision_workshop lab compare --stress-example --out alert-lab
python3 -BIS alert-lab/example.py > repeated.json
python3 -B -S -m decision_workshop lab compare repeated.json
```

In the exported page, expand **2 groups have both gains and regressions**. In **brief**, try **See gain**, then **See loss**. The interruptions last 50 ms. Only the start time changes. The new schedule catches an interruption starting at 100 ms and misses one starting at 0 ms. Choose **Save both**. Run `python3 -m decision_workshop lab compare group-1.json --out challenge` from the folder with that download to inspect the two histories alone.

The 32 synthetic cases give six gains, six regressions, thirteen shared successes, six shared failures and one unresolved case. A quiet second is a genuine negative control. A missing event log cannot tell you whether silence was correct. The command reports `tradeoffs` for any input with a gain and a loss in the same group. It selects the first of each in input order. Groups describe related inputs. Membership alone does not prove why a result changed. Single cases and incomplete groups remain in the full report.

### Give a new agent a small challenge

> Pick a decision where two options look equally good on average. Use invented data. Keep the input identical across options. Move one event just before, onto and just past a boundary. Include a quiet control, missing evidence and a genuine failure. Use a separate way to calculate the answer. Give me a runnable example, a gain and regression from the same family, and the smallest replay that retains both. If no such pair exists, report what you found. Keep the original trial unchanged.

Start with one example, record the first result, and withhold your evaluator's cases. Vary timing, order or workload in separate trials. Test each saved pair on the original implementation and a proposed repair. After trying a repair, evaluate the whole batch and a new family. Record controls, checks that changed, unresolved outcomes and the cost of the repair. The small replay diagnoses a failure. The full set measures the trade.

## Give two search orders the same number of attempts

You have time to try one encoding before sending a message. The compact encoding uses 40 bytes where the standard one takes 100. Would you try it first if some messages became unreadable? Inspect a small invented example, then give both orders a second attempt.

```sh
python3 -m decision_workshop lab budget examples/search-budget.json --attempts 1 --pairs first.json
python3 -m decision_workshop lab compare first.json --out first-look
python3 -m decision_workshop lab budget examples/search-budget.json --attempts 2
```

Open `first-look/index.html`. At one attempt the 60% saving covers just one shared success. The compact order loses `accents`, and the outcome for `symbols` is unknown. At two attempts both orders verify all three messages at a total of 215 bytes each. One measurement is still missing in each order. A verified result can coexist with an unanswered question about a cheaper choice.

Copy [the example](../examples/search-budget.json) to try your own search. Freeze both orders before inspecting outcomes. Supply a unique case ID, group and an input identifier that covers the input, constraints and evaluator version. For each case both orders must list every choice in the common `observed` table exactly once. Each position costs one attempt. Include rejected attempts. Give a retry a distinct identity only when you can reproduce its conditions and outcome across both orders.

- Use a nonnegative cost for a verified result, `"fail"` for a checked rejection and `null` for a missing result. Lower cost wins. Zero is valid.
- For each limit from one to `--attempts`, read the number verified on each side and the lists of gained, lost and unresolved cases first. A side with no success and a missing result stays unknown. Missing checks always consume an attempt.
- `counts.pass` is the number of shared successes. Each `shared_cost` sums the best observed costs on those same cases and is null if there are none. Compare within a limit because the shared cases may change. `--pairs` exports only the requested limit to a new file.
- Use this for fixed orders with comparable check costs and repeatable observations. If earlier choices change later outcomes, identify each complete history separately. Measure time independently before making a speed claim.
