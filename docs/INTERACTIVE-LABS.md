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
