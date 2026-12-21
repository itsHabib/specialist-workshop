# Which option should we check first?

You can test one encoding before sending a message. Both encodings work on a short message and one saves 60 bytes. The compact one loses accented text. Give both orders a second attempt. Can you keep the saving and recover the missing message?

## Give this to an agent

> Pick one repeated decision where checking an option is expensive. Keep all inputs and domain checks in the host project. On identical starting states compare the current order, a simple rule and the proposed order. Freeze the rules first. At one, two and three checks, name the cases each method gains, loses or leaves unknown. Compare cost only where both succeed. Show the first difference and replay a loss. Return a runnable local comparison and one recommendation, including when to keep the current approach.

## Collect enough to replay a decision

1. Give each case a stable identity. Include the starting state, constraints and evaluator version in the input identity. Keep related cases together when reserving new groups. Record what the decision maker knew before choosing.
2. Predeclare the minimum useful improvement and unacceptable losses. Write down the options and each order before seeing results. If the chooser adapts, freeze the rule first and record each next choice before its result.
3. Record the attempted choice, earlier choices it depends on, check result, measured cost, rejection reason and evidence location. Record a fallback separately. Count rejected and missing checks. A skipped option has no known outcome. Do not treat a human selection as proof that alternatives failed.
4. Check every claimed success independently, including the effect on the next step. Require the unchanged evaluator to pass. Compare success and loss IDs before paired costs. Record elapsed time separately. Equal attempts can have different runtimes.

## Show the trade

Keep the selected case in place when the reader changes the limit. Reveal only the attempts within that limit. Show both best verified results, which checks were missing and how many cases contributed to each number. Add a way to jump to the next loss. If there are no shared successes, say so and leave cost blank.

The following invented records are enough to test the interaction. Save them as `orders.json`. A number is the cost of a verified success. A checked failure is `"fail"`. An unknown result is `null`.

```json
{
  "goal": "Which order keeps each message readable?",
  "unit": "bytes",
  "baseline": "Standard first",
  "candidate": "Compact first",
  "cases": [
    {"id":"short","input":"v1-1","group":"plain","observed":{"standard":100,"compact":40},
     "baseline":["standard","compact"],"candidate":["compact","standard"]},
    {"id":"accents","input":"v1-2","group":"extended","observed":{"standard":80,"compact":"fail"},
     "baseline":["standard","compact"],"candidate":["compact","standard"]},
    {"id":"symbols","input":"v1-3","group":"extended","observed":{"standard":95,"compact":null},
     "baseline":["standard","compact"],"candidate":["compact","standard"]}
  ]
}
```

With a Workshop checkout that includes `lab budget`, run the following on the example. Use fresh output paths. Without the command, implement the same checks in the host's existing evaluation script.

```sh
python3 -m decision_workshop lab budget orders.json --attempts 1 --pairs first.json
python3 -m decision_workshop lab compare first.json --out review
python3 -m decision_workshop lab budget orders.json --attempts 2
```

At one check expect one shared success, one loss and one unknown. At two checks both sides have three successes and 215 bytes each. Both still have one missing check. The benefit of the new order depends on the limit and on which messages are counted.

Use this file format only for comparable, repeatable options. Both lists must be permutations of the same keys. If one attempt changes the next input, replay branches from their recorded state in the host. Distinguish each history. A single table of interchangeable outcomes cannot evaluate an adaptive policy.
