# Test an answer picker

A model can propose a good answer and still select the wrong one. Let the reader make that mistake, find a case where the other rule fails, and decide whether to switch.

Run from the Workshop checkout with Python 3.12+ and a fresh output filename.

    python3 -B -m experiments.scaling_lab.choice --out choice.html

Open the file offline. The example trains a small classifier on 20 synthetic directories. The ticket number indexes one entry within a directory. Both rules see the same ordered attempts. The first disagreement is an illustration. Use all cases to compare rules.

1. Pick a rule. Identify the correct desk and check that the vote count matches the letters.
2. Select unchanged, then Loss. Find the answer the model stopped getting right when the rule changed. Move to the next case and back.
3. Set attempts to one. The rules must now agree. The ticket should stay put. Restore eight, then inspect Fix. Explain what the sample contains that a larger model might never need to learn again.
4. Make a decision on fresh groups. A rule picked using these cases still needs a new test. A positive total can conceal harm.

## Adapt to your own evidence

Pass --input cases.json with a JSON array of complete records. This viewer handles four fixed options and eight ordered draws. All option indices must mean the same thing in scores, draws and target. Use opaque IDs. Only include cases with a recorded outcome. Count exclusions separately. Read the HTML as a private export because it contains all answers.

    [{"group":"g1","case":"c1","bucket":"familiar","draws":[0,1,1,2,1,2,2,2],"scores":[-1,2,1,0],"target":1}]

Use unnormalized model scores, higher wins. The two rules use the same draws. Changing the attempt count replays a prefix and does not retrain anything. If cases have unequal importance, report that separately. The UI shows raw counts. For paired group estimates use workshop.capability.

## Give another agent a test it can run

With Playwright and WebKit already available, run this against the generated demo only.

    node skills/craft-lab/references/check-choice.cjs choice.html

When adapting the check, replace the expected totals using your independent evaluator. Keep these assertions.

- Before reveal the correct answer is absent from the rendered controls. Ask a new reader to explain the decision using just the first screen.
- Toggle a single variable. Keep the case identity and the random draws fixed. Construct a setting where the methods must agree.
- Pick a regression by keyboard. Navigate away and back. Match the selected case and totals against the original evidence.
- At narrow and wide widths check for overflow, unexpected requests and script errors. Inspect a screenshot for clipped labels. WebKit emulation does not verify a physical phone.
