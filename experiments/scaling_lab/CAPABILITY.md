# Was the right answer already there?

A model learns six corrections and starts giving wrong answers to old questions. Before buying another training run, check what it proposed. If it produced a good answer and discarded it, try changing how you choose among responses.

From the repository root, run each command with Python 3.12+.

    python3 -B -m experiments.scaling_lab.attempts | python3 -B -m workshop.capability
    python3 -B -m experiments.scaling_lab.attempts --replay | python3 -B -m workshop.capability
    python3 -B -m experiments.scaling_lab.attempts --replay --compare | python3 -B -m workshop.capability

The first two runs compare the model before and after 192 updates. Both use the same 20 synthetic directories and width 12. Replay spends half the updates practicing unchanged entries. Each question gets eight samples drawn from the classifier with matching random draws across conditions. The most frequent answer wins, with ties going to the first seen.

| Training | Revised answers correct | Unchanged correct | Previously correct lost | No correct sample among losses | Correct sample skipped among losses |
|---|---:|---:|---:|---:|---:|
| Corrections only | 120/120 | 173/360 | 135 | 51 | 84 |
| Replay | 115/120 | 266/360 | 51 | 7 | 44 |

The third command holds the replay model and all sampled answers fixed. Before means vote, after means pick the sampled answer with the highest model score. It fixes five revised answers. On unchanged entries it fixes 20 and breaks 10, reaching 276/360. The descriptive paired interval for that change reaches zero. Keep the comparator, repeat on fresh groups and inspect the ten regressions before changing defaults. A classifier with four outputs can also take the maximum directly. These results do not show generalization to new tasks or larger models.

## Use your own model

Pipe JSONL to python3 -B -m workshop.capability. Each line pairs a single case. Use anonymous identifiers. Keep raw inputs and answers private.

    {"group":"g1","case":"q1","slice":"protected","before":{"grades":[true,false],"chosen":0},"after":{"grades":[false,true],"chosen":0}}

Choose an index starting at zero before exposing the grades. Grade independently with a fixed checker. Use identical sampling budgets, prompts and decoding settings across checkpoints. Keep failed attempts. Put related variants in one group and define slices before opening results. Include unseen task families as a separate transfer slice. The tool cannot verify independence, selection timing, completeness or leakage.

- pass@k measures the chance of at least one success in a uniformly drawn subset of k attempts without replacement. For n attempts and h hits this is 1 − C(n−h,k)/C(n,k). With correlated attempts this describes only the recorded pool.
- chosen equals covered minus missed_choice. A miss with zero hits only rules out success in that sample. A perfect chooser is an upper bound, often unattainable.
- Rates weight each group equally within a slice. The paired bootstrap resamples groups. Counts and lost_cases are raw. For a clean selector comparison preserve candidate order and grades and change only chosen.
- For vector forecasts use workshop.energy.Support instead of reducing a range to a hit. For example Support([(0,0),(4,0)]).score([3,1],(0,0)) gives expected distance 1 minus spread credit 0.75, hence energy 0.25. Lower is better across paired cases. Compare against uniform weights and permuted weights on the same points. Report region size alongside coverage. The radius method measures forecast mass around a supplied center, not observed calibration.
