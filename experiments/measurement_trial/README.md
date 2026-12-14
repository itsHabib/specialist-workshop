# Which six messages should we compress next?

A sender knows how large every message is, but has tried gzip on only eight.
Does following Decision Lab's queue save more bytes on new messages than
spending the same six measurements on a random sample?

## Protocol fixed before scoring

- Use seeds **41000–41047**. Per seed, generate 32 training messages and later
  64 check messages using separate batch names in `workshop.message_example`.
  Keep the generator's equal mix of four styles. Retry exact duplicates within
  the seed using a new batch name at the same index. Shuffle training messages
  before assigning IDs so ties in the queue cannot exploit style order.
- **Primary** starts with the first eight shuffled messages measured. **Stress**
  starts with the eight longest instead, simulating past measurements focused
  on large transfers. Reuse each seed's pool and check set across conditions.
  Report each condition separately to avoid counting the same check cases twice.
- Every arm sees the same starting cases within a condition. Measure real gzip
  savings with round-trip checks. Record zero for plain and leave the other
  gzip values unknown. For each of six steps take the first request from a
  recomputed queue, or sample uniformly from remaining rows using a separate
  seeded random stream. Use one random trajectory per seed and condition.
- Run the same six-configuration grouped search on each final training set
  and on the starting set with zero extra measurements. Finish selection
  before generating the check rows. Check all choices on the same new groups,
  including always gzip and always plain. Fallback keeps plain for zero gain.
- Primary outcome is **total bytes saved by priority minus uniform**. Also
  report paired seed wins, losses, ties, median difference and worst seed,
  plus comparisons to controls. Keep all seeds including regressions.

These are descriptive results on generated messages. They exclude CPU cost,
and a single random draw per pool can be noisy. Use a fresh seed range after
changing the method. Save detailed JSON outside the repository.

```sh
python3 -BS -m experiments.measurement_trial.run --output /tmp/measurement-trial.json
python3 -BS -m experiments.measurement_trial.run --start 42000 --count 48 --output /tmp/measurement-next.json
```

## What changed after the first run

The first queue mostly followed its own predictions. On seeds 41000–41047,
one big win accounted for its entire 874-byte advantage. With the longest
messages measured first it lost 6,886 bytes to random sampling. A second
queue favored gaps far from measured examples. On new seeds 42000–42127
it improved both results relative to the original queue on the same seeds,
but still lost 4,918 bytes to random sampling under the biased start.

The current queue also accounts for how common an input is across groups.
Among comparable requests it favors a point close to the full training
distribution and far from what has already been measured. Numeric inputs
use their training ranges. The first point is central. Each group shares
one vote across its rows. Differences between rules and unseen categories
retain priority. The method never sees future groups or missing values.

### Confirmation on 256 new pools

We fixed the selector and the range 43000–43255 before scoring. Same pools,
training order, budgets, uniform draws, controls and 64 later groups for
both selectors. The two conditions reuse those groups, so read each row
separately. Python 3.14.6, zlib 1.2.12, storage only.

| Initial eight | Queue saved | Uniform saved | Extra bytes | Wins / losses / ties | Median gap | Worst gap | Gap without best pool |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Shuffled | 803,236 | 777,202 | +26,034 | 121 / 68 / 67 | 0 | −2,254 | +22,745 |
| Longest | 777,162 | 761,620 | +15,542 | 142 / 87 / 27 | +21.5 | −467 | +14,817 |

Relative to the second queue, total gains were 16,276 and 39,972 bytes
respectively. Both positive gaps over uniform survive dropping the single
best pool in each row. The median shuffled pool tied. The worst losses
were on seeds 43253 and 43252, respectively. No guarantee extends to
another distribution or to a particular batch.

To reproduce this comparison with uniform sampling, choose a new path.

```sh
python3 -BS -m experiments.measurement_trial.run --start 43000 --count 256 --output /tmp/measurement-confirmation.json
```
