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
