# Which minibatch positions have to change?

## Start with IDs

If you have original sampled IDs and revised weights, `couple_ids` aligns the
inventories for you. Here `a` disappears, `b` keeps its probability and `c` is new. Each record
contains an ID, a stable feature fingerprint, and an unnormalized weight.
Labels are separate and may change. Keep the fingerprint tied to the features
represented by the ID.

```python
from workshop.keyed_draws import couple_ids

before = [["a", "features-a", 1], ["b", "features-b", 1]]
after = [["b", "features-b", 2], ["c", "features-c", 2]]
draws = ["a", "b", "a", "b"]  # already sampled from before, with replacement
revised, stats = couple_ids(before, after, draws, seed=12)
print(revised, stats)
```

Install the repository requirements, then run this from the repository root.
Use an independent seed for pairing, unrelated to the draws. Inventories are
lists of unique nonempty string IDs, nonempty string fingerprints, and finite
nonnegative Python int or float weights. Each inventory needs positive mass.
A shared ID must keep the same fingerprint. Draws must be a nonempty list of
IDs with positive original weight. Invalid inputs raise `ValueError`, including
positive weights too small to survive normalization. The caller supplies the
fingerprints and original random draws. The function cannot verify their truth
or independence. The result is a list of IDs and the same stats as `couple`.
It uses floating-point probabilities and its guarantees are distributional. Any one batch can vary.

## Already have aligned arrays?

Suppose you remove the first of eight equally weighted development rows and give its probability to the last row. Replaying the same random numbers shifts every cumulative interval in between. Seven eighths of positions change in expectation, even though only one eighth sampled the deleted row. With paired draws, only those positions change.

```python
import numpy as np
from workshop.paired_draws import couple

before = np.full(8, 0.125)
after = before.copy()
after[0], after[7] = 0, 0.25
u = np.random.default_rng(31).random(4096)
draws = np.searchsorted(before.cumsum(), u, side="right")
replay = np.searchsorted(after.cumsum(), u, side="right")
paired, stats = couple(before, after, draws, seed=12)
print(int(np.count_nonzero(replay != draws)), stats)
```

Keep a common row order, including removed rows with zero weight. The function checks shapes and support. Only the caller can check row identity. Use independent draws with replacement from the original weights and a fresh independent seed for pairing. The indices alone cannot reconstruct the original sampler's random numbers, so measure same-seed changes separately using the actual sampler.

For each identity the two arms can agree on at most the smaller probability. Keep that much mass by retaining a draw with probability `min(before[i], after[i]) / before[i]`. Redistribute replacements proportionally to positive increases. This gives the revised distribution and the largest possible agreement probability. The expected fraction changed is the total variation distance, half the sum of absolute probability differences. A finite run can differ from that expectation. The guarantee concerns sampled identities, not training outcomes.
