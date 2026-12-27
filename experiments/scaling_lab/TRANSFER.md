# Does the model still work when a shortcut reverses?

A binary cue predicts the right answer during training. A team deciding whether to train longer needs to know what happens when that cue lies. Here you can train a small model on the same graph with opposite cues, then check whether it gets both versions right on new graph types while retaining a second task.

## Run one local trial

From the Workshop root, use Python 3.12+ with pytest for the checks. The experiment itself uses the standard library. Run this in a POSIX shell with a private temporary directory outside Git. Set TMPDIR to a local SSD directory first if desired.

```sh
set -e
umask 077
python3 -B -m pytest -p no:cacheprovider -q tests/test_scaling_transfer_trial.py tests/test_domain_neutrality.py
run=$(mktemp -d "${TMPDIR:-/tmp}/transfer-trial.XXXXXXXX")
echo "$run"
python3 -B -m workshop.transfer_trial fit "$run/frozen.json" 250611 > "$run/pin"
cat "$run/pin"
```

Record the printed pin separately before drawing the audit seed. It covers the module source, plan, training seed, fitted weights and symbolic hypotheses. Keep the same shell and interpreter for the next commands.

```sh
python3 -B -c 'import secrets; print(secrets.randbits(128))' > "$run/audit-seed"
python3 -B -m workshop.transfer_trial audit "$run/frozen.json" "$(cat "$run/audit-seed")" "$(cat "$run/pin")" > "$run/report.txt"
cat "$run/report.txt"
```

Keep all four files private. Read the last line even if the command succeeds. A completed audit can recommend STOP. Reusing the seed reproduces an observation. After changing the experiment, use a fresh directory and independent holdout and disclose any earlier looks.

## Read the comparison

Each of 24 runs starts with 192 warm-up steps. Five branches each get 288 updates with 32 observations per update. They share the starting weights and graph stream. Compare the frozen base with continued biased training, opposing cue pairs, a random cue repeated twice (coin), rotated target labels (sham), and pairs without protected-task replay (solo). The cue-only rule and an exact solver fitted on warm-up data check the measurement.

- A and R measure accuracy when the cue agrees and disagrees with the answer. B requires both answers on the same graph to be right. Chain, grid and cross show B separately for unseen structures and coordinate magnitudes.
- M averages two signed scores before choosing. If this cheap operation already solves the task, the post-training gain has little value. P requires both answers on the protected task.
- Compare pair with coin before attributing any gain to pairing. Compare pair with solo for replay. Both comparisons are diagnostic. The report prints the required bounds for each decision and resamples whole paired runs 4,000 times. These are individual 95% percentile intervals.

The 20-parameter model already has a bilinear representation. A pass supports testing transfer within that representation. The exact solver searches only 32 candidates per task and is preferable here. No external training or spending occurs.

## External adapter boundary

The CLI runs the built-in model only. For Python integrations, construct `Adapter(name, initializer, trainer, train, load)`. Pass local Path objects for the actual starting checkpoint and the frozen trainer/scorer bundle. The built-in seeded initializer lives in the same source file as its trainer. Both files are hashed independently before and after fitting and checked at audit before any example is scored. A version label alone cannot establish identity.

`train(initial, seed, steps)` starts from the declared initializer when initial is None and otherwise restores the supplied bytes. Return complete immutable checkpoint bytes. `load(checkpoint)` returns a deterministic function from Query to a finite signed margin. Save `blob = fit(training_seed, adapter)` and its `fingerprint(blob)` separately. In a fresh process use `audit(blob, audit_seed, adapter, pin=saved_pin)` and pass the resulting rows and audit seed to `report`.

The integration must ensure the callbacks actually use those artifacts and freeze dependencies. The checks detect file changes across phases. They cannot attest to arbitrary callback behavior or prevent someone replacing both archive and pin.
