# Predict a finish before the point lands

At time zero you can keep a moving point on course or switch to one of two
vertical offsets. Use the [selector trial](README.md) to compare the trained
rules on the same points. Use the local API to make a choice on a fresh case
with only the cue available. Change the cue from +1 to 0 and see whether the
risk selector still switches.

The supplied fit is a synthetic demonstration. The trial found insufficient
evidence to advance risk. Direction can reverse, and sometimes all three points
miss. A selected point carries no confidence guarantee.

## Make a local request

From the repository root with Workshop dependencies installed, run one worker.

```sh
python -m uvicorn workshop.app:app --host 127.0.0.1 --port 8787 --workers 1
```

Run this in another terminal with the same environment.

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8787/api/forecast/", trust_env=False) as client:
    catalog = client.get("catalog").raise_for_status().json()
    risk = next(s for s in catalog["selectors"] if s["model"] == "risk")
    rows = [
        {**catalog["example"], "case": str(i), "context": {"cue": cue}}
        for i, cue in enumerate([1, 0, -1])
    ]
    reply = client.post("predict", json={"selector": risk, "rows": rows})
    print(reply.raise_for_status().json()["predictions"])
```

Expect `a` at [5, 8], `direct` at [5, 0] and `b` at [5, −8], in that order.
The response repeats the selected model and checkpoint, the scope and a digest
of the submitted rows. Save the response alongside the inputs before opening
outcomes. Replaying a case adds no new evaluation evidence.

## Request contract

**GET /api/forecast/catalog** returns the supported selectors, an example and
limits. The first request fits the five linear heads from the fixed cue world
in memory. The fit uses development labels and calibrates margins separately.
The model name picks one readout. The checkpoint digest matches the complete
training block in the cue trial receipt. Keep the selector unchanged to pin
that method, checkpoint, version and arm order.

**POST /api/forecast/predict** accepts a JSON object containing exactly
`selector` and `rows`. Send 1–256 rows in at most 256 KiB. Each row has
exactly the fields below.

```json
{
  "group": "demo", "case": "one", "play": "p0", "cutoff": 0,
  "baseline": [5, 0], "alternatives": {"a": [5, 8], "b": [5, -8]},
  "original": "direct", "context": {"cue": 1}, "version": "paired-v1"
}
```

Use synthetic IDs and unique (group, case) pairs. Supply integer baseline
coordinates with x from 3 through 10 and y from −3 through 3. List a then b,
at the same x and y offsets +8 and −8. The original choice can be direct, a
or b. The cue takes −1, −0.4, 0, 0.4 or 1. Only the cue and its magnitude
drive the readouts, with the hidden control masking both. A score advantage
must exceed the fitted margin to switch. Equal advantages follow arm order.

A 409 means the selector is stale. Refresh the catalog and check the
version and order before continuing. A 422 rejects the entire batch for a
contract violation. A 413 flags size, 415 requires application/json and 403
rejects cross-origin use. Keep the process on loopback. The forecast routes
need no credentials and keep the fit in memory. They accept no paths, weights,
labels or training commands. Field checks cannot establish how the cue was
obtained. Audit the cutoff separately.

## Apply your own fit in Python

For your own version, arm geometry and held-back cases, keep the artifacts
inside your process. Use the plan and receipt produced by
`workshop.forecast_trial.evaluate`. With the trial CLI these are
`recipe.json` and `checkpoint.json` in one world's evidence folder. Pin the
combined digest while you control the artifacts, then retain it separately.
A digest detects changes relative to that copy. It cannot authenticate whoever
supplied the artifacts.

```python
from experiments.forecast_lab.worlds import generate
from workshop.forecast_api import predict_local
from workshop.forecast_trial import digest, evaluate

inputs, labels, split = generate("cue", seed=51)
trial = evaluate(inputs, labels, split)
plan, receipt = trial["plan"], trial["receipt"]
pin = digest([plan, receipt])

new_rows, _, _ = generate("cue", seed=52)
fresh = [{**r, "group": "new"} for r in new_rows[:8]]
print(predict_local(plan, receipt, "risk", fresh, expected_sha256=pin)["predictions"])
```

Keep the same ordered alternative names, version, normalized cue and point
units as your fit. The in-process helper checks the digest, plan and training
links, readout shape and numeric values. It uses the same pre-reveal row
validator and selector as the trial. Its schema permits other candidate sets,
so check support against your own training distribution before use.
