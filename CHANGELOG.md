# Changelog

## Unreleased

- Train three small models on the same observations and inspect what a teacher's extra information changes. [Package the exercise for an offline trial](experiments/forecast_lab/KIT.md).
- Check for decision losses between preset cutoffs, track previously correct answers and test whether a learned rule transfers to a new task.
- Run a development baseline from the task page without model weights. Explore grouped forecasts, post-training diagnostics, local services and interactive replays from [the guide](README.md).
- Use one pinned 4-bit MLX snapshot for the optional classifier and task package backend. Rebuild adapters for this revision before comparing them with a baseline.


- Development evaluation by default, explicit final evaluation, split-aware comparison and reserved development checkpoint binding.
- Portable retry comparisons with selectable package, checkpoint, policies, split and budgets; partial failures remain recorded.

- Qualification criteria based on complete task cost, quality and latency, including bounded retries; with a recorded 12-case diagnostic retry comparison and usage-based API costs.

- Local task packages with separate practice, development, and final data.
- Real supervised LoRA training, checkpoint inference, and recorded comparisons.
- Immutable practice corrections and resettable workflow examples.
- A first-run deterministic control, portable example scripts, and public setup documentation.
