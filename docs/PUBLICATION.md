# Publication notes

Specialist Workshop is a local research application with inspected examples and retained experimental results. Public source does not make it a hosted service or qualify any of its trained models for production.

## Included material

- The application, tests, synthetic task packages, and MIT license.
- The copied CI evaluation corpus with its original license, revision, and byte hash. These are personal-project CI excerpts and historical labels, not independently adjudicated diagnoses.
- Synthetic analytics and workflow examples, plus explicitly identified retained personal experiment cases.
- Selected outputs and failed trials from earlier experiments. Older model names and paths have been generalized in published copies. Labels such as `local-open/compact-4b-instruct-4bit` identify historical experiments only. They are not download locations. Retained hashes from the original runs may describe the source before these edits.

## Running a comparison

Start the local app using the [local setup](../README.md#local-development). From `/packages`, import the synthetic support starter. Choose **Run majority baseline**. This evaluates the most frequent practice answer on development cases without running a language model. Inspect the split and the recorded case count before comparing methods.

The optional classifier and package model share one [pinned MLX snapshot](../workshop/local_model.py). The declarative GPU training plan uses the upstream model identifier. Creating that plan does not launch training. Existing adapters and metrics belong to the base revision recorded in their runs. A new base requires new training and evaluation.

No model weights, credentials or private training state ship with the code. Even an offline run can contain the full input package, model output and corrections. Review files before sharing. The [portable exercise](../experiments/forecast_lab/KIT.md) builds a separate, fixed set of source files with fictional inputs. It excludes local state and saved runs.

## Release checks

Run the checks in [the README](../README.md) on a clean checkout. Exercise the package baseline with a fresh state directory, inspect the desktop and phone layouts and verify the examples in an isolated directory. Keep local software checks separate from measurements on a new model or real deployment. Read [the experiment limits](READINESS.md) before interpreting results.
