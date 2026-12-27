# Hand an agent one experiment

You need to decide whether a new model should replace the current one. A missed event costs three times as much as a false alarm. Give someone the ZIP and ask them to find a case where a better probability estimate still leads to a worse decision.

From the checkout root, choose an unused path and run

```sh
python3 -m experiments.forecast_lab.kit --out workshop-trial.zip
python3 -I -S workshop-trial.zip
python3 -I -S workshop-trial.zip --share 0
```

The first command prints the file digest. The next two train tiny models and rerun the trial without hints. At zero hints their predictions should agree. The ZIP runs on Python 3.9 or newer without installing packages. It contains four source modules, an empty package initializer, a launcher, fictional examples and guides, the license and an inventory. It leaves the rest of the checkout, models and run history behind.

Send only a reviewed ZIP. Ask the recipient to verify its digest and [follow the exercise](portable/README.md). To compare their own paired forecasts they can use `--pairs` on their machine. Keep these inputs and reports separate from the ZIP.

[How training works](TEACHING.md) · [Cost at a decision threshold](COSTS.md) · [Which examples the teacher saw](TEACHERS.md)
