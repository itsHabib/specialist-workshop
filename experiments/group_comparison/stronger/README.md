# Does the new model still win?

Run python3 -B challenge.py example.json here. The sample reverses an apparent win against a weak baseline. Each row is [group, candidate loss, one loss per named baseline] in nonnegative integers. Use the same unit and examples. Never substitute zero for missing outcomes. Predeclare groups, baselines, precision and exclusions before opening the holdout.

Mean loss per group receives equal weight. The lowest mean baseline wins ties by input order. Gain is the exact fraction of loss saved. Both positive gain and winning a strict majority of groups are required. This diagnostic does not certify generalization. Report uncertainty and apply stricter predeclared criteria separately.

The specification owner sealed contract.py before an independent builder wrote compare.py. The wrapper and upstream data are outside the seal. Keep this pin separately. From this directory run

    PYTHONPATH=../../.. python3 -B -m workshop.contract_lock verify contract.py --impl compare.py --target compare.py:compare --lock workshop-lock.json --pin 02b24208f0676d5e43c9a03cb1eb0797224cb5bfe561a40038d782c366d884b9 --seed 7331 --cases 12
    PYTHONPATH=../../.. python3 -B verify_local.py

The latter runs inspected code in-process and writes sealed.json and fresh.json. Never run untrusted code here. Mutants exercise last-winner ties, sample weighting and promotion on mean alone.
