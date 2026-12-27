# When Does a Second Check Add New Evidence?

Stacking two `85%`-accurate checks only cuts the error rate from `15%` to `2.25%` if their failures are statistically independent. In real pipelines, two rubric judges, prompt variants, or similarly trained classifiers routinely share the same blind spots (`P(C2 fails | C1 fails) ≈ 0.85–0.95`), burning extra latency and budget for zero net decision flips — or worse, vetoing valid outputs that `C1` already accepted.

`workshop.verifier_diversity` (also exported as `specialist_workshop.second_check`) audits paired `(y, c1, c2)` observations using only the Python standard library and `workshop.decision_cost`.

## 30-Second CPU Quickstart (Zero Third-Party Packages)

Run from the repository root with `site` disabled (`-S`):

```sh
python3 -B -S -m experiments.verifier_lab.inspect_second_check
python3 -B -S -m experiments.verifier_lab.inspect_second_check --format json
```

The quickstart runs four synthetic, domain-neutral scenarios (`N = 400` paired observations each, `2,000` paired bootstrap resamples) demonstrating all four deployment verdicts:

1. `correlated_clone_judge` -> `REDUNDANT_DROP`: Two `85%`-accurate checks with `rho_err = 0.90` produce `13.50%` empirical joint error versus the `2.25%` independence assumption (`6.0x` inflation) and zero net rescued decisions.
2. `blindspot_overstrict_veto` -> `HARMFUL_VETO`: A secondary judge shares `C1`'s blind spots on defective items (`rho_FP = 0.90`) while nitpicking valid items into false rejections (`net_rescued = -22`).
3. `orthogonal_invariant_gate` -> `ADD_AND_GATE`: A fast `2 ms` deterministic schema/invariant check catches `75%` of `C1`'s false positives (`rho_FP = 0.25`) under high false-positive cost (`fp_fn_ratio = 2.0`), clearing cost, 95% CI, and latency gates.
4. `selective_recall_escalator` -> `ADD_OR_ESCALATE`: A specialist second-look check invoked only when `C1` rejects (`P(c1_hat = 0)`) rescues `38/52` false negatives under high false-negative cost (`fp_fn_ratio = 0.25`).

## Minimal Python API

```python
from specialist_workshop.second_check import evaluate_second_check

# Each tuple is (y_true, check1_reading, check2_reading) with y_true in {0, 1}.
observations = (
    [(0, 0, 0)] * 158
    + [(0, 0, 1)] * 2
    + [(0, 1, 0)] * 30   # C1 FPs caught by C2 under AND_GATE
    + [(0, 1, 1)] * 10   # Shared FP blind spot
    + [(1, 0, 0)] * 18
    + [(1, 0, 1)] * 2
    + [(1, 1, 0)] * 4    # C1 TPs falsely vetoed by C2 under AND_GATE
    + [(1, 1, 1)] * 176
)

report = evaluate_second_check(
    observations,
    fp_fn_ratio=2.0,
    latency_c1_ms=10.0,
    latency_c2_ms=2.0,
    n_resamples=2000,
    seed=17,
)

print(report.verdict, report.selected_policy)
print("rho_FP:", report.correlation.fp_conditional_overlap)
print("I(Y; C2 | C1) bits:", round(report.information.cmi_y_c2_given_c1, 4))
print("AND break-even FP/FN ratio >", report.and_gate_cost.min_profitable_fp_fn_ratio)
```

## What the Audit Measures

- **Conditional error overlap:** Marginal errors `eps_1`, `eps_2`, empirical vs. naive independent joint error (`independence_inflation_ratio`), overall `P(E2 = 1 | E1 = 1)`, directional blind spots `rho_FP = P(Y2_hat = 1 | Y = 0, Y1_hat = 1)` and `rho_FN = P(Y2_hat = 0 | Y = 1, Y1_hat = 0)`, and error correlation `phi_err`.
- **Conditional mutual information:** Exact empirical Shannon entropies `H(Y)`, `H(Y | C1)`, `H(Y | C1, C2)` and `I(Y; C2 | C1)` in bits (`0.0` whenever `Y` and `C2` are conditionally independent given `C1`).
- **Asymmetric decision cost (`workshop.decision_cost`):** Maps any `fp_fn_ratio = c_FP / c_FN > 0` to cutoff `t = r / (1 + r)`, evaluates `compare()` and exact rational `window()` worst-case interval gains, and reports closed-form break-even bounds (`n110 / n010` for `AND_GATE`, `n101 / n001` for `OR_ESCALATE`).
- **Distribution-free paired & cluster bootstrap:** Fast exact 8-cell multinomial resampling (or per-cluster sufficiency resampling when `group_ids` are supplied) returning `ci_low`, `ci_high`, and `prob_positive`.
- **Sequential latency frontier:** Models selective invocation (`L1 + P(Y1_hat = 1) * L2` for `AND_GATE`, `L1 + P(Y1_hat = 0) * L2` for `OR_ESCALATE`), computes the Pareto frontier across `{C1_ONLY, C2_ONLY, AND_GATE, OR_ESCALATE}`, and emits `ADD_AND_GATE`, `ADD_OR_ESCALATE`, `REDUNDANT_DROP`, or `HARMFUL_VETO`.
