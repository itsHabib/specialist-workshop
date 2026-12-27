"""30-second stdlib-only quickstart for second-check conditional evidence auditing.

Run from the repository root with site packages disabled:
    python3 -B -S -m experiments.verifier_lab.inspect_second_check
    python3 -B -S -m experiments.verifier_lab.inspect_second_check --format json
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import random
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _candidate in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from specialist_workshop.second_check import (
    VERDICT_ADD_AND_GATE,
    VERDICT_ADD_OR_ESCALATE,
    VERDICT_HARMFUL_VETO,
    VERDICT_REDUNDANT_DROP,
    evaluate_second_check,
)


def _observations_from_cells(
    *,
    n000: int,
    n001: int,
    n010: int,
    n011: int,
    n100: int,
    n101: int,
    n110: int,
    n111: int,
    shuffle_seed: int = 17,
) -> list[tuple[int, int, int]]:
    rows: list[tuple[int, int, int]] = (
        [(0, 0, 0)] * n000
        + [(0, 0, 1)] * n001
        + [(0, 1, 0)] * n010
        + [(0, 1, 1)] * n011
        + [(1, 0, 0)] * n100
        + [(1, 0, 1)] * n101
        + [(1, 1, 0)] * n110
        + [(1, 1, 1)] * n111
    )
    random.Random(shuffle_seed).shuffle(rows)
    return rows


def build_synthetic_scenarios() -> list[dict[str, Any]]:
    """Return 4 domain-neutral synthetic check-stacking scenarios covering all 4 verdicts."""
    return [
        {
            "name": "correlated_clone_judge",
            "title": "85%-accurate primary check + correlated 85% clone judge (rho_err = 0.90)",
            "expected_verdict": VERDICT_REDUNDANT_DROP,
            "fp_fn_ratio": 1.0,
            "latency_c1_ms": 10.0,
            "latency_c2_ms": 10.0,
            "proposed_mode": "auto",
            "observations": _observations_from_cells(
                n000=167,
                n001=3,
                n010=3,
                n011=27,
                n100=27,
                n101=3,
                n110=3,
                n111=167,
                shuffle_seed=101,
            ),
        },
        {
            "name": "blindspot_overstrict_veto",
            "title": "Shared-blind-spot + over-strict nitpick judge that vetoes valid outputs",
            "expected_verdict": VERDICT_HARMFUL_VETO,
            "fp_fn_ratio": 1.0,
            "latency_c1_ms": 10.0,
            "latency_c2_ms": 12.0,
            "proposed_mode": "auto",
            "observations": _observations_from_cells(
                n000=162,
                n001=8,
                n010=3,
                n011=27,
                n100=29,
                n101=1,
                n110=25,
                n111=145,
                shuffle_seed=202,
            ),
        },
        {
            "name": "orthogonal_invariant_gate",
            "title": "Orthogonal fast schema/invariant check under high false-positive cost (r = 2.0)",
            "expected_verdict": VERDICT_ADD_AND_GATE,
            "fp_fn_ratio": 2.0,
            "latency_c1_ms": 10.0,
            "latency_c2_ms": 2.0,
            "proposed_mode": "auto",
            "observations": _observations_from_cells(
                n000=158,
                n001=2,
                n010=30,
                n011=10,
                n100=18,
                n101=2,
                n110=4,
                n111=176,
                shuffle_seed=303,
            ),
        },
        {
            "name": "selective_recall_escalator",
            "title": "Selective second-look escalator on C1 rejections under high FN cost (r = 0.25)",
            "expected_verdict": VERDICT_ADD_OR_ESCALATE,
            "fp_fn_ratio": 0.25,
            "latency_c1_ms": 5.0,
            "latency_c2_ms": 12.0,
            "proposed_mode": "auto",
            "observations": _observations_from_cells(
                n000=187,
                n001=5,
                n010=3,
                n011=5,
                n100=14,
                n101=38,
                n110=6,
                n111=142,
                shuffle_seed=404,
            ),
        },
    ]


def run_scenarios(*, n_resamples: int = 2000, seed: int = 17) -> dict[str, Any]:
    """Execute all 4 synthetic scenarios and return a JSON-serializable summary."""
    results: list[dict[str, Any]] = []
    for spec in build_synthetic_scenarios():
        report = evaluate_second_check(
            spec["observations"],
            fp_fn_ratio=spec["fp_fn_ratio"],
            n_resamples=n_resamples,
            seed=seed,
            latency_c1_ms=spec["latency_c1_ms"],
            latency_c2_ms=spec["latency_c2_ms"],
            proposed_mode=spec["proposed_mode"],
        )
        results.append(
            {
                "name": spec["name"],
                "title": spec["title"],
                "expected_verdict": spec["expected_verdict"],
                "matches_expected": report.verdict == spec["expected_verdict"],
                "report": report.to_dict(),
            }
        )
    return {
        "scenario_count": len(results),
        "all_expected_verdicts_matched": all(item["matches_expected"] for item in results),
        "scenarios": results,
    }


def _fmt_opt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def format_text_report(payload: Mapping[str, Any]) -> str:
    """Render a compact, readable diagnostic table across all scenarios."""
    lines = [
        "Second-Check Evidence & Conditional Error-Correlation Audit (synthetic cases)",
        "=" * 94,
        (
            f"{'scenario':27} {'r=FP/FN':>7} {'err1':>6} {'indep':>6} {'joint':>6} "
            f"{'rho_err':>7} {'CMI(b)':>7} {'AND_net':>7} {'OR_net':>6} {'verdict':>16}"
        ),
        "-" * 94,
    ]
    for item in payload["scenarios"]:
        rep = item["report"]
        corr = rep["correlation"]
        info = rep["information"]
        and_c = rep["and_gate_cost"]
        or_c = rep["or_escalate_cost"]
        lines.append(
            f"{item['name']:27} "
            f"{rep['fp_fn_ratio']:7.2f} "
            f"{corr['error_rate_c1']:6.1%} "
            f"{corr['naive_independent_joint_error']:6.2%} "
            f"{corr['empirical_joint_error']:6.2%} "
            f"{_fmt_opt(corr['conditional_error_overlap']):>7} "
            f"{info['cmi_y_c2_given_c1']:7.4f} "
            f"{and_c['net_rescued']:+7d} "
            f"{or_c['net_rescued']:+6d} "
            f"{rep['verdict']:>16}"
        )
    lines.append("-" * 94)

    for item in payload["scenarios"]:
        rep = item["report"]
        corr = rep["correlation"]
        front = rep["frontier"]
        infl = _fmt_opt(corr["independence_inflation_ratio"])
        lines.append(
            f"* {item['name']} -> {rep['verdict']} (selected={rep['selected_policy']}, "
            f"inflation={infl}x, frontier={front['pareto_frontier']})"
        )
        lines.append(f"  {front['rationale']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit whether a second check adds conditional evidence or correlated latency."
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=2000,
        help="Number of paired bootstrap resamples (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=17,
        help="Deterministic PRNG seed (default: 17).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    payload = run_scenarios(n_resamples=args.resamples, seed=args.seed)
    if args.format == "json":
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(format_text_report(payload))
    return 0 if payload["all_expected_verdicts_matched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
