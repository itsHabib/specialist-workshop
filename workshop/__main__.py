"""Unified flagship CLI for Specialist Workshop: xray, ceiling, compile, evaporate-demo, studio, grove."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Callable


def _load_python_callable(spec: str) -> tuple[Callable[..., Any], str]:
    if ":" not in spec:
        raise ValueError(f"expected '<path.py>:<function_name>', got {spec!r}")
    raw_path, fn_name = spec.rsplit(":", 1)
    file_path = Path(raw_path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"module file not found: {file_path}")
    mod_name = f"_workshop_xray_target_{file_path.stem}"
    mod_spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"unable to load module spec from {file_path}")
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_name] = module
    mod_spec.loader.exec_module(module)
    fn = getattr(module, fn_name, None)
    if not callable(fn):
        raise AttributeError(f"callable {fn_name!r} not found in {file_path}")
    return fn, fn_name


def _parse_monotone_specs(raw_items: list[str]) -> list[Any]:
    from workshop.rule_prover import MonotoneSpec

    specs = []
    for item in raw_items:
        if ":" not in item:
            raise ValueError(f"expected 'feature:non_decreasing|non_increasing', got {item!r}")
        feat, direction = item.split(":", 1)
        specs.append(MonotoneSpec(feat.strip(), direction.strip()))
    return specs


def _cmd_xray(args: argparse.Namespace) -> int:
    from workshop.ast_xray import xray_policy_function

    fn, _ = _load_python_callable(args.target)
    actions = [a.strip() for a in args.actions.split(",") if a.strip()]
    monotone = _parse_monotone_specs(args.monotone or [])
    report = xray_policy_function(
        fn,
        action_order=actions,
        monotone_specs=monotone,
        repair=not args.no_repair,
        max_cells=args.max_cells,
    )
    payload = report.to_dict()
    if args.out_policy:
        out_p = Path(args.out_policy).resolve()
        if report.verified_policy is None:
            if out_p.is_file():
                out_p.unlink()
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 1
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report.verified_policy.to_json() + "\n", encoding="utf-8")
        payload["saved_repaired_policy"] = str(out_p)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_ceiling(args: argparse.Namespace) -> int:
    from workshop.pipeline_ceiling import diagnose_pipeline_ceiling

    in_path = Path(args.records).resolve()
    raw_lines = [ln.strip() for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = [json.loads(ln) for ln in raw_lines]
    report = diagnose_pipeline_ceiling(
        records,
        target_accuracy=args.target_accuracy,
        binary_positive_label=args.positive_label or None,
        max_positive_loss=args.max_positive_loss,
        max_rescue_arity=args.max_rescue_arity,
    )
    if args.format == "text":
        print(report.render_sankey_text())
        return 0
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    from workshop.cegis_repair import VerifiedEdgePolicy
    from workshop.proof_carrying_edge import compile_proof_carrying_bundle, verify_four_target_parity

    policy = VerifiedEdgePolicy.from_json(Path(args.policy).read_text(encoding="utf-8"))
    targets = tuple(t.strip() for t in args.targets.split(",") if t.strip())
    bundle = compile_proof_carrying_bundle(
        policy,
        args.out_dir,
        targets=targets,
        stem=args.stem,
        go_module=args.go_module,
    )
    result = bundle.to_dict()
    if args.verify_parity:
        sample_count = min(24, policy.cell_space.cell_count)
        states = [policy.cell_space.cell_at(i) for i in range(sample_count)]
        result["parity"] = verify_four_target_parity(policy, states, bundle=bundle)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_evaporate_demo(args: argparse.Namespace) -> int:
    from workshop.evaporate import EvaporationConfig, OracleEvaporator
    from workshop.rule_prover import CellSpace, FeatureAxis, MonotoneSpec

    space = CellSpace(
        (
            FeatureAxis.numeric("attempt_band", 1, 5, (2, 4)),
            FeatureAxis.categorical("error_class", ("transient_503", "rate_limit_429", "schema_400")),
            FeatureAxis.boolean("idempotent"),
            FeatureAxis.numeric("queue_load", 10, 100, (85,)),
        )
    )
    actions = ("DEAD_LETTER", "DEFER_BACKOFF", "RETRY_NOW")
    monotone = (
        MonotoneSpec("attempt_band", "non_increasing"),
        MonotoneSpec("queue_load", "non_increasing"),
    )

    def invariant(cell: dict[str, Any], act: str) -> tuple[bool, str]:
        if cell["error_class"] == "schema_400" and act != "DEAD_LETTER":
            return False, "schema_400 requires DEAD_LETTER"
        if not cell["idempotent"] and cell["attempt_band"] >= 2 and act == "RETRY_NOW":
            return False, "non-idempotent retry forbidden"
        return True, ""

    def teacher(cell: dict[str, Any]) -> str:
        if cell["error_class"] == "schema_400":
            return "DEAD_LETTER"
        if cell["attempt_band"] >= 4 and not cell["idempotent"]:
            return "DEAD_LETTER"
        if cell["attempt_band"] >= 4 or cell["error_class"] == "rate_limit_429":
            return "DEFER_BACKOFF"
        if not cell["idempotent"] and cell["attempt_band"] >= 2:
            return "DEFER_BACKOFF"
        if cell["queue_load"] >= 85:
            return "DEFER_BACKOFF"
        return "RETRY_NOW"

    evap = OracleEvaporator(
        teacher,
        space,
        action_order=actions,
        monotone_specs=monotone,
        tier0_invariant=invariant,
        config=EvaporationConfig(min_open_groups=18, min_holdout_groups=6, min_local_coverage=0.50),
    )

    for step in range(args.warmup_calls):
        st = space.cell_at(step % space.cell_count)
        evap.decide(st, group_id=f"warmup_grp_{step // 2}")

    receipt = evap.last_receipt or evap.distill()
    post_local = 0
    for step in range(args.live_calls):
        st = space.cell_at((step * 7) % space.cell_count)
        dec = evap.decide(st, group_id=f"live_grp_{step}")
        if not dec.teacher_called:
            post_local += 1

    summary: dict[str, Any] = {
        "distillation": receipt.to_dict() if receipt is not None else None,
        "live_evaporated_fraction": round(post_local / max(1, args.live_calls), 4),
        "metrics_before_drift": evap.metrics(),
    }
    if args.out_dir and receipt is not None and receipt.promoted:
        bundle = evap.export_bundle(args.out_dir)
        summary["bundle"] = bundle.to_dict()
    if args.inject_drift and receipt is not None and receipt.promoted:
        drift_triggered_at = None
        for step in range(24):
            ood_state = {"attempt_band": 999, "error_class": "unseen_fault", "idempotent": False, "queue_load": 999}
            d_dec = evap.decide(ood_state, group_id=f"drift_grp_{step}")
            if d_dec.drift_reverted and drift_triggered_at is None:
                drift_triggered_at = step + 1
        summary["drift_injection"] = {
            "drift_reverted": evap.drift_reverted,
            "triggered_at_ood_call": drift_triggered_at,
            "metrics_after_drift": evap.metrics(),
        }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    from workshop.studio_export import export_standalone_studio

    info = export_standalone_studio(args.out)
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


def _cmd_grove(args: argparse.Namespace) -> int:
    from workshop.grove_export import export_grove

    print(json.dumps(export_grove(args.out), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m workshop",
        description="Specialist Workshop flagship CLI: AST X-Ray, Pipeline Ceiling, 4-Target Proof Compiler, Oracle Evaporator, and Offline Studio.",
    )
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_xray = sub.add_parser("xray", help="Harvest AST splits, prove equivalence cells, and CEGIS-repair cliffs")
    p_xray.add_argument("target", help="Module and function as path/to/file.py:function_name")
    p_xray.add_argument("--actions", required=True, help="Comma-separated ordered actions (lowest to highest)")
    p_xray.add_argument("--monotone", action="append", default=[], help="Monotone spec feature:non_decreasing|non_increasing")
    p_xray.add_argument("--max-cells", type=int, default=100_000, help="Maximum Cartesian cell budget")
    p_xray.add_argument("--no-repair", action="store_true", help="Skip CEGIS auto-repair")
    p_xray.add_argument("--out-policy", default="", help="Optional output path for repaired VerifiedEdgePolicy JSON")
    p_xray.set_defaults(func=_cmd_xray)

    p_ceil = sub.add_parser("ceiling", help="Diagnose pipeline information-loss ceilings and minimal field rescues")
    p_ceil.add_argument("records", help="Path to JSONL file with stage_states and target_action")
    p_ceil.add_argument("--target-accuracy", type=float, default=0.95, help="Required accuracy threshold")
    p_ceil.add_argument("--positive-label", default="", help="Optional binary positive action label for filter bounds")
    p_ceil.add_argument("--max-positive-loss", type=int, default=0, help="Max positive loss for binary filter bounds")
    p_ceil.add_argument("--max-rescue-arity", type=int, default=2, help="Max upstream field subset size")
    p_ceil.add_argument("--format", choices=("json", "text"), default="json", help="Output format")
    p_ceil.set_defaults(func=_cmd_ceiling)

    p_comp = sub.add_parser("compile", help="Compile a VerifiedEdgePolicy to .py, .mjs, .go, and ISO C99 .h + contract-lock")
    p_comp.add_argument("policy", help="Path to VerifiedEdgePolicy JSON")
    p_comp.add_argument("--out-dir", required=True, help="Output directory for compiled bundle")
    p_comp.add_argument("--targets", default="py,mjs,go,c", help="Comma-separated targets (py,mjs,go,c)")
    p_comp.add_argument("--stem", default="edge_policy", help="Base filename stem")
    p_comp.add_argument("--go-module", default="example.com/edgepolicy", help="Go module path")
    p_comp.add_argument("--verify-parity", action="store_true", help="Execute cross-language parity verification")
    p_comp.set_defaults(func=_cmd_compile)

    p_evap = sub.add_parser("evaporate-demo", help="Run an end-to-end live teacher evaporation benchmark")
    p_evap.add_argument("--warmup-calls", type=int, default=144, help="Warmup calls before distillation")
    p_evap.add_argument("--live-calls", type=int, default=72, help="Post-promotion live calls")
    p_evap.add_argument("--inject-drift", action="store_true", help="Inject OOD burst to demonstrate <1 ms auto-revert")
    p_evap.add_argument("--out-dir", default="", help="Optional output directory for compiled 4-target bundle")
    p_evap.set_defaults(func=_cmd_evaporate_demo)

    p_stud = sub.add_parser("studio", help="Export the zero-server offline Proof & Evaporation HTML Studio")
    p_stud.add_argument("--out", default="studio-standalone.html", help="Output standalone HTML path")
    p_stud.set_defaults(func=_cmd_studio)

    p_grove = sub.add_parser("grove", help="Export the Grove flight experiment as one offline HTML file")
    p_grove.add_argument("--out", default="Grove.html", help="Output standalone HTML path")
    p_grove.set_defaults(func=_cmd_grove)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
