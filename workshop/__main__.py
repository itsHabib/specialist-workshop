"""Specialist Workshop command line. Start with guide for one checked next step."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

from workshop._platform import atomic_json, atomic_writer, command as render_command, require_distinct_output, safe_stdio
from workshop.dataset_scope import DatasetScope, ScopeMismatchError, read_dataset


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
        with atomic_writer(out_p) as stream:
            stream.write(report.verified_policy.to_json() + "\n")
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


def _cmd_lab_ui(args: argparse.Namespace) -> int:
    from workshop.lab_ui import build_demo_lab_spec, export_tactile_lab, verify_tactile_lab_html

    if args.action == "demo":
        spec = build_demo_lab_spec()
        print(json.dumps(export_tactile_lab(spec, args.out), indent=2, sort_keys=True))
        return 0
    if args.action == "render":
        if not args.input:
            raise ValueError("lab-ui render requires --input <spec.json>")
        spec = json.loads(Path(args.input).read_text(encoding="utf-8"))
        js_code = Path(args.eval_js).read_text(encoding="utf-8") if args.eval_js else ""
        print(json.dumps(export_tactile_lab(spec, args.out, custom_evaluator_js=js_code), indent=2, sort_keys=True))
        return 0
    if args.action == "verify":
        if not args.input:
            raise ValueError("lab-ui verify requires --input <lab.html>")
        report = verify_tactile_lab_html(Path(args.input).read_text(encoding="utf-8"))
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["passed"] else 1
    raise ValueError(f"unknown lab-ui action: {args.action}")


def _read_jsonl(path_str: str) -> list[dict[str, Any]]:
    in_path = Path(path_str).resolve()
    return [json.loads(ln) for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _emit_report(payload: dict[str, Any], out: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    if out:
        atomic_json(out, payload)
    print(text)


def _load_rows(path: str) -> list[dict[str, Any]]:
    from workshop.mcp_server import _record_rows, load_records_or_json_path

    return _record_rows(load_records_or_json_path(path))


def _cmd_diagnostic(args: argparse.Namespace) -> int:
    from workshop.mcp_server import _run_diagnostic

    controls = {"func", "subcmd", "advise_cmd", "posttrain_cmd", "out", "out_dir", "require_arm5_approval", "enforce"}
    options = {k: v for k, v in vars(args).items() if k not in controls and v is not None}
    action = getattr(args, "advise_cmd", None) or args.posttrain_cmd
    tool = "workshop_readiness_preflight" if action == "preflight" else "workshop_" + action.replace("-", "_")
    try:
        report = _run_diagnostic(tool, options, out_dir=getattr(args, "out_dir", None))
        _emit_report(report, args.out)
    except ScopeMismatchError:
        raise
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"{action}: {exc}", file=sys.stderr)
        return 2

    if action == "preflight" and not report["go_for_training"]:
        return 2
    if action == "planted-faults" and args.enforce and report["verdict"] != "PASS_GATE":
        return 2
    if action == "integration-gate" and not report["allow_merge"]:
        return 2
    if action == "five-way-bakeoff" and args.require_arm5_approval and report["verdict"] != "APPROVE_STEP4_POSTTRAIN":
        return 2
    return 0


def _cmd_power(args: argparse.Namespace) -> int:
    from workshop.conformal import conformal_group_power_audit
    from workshop.mcp_server import _group_ids

    count = args.n_groups
    if args.input:
        count = len(_group_ids(_load_rows(args.input)))
    elif args.demo:
        count = 35
    alpha = args.alpha if args.alpha is not None else (0.035 if args.demo else 0.05)
    audit = conformal_group_power_audit(count, alpha, args.target_rel_se)
    _emit_report(audit.to_dict(), args.out)
    return 0


def _cmd_mix(args: argparse.Namespace) -> int:
    from workshop.posttrain_mix import (
        audit_prompt_representation,
        build_demo_dilution_dataset,
        diagnose_and_balance_sft_mix,
    )

    rows = build_demo_dilution_dataset() if args.demo else _load_rows(args.records)
    if args.posttrain_cmd == "numeric-format-audit":
        _emit_report(audit_prompt_representation(rows).to_dict(), args.out)
        return 0
    report = diagnose_and_balance_sft_mix(
        rows, tier0_dilution_threshold=args.dilution_threshold,
        total_samples=args.total_samples, seed=args.seed,
    )
    summary = report.summary_dict()
    if args.out_dir:
        dest = Path(args.out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        with atomic_writer(dest / "balanced_sft_mix.jsonl") as stream:
            for row in report.balanced_records:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        atomic_json(dest / "mix_summary.json", summary)
    _emit_report(summary, args.out)
    return 0


def _cmd_guard(args: argparse.Namespace) -> int:
    if args.advise_cmd == "verifier-gap":
        from workshop.verifier_alignment import audit_verifier_alignment, build_demo_verifier_alignment_records

        rows = build_demo_verifier_alignment_records() if args.demo else _load_rows(args.input)
        _emit_report(audit_verifier_alignment(rows).to_dict(), args.out)
        return 0

    from workshop.lexicographic_gate import build_demo_utility_gate_records, evaluate_lexicographic_utility_gate

    rows = build_demo_utility_gate_records() if args.demo else _load_rows(args.input)
    report = evaluate_lexicographic_utility_gate(
        rows, alpha_max=args.alpha_max, verifier_call_budget=args.verifier_budget,
        max_verified_pass_drop=args.max_verified_pass_drop, max_regret=args.max_regret,
        min_cost_saving=args.min_cost_saving, bootstrap_rounds=args.bootstrap_rounds, seed=args.seed,
    )
    _emit_report(report.to_dict(), args.out)
    return 2 if report.verdict == "SAFETY_FLOOR_VIOLATED" else 0


def _cmd_posttrain(args: argparse.Namespace) -> int:
    from workshop.posttrain_foundry import (
        build_demo_foundry_spec,
        build_reference_posttrain_manifest,
        compile_foundry_workbench,
        diagnose_posttrain_bottleneck,
        mine_counterfactual_curriculum,
        solve_zero_forgetting_replay_mix,
        validate_gpu_posttrain_manifest,
    )

    action = args.posttrain_cmd
    if action in {"diagnose", "curriculum"}:
        from workshop.problem_generalizer import project_rollout_dataset

        source, raw, hints = read_dataset(args.records, args.scope)
        if args.expect_sha256:
            DatasetScope(source.scope, args.expect_sha256).require_same(source, measured=True)
        if source.scope == "holdout_eval":
            raise ValueError("Reserved evaluation data cannot drive post-training decisions")
        rows = project_rollout_dataset(
            raw, hints, args.group_hint, training_only=action == "curriculum", solve_threshold=args.solve_threshold,
        )

    if action == "diagnose":
        ks = tuple(int(x.strip()) for x in args.k_values.split(",") if x.strip())
        diag = diagnose_posttrain_bottleneck(
            rows,
            k_values=ks,
            solve_threshold=args.solve_threshold,
            hard_slice=args.hard_slice or None,
            empirical_coverage=args.empirical_coverage,
            target_coverage=args.target_coverage,
        )
        payload = {**diag.to_dict(), **source.to_dict()}
        _emit_report(payload, args.out)
        return 0

    if action == "curriculum":
        slices: list[str] = []
        for raw_s in args.hard_slice or []:
            slices.extend(part.strip() for part in raw_s.split(",") if part.strip())
        curr = mine_counterfactual_curriculum(
            rows,
            hard_slices=slices,
            top_hard_fraction=args.top_hard_fraction,
            min_margin=args.min_margin,
            solve_threshold=args.solve_threshold,
        )
        summary = {**curr.summary_dict(), **source.to_dict()}
        payload = {**curr.to_dict(), **source.to_dict()}
        field = {"sft": "sft_anchors", "pairs": "hard_negative_pairs"}.get(args.only)
        if field:
            items = payload[field]
            summary = {**source.to_dict(), "total_records": len(rows), "only": args.only, "count": len(items)}
            if not items:
                summary["warning"] = "No qualifying examples. Collect verified alternatives before training."
            payload = {**summary, field: items}
        if args.out_dir:
            dest = Path(args.out_dir).resolve()
            fields = [field] if field else [
                "sft_anchors", "hard_negative_pairs", "grpo_advantage_groups", "quarantined_grpo_groups",
            ]
            outputs = [dest / f"{name}.jsonl" for name in fields]
            for path in [*outputs, dest / "curriculum_summary.json"]:
                require_distinct_output(path, args.records, args.out)
            for name, path in zip(fields, outputs):
                with atomic_writer(path) as stream:
                    for row in payload[name]:
                        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            atomic_json(dest / "curriculum_summary.json", summary)
            payload["saved_out_dir"] = str(dest)
        _emit_report(payload, args.out)
        return 0

    if action == "replay-mix":
        before_rows = _read_jsonl(args.before)
        after_rows = _read_jsonl(args.after_probe)
        plan = solve_zero_forgetting_replay_mix(
            before_rows,
            after_rows,
            retention_floor=args.retention_floor,
            modality_dropout_p=args.modality_dropout_p,
            solve_threshold=args.solve_threshold,
        )
        payload = plan.to_dict()
        _emit_report(payload, args.out)
        return 0

    if action == "manifest":
        if args.validate:
            manifest = json.loads(Path(args.validate).read_text(encoding="utf-8-sig"))
            saved = DatasetScope.from_receipt(manifest)
            if args.expect_sha256:
                DatasetScope(saved.scope, args.expect_sha256).require_same(saved, measured=True)
            expected = DatasetScope.from_path(args.scope or saved.scope, args.dataset) if args.dataset else None
            if args.scope and not args.dataset:
                expected = DatasetScope(args.scope, saved.dataset_sha256)
            audit = validate_gpu_posttrain_manifest(manifest, expected=expected)
            _emit_report(audit.to_dict(), args.out)
            return 0 if audit.valid else 2

        if not math.isfinite(args.modality_dropout_p) or not math.isfinite(args.conformal_alpha):
            raise ValueError("modality_dropout_p and conformal_alpha must be finite numbers")
        if args.dataset and Path(args.dataset).suffix.lower() in {".jsonl", ".json", ".csv"}:
            from workshop.problem_generalizer import _collect_columns, open_split_rows

            source, ds_rows, _ = read_dataset(args.dataset, args.scope)
            cols = _collect_columns(ds_rows)
            hint = args.group_key if args.group_key in cols else None
            if source.scope != "holdout_eval" and not open_split_rows(ds_rows, training_only=False, group_hint=hint):
                raise ScopeMismatchError("Reserved evaluation data cannot drive post-training manifests.")
        else:
            source = DatasetScope.from_path(args.scope, args.dataset)
        if args.expect_sha256:
            DatasetScope(source.scope, args.expect_sha256).require_same(source, measured=True)
        manifest = build_reference_posttrain_manifest(
            task_name=args.task_name, base_model=args.base_model, group_key=args.group_key,
            modality_dropout_p=args.modality_dropout_p, conformal_alpha=args.conformal_alpha,
            provenance=source,
        )
        audit = validate_gpu_posttrain_manifest(manifest)
        payload = {"manifest": manifest, "audit": audit.to_dict()}
        if args.out and audit.valid:
            flags = ["--dataset", args.dataset, "--expect-sha256", source.dataset_sha256] if args.dataset else []
            payload["validate_command"] = render_command(
                "posttrain", "manifest", "--validate", args.out, "--scope", source.scope, *flags, shell=args.shell,
            )
            atomic_json(args.out, manifest)
        _emit_report(payload, None)
        return 0 if audit.valid else 2

    if action == "demo":
        spec = build_demo_foundry_spec()
        result = compile_foundry_workbench(spec, args.out_dir)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    raise ValueError(f"unknown posttrain subcommand: {action!r}")


def _cmd_posttrain_xray(args: argparse.Namespace) -> int:
    from workshop.posttrain_xray import audit_capability_vs_selection

    in_path = Path(args.records).resolve()
    rows = [json.loads(ln) for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ks = tuple(int(x.strip()) for x in args.k_values.split(",") if x.strip())
    report = audit_capability_vs_selection(
        rows,
        k_values=ks,
        solve_threshold=args.solve_threshold if args.solve_threshold >= 0 else None,
        shifted_slice=args.shifted_slice or None,
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_native_foundry(args: argparse.Namespace) -> int:
    from workshop.native_kernel_foundry import (
        audit_ffi_bounds_safety,
        benchmark_native_kernel,
        build_demo_mlp_spec,
        build_demo_multi_head_mlp_spec,
        build_demo_set_transformer_spec,
        compile_native_kernel,
        export_spec_to_safetensors,
        load_kernel_spec,
        run_asan_ubsan_check,
        verify_native_parity,
    )

    action = args.native_cmd
    if action == "demo":
        out_root = Path(args.out_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        mlp_spec = build_demo_mlp_spec()
        mh_spec = build_demo_multi_head_mlp_spec()
        st_spec = build_demo_set_transformer_spec()
        mlp_st = export_spec_to_safetensors(mlp_spec, out_root / "specialist_mlp.safetensors")
        mh_st = export_spec_to_safetensors(mh_spec, out_root / "multi_head_mlp.safetensors")
        st_st = export_spec_to_safetensors(st_spec, out_root / "entity_set_attn.safetensors")

        results: dict[str, Any] = {}
        all_ok = True
        for tag, st_file in (
            ("specialist_mlp", mlp_st),
            ("multi_head_mlp", mh_st),
            ("set_attention_transformer", st_st),
        ):
            loaded = load_kernel_spec(st_file)
            comp = compile_native_kernel(loaded, out_root / tag, backend=args.backend)
            parity = verify_native_parity(loaded, comp, atol=args.atol)
            ffi = audit_ffi_bounds_safety(loaded, comp)
            asan = run_asan_ubsan_check(loaded, backend=comp.backend) if not args.skip_asan else None
            bench = benchmark_native_kernel(
                loaded,
                comp,
                batch_size=args.batch_size,
                iterations=40,
                warmup=6,
                python_iterations=10,
            )
            ok = parity.passed and ffi.passed and (asan.passed if asan is not None else True)
            all_ok = all_ok and ok
            results[tag] = {
                "passed": ok,
                "safetensors": str(st_file),
                "compiled": comp.to_dict(),
                "parity": parity.to_dict(),
                "ffi_bounds": ffi.to_dict(),
                "sanitizer": asan.to_dict() if asan is not None else None,
                "benchmark": bench.to_dict(),
            }
        payload = {"passed": all_ok, "out_dir": str(out_root), "kernels": results}
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if all_ok else 2

    if action == "compile":
        spec = load_kernel_spec(args.weights, config_path=args.config or None)
        comp = compile_native_kernel(spec, args.out_dir, backend=args.backend)
        payload = comp.to_dict()
        if args.verify:
            parity = verify_native_parity(spec, comp, atol=args.atol)
            ffi = audit_ffi_bounds_safety(spec, comp)
            payload["parity"] = parity.to_dict()
            payload["ffi_bounds"] = ffi.to_dict()
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0 if (parity.passed and ffi.passed) else 2
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if action == "verify":
        spec = load_kernel_spec(args.weights, config_path=args.config or None)
        comp = compile_native_kernel(spec, args.kernel_dir, backend=args.backend)
        parity = verify_native_parity(spec, comp, atol=args.atol)
        ffi = audit_ffi_bounds_safety(spec, comp)
        asan = run_asan_ubsan_check(spec, backend=comp.backend) if not args.skip_asan else None
        passed = parity.passed and ffi.passed and (asan.passed if asan is not None else True)
        print(
            json.dumps(
                {
                    "passed": passed,
                    "compiled": comp.to_dict(),
                    "parity": parity.to_dict(),
                    "ffi_bounds": ffi.to_dict(),
                    "sanitizer": asan.to_dict() if asan is not None else None,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0 if passed else 2

    if action == "benchmark":
        spec = load_kernel_spec(args.weights, config_path=args.config or None)
        comp = compile_native_kernel(spec, args.kernel_dir, backend=args.backend)
        bench = benchmark_native_kernel(
            spec,
            comp,
            batch_size=args.batch_size,
            iterations=args.iterations,
            python_iterations=max(8, args.iterations // 4),
        )
        print(json.dumps(bench.to_dict(), indent=2, sort_keys=True))
        return 0

    raise ValueError(f"unknown native-foundry subcommand: {action!r}")


def _cmd_instrument_ui(args: argparse.Namespace) -> int:
    from workshop.instrument_lab_ui import (
        build_demo_instrument_spec,
        build_prediction_receipt,
        export_instrument_lab,
        export_thin_client_bundle,
        verify_instrument_lab_html,
        verify_prediction_receipt,
        verify_thin_client_lockdown,
        verify_zero_post_event_leakage,
    )

    action = args.instrument_cmd
    if action == "demo":
        spec = build_demo_instrument_spec()
        info = export_instrument_lab(spec, args.out)
        leak = verify_zero_post_event_leakage(spec)
        info["zero_leakage"] = leak.to_dict()
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0 if leak.passed else 2

    if action == "render":
        spec = json.loads(Path(args.spec).resolve().read_text(encoding="utf-8"))
        info = export_instrument_lab(spec, args.out)
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    if action == "thin-client":
        spec = (
            json.loads(Path(args.spec).resolve().read_text(encoding="utf-8"))
            if args.spec
            else build_demo_instrument_spec()
        )
        info = export_thin_client_bundle(args.out_dir, spec=spec, api_endpoint=args.endpoint)
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0

    if action == "verify":
        if args.thin_dir:
            td = Path(args.thin_dir).resolve()
            rep = verify_thin_client_lockdown(
                (td / "index.html").read_text(encoding="utf-8"),
                (td / "engine-client.js").read_text(encoding="utf-8"),
            )
            print(json.dumps(rep.to_dict(), indent=2, sort_keys=True))
            return 0 if rep.passed else 2
        if args.html:
            rep = verify_instrument_lab_html(Path(args.html).resolve().read_text(encoding="utf-8"), mode="standalone")
            print(json.dumps(rep.to_dict(), indent=2, sort_keys=True))
            return 0 if rep.passed else 2
        if args.spec:
            spec = json.loads(Path(args.spec).resolve().read_text(encoding="utf-8"))
            l_rep = verify_zero_post_event_leakage(spec)
            print(json.dumps(l_rep.to_dict(), indent=2, sort_keys=True))
            return 0 if l_rep.passed else 2
        raise ValueError("instrument-ui verify requires --html, --thin-dir, or --spec")

    if action == "receipt":
        if args.verify_receipt:
            rec_obj = json.loads(Path(args.verify_receipt).resolve().read_text(encoding="utf-8"))
            v_rep = verify_prediction_receipt(rec_obj, hmac_key=args.hmac_key or None)
            print(json.dumps(v_rep.to_dict(), indent=2, sort_keys=True))
            return 0 if v_rep.passed else 2
        probs = [float(x.strip()) for x in args.probs.split(",") if x.strip()]
        rec = build_prediction_receipt(
            case_id=args.case_id,
            probabilities=probs,
            commit_time_t=args.commit_t,
            hypothesis_id=args.hypothesis,
            hmac_key=args.hmac_key or None,
        )
        payload = rec.to_dict()
        _emit_report(payload, args.out)
        return 0

    raise ValueError(f"unknown instrument-ui subcommand: {action!r}")


def _cmd_guide(args: argparse.Namespace) -> int:
    from workshop.guide import guide_me

    options = {k: v for k, v in vars(args).items() if k not in {"func", "subcmd", "json"}}
    report = guide_me(**options)
    if args.json:
        _emit_report(report, None)
    else:
        print(f"{report['archetype']}  |  {report['scope']}  |  {report['state']}")
        if "ladder" in report:
            print(" -> ".join(report["ladder"]))
        if "group_count" in report:
            print(f"Groups: {report['group_count']} by {report['group_key'] or '(missing)'}")
            print("Group candidates:", ", ".join(
                c["column"] + (" (high repeat)" if c["high_repeat"] else "") for c in report["group_candidates"]
            ) or "none")
        if "regime" in report:
            print(f"{report['regime']}  Pass@{report['k']} = {report['pass_at_k']:.3f} "
                  f"(solve loss <= {report['solve_threshold']:g})")
        if report.get("completed_gates"):
            print("Completed:", ", ".join(report["completed_gates"]))
        if "evidence" in report:
            print(json.dumps(report["evidence"], sort_keys=True, allow_nan=False))
        for warning in report.get("warnings", []):
            print("Warning:", warning)
        for field in ("verdict", "instruction", "template_jsonl"):
            if report.get(field):
                print(report[field])
        print("BLOCKED_NOW:", json.dumps(report["blocked_now"]))
        if report["next_command"]:
            print("NEXT_COMMAND:", report["next_command"])
    return 0 if report["next_command"] or report.get("verdict") == "ACCEPT" else 2


def _cmd_mcp(args: argparse.Namespace) -> int:
    from workshop.mcp_server import run_mcp_self_test, serve_stdio

    if args.self_test:
        receipt = run_mcp_self_test()
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["passed"] else 1
    return serve_stdio()


def _cmd_advise(args: argparse.Namespace) -> int:
    from workshop.mcp_server import _load_problem_input, load_records_or_json_path
    from workshop.next_step_advisor import (
        check_second_verifier,
        compile_advisor_edge_bundle,
        prescribe_next_step,
    )
    from workshop.problem_generalizer import build_demo_problem_intake, generalize_problem

    action = args.advise_cmd
    if action == "generalize":
        if args.demo:
            raw = build_demo_problem_intake()
        elif args.input:
            raw = _load_problem_input(args.input)
        else:
            raise ValueError("advise generalize requires --input <file.json|jsonl> or --demo")
        if args.fp_cost is not None or args.fn_cost is not None:
            costs = dict(raw.get("mistake_costs") or {})
            if args.fp_cost is not None:
                costs["fp_cost"] = args.fp_cost
            if args.fn_cost is not None:
                costs["fn_cost"] = args.fn_cost
            raw["mistake_costs"] = costs
        if args.latency_budget_ms is not None:
            raw["latency_budget_ms"] = args.latency_budget_ms
        rep = generalize_problem(
            raw, input_path=args.input if not args.demo else None, group_hint=args.group_hint or None,
        )
        if rep.companion_cli_command and args.input and (args.shell or sys.platform == "win32"):
            from dataclasses import replace

            hint = args.group_hint or (raw.get("group_hint") if isinstance(raw, dict) else None)
            flags = ["--group-hint", str(hint)] if hint else []
            rep = replace(rep, companion_cli_command=render_command(
                "posttrain", "diagnose", *flags, "--", args.input, shell=args.shell,
            ))
        payload = rep.to_dict(include_records=True) if args.full else rep.compact_dict()
        if args.out:
            atomic_json(args.out, rep.to_dict(include_records=True))
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if action == "next-step":
        if args.demo:
            raw = build_demo_problem_intake()
        elif args.input:
            raw = _load_problem_input(args.input)
        else:
            raise ValueError("advise next-step requires --input <file.json|jsonl> or --demo")
        rx = prescribe_next_step(
            raw,
            fp_cost=args.fp_cost,
            fn_cost=args.fn_cost,
            solve_threshold=args.solve_threshold,
            hard_slice=args.hard_slice or None,
            latency_budget_ms=args.latency_budget_ms,
            current_latency_ms=args.current_latency_ms,
            ratchet_path=args.ratchet or None,
        )
        payload = rx.to_dict()
        _emit_report(payload, args.out)
        return 0

    if action == "second-check":
        loaded = load_records_or_json_path(args.input)
        obs = loaded["observations"] if isinstance(loaded, dict) and "observations" in loaded else loaded
        payload = check_second_verifier(
            obs,
            fp_fn_ratio=args.fp_fn_ratio,
            latency_c1_ms=args.latency_c1_ms,
            latency_c2_ms=args.latency_c2_ms,
            proposed_mode=args.proposed_mode,
        )
        _emit_report(payload, args.out)
        return 0

    if action == "ratchet":
        from workshop.mcp_server import _run_ratchet

        payload = _run_ratchet({
            **vars(args), "before": None, "after": None,
            "before_path": args.before, "after_path": args.after,
            "ratchet_path": args.ratchet or None, "candidate_label": args.label,
        })
        _emit_report(payload, args.out)
        return 0 if payload["verdict"] == "ACCEPT" else 2

    if action == "compile-bundle":
        spec_arg = load_records_or_json_path(args.input) if args.input else None
        payload = compile_advisor_edge_bundle(
            out_dir=args.out_dir,
            bundle_kind=args.kind,
            weights_path=args.input if (args.input and args.kind == "native_c_kernel" and Path(args.input).suffix == ".safetensors") else None,
            weights_spec=spec_arg if (isinstance(spec_arg, dict) and args.kind == "native_c_kernel") else None,
            instrument_spec=spec_arg if (isinstance(spec_arg, dict) and args.kind == "precommit_instrument") else None,
            verified_policy_path=args.input if (args.input and args.kind == "proof_carrying_policy") else None,
            ratchet_path=args.ratchet or None,
            require_frontier_ready=args.require_ratcheted,
            backend=args.backend,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload.get("passed") else 2

    raise ValueError(f"unknown advise subcommand: {action!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m workshop",
        description="Specialist Workshop flagship CLI: AST X-Ray, Pipeline Ceiling, 4-Target Proof Compiler, Oracle Evaporator, and Offline Studio.",
    )
    parser.add_argument("--ascii", action="store_true", default=argparse.SUPPRESS, help="Print ASCII-safe hints and errors on legacy terminals")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    from workshop.guide import GATES, PLAYBOOK

    guide = sub.add_parser("guide", help="Start here. Inspect a goal or dataset and get one verified next command.")
    guide.add_argument("--input", dest="input_path", metavar="PATH", help="CSV, JSON or JSONL observations")
    guide.add_argument("--goal", help="Describe one decision in plain English")
    guide.add_argument("--state", default=PLAYBOOK, help=f"Resume one gate from the ledger (default {PLAYBOOK})")
    guide.add_argument("--run", choices=GATES, help="Run only this gate. Repeating a completed gate is safe.")
    guide.add_argument("--scope", help="synthetic_lab, product_replay, live_shadow or holdout_eval")
    guide.add_argument("--fp-cost", type=float, help="False-positive cost")
    guide.add_argument("--fn-cost", type=float, help="False-negative cost")
    guide.add_argument("--group-key", help="Independent group column")
    guide.add_argument("--label-key", help="Check the detected outcome column")
    guide.add_argument("--baseline-key", help="Check the detected rule column")
    guide.add_argument("--shell", choices=("posix", "powershell"), help="Shell for the next command")
    guide.add_argument("--json", action="store_true", help="Emit the same structured receipt as MCP")
    guide.set_defaults(func=_cmd_guide)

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

    p_lab = sub.add_parser("lab-ui", help="Compile or verify tactile spatial-temporal & counterfactual Lab UIs")
    p_lab.add_argument("action", choices=("demo", "render", "verify"), help="demo, render, or verify")
    p_lab.add_argument("--input", default="", help="Input TactileLabSpec JSON (for render) or HTML path (for verify)")
    p_lab.add_argument("--eval-js", default="", help="Optional custom JS counterfactual model kernel path")
    p_lab.add_argument("--out", default="tactile-lab.html", help="Output standalone HTML path")
    p_lab.set_defaults(func=_cmd_lab_ui)

    p_ptx = sub.add_parser("posttrain-xray", help="Decompose Pass@K generator capability vs Top-1 selection regret")
    p_ptx.add_argument("records", help="JSONL file with candidate_losses, selected_loss, baseline_loss, group_id, slices")
    p_ptx.add_argument("--k-values", default="1,2,4,8", help="Comma-separated K values for Pass@K")
    p_ptx.add_argument("--solve-threshold", type=float, default=-1.0, help="Optional solve loss threshold (>=0 enables)")
    p_ptx.add_argument("--shifted-slice", default="", help="Optional shifted/reversal slice name to gate shortcut collapse")
    p_ptx.set_defaults(func=_cmd_posttrain_xray)

    p_pt = sub.add_parser(
        "posttrain",
        help="Post-Training Foundry: bottleneck diagnosis, counterfactual curriculum, replay-mix solver, GPU manifest & tactile lab demo",
    )
    sub_pt = p_pt.add_subparsers(dest="posttrain_cmd", required=True)

    p_pt_diag = sub_pt.add_parser("diagnose", help="Classify K-rollout records into 5 exact post-training regimes")
    p_pt_diag.add_argument("records", help="JSON or JSONL rows with candidate losses or menus and selected picks")
    p_pt_diag.add_argument("--group-hint", help="Group column used during generalization")
    p_pt_diag.add_argument("--k-values", default="1,2,4,8", help="Comma-separated K values")
    p_pt_diag.add_argument("--solve-threshold", type=float, default=None, help="Optional solve threshold")
    p_pt_diag.add_argument("--hard-slice", default="", help="Optional disguised/shifted slice tag to audit degradation")
    p_pt_diag.add_argument("--empirical-coverage", type=float, default=None, help="Observed conformal coverage in [0, 1]")
    p_pt_diag.add_argument("--target-coverage", type=float, default=None, help="Target conformal coverage in (0, 1)")
    p_pt_diag.add_argument("--out", default="", help="Optional output JSON path")
    p_pt.set_defaults(func=_cmd_posttrain)

    p_pt_curr = sub_pt.add_parser("curriculum", help="Mine SFT anchors, deceptive near-miss DPO pairs, and quarantined GRPO groups")
    p_pt_curr.add_argument("records", help="JSON or JSONL file with candidate_losses or rollouts")
    p_pt_curr.add_argument("--only", choices=("sft", "pairs"), help="Return only the requested curriculum")
    p_pt_curr.add_argument("--group-hint", help="Group column used during generalization")
    p_pt_curr.add_argument("--hard-slice", action="append", default=[], help="Hard/disguised slice name(s)")
    p_pt_curr.add_argument("--top-hard-fraction", type=float, default=0.25, help="Top regret fraction for hard anchors")
    p_pt_curr.add_argument("--min-margin", type=float, default=0.05, help="Minimum loss margin for deceptive negatives")
    p_pt_curr.add_argument("--solve-threshold", type=float, default=None, help="Optional maximum loss for solved anchors")
    p_pt_curr.add_argument("--out-dir", default="", help="Optional directory to emit ready-to-train JSONL splits")
    p_pt_curr.add_argument("--out", default="", help="Optional single summary JSON path")

    p_pt_mix = sub_pt.add_parser("replay-mix", help="Solve bounded zero-forgetting replay weights + modality dropout")
    p_pt_mix.add_argument("before", help="JSONL baseline/before-checkpoint per-case records")
    p_pt_mix.add_argument("after_probe", help="JSONL probe-checkpoint per-case records")
    p_pt_mix.add_argument("--retention-floor", type=float, default=0.98, help="Minimum required retention on prior solved cases")
    p_pt_mix.add_argument("--modality-dropout-p", type=float, default=0.50, help="Training modality-dropout rate for single-snapshot invariance")
    p_pt_mix.add_argument("--solve-threshold", type=float, default=1.0, help="Maximum loss counted as solved")
    p_pt_mix.add_argument("--out", default="", help="Optional output JSON path")

    p_pt_man = sub_pt.add_parser("manifest", help="Generate or validate a declarative GPU post-training manifest")
    p_pt_man.add_argument("--validate", default="", help="Validate an existing manifest JSON file (exits 2 on violation)")
    p_pt_man.add_argument("--task-name", default="multi_agent_spatial_formation_decoder", help="Task identifier")
    p_pt_man.add_argument("--base-model", default="ibm-granite/granite-4.2-3b", help="Approved open base model ID")
    p_pt_man.add_argument("--group-key", default="formation_family_id", help="Mandatory leak-free group split key")
    p_pt_man.add_argument("--modality-dropout-p", type=float, default=0.50, help="Temporal/sensor modality dropout probability")
    p_pt_man.add_argument("--conformal-alpha", type=float, default=0.10, help="Target miscoverage alpha in (0, 0.50]")
    p_pt_man.add_argument("--out", default="", help="Optional output JSON path")
    for command in (p_pt_diag, p_pt_curr, p_pt_man):
        command.add_argument("--expect-sha256", help="Refuse a changed guide input")
    for command in (p_pt_diag, p_pt_curr):
        command.add_argument("--scope", help="Population used for diagnosis or curriculum")

    p_pt_demo = sub_pt.add_parser("demo", help="Compile an end-to-end Foundry workbench + #FAF8F4 Tactile Counterfactual Lab")
    p_pt_demo.add_argument("--out-dir", default="foundry-demo", help="Output directory for diagnosis, curriculum, manifest & lab.html")

    p_nf = sub.add_parser(
        "native-foundry",
        help="Native C11/Accelerate & C99 Kernel Foundry: compile .safetensors/JSON MLPs & Set-Transformers with <=1e-12 parity",
    )
    sub_nf = p_nf.add_subparsers(dest="native_cmd", required=True)
    p_nf.set_defaults(func=_cmd_native_foundry)

    p_nf_demo = sub_nf.add_parser("demo", help="Compile, parity-check, FFI-audit, ASan-test, and benchmark MLP + Set-Transformer")
    p_nf_demo.add_argument("--out-dir", default="native-foundry-demo", help="Output directory for .safetensors, C sources & dylibs")
    p_nf_demo.add_argument("--backend", choices=("auto", "accelerate_c11", "portable_c99"), default="auto", help="C backend")
    p_nf_demo.add_argument("--atol", type=float, default=1e-12, help="Float64 parity tolerance")
    p_nf_demo.add_argument("--batch-size", type=int, default=8, help="Batch size for benchmark")
    p_nf_demo.add_argument("--skip-asan", action="store_true", help="Skip ASan/UBSan check")

    p_nf_comp = sub_nf.add_parser("compile", help="Compile .safetensors or JSON weights into .h/.c/.dylib + hardened ctypes wrapper")
    p_nf_comp.add_argument("weights", help="Path to .safetensors or .json specialist weights")
    p_nf_comp.add_argument("--config", default="", help="Optional external config JSON")
    p_nf_comp.add_argument("--out-dir", required=True, help="Output directory")
    p_nf_comp.add_argument("--backend", choices=("auto", "accelerate_c11", "portable_c99"), default="auto", help="C backend")
    p_nf_comp.add_argument("--verify", action="store_true", help="Run <=1e-12 parity and 20-point FFI bounds audit")
    p_nf_comp.add_argument("--atol", type=float, default=1e-12, help="Float64 parity tolerance")

    p_nf_ver = sub_nf.add_parser("verify", help="Verify <=1e-12 float64 parity, ThreadPool stress, FFI bounds, and ASan/UBSan")
    p_nf_ver.add_argument("weights", help="Path to .safetensors or .json specialist weights")
    p_nf_ver.add_argument("--config", default="", help="Optional external config JSON")
    p_nf_ver.add_argument("--kernel-dir", required=True, help="Build directory for compiled shared library")
    p_nf_ver.add_argument("--backend", choices=("auto", "accelerate_c11", "portable_c99"), default="auto", help="C backend")
    p_nf_ver.add_argument("--atol", type=float, default=1e-12, help="Float64 parity tolerance")
    p_nf_ver.add_argument("--skip-asan", action="store_true", help="Skip ASan/UBSan check")

    p_nf_bench = sub_nf.add_parser("benchmark", help="Benchmark p50/p95/p99 microseconds and CPU speedup vs pure Python")
    p_nf_bench.add_argument("weights", help="Path to .safetensors or .json specialist weights")
    p_nf_bench.add_argument("--config", default="", help="Optional external config JSON")
    p_nf_bench.add_argument("--kernel-dir", required=True, help="Build directory for compiled shared library")
    p_nf_bench.add_argument("--backend", choices=("auto", "accelerate_c11", "portable_c99"), default="auto", help="C backend")
    p_nf_bench.add_argument("--batch-size", type=int, default=8, help="Batch size")
    p_nf_bench.add_argument("--iterations", type=int, default=60, help="Measured native iterations")

    p_iu = sub.add_parser(
        "instrument-ui",
        help="Tactile #FAF8F4 Pre-Commit SHA-256 Research Instrument & <= 4,096 B Thin-Client Lockdown Kit",
    )
    sub_iu = p_iu.add_subparsers(dest="instrument_cmd", required=True)
    p_iu.set_defaults(func=_cmd_instrument_ui)

    p_iu_demo = sub_iu.add_parser("demo", help="Export & verify standalone #FAF8F4 Pre-Commit & Conformal Instrument HTML")
    p_iu_demo.add_argument("--out", default="instrument-lab.html", help="Output HTML path")

    p_iu_ren = sub_iu.add_parser("render", help="Compile an InstrumentLabSpec JSON to standalone #FAF8F4 HTML")
    p_iu_ren.add_argument("spec", help="Path to InstrumentLabSpec JSON")
    p_iu_ren.add_argument("--out", default="instrument-lab.html", help="Output HTML path")

    p_iu_thin = sub_iu.add_parser("thin-client", help="Export & audit a <= 4,096 B IP-locked thin-client HTML + engine-client.js bundle")
    p_iu_thin.add_argument("--out-dir", required=True, help="Output directory for index.html and engine-client.js")
    p_iu_thin.add_argument("--spec", default="", help="Optional InstrumentLabSpec JSON")
    p_iu_thin.add_argument("--endpoint", default="/api/v1/instrument/evaluate", help="Authorized server endpoint")

    p_iu_ver = sub_iu.add_parser("verify", help="Verify standalone instrument HTML, <=4KB thin-client bundle, or zero-leakage spec")
    p_iu_ver.add_argument("--html", default="", help="Standalone instrument HTML path")
    p_iu_ver.add_argument("--thin-dir", default="", help="Thin-client directory with index.html and engine-client.js")
    p_iu_ver.add_argument("--spec", default="", help="InstrumentLabSpec JSON path for zero-leakage poisoning check")

    p_iu_rec = sub_iu.add_parser("receipt", help="Mint or verify a canonical half-up SHA-256 / HMAC-SHA256 pre-commit receipt")
    p_iu_rec.add_argument("--case-id", default="inst_01", help="Case identifier")
    p_iu_rec.add_argument("--probs", default="0.14,0.74,0.12", help="Comma-separated probabilities")
    p_iu_rec.add_argument("--commit-t", type=float, default=0.0, help="Pre-commit timestamp (must be <= 0.0)")
    p_iu_rec.add_argument("--hypothesis", default="top1", help="Committed hypothesis identifier")
    p_iu_rec.add_argument("--hmac-key", default="", help="Optional HMAC-SHA256 secret key")
    p_iu_rec.add_argument("--verify-receipt", default="", help="Path to existing receipt JSON to verify")
    p_iu_rec.add_argument("--out", default="", help="Optional output receipt JSON path")

    p_mcp = sub.add_parser(
        "mcp",
        help="Run the zero-dependency JSON-RPC 2.0 stdio Model Context Protocol (MCP) server for lower/coding models",
    )
    p_mcp.add_argument("--self-test", action="store_true", help="Run full 19-tool JSON-RPC 2.0 stdio loopback self-test")
    p_mcp.set_defaults(func=_cmd_mcp)

    p_adv = sub.add_parser(
        "advise",
        help="Lower-Model Problem Generalizer, <400-Token Next-Step Prescription Engine & Stateful Ratchet",
    )
    sub_adv = p_adv.add_subparsers(dest="advise_cmd", required=True)
    p_adv.set_defaults(func=_cmd_advise)

    p_adv_gen = sub_adv.add_parser("generalize", help="Map messy domain rows & costs to 1 of 7 canonical decision archetypes")
    p_adv_gen.add_argument("--input", default="", help="JSON/JSONL intake or sample records path")
    p_adv_gen.add_argument("--demo", action="store_true", help="Run on built-in synthetic service-credit intake")
    p_adv_gen.add_argument("--fp-cost", type=float, default=None, help="False-positive cost weight")
    p_adv_gen.add_argument("--fn-cost", type=float, default=None, help="False-negative cost weight")
    p_adv_gen.add_argument("--group-hint", default="", help="Optional candidate group column name")
    p_adv_gen.add_argument("--latency-budget-ms", type=float, default=None, help="Optional latency SLA in milliseconds")
    p_adv_gen.add_argument("--full", action="store_true", help="Include all normalized records in stdout JSON")
    p_adv_gen.add_argument("--out", default="", help="Optional path to save full normalized JSON report")

    p_adv_ns = sub_adv.add_parser("next-step", help="Diagnose bottleneck and emit <400-token DO_THIS_NEXT + BLOCKED_TRAPS")
    p_adv_ns.add_argument("--input", default="", help="JSON/JSONL problem intake or rollout/prediction rows")
    p_adv_ns.add_argument("--demo", action="store_true", help="Run on built-in Brier-vs-asymmetric-cost trap")
    p_adv_ns.add_argument("--fp-cost", type=float, default=None, help="False-positive cost weight")
    p_adv_ns.add_argument("--fn-cost", type=float, default=None, help="False-negative cost weight")
    p_adv_ns.add_argument("--solve-threshold", type=float, default=None, help="Optional solve loss threshold")
    p_adv_ns.add_argument("--hard-slice", default="", help="Optional hard/shifted slice tag")
    p_adv_ns.add_argument("--latency-budget-ms", type=float, default=None, help="Optional latency budget (ms)")
    p_adv_ns.add_argument("--current-latency-ms", type=float, default=None, help="Observed current runtime latency (ms)")
    p_adv_ns.add_argument("--ratchet", default="", help="Optional .workshop_ratchet.json path")
    p_adv_ns.add_argument("--out", default="", help="Optional output JSON path")

    p_adv_sc = sub_adv.add_parser("second-check", help="Check whether a proposed 2nd verifier adds independent evidence")
    p_adv_sc.add_argument("--input", required=True, help="JSON/JSONL paired observations {y, c1, c2}")
    p_adv_sc.add_argument("--fp-fn-ratio", type=float, default=1.0, help="Asymmetric FP/FN cost ratio")
    p_adv_sc.add_argument("--latency-c1-ms", type=float, default=10.0, help="Primary check latency (ms)")
    p_adv_sc.add_argument("--latency-c2-ms", type=float, default=10.0, help="Proposed second check latency (ms)")
    p_adv_sc.add_argument("--proposed-mode", choices=("auto", "and_gate", "or_escalate"), default="auto")
    p_adv_sc.add_argument("--out", default="", help="Optional output JSON path")

    p_adv_rat = sub_adv.add_parser("ratchet", help="Compare before vs after across 5 anti-regression gates (exits 2 on revert)")
    p_adv_rat.add_argument("--before", default="", help="Before predictions/losses JSON/JSONL (optional if --ratchet exists)")
    p_adv_rat.add_argument("--after", required=True, help="Candidate after predictions/losses JSON/JSONL")
    p_adv_rat.add_argument("--ratchet", default="", help="Optional stateful .workshop_ratchet.json path")
    p_adv_rat.add_argument("--fp-cost", type=float, default=None, help="False-positive cost weight (reloads from ratchet if omitted)")
    p_adv_rat.add_argument("--fn-cost", type=float, default=None, help="False-negative cost weight (reloads from ratchet if omitted)")
    p_adv_rat.add_argument("--solve-threshold", type=float, default=None, help="Loss threshold counted as solved")
    p_adv_rat.add_argument("--max-forgetting-rate", type=float, default=None, help="Max allowed forgetting rate")
    p_adv_rat.add_argument("--retention-floor", type=float, default=None, help="Minimum retention of prior solved cases")
    p_adv_rat.add_argument("--latency-budget-ms", type=float, default=None, help="Optional latency budget (ms)")
    p_adv_rat.add_argument("--before-latency-ms", type=float, default=None, help="Optional baseline latency (ms)")
    p_adv_rat.add_argument("--after-latency-ms", type=float, default=None, help="Optional candidate latency (ms)")
    p_adv_rat.add_argument("--label", default="candidate", help="Candidate checkpoint label")
    p_adv_rat.add_argument("--out", default="", help="Optional output JSON path")

    p_adv_cb = sub_adv.add_parser("compile-bundle", help="Compile ratcheted specialist to C11/C99 native kernel or #FAF8F4 instrument")
    p_adv_cb.add_argument("--kind", choices=("native_c_kernel", "precommit_instrument", "proof_carrying_policy"), default="native_c_kernel")
    p_adv_cb.add_argument("--out-dir", required=True, help="Output directory")
    p_adv_cb.add_argument("--input", default="", help="Optional weights (.safetensors/.json), instrument spec, or policy JSON")
    p_adv_cb.add_argument("--ratchet", default="", help="Optional .workshop_ratchet.json path")
    p_adv_cb.add_argument("--require-ratcheted", action="store_true", help="Block compile unless ratchet has >=1 accepted step")
    p_adv_cb.add_argument("--backend", choices=("auto", "accelerate_c11", "portable_c99"), default="auto")

    p_power = sub.add_parser("conformal-power", help="Estimate calibration group requirements for a tail probability")
    power_source = p_power.add_mutually_exclusive_group(required=True)
    power_source.add_argument("--n-groups", type=int)
    power_source.add_argument("--input", help="JSON or JSONL calibration rows with group_id")
    power_source.add_argument("--demo", action="store_true", help="Use 35 groups at alpha 0.035")
    p_power.add_argument("--alpha", type=float, help="Target miscoverage (default 0.05)")
    p_power.add_argument("--target-rel-se", type=float, default=0.25)
    p_power.add_argument("--out")
    p_power.set_defaults(func=_cmd_power)

    p_balance = sub_pt.add_parser("balance-mix", help="Diagnose dilution and sample a training-only SFT mix")
    p_format = sub_pt.add_parser("numeric-format-audit", help="Check numeric prompts and closed-menu target formats")
    for command in (p_balance, p_format):
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("records", nargs="?", help="JSON or JSONL training records")
        source.add_argument("--demo", action="store_true")
        command.add_argument("--out", help="Save report JSON")
        command.set_defaults(func=_cmd_mix)
    p_balance.add_argument("--dilution-threshold", type=float, default=0.90)
    p_balance.add_argument("--total-samples", type=int)
    p_balance.add_argument("--seed", type=int, default=17)
    p_balance.add_argument("--out-dir", help="Write balanced_sft_mix.jsonl and mix_summary.json")

    p_utility = sub_adv.add_parser("utility-gate", help="Compare paired costs after safety checks (exit 2 on violation)")
    p_gap = sub_adv.add_parser("verifier-gap", help="Find disagreements between fast, benchmark and reference checks")
    for command in (p_utility, p_gap):
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--input", help="JSON or JSONL observations")
        source.add_argument("--demo", action="store_true")
        command.add_argument("--out", help="Save report JSON")
        command.set_defaults(func=_cmd_guard)
    p_utility.add_argument("--alpha-max", type=float, default=0.05)
    p_utility.add_argument("--verifier-budget", type=float)
    p_utility.add_argument("--max-verified-pass-drop", type=float, default=0.0)
    p_utility.add_argument("--max-regret", type=float, help="Bound the observed group-equal mean regret")
    p_utility.add_argument("--min-cost-saving", type=float, default=0.0)
    p_utility.add_argument("--bootstrap-rounds", type=int, default=2000)
    p_utility.add_argument("--seed", type=int, default=17)

    from workshop.readiness_preflight import _ALIASES, _METRICS, _THRESHOLDS

    readiness = sub_adv.add_parser("preflight", help="Check inputs, verifier quality and candidate coverage")
    bakeoff = sub_adv.add_parser("five-way-bakeoff", help="Compare five policies under one verification budget")
    integration = sub_adv.add_parser("integration-gate", help="Check utility and PR coverage before merging")
    ledger = sub_pt.add_parser("trace-ledger", help="Extract verified repairs and audit small-sample claims")
    faults = sub_adv.add_parser("planted-faults", help="Check binomial recall bounds and attribute false stops")
    abstain = sub_adv.add_parser("abstain-audit", help="Separate verified items, handoffs and operation blockers")
    compare = sub_pt.add_parser("menu-vs-free", help="Pair menu and free proposals by group and decision")
    multi_head = sub_adv.add_parser("multi-head-xray", help="Audit coupled multi-head costs, disguise traps and observation value")
    conf_act = sub_adv.add_parser(
        "conformal-action-rank",
        help="Calibrate group-split multi-head conformal sets and rank counterfactual interventions",
    )
    for command in (readiness, bakeoff, integration, ledger, faults, abstain, compare, multi_head, conf_act):
        source = command.add_mutually_exclusive_group(required=command not in (readiness, ledger))
        source.add_argument("--input", dest="records_path", metavar="PATH", help="JSON document or JSONL observations")
        source.add_argument("--demo", action="store_true", help="Run on synthetic data")
        if command is compare:
            source.add_argument("--menu", dest="menu_path", metavar="PATH", help="Menu JSONL paired with --free")
        command.add_argument("--out", help="Save the printed JSON report")
        command.set_defaults(func=_cmd_diagnostic)

    faults.add_argument("--target-recall", type=float, help="Required per-family lower bound (default 0.95)")
    faults.add_argument("--alpha", type=float, help="One-sided significance level (default 0.05)")
    faults.add_argument("--max-false-stop-rate", type=float, help="Clean-control limit (default 0.02)")
    faults.add_argument("--enforce", action="store_true", help="Exit 2 when the gate blocks")
    compare.add_argument("--free", dest="free_path", metavar="PATH", help="Free proposals paired with --menu")
    compare.add_argument("--solve-threshold", type=float, help="Largest passing candidate loss (default 0.5)")
    multi_head.add_argument("--baseline-tier", help="Reference baseline tier key (default tier1_lookup)")
    multi_head.add_argument("--disguise-slice", help="Slice tag for deceptive disguised states")
    multi_head.add_argument("--bootstrap-rounds", type=int, help="Group bootstrap draws (default 500)")
    multi_head.add_argument("--seed", type=int, help="Bootstrap RNG seed")
    conf_act.add_argument("--source-tier", help="Tier key to calibrate and evaluate")
    conf_act.add_argument("--uncalibrated-tier", help="Optional uncalibrated baseline tier for efficiency comparison")
    conf_act.add_argument("--alpha", type=float, help="Conformal miscoverage rate in (0, 1) (default 0.10)")
    conf_act.add_argument("--score-method", choices=("lac", "aps"), help="Nonconformity score method (default lac)")
    conf_act.add_argument("--cluster-correction", action="store_true", default=None, help="Apply Kish intracluster design-effect adjustment")
    conf_act.add_argument("--baseline-action", help="Default no-op intervention name")
    conf_act.add_argument("--switching-margin", type=float, help="Required delta-utility margin over no-op (default 0.03)")
    conf_act.add_argument("--cvar-alpha", type=float, help="Downside tail quantile for CVaR (default 0.10)")
    conf_act.add_argument("--cvar-weight", type=float, help="Risk-aversion weight on CVaR in [0, 1] (default 0.25)")
    conf_act.add_argument("--max-cvar-drop", type=float, help="Maximum allowed CVaR regression vs baseline")
    conf_act.add_argument("--disguise-slice", help="Slice tag for deceptive disguised states")
    conf_act.add_argument("--bootstrap-rounds", type=int, help="Group bootstrap draws (default 500)")
    conf_act.add_argument("--seed", type=int, help="Bootstrap RNG seed")

    for command in (readiness, p_pt_man, p_adv_rat):
        command.add_argument("--scope", help="Named population, e.g. synthetic_lab or product_replay")
        command.add_argument("--dataset", metavar="PATH", help="Bind the receipt to this file's exact bytes")
    for command in (p_pt_man, p_adv_gen):
        command.add_argument("--shell", choices=("posix", "powershell"), help="Shell for copyable commands")
    readiness.add_argument("--target-dataset", help="File to gate, or the named target scope")
    readiness.add_argument("--target-scope", help="Population on which training is being considered")
    for name in (*_METRICS, *_ALIASES, *_THRESHOLDS):
        readiness.add_argument("--" + name.replace("_", "-"), type=float, metavar="RATE")

    bakeoff.add_argument("--max-verifier-evals", type=int, help="Per-case cap for every arm")
    bakeoff.add_argument("--min-lift", type=float, help="Required lower confidence bound (default 0.02)")
    bakeoff.add_argument("--max-deploy-vram-gb", type=float, help="Deployment limit (default 8)")
    bakeoff.add_argument("--arm5-deploy-vram-gb", type=float)
    bakeoff.add_argument("--distilled-student-vram-gb", type=float)
    bakeoff.add_argument("--max-cycle-cost-ratio", type=float, help="Default 1.25")
    bakeoff.add_argument("--max-action-count-ratio", type=float, help="Default 1.5")
    bakeoff.add_argument("--max-context-switches-ratio", type=float, help="Default 1.5")
    bakeoff.add_argument("--bootstrap-rounds", type=int, help="Default 2000")
    bakeoff.add_argument("--seed", type=int, help="Default 17")
    bakeoff.add_argument("--require-arm5-approval", action="store_true", help="Exit 2 unless arm 5 wins")

    integration.add_argument("--fp-cost", type=float, help="Cost per new high-cost error (default 10)")
    integration.add_argument("--fn-cost", type=float, help="Value per new solution (default 1)")

    ledger.add_argument("--out-dir", help="Write pairs, abstentions, quarantined repairs and ledger summary")
    ledger.add_argument("--max-repair-cost-ratio", type=float, help="Default 1.25")
    ledger.add_argument("--n-cases", type=int)
    ledger.add_argument("--model-wins", type=int)
    ledger.add_argument("--search-wins", type=int)
    ledger.add_argument("--gbdt-wins", type=int)
    ledger.add_argument("--min-cases", type=int, help="Minimum trial size (default 100)")

    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    end = raw.index("--") if "--" in raw else len(raw)
    with safe_stdio("--ascii" in raw[:end]):
        args = build_parser().parse_args([a for a in raw[:end] if a != "--ascii"] + raw[end:])
        try:
            if args.subcmd in {"advise", "posttrain"}:
                keys = ("input", "records", "records_path", "dataset", "target_dataset", "validate",
                        "ratchet", "before", "after", "after_probe", "menu_path", "free_path")
                require_distinct_output(getattr(args, "out", None), *(vars(args).get(key) for key in keys))
            return int(args.func(args))
        except ScopeMismatchError as exc:
            print(json.dumps(exc.to_dict()))
            return 2
        except (OSError, ValueError) as exc:
            if args.subcmd == "guide" and args.json:
                print(json.dumps({"error": type(exc).__name__, "message": str(exc)}))
                return 2
            print(f"{args.subcmd}: {exc}", file=sys.stderr)
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
