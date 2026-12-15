"""Execution fidelity classifier, vacuous-pass auditor, and coupled-parameter repair validator."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import inspect
import math
from typing import Any, Callable, Sequence


_BENIGN_PASS_CODES = frozenset(
    {
        "0",
        "ok",
        "pass",
        "passed",
        "clean",
        "clean_verified_match",
        "succeeded",
        "success",
    }
)


def _has_diagnostic_errors(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, float):
        return not math.isfinite(value) or value != 0.0
    if isinstance(value, (str, bytes, bytearray)):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return any(_has_diagnostic_errors(v) for v in value.values())
    if isinstance(value, (Sequence, set, frozenset)):
        return any(_has_diagnostic_errors(item) for item in value)
    return False


def _is_error_code(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    if isinstance(value, float):
        return not math.isfinite(value) or value != 0.0
    if isinstance(value, (bytes, bytearray)):
        text = bytes(value).decode("utf-8", errors="replace").strip().lower()
        return bool(text) and text not in _BENIGN_PASS_CODES
    if isinstance(value, str):
        text = value.strip().lower()
        return bool(text) and text not in _BENIGN_PASS_CODES
    if isinstance(value, Mapping):
        return any(_is_error_code(v) for v in value.values())
    if isinstance(value, (Sequence, set, frozenset)):
        return any(_is_error_code(item) for item in value)
    return False


def audit_vacuous_pass(
    verification_result: dict[str, Any],
    *,
    min_effect_coverage: float = 1e-6,
) -> dict[str, Any]:
    """Catch verification passes that achieved zero real state change or masked diagnostic errors."""
    out = dict(verification_result)
    passed = bool(out.get("passed", False))
    if not passed:
        out.setdefault("vacuous_pass", False)
        return out

    zero_effect_reasons: list[str] = []
    if out.get("output_present") is False:
        zero_effect_reasons.append("output_present=False")
    if out.get("fresh_output") is False:
        zero_effect_reasons.append("fresh_output=False")

    effect_cov = out.get("effect_coverage")
    if effect_cov is not None:
        cov_val = float(effect_cov)
        if not math.isfinite(cov_val) or cov_val == 0.0 or cov_val < float(min_effect_coverage):
            zero_effect_reasons.append(f"effect_coverage={cov_val} < {min_effect_coverage}")

    nodes_total = out.get("target_nodes_total")
    nodes_affected = out.get("target_nodes_affected")
    if nodes_total is not None and int(nodes_total) > 0:
        if nodes_affected is not None and int(nodes_affected) <= 0:
            zero_effect_reasons.append(
                f"target_nodes_affected={int(nodes_affected)} for target_nodes_total={int(nodes_total)}"
            )

    ops_emitted = out.get("operations_emitted")
    if ops_emitted is not None and int(ops_emitted) <= 0:
        zero_effect_reasons.append(f"operations_emitted={int(ops_emitted)}")

    has_diag_field = _has_diagnostic_errors(out.get("diagnostic_errors")) or _has_diagnostic_errors(
        out.get("error_diagnostics")
    )
    has_err_code = _is_error_code(out.get("error_code")) or _is_error_code(out.get("code"))
    has_diag = has_diag_field or has_err_code

    reasons = list(zero_effect_reasons)
    if has_diag_field:
        reasons.append("diagnostic_errors present on passed status")
    if has_err_code:
        reasons.append("error_code or non-benign code present on passed status")

    if reasons:
        new_code = "VACUOUS_PASS_ZERO_EFFECT" if zero_effect_reasons else "DIAGNOSTIC_MASKED_FAILURE"
        prev_code = out.get("code")
        if prev_code is not None and prev_code != new_code:
            out.setdefault("original_code", prev_code)
        out["passed"] = False
        out["code"] = new_code
        out["vacuous_pass"] = True
        out["vacuous_reasons"] = reasons
        return out

    out["vacuous_pass"] = False
    return out


class ExecutionFidelityClassifier:
    """Separates host adapter / vacuous verifier defects from real model ranking misses."""

    def __init__(self, *, min_effect_coverage: float = 1e-6) -> None:
        self.min_effect_coverage = float(min_effect_coverage)

    @staticmethod
    def _extract_verification(episode: dict[str, Any]) -> dict[str, Any]:
        raw = episode.get("verification_result")
        metric_keys = (
            "target_nodes_total",
            "target_nodes_affected",
            "operations_emitted",
            "effect_coverage",
            "output_present",
            "fresh_output",
            "diagnostic_errors",
            "error_diagnostics",
            "error_code",
            "code",
        )
        if isinstance(raw, Mapping):
            ver: dict[str, Any] = dict(raw)
            for key in metric_keys:
                if key not in ver and key in episode:
                    ver[key] = episode[key]
        else:
            ver = {}
            for key in ("passed", *metric_keys):
                if key in episode:
                    ver[key] = episode[key]

        if "passed" not in ver or ver["passed"] is None:
            if "passed" in ver and ver["passed"] is None:
                ver["missing_evidence"] = True
                ver["passed"] = None
            elif "verification_passed" in episode:
                if episode["verification_passed"] is None:
                    ver["missing_evidence"] = True
                    ver["passed"] = None
                else:
                    ver["passed"] = bool(episode["verification_passed"])
            elif (
                episode.get("planned_choice") is not None
                and episode.get("verified_target_choice") is not None
            ):
                ver["passed"] = str(episode["planned_choice"]) == str(episode["verified_target_choice"])
            else:
                ver["missing_evidence"] = True
                ver["passed"] = None
        return ver

    def classify_episode(self, episode: dict[str, Any]) -> dict[str, Any]:
        stage = str(episode.get("stage") or episode.get("stage_name") or "stage")
        case_id = episode.get("case_id")
        group_id = episode.get("group_id") or episode.get("family_id") or episode.get("group")

        # 1. Upstream already satisfied
        rem_work = episode.get("pre_stage_remaining_work")
        if episode.get("target_satisfied_upstream") is True or (
            rem_work is not None and float(rem_work) <= 0.0
        ):
            return {
                "case_id": case_id,
                "group_id": group_id,
                "stage": stage,
                "category": "UPSTREAM_ALREADY_SATISFIED",
                "train_eligible": False,
                "label_excluded": True,
                "defect_signature": None,
                "reason": "upstream stage left zero remaining work",
            }

        # 2. Host apply defect
        planned = episode.get("planned_choice")
        applied = episode.get("applied_choice")
        host_err = episode.get("host_apply_error")
        truncated = episode.get("adapter_truncated") is True
        intentional_repair = episode.get("intentional_repair") is True
        choice_mismatch = (
            planned is not None
            and applied is not None
            and str(applied) != str(planned)
            and not intentional_repair
        )

        if host_err or truncated or choice_mismatch:
            if host_err:
                if isinstance(host_err, dict):
                    err_tag = str(host_err.get("code") or host_err.get("message") or "HOST_APPLY_ERROR")
                else:
                    err_tag = str(host_err)
                sig = f"{stage}:{err_tag}"
                reason = f"host apply error: {err_tag}"
            elif truncated:
                sig = f"{stage}:ADAPTER_TRUNCATED"
                reason = "host adapter truncated planned operation"
            else:
                sig = f"{stage}:APPLY_MISMATCH:{planned}->{applied}"
                reason = f"host applied {applied!r} instead of planned {planned!r}"
            return {
                "case_id": case_id,
                "group_id": group_id,
                "stage": stage,
                "category": "HOST_APPLY_DEFECT",
                "train_eligible": False,
                "label_excluded": True,
                "defect_signature": sig,
                "reason": reason,
            }

        # 3. Missing verification evidence vs vacuous verifier defect
        raw_ver = self._extract_verification(episode)
        if raw_ver.get("missing_evidence") is True:
            return {
                "case_id": case_id,
                "group_id": group_id,
                "stage": stage,
                "category": "MISSING_VERIFICATION_EVIDENCE",
                "train_eligible": False,
                "label_excluded": True,
                "defect_signature": None,
                "reason": "no verification outcome or verified target supplied",
            }

        audited_ver = audit_vacuous_pass(raw_ver, min_effect_coverage=self.min_effect_coverage)
        if audited_ver.get("vacuous_pass") is True:
            return {
                "case_id": case_id,
                "group_id": group_id,
                "stage": stage,
                "category": "VACUOUS_VERIFIER_DEFECT",
                "train_eligible": False,
                "label_excluded": True,
                "defect_signature": None,
                "code": audited_ver.get("code"),
                "reason": "; ".join(audited_ver.get("vacuous_reasons", [])) or "vacuous zero-effect pass",
            }

        # 4. Model ranking miss vs 5. Clean verified match
        verified_target = episode.get("verified_target_choice")
        ver_passed = bool(audited_ver.get("passed", False))
        alt_succeeded = bool(episode.get("alternative_succeeded", False))

        is_mismatch = (
            planned is not None
            and verified_target is not None
            and str(planned) != str(verified_target)
        )
        is_failed_with_alt = (not ver_passed) and alt_succeeded

        if is_mismatch or is_failed_with_alt:
            return {
                "case_id": case_id,
                "group_id": group_id,
                "stage": stage,
                "category": "MODEL_RANKING_MISS",
                "train_eligible": True,
                "label_excluded": False,
                "defect_signature": None,
                "reason": (
                    f"planned {planned!r} != verified_target {verified_target!r}"
                    if is_mismatch
                    else "planned choice failed verification while an alternative succeeded"
                ),
            }

        if not ver_passed:
            return {
                "case_id": case_id,
                "group_id": group_id,
                "stage": stage,
                "category": "UNRESOLVED_VERIFICATION_FAILURE",
                "train_eligible": False,
                "label_excluded": True,
                "defect_signature": None,
                "reason": "verification failed and no alternative succeeded",
            }

        return {
            "case_id": case_id,
            "group_id": group_id,
            "stage": stage,
            "category": "CLEAN_VERIFIED_MATCH",
            "train_eligible": True,
            "label_excluded": False,
            "defect_signature": None,
            "reason": "faithfully applied, non-vacuous, and verified",
        }

    def classify_batch(self, episodes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.classify_episode(ep) for ep in episodes]

    @staticmethod
    def summarize_defect_burndown(
        classified_rows: Sequence[dict[str, Any]],
        *,
        max_sample_case_ids: int = 5,
    ) -> list[dict[str, Any]]:
        """Group HOST_APPLY_DEFECT rows by defect_signature and rank by frequency and group impact."""
        buckets: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "groups": set(), "sample_case_ids": []}
        )

        for row in classified_rows:
            if row.get("category") != "HOST_APPLY_DEFECT":
                continue
            sig = row.get("defect_signature")
            if not sig:
                continue
            entry = buckets[str(sig)]
            entry["count"] += 1
            gid = row.get("group_id") or row.get("family_id") or row.get("group")
            if gid is not None and str(gid).strip():
                entry["groups"].add(str(gid))
            cid = row.get("case_id")
            if cid is not None:
                cid_s = str(cid)
                if cid_s not in entry["sample_case_ids"] and len(entry["sample_case_ids"]) < max_sample_case_ids:
                    entry["sample_case_ids"].append(cid_s)

        ranked = [
            {
                "defect_signature": sig,
                "count": data["count"],
                "groups_affected": len(data["groups"]),
                "sample_case_ids": data["sample_case_ids"],
            }
            for sig, data in buckets.items()
        ]
        ranked.sort(key=lambda item: (-item["count"], -item["groups_affected"], item["defect_signature"]))
        return ranked


class CoupledRepairValidator:
    """Rejects repair retries that mutate a primary parameter while leaving coupled dependents stale."""

    def __init__(
        self,
        couplings: dict[str, Sequence[str]],
        custom_validators: dict[tuple[str, str], Callable[..., bool]] | None = None,
    ) -> None:
        self.couplings: dict[str, list[str]] = {
            str(k): [str(d) for d in deps] for k, deps in couplings.items()
        }
        self.custom_validators: dict[tuple[str, str], Callable[..., bool]] = dict(custom_validators or {})

    def _call_custom_validator(
        self,
        validator: Callable[..., bool],
        attempt_1: dict[str, Any],
        attempt_2: dict[str, Any],
    ) -> bool:
        try:
            sig = inspect.signature(validator)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if len(positional) >= 2:
                return bool(validator(attempt_1, attempt_2))
        except (TypeError, ValueError):
            pass
        return bool(validator(attempt_2))

    def validate(
        self,
        attempt_1: dict[str, Any],
        attempt_2: dict[str, Any],
        *,
        recomputed_fields: set[str] | Sequence[str] | None = None,
    ) -> dict[str, Any]:
        recomputed = {str(f) for f in recomputed_fields} if recomputed_fields is not None else set()
        violated: list[dict[str, Any]] = []

        for primary, dependents in self.couplings.items():
            if attempt_1.get(primary) == attempt_2.get(primary):
                continue

            stale_deps: list[str] = []
            for dep in dependents:
                if dep not in attempt_2 or (
                    attempt_2.get(dep) is None and dep in attempt_1 and attempt_1.get(dep) is not None
                ):
                    stale_deps.append(dep)
                    continue
                if attempt_2.get(dep) != attempt_1.get(dep):
                    continue
                if dep in recomputed:
                    continue
                custom_fn = self.custom_validators.get((primary, dep))
                if custom_fn is not None and self._call_custom_validator(custom_fn, attempt_1, attempt_2):
                    continue
                stale_deps.append(dep)

            if stale_deps:
                violated.append(
                    {
                        "primary_changed": primary,
                        "stale_dependents": stale_deps,
                    }
                )

        if violated:
            return {
                "valid": False,
                "code": "STALE_COUPLED_PARAMETER",
                "primary_changed": violated[0]["primary_changed"],
                "stale_dependents": violated[0]["stale_dependents"],
                "couplings_violated": violated,
            }

        return {
            "valid": True,
            "code": None,
            "primary_changed": None,
            "stale_dependents": [],
            "couplings_violated": [],
        }
