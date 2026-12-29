"""Executable anti-stubborn-agent preflight gate and multi-view committee abstainer."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

from workshop._platform import atomic_writer, safe_stdio
from workshop.cascade import ConstraintGuard, DeclarativeRule
from workshop.claim_dag import SpecificityClaimPlanner
from workshop.monotonic_metrics import (
    Step0ReferenceSanityGate,
    verify_metric_monotonicity,
)
from workshop.scoped_objective import audit_objective_scope_leakage
from workshop.slice_finder import FailureSlice, ResidualFailureSliceMiner, format_table


@dataclass
class PreflightViolation:
    """Structured preflight audit failure with offending culprit and exact remediation."""

    code: str
    severity: str = "refusal"
    summary: str = ""
    culprit: dict[str, Any] = field(default_factory=dict)
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PreflightViolation":
        return cls(
            code=str(payload["code"]),
            severity=str(payload.get("severity", "refusal")),
            summary=str(payload.get("summary", "")),
            culprit=dict(payload.get("culprit", {})),
            remediation=str(payload.get("remediation", "")),
        )


class PreflightRefusalError(RuntimeError):
    """Hard refusal raised when a training/eval setup exhibits stubborn-agent pathologies."""

    def __init__(
        self,
        violations: list[PreflightViolation],
        message: str | None = None,
    ) -> None:
        self.violations: list[PreflightViolation] = list(violations)
        super().__init__(message or self.format_report())

    def format_report(self) -> str:
        lines = [
            f"PREFLIGHT REFUSED ({len(self.violations)} violation(s)):",
            "=" * 72,
        ]
        for idx, v in enumerate(self.violations, start=1):
            lines.append(f"[{idx}] {v.code} ({v.severity})")
            lines.append(f"    Summary    : {v.summary}")
            lines.append(f"    Culprit    : {json.dumps(v.culprit, sort_keys=True)}")
            lines.append(f"    Remediation: {v.remediation}")
        lines.append("=" * 72)
        return "\n".join(lines)


def _cosine_angle_deg(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 180.0
    norm_a = math.sqrt(sum(float(x) * float(x) for x in vec_a))
    norm_b = math.sqrt(sum(float(x) * float(x) for x in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 180.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    cos_val = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return math.degrees(math.acos(cos_val))


def _record_candidates(rec: dict[str, Any]) -> list[str]:
    raw = rec.get("candidates")
    if raw is None:
        raw = rec.get("legal_actions")
    if not raw:
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            raw_id = item.get("id") if "id" in item else item.get("candidate_id")
            if raw_id is not None:
                out.append(str(raw_id))
            else:
                out.append(str(item))
        else:
            out.append(str(item))
    return out


_CANDIDATE_RESERVED_KEYS = {"id", "candidate_id", "features"}


def _extract_candidate_features(rec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract per-candidate feature dicts from candidate_features and/or inline candidate dicts."""
    merged: dict[str, dict[str, Any]] = {}

    raw_cands = rec.get("candidates")
    if raw_cands is None:
        raw_cands = rec.get("legal_actions")
    if isinstance(raw_cands, (list, tuple)):
        for item in raw_cands:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("id") if "id" in item else item.get("candidate_id")
            if raw_id is None:
                continue
            cid = str(raw_id)
            feats: dict[str, Any] = {}
            nested = item.get("features")
            if isinstance(nested, dict):
                feats.update(nested)
            for k, v in item.items():
                if k not in _CANDIDATE_RESERVED_KEYS:
                    feats[k] = v
            merged[cid] = feats

    raw_cf = rec.get("candidate_features")
    if isinstance(raw_cf, dict):
        for cid, cf in raw_cf.items():
            if isinstance(cf, dict):
                merged[str(cid)] = {**merged.get(str(cid), {}), **cf}

    return merged


def _record_state(rec: dict[str, Any]) -> dict[str, Any]:
    st = rec.get("state")
    if st is None:
        st = rec.get("context")
    return dict(st) if isinstance(st, dict) else {}


def _record_target(rec: dict[str, Any]) -> str | None:
    for key in ("target", "shipped_choice", "best_action"):
        if key in rec and rec[key] is not None:
            return str(rec[key])
    expected = rec.get("expected")
    if isinstance(expected, dict) and expected.get("action") is not None:
        return str(expected["action"])
    return None


def _record_group(rec: dict[str, Any], idx: int) -> str:
    for key in ("group_id", "family_id", "group"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val)
    return f"group-{idx}"


def _equivalence_groups_for_record(
    rec: dict[str, Any],
    candidates: list[str],
    global_eq_map: dict[str, str] | None,
    angle_tolerance_deg: float,
) -> list[list[str]]:
    """Return clusters of candidate IDs belonging to the same semantic equivalence class."""
    cand_feats = _extract_candidate_features(rec)
    rec_eq_map = rec.get("equivalence_map") or {}
    rec_eq_keys = rec.get("equivalence_keys") or {}

    key_clusters: dict[str, list[str]] = defaultdict(list)
    embedding_vectors: list[tuple[str, list[float]]] = []

    for cid in candidates:
        feats = cand_feats.get(cid, {}) if isinstance(cand_feats, dict) else {}
        eq_key = None
        if isinstance(feats, dict) and feats.get("equivalence_key") is not None:
            eq_key = f"key:{feats['equivalence_key']}"
        elif cid in rec_eq_keys and rec_eq_keys[cid] is not None:
            eq_key = f"key:{rec_eq_keys[cid]}"
        elif cid in rec_eq_map and rec_eq_map[cid] is not None:
            eq_key = f"map:{rec_eq_map[cid]}"
        elif global_eq_map and cid in global_eq_map:
            eq_key = f"map:{global_eq_map[cid]}"

        if eq_key is not None:
            key_clusters[eq_key].append(cid)

        vec_raw = feats.get("embedding_vec") if isinstance(feats, dict) else None
        if vec_raw is None and isinstance(feats, dict):
            vec_raw = feats.get("feature_vector")
        if isinstance(vec_raw, (list, tuple)):
            embedding_vectors.append((cid, [float(x) for x in vec_raw]))

    clusters: list[list[str]] = [cids for cids in key_clusters.values() if len(cids) >= 2]
    seen_pairs = {tuple(sorted(c)) for c in clusters}

    if len(embedding_vectors) >= 2:
        assigned: set[str] = set()
        for i, (cid_a, vec_a) in enumerate(embedding_vectors):
            if cid_a in assigned:
                continue
            group = [cid_a]
            for cid_b, vec_b in embedding_vectors[i + 1 :]:
                if cid_b in assigned:
                    continue
                if _cosine_angle_deg(vec_a, vec_b) <= angle_tolerance_deg:
                    group.append(cid_b)
                    assigned.add(cid_b)
            if len(group) >= 2:
                sig = tuple(sorted(group))
                if sig not in seen_pairs:
                    clusters.append(group)
                    seen_pairs.add(sig)
                assigned.add(cid_a)

    return clusters


def collapse_equivalent_candidates(
    records: list[dict[str, Any]],
    *,
    equivalence_map: dict[str, str] | None = None,
    angle_tolerance_deg: float = 1.0,
) -> list[dict[str, Any]]:
    """Collapse equivalent candidate IDs in one line before training or scoring."""
    collapsed_records: list[dict[str, Any]] = []
    for rec in records:
        new_rec = copy.deepcopy(rec)
        candidates = _record_candidates(new_rec)
        if not candidates:
            new_rec["equivalences_collapsed"] = True
            collapsed_records.append(new_rec)
            continue

        cand_feats = _extract_candidate_features(new_rec)
        rec_eq_map = new_rec.get("equivalence_map") or {}
        rec_eq_keys = new_rec.get("equivalence_keys") or {}

        # Map each candidate to a canonical representative ID
        canonical_for: dict[str, str] = {}
        eq_key_rep: dict[str, str] = {}
        embedding_reps: list[tuple[str, list[float]]] = []

        # Prefer HASH_LOCAL if present in an equivalence cluster
        ordered = sorted(
            candidates,
            key=lambda cid: (0 if cid == "HASH_LOCAL" else 1, candidates.index(cid)),
        )
        for cid in ordered:
            feats = cand_feats.get(cid, {}) if isinstance(cand_feats, dict) else {}
            eq_key = None
            if isinstance(feats, dict) and feats.get("equivalence_key") is not None:
                eq_key = str(feats["equivalence_key"])
            elif cid in rec_eq_keys and rec_eq_keys[cid] is not None:
                eq_key = str(rec_eq_keys[cid])
            elif cid in rec_eq_map and rec_eq_map[cid] is not None:
                eq_key = str(rec_eq_map[cid])
            elif equivalence_map and cid in equivalence_map:
                eq_key = str(equivalence_map[cid])

            if eq_key is not None:
                if eq_key in eq_key_rep:
                    canonical_for[cid] = eq_key_rep[eq_key]
                    continue
                eq_key_rep[eq_key] = cid

            vec_raw = feats.get("embedding_vec") if isinstance(feats, dict) else None
            if vec_raw is None and isinstance(feats, dict):
                vec_raw = feats.get("feature_vector")
            if isinstance(vec_raw, (list, tuple)):
                vec = [float(x) for x in vec_raw]
                matched_rep = None
                for rep_id, rep_vec in embedding_reps:
                    if _cosine_angle_deg(vec, rep_vec) <= angle_tolerance_deg:
                        matched_rep = rep_id
                        break
                if matched_rep is not None:
                    canonical_for[cid] = matched_rep
                    continue
                embedding_reps.append((cid, vec))

            canonical_for[cid] = cid

        new_candidates: list[str] = []
        seen_cands: set[str] = set()
        for cid in candidates:
            rep = canonical_for.get(cid, cid)
            if rep not in seen_cands:
                seen_cands.add(rep)
                new_candidates.append(rep)

        if "candidates" in new_rec:
            raw_cands = new_rec["candidates"]
            if isinstance(raw_cands, list) and any(isinstance(c, dict) for c in raw_cands):
                dict_by_id: dict[str, dict[str, Any]] = {}
                for item in raw_cands:
                    if isinstance(item, dict):
                        rid = item.get("id") if "id" in item else item.get("candidate_id")
                        if rid is not None and str(rid) not in dict_by_id:
                            dict_by_id[str(rid)] = item
                new_rec["candidates"] = [
                    dict_by_id[cid] if cid in dict_by_id else cid for cid in new_candidates
                ]
            else:
                new_rec["candidates"] = new_candidates
        if "legal_actions" in new_rec:
            raw_legal = new_rec["legal_actions"]
            if isinstance(raw_legal, list) and any(isinstance(c, dict) for c in raw_legal):
                legal_by_id: dict[str, dict[str, Any]] = {}
                for item in raw_legal:
                    if isinstance(item, dict):
                        rid = item.get("id") if "id" in item else item.get("candidate_id")
                        if rid is not None and str(rid) not in legal_by_id:
                            legal_by_id[str(rid)] = item
                new_rec["legal_actions"] = [
                    legal_by_id[cid] if cid in legal_by_id else cid for cid in new_candidates
                ]
            else:
                new_rec["legal_actions"] = list(new_candidates)

        if isinstance(new_rec.get("candidate_features"), dict):
            raw_cf = new_rec["candidate_features"]
            new_rec["candidate_features"] = {
                cid: raw_cf[cid] for cid in new_candidates if cid in raw_cf
            }

        for tkey in ("target", "shipped_choice", "best_action"):
            if tkey in new_rec and new_rec[tkey] is not None:
                raw_t = str(new_rec[tkey])
                new_rec[tkey] = canonical_for.get(raw_t, raw_t)

        new_rec["equivalences_collapsed"] = True
        collapsed_records.append(new_rec)

    return collapsed_records


class CommitteeDisagreementGate:
    """Parameter-free multi-view agreement gate replacing brittle tuned float cutoffs."""

    def __init__(
        self,
        predictors: Sequence[Any] | dict[str, Any],
        *,
        min_agreement: float = 1.0,
    ) -> None:
        if isinstance(predictors, dict):
            items = list(predictors.items())
        else:
            items = [(f"view_{idx}", pred) for idx, pred in enumerate(predictors)]
        if len(items) < 2:
            raise ValueError("CommitteeDisagreementGate requires at least 2 view-diverse predictors")
        self.members: list[tuple[str, Any, list[str] | None]] = []
        for name, spec in items:
            if isinstance(spec, dict) and "predictor" in spec:
                allowed = list(spec["allowed_features"]) if spec.get("allowed_features") else None
                self.members.append((str(name), spec["predictor"], allowed))
            else:
                self.members.append((str(name), spec, None))
        self.min_agreement = float(min_agreement)

    @staticmethod
    def _invoke_member(
        predictor: Any,
        state: dict[str, Any],
        legal_candidates: list[str],
    ) -> dict[str, Any]:
        if hasattr(predictor, "predict"):
            raw = predictor.predict(state, legal_candidates)
        elif hasattr(predictor, "decide"):
            raw = predictor.decide(state, legal_candidates)
        elif callable(predictor):
            raw = predictor(state, legal_candidates)
        else:
            raise TypeError(f"unsupported committee predictor type: {type(predictor).__name__}")

        if isinstance(raw, str):
            return {"abstained": False, "action": raw, "confidence": 1.0}
        if isinstance(raw, dict):
            abstained = bool(raw.get("abstained", False))
            action = raw.get("action")
            if action is None and not abstained:
                action = raw.get("preferred")
            if action is None:
                abstained = True
            return {
                "abstained": abstained,
                "action": str(action) if action is not None else None,
                "confidence": float(raw.get("confidence", 1.0 if not abstained else 0.0)),
            }
        raise ValueError(f"committee predictor returned unsupported value: {raw!r}")

    def predict(
        self,
        state: dict[str, Any],
        legal_candidates: list[str],
    ) -> dict[str, Any]:
        if not legal_candidates:
            return {
                "abstained": True,
                "action": None,
                "escalate": True,
                "reason": "no_legal_actions",
                "confidence": 0.0,
                "agreement": 0.0,
                "member_votes": {},
                "top_candidates": [],
            }

        votes: dict[str, dict[str, Any]] = {}
        active_actions: list[str] = []
        confidences: list[float] = []

        for name, predictor, allowed_features in self.members:
            view_state = (
                {k: state[k] for k in allowed_features if k in state}
                if allowed_features is not None
                else state
            )
            res = self._invoke_member(predictor, view_state, legal_candidates)
            if res["action"] is not None and res["action"] not in legal_candidates:
                res["abstained"] = True
                res["action"] = None
            votes[name] = res
            if not res["abstained"] and res["action"] is not None:
                active_actions.append(res["action"])
                confidences.append(float(res["confidence"]))

        if len(active_actions) < len(self.members):
            ranked = [a for a, _ in Counter(active_actions).most_common()]
            return {
                "abstained": True,
                "action": None,
                "escalate": True,
                "reason": "member_abstained",
                "confidence": 0.0,
                "agreement": 0.0,
                "member_votes": votes,
                "top_candidates": ranked[:2],
            }

        counts = Counter(active_actions)
        winner, winner_count = counts.most_common(1)[0]
        agreement = winner_count / len(self.members)
        if agreement + 1e-12 < self.min_agreement:
            ranked = [a for a, _ in counts.most_common()]
            return {
                "abstained": True,
                "action": None,
                "escalate": True,
                "reason": "committee_disagreement",
                "confidence": sum(confidences) / len(confidences),
                "agreement": agreement,
                "member_votes": votes,
                "top_candidates": ranked[:2],
            }

        winner_confs = [
            votes[name]["confidence"]
            for name, _, _ in self.members
            if votes[name]["action"] == winner
        ]
        return {
            "abstained": False,
            "action": winner,
            "escalate": False,
            "reason": None,
            "confidence": sum(winner_confs) / len(winner_confs),
            "agreement": agreement,
            "member_votes": votes,
            "top_candidates": [a for a, _ in counts.most_common()[:2]],
        }

    def decide(self, state: dict[str, Any], legal_candidates: list[str]) -> dict[str, Any]:
        return self.predict(state, legal_candidates)


def _patches_identical(patches: list[Any]) -> bool:
    if len(patches) < 2:
        return False
    first = json.dumps(patches[0], sort_keys=True)
    return all(json.dumps(p, sort_keys=True) == first for p in patches[1:])


class CascadePreflightAuditor:
    """Executable preflight auditor that refuses all 9 stubborn-agent pathologies."""

    def __init__(
        self,
        *,
        max_false_veto_rate: float = 0.02,
        min_dev_groups_for_tuning: int = 15,
        angle_tolerance_deg: float = 1.0,
    ) -> None:
        self.max_false_veto_rate = float(max_false_veto_rate)
        self.min_dev_groups_for_tuning = int(min_dev_groups_for_tuning)
        self.angle_tolerance_deg = float(angle_tolerance_deg)

    @staticmethod
    def _resolve_guard(
        guard: ConstraintGuard | None,
        config: dict[str, Any],
    ) -> ConstraintGuard | None:
        if guard is not None:
            return guard
        raw_guard = config.get("guard")
        if isinstance(raw_guard, ConstraintGuard):
            return raw_guard
        if isinstance(raw_guard, dict):
            return ConstraintGuard.from_dict(raw_guard)
        raw_rules = config.get("rules")
        if isinstance(raw_rules, list) and raw_rules:
            parsed: list[DeclarativeRule] = []
            for r in raw_rules:
                if isinstance(r, DeclarativeRule):
                    parsed.append(r)
                elif isinstance(r, dict):
                    parsed.append(DeclarativeRule.from_dict(r))
            return ConstraintGuard(rules=parsed)
        return None

    def _check_inverted_cascade_order(
        self,
        config: dict[str, Any],
        violations: list[PreflightViolation],
    ) -> None:
        if config.get("learned_before_deterministic") is True:
            violations.append(
                PreflightViolation(
                    code="INVERTED_CASCADE_ORDER",
                    summary="Learned/uncertain tier is configured above a deterministic fallback rule.",
                    culprit={"learned_before_deterministic": True},
                    remediation=(
                        "Place high-precision deterministic T0 agreement first "
                        "(T0 -> T0.5 -> T1 -> T2 -> Top-2 Assist); never dump the hardest "
                        "declined tail onto a weak legacy rule."
                    ),
                )
            )
            return

        tiers = config.get("tiers") or []
        if not isinstance(tiers, list) or not tiers:
            return

        seen_learned: list[dict[str, Any]] = []
        for idx, tier in enumerate(tiers):
            if not isinstance(tier, dict):
                continue
            kind = str(tier.get("kind", "")).lower()
            role = str(tier.get("role", "")).lower()
            is_guard = bool(tier.get("is_guard", False)) or role in ("guard", "pre_guard")
            name = str(tier.get("name") or tier.get("tier") or f"tier_{idx}")
            acc = tier.get("accuracy")
            fb_acc = tier.get("fallback_accuracy")

            if kind in ("learned", "ml", "neural", "specialist", "uncertain", "tree"):
                if acc is not None and fb_acc is not None and float(fb_acc) < float(acc):
                    violations.append(
                        PreflightViolation(
                            code="INVERTED_CASCADE_ORDER",
                            summary=(
                                f"Learned tier {name!r} (accuracy={float(acc):.3f}) falls back "
                                f"on declined cases to a weaker deterministic rule "
                                f"(fallback_accuracy={float(fb_acc):.3f})."
                            ),
                            culprit={
                                "tier": name,
                                "tier_accuracy": float(acc),
                                "fallback_accuracy": float(fb_acc),
                            },
                            remediation=(
                                "Place high-precision deterministic T0 agreement first "
                                "(T0 -> T0.5 -> T1 -> T2 -> Top-2 Assist) and route declined "
                                "cases upward to stronger verifiers/committees, never downward."
                            ),
                        )
                    )
                    return
                seen_learned.append({"index": idx, "name": name, "accuracy": acc})
            elif kind in ("deterministic", "rule", "legacy_rule", "heuristic") and not is_guard:
                for learned in seen_learned:
                    l_acc = learned.get("accuracy")
                    if role == "fallback" or (
                        acc is not None and l_acc is not None and float(acc) < float(l_acc)
                    ):
                        violations.append(
                            PreflightViolation(
                                code="INVERTED_CASCADE_ORDER",
                                summary=(
                                    f"Learned tier {learned['name']!r} precedes lower-accuracy "
                                    f"deterministic fallback {name!r}."
                                ),
                                culprit={
                                    "learned_tier": learned["name"],
                                    "learned_accuracy": l_acc,
                                    "deterministic_fallback": name,
                                    "fallback_accuracy": acc,
                                },
                                remediation=(
                                    "Reorder tiers so high-precision deterministic T0 runs first "
                                    "(T0 -> T0.5 -> T1 -> T2 -> Top-2 Assist)."
                                ),
                            )
                        )
                        return

    def _check_candidate_blind_features(
        self,
        records: list[dict[str, Any]],
        violations: list[PreflightViolation],
    ) -> int:
        multi_cand_records = [r for r in records if len(_record_candidates(r)) >= 2]
        if not multi_cand_records:
            violations.append(
                PreflightViolation(
                    code="CANDIDATE_BLIND_FEATURES",
                    summary="Zero records expose >= 2 candidates; cannot verify per-candidate variance.",
                    culprit={"multi_candidate_records": 0, "total_records": len(records)},
                    remediation="Provide >= 2 candidates per decision record with per-candidate descriptors.",
                )
            )
            return 0

        missing_indices: list[int] = []
        varying_fields: set[str] = set()
        constant_fields: set[str] = set()
        identical_patch_cases: list[int] = []
        partial_patch_cases: list[int] = []
        zero_variance_indices: list[int] = []

        for idx, rec in enumerate(records):
            cands = _record_candidates(rec)
            if len(cands) < 2:
                continue
            cand_feats = _extract_candidate_features(rec)
            if not cand_feats:
                missing_indices.append(idx)
                continue

            present_cands = [cid for cid in cands if isinstance(cand_feats.get(cid), dict)]
            if len(present_cands) < 2:
                missing_indices.append(idx)
                continue

            patches = []
            for cid in present_cands:
                cf = cand_feats[cid]
                p = cf.get("patch") if "patch" in cf else cf.get("spatial_patch")
                if p is not None:
                    patches.append(p)
            if 0 < len(patches) < len(present_cands):
                partial_patch_cases.append(idx)
            elif len(patches) == len(present_cands) and _patches_identical(patches):
                identical_patch_cases.append(idx)

            common_keys = set(cand_feats[present_cands[0]].keys())
            for cid in present_cands[1:]:
                common_keys &= set(cand_feats[cid].keys())

            rec_varying: set[str] = set()
            for key in sorted(common_keys):
                vals = [cand_feats[cid][key] for cid in present_cands]
                if all(isinstance(v, bool) for v in vals):
                    if len(set(vals)) > 1:
                        varying_fields.add(key)
                        rec_varying.add(key)
                    else:
                        constant_fields.add(key)
                elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                    fvals = [float(v) for v in vals]
                    if max(fvals) - min(fvals) > 1e-12:
                        varying_fields.add(key)
                        rec_varying.add(key)
                    else:
                        constant_fields.add(key)

            if not rec_varying:
                zero_variance_indices.append(idx)

        constant_only = sorted(constant_fields - varying_fields)
        zero_var_rate = len(zero_variance_indices) / len(multi_cand_records)

        if missing_indices:
            violations.append(
                PreflightViolation(
                    code="CANDIDATE_BLIND_FEATURES",
                    summary=(
                        f"{len(missing_indices)} multi-candidate record(s) are missing "
                        "per-candidate descriptors (candidate_features)."
                    ),
                    culprit={
                        "missing_record_indices": missing_indices[:10],
                        "constant_fields": constant_only,
                    },
                    remediation=(
                        "Attach per-candidate projected descriptors in candidate_features[cid] "
                        "(e.g. uncontended_share, skew_score, contention_count, headroom_margin)."
                    ),
                )
            )
            return 0

        if partial_patch_cases:
            violations.append(
                PreflightViolation(
                    code="CANDIDATE_BLIND_FEATURES",
                    summary=(
                        f"Partial spatial patches omitted on some candidates in "
                        f"{len(partial_patch_cases)} record(s)."
                    ),
                    culprit={"partial_patch_record_indices": partial_patch_cases[:10]},
                    remediation=(
                        "Attach a candidate-projected spatial patch for every candidate in a record, "
                        "never only a subset."
                    ),
                )
            )
            return len(varying_fields)

        if identical_patch_cases:
            violations.append(
                PreflightViolation(
                    code="CANDIDATE_BLIND_FEATURES",
                    summary=(
                        f"Identical spatial patches attached across all candidates in "
                        f"{len(identical_patch_cases)} record(s) (zero intra-case spatial variance)."
                    ),
                    culprit={
                        "identical_patch_record_indices": identical_patch_cases[:10],
                        "constant_fields": constant_only,
                    },
                    remediation=(
                        "Compute candidate-projected spatial patches and per-candidate descriptors "
                        "(uncontended_share, skew_score, contention_count, headroom_margin)."
                    ),
                )
            )
            return len(varying_fields)

        if not varying_fields or zero_var_rate > 0.05:
            violations.append(
                PreflightViolation(
                    code="CANDIDATE_BLIND_FEATURES",
                    summary=(
                        f"{len(zero_variance_indices)}/{len(multi_cand_records)} ({zero_var_rate:.1%}) "
                        "multi-candidate record(s) have zero intra-case feature variance across candidates."
                    ),
                    culprit={
                        "zero_variance_record_indices": zero_variance_indices[:10],
                        "zero_variance_rate": round(zero_var_rate, 6),
                        "constant_fields": constant_only,
                    },
                    remediation=(
                        "Replace constant/bookkeeping-only fields with per-candidate projected "
                        "descriptors (uncontended_share, skew_score, contention_count, headroom_margin)."
                    ),
                )
            )
            return 0 if not varying_fields else len(varying_fields)

        return len(varying_fields)

    def _check_over_zealous_guard(
        self,
        records: list[dict[str, Any]],
        guard: ConstraintGuard | None,
        violations: list[PreflightViolation],
    ) -> float:
        if guard is None or (not guard.rules and not guard.post_invariants and guard.post_verifier is None):
            return 0.0

        eval_rows = [
            (_record_state(rec), _record_candidates(rec), _record_target(rec))
            for rec in records
            if _record_target(rec) is not None
        ]
        if not eval_rows:
            return 0.0

        max_observed_rate = 0.0
        for kind, rule_list in (("pre_rule", guard.rules), ("post_invariant", guard.post_invariants)):
            for rule in rule_list:
                false_vetoes = 0
                for state, _, target in eval_rows:
                    if target in rule.forbid_actions and rule.matches(state):
                        false_vetoes += 1
                rate = false_vetoes / len(eval_rows)
                if rate > max_observed_rate:
                    max_observed_rate = rate
                if rate > self.max_false_veto_rate:
                    violations.append(
                        PreflightViolation(
                            code="OVER_ZEALOUS_GUARD_FALSE_VETO",
                            summary=(
                                f"Guard {kind} {rule.name!r} falsely vetoes {false_vetoes}/{len(eval_rows)} "
                                f"({rate:.1%}) verified ground-truth targets (> {self.max_false_veto_rate:.1%})."
                            ),
                            culprit={
                                "rule_kind": kind,
                                "rule_name": rule.name,
                                "false_veto_rate": round(rate, 6),
                                "false_veto_count": false_vetoes,
                                "evaluated_rows": len(eval_rows),
                                "max_false_veto_rate": self.max_false_veto_rate,
                            },
                            remediation=(
                                f"Demote soft preference rule {rule.name!r} out of ConstraintGuard "
                                "into a numeric/boolean ranking feature."
                            ),
                        )
                    )

        # Combined guard audit across pre-mask + post_invariants + post_verifier
        combined_false_vetoes = 0
        for state, cands, target in eval_rows:
            ver = guard.verify(state, target)
            legal = guard.legal_actions(state, cands) if cands else [target]
            if (not ver.get("passed", False)) or (cands and target in cands and target not in legal):
                combined_false_vetoes += 1

        combined_rate = combined_false_vetoes / len(eval_rows)
        if combined_rate > max_observed_rate:
            max_observed_rate = combined_rate
        if combined_rate > self.max_false_veto_rate:
            violations.append(
                PreflightViolation(
                    code="OVER_ZEALOUS_GUARD_FALSE_VETO",
                    summary=(
                        f"Combined ConstraintGuard falsely vetoes {combined_false_vetoes}/{len(eval_rows)} "
                        f"({combined_rate:.1%}) verified ground-truth targets (> {self.max_false_veto_rate:.1%})."
                    ),
                    culprit={
                        "rule_kind": "combined",
                        "rule_name": "__combined_guard__",
                        "false_veto_rate": round(combined_rate, 6),
                        "false_veto_count": combined_false_vetoes,
                        "evaluated_rows": len(eval_rows),
                        "max_false_veto_rate": self.max_false_veto_rate,
                    },
                    remediation=(
                        "Demote soft rules / over-strict post_invariants or post_verifier thresholds "
                        "out of ConstraintGuard until combined false_veto_rate <= 2%."
                    ),
                )
            )
        return max_observed_rate

    def _check_correlated_sub_unit_splitting(
        self,
        records: list[dict[str, Any]],
        config: dict[str, Any],
        predictions: list[dict[str, Any]] | None,
        violations: list[PreflightViolation],
    ) -> int:
        job_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in records:
            jid = rec.get("job_id")
            if jid is not None and str(jid).strip():
                job_rows[str(jid)].append(rec)

        correlated_jobs: list[str] = []
        for jid, rows in job_rows.items():
            if len(rows) > 1:
                correlated_jobs.append(jid)

        split_jobs: list[str] = []
        if predictions:
            pred_actions_by_job: dict[str, set[str]] = defaultdict(set)
            for idx, pred in enumerate(predictions):
                jid = pred.get("job_id")
                if jid is None and idx < len(records):
                    jid = records[idx].get("job_id")
                act = pred.get("action")
                if jid is not None and act is not None:
                    pred_actions_by_job[str(jid)].add(str(act))
            split_jobs = sorted(jid for jid, acts in pred_actions_by_job.items() if len(acts) > 1)

        decision_unit = config.get("decision_unit", "sub_unit")
        if split_jobs or correlated_jobs:
            violations.append(
                PreflightViolation(
                    code="CORRELATED_SUB_UNIT_SPLITTING",
                    summary=(
                        f"Detected {len(correlated_jobs)} unpooled multi-row job(s) "
                        f"(decision_unit={decision_unit!r}) and {len(split_jobs)} split prediction job(s)."
                    ),
                    culprit={
                        "decision_unit": decision_unit,
                        "correlated_job_ids": correlated_jobs[:10],
                        "split_job_count": len(split_jobs),
                        "split_job_ids": split_jobs[:10],
                    },
                    remediation=(
                        "Pool sub-unit rows to 1 record per job_id via auto_remediate_records(records) "
                        "or --write-sanitized before training and scoring."
                    ),
                )
            )
        return len(job_rows)

    def _check_uncollapsed_equivalence_classes(
        self,
        records: list[dict[str, Any]],
        config: dict[str, Any],
        violations: list[PreflightViolation],
    ) -> None:
        if config.get("collapse_equivalences") is True:
            return
        global_eq_map = config.get("equivalence_map")
        offending: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            cands = _record_candidates(rec)
            if len(cands) < 2:
                continue
            clusters = _equivalence_groups_for_record(
                rec, cands, global_eq_map, self.angle_tolerance_deg
            )
            if clusters:
                offending.append({"record_idx": idx, "clusters": clusters})

        if offending:
            violations.append(
                PreflightViolation(
                    code="UNCOLLAPSED_EQUIVALENCE_CLASSES",
                    summary=(
                        f"{len(offending)} record(s) expose multiple candidate IDs sharing "
                        "identical functional equivalence classes."
                    ),
                    culprit={"offending_examples": offending[:5]},
                    remediation=(
                        "Call collapse_equivalent_candidates(records) or set "
                        "collapse_equivalences=True in config before training/evaluation."
                    ),
                )
            )

    def _check_tiny_dev_margin_overfitting(
        self,
        records: list[dict[str, Any]],
        config: dict[str, Any],
        violations: list[PreflightViolation],
    ) -> None:
        tuning_mode = str(config.get("threshold_tuning_mode", "")).lower()
        uses_tuned = tuning_mode in ("grid_search", "tuned_float") or bool(
            config.get("grid_search_thresholds") or config.get("tuned_float_margins")
        )
        if not uses_tuned:
            return

        if config.get("dev_group_count") is not None:
            dev_group_count = int(config["dev_group_count"])
        else:
            dev_rows = [r for r in records if str(r.get("split", "")).lower() in ("dev", "val")]
            target_rows = dev_rows if dev_rows else records
            dev_group_count = len({_record_group(r, idx) for idx, r in enumerate(target_rows)})

        if dev_group_count < self.min_dev_groups_for_tuning:
            violations.append(
                PreflightViolation(
                    code="TINY_DEV_MARGIN_OVERFITTING",
                    summary=(
                        f"Threshold tuning mode {tuning_mode or 'tuned_float'!r} on only "
                        f"{dev_group_count} dev group(s) (< {self.min_dev_groups_for_tuning}) "
                        "overfits float decision margins."
                    ),
                    culprit={
                        "dev_group_count": dev_group_count,
                        "min_dev_groups_for_tuning": self.min_dev_groups_for_tuning,
                        "threshold_tuning_mode": tuning_mode or "tuned_float",
                    },
                    remediation=(
                        "Replace grid-searched float margins with CommitteeDisagreementGate "
                        "(parameter-free multi-view agreement) or LOFO with pre-registered fixed thresholds."
                    ),
                )
            )

    def _check_information_ceiling_escalation(
        self,
        config: dict[str, Any],
        violations: list[PreflightViolation],
    ) -> None:
        tiers = config.get("tiers") or []
        escalation_specs: list[dict[str, Any]] = []
        base_feature_sets: list[tuple[str, Any]] = []

        if isinstance(tiers, list):
            for idx, tier in enumerate(tiers):
                if not isinstance(tier, dict):
                    continue
                name = str(tier.get("name") or tier.get("tier") or f"tier_{idx}")
                kind = str(tier.get("kind", "")).lower()
                is_esc = (
                    bool(tier.get("is_escalation", False))
                    or name.upper() in ("T3", "FRONTIER", "LLM")
                    or kind in ("frontier_text", "llm", "text_escalation", "expensive_escalation")
                    or float(tier.get("cost_multiplier", 1.0)) >= 10.0
                )
                if is_esc:
                    escalation_specs.append({**tier, "_resolved_name": name})
                else:
                    if "feature_set" in tier:
                        base_feature_sets.append((name, tier["feature_set"]))

        if isinstance(config.get("escalation_tier"), dict):
            et = dict(config["escalation_tier"])
            et.setdefault("_resolved_name", str(et.get("name") or "T3"))
            escalation_specs.append(et)

        for spec in escalation_specs:
            has_richer = bool(
                spec.get("has_deterministic_verifier")
                or spec.get("has_verifier")
                or spec.get("has_per_candidate_spatial_patch")
                or spec.get("has_top2_human_assist")
            )
            if has_richer:
                continue
            esc_fset = spec.get("feature_set")
            same_scalar = bool(spec.get("uses_same_scalar_features", False))
            if not same_scalar and esc_fset is not None and base_feature_sets:
                same_scalar = any(esc_fset == bf for _, bf in base_feature_sets)
            if not same_scalar and esc_fset is None and not spec.get("richer_information_source"):
                same_scalar = True

            if same_scalar:
                violations.append(
                    PreflightViolation(
                        code="INFORMATION_CEILING_ESCALATION",
                        summary=(
                            f"Escalation tier {spec['_resolved_name']!r} consumes the same scalar "
                            "feature set as lower tiers with zero richer information sources "
                            "(Information Ceiling Law)."
                        ),
                        culprit={
                            "tier": spec["_resolved_name"],
                            "has_deterministic_verifier": bool(
                                spec.get("has_deterministic_verifier", spec.get("has_verifier", False))
                            ),
                            "has_per_candidate_spatial_patch": bool(
                                spec.get("has_per_candidate_spatial_patch", False)
                            ),
                            "has_top2_human_assist": bool(spec.get("has_top2_human_assist", False)),
                        },
                        remediation=(
                            "Attach a strictly richer signal to the escalation tier "
                            "(has_deterministic_verifier=True, has_per_candidate_spatial_patch=True, or "
                            "has_top2_human_assist=True) instead of scaling text capacity on saturated scalars."
                        ),
                    )
                )

    def _check_candidate_source_leakage(
        self,
        records: list[dict[str, Any]],
        config: dict[str, Any],
        bare_pipeline: bool,
        violations: list[PreflightViolation],
    ) -> None:
        is_bare = bool(bare_pipeline) or config.get("evaluation_mode") in ("bare_pipeline", "bare_program")
        if not is_bare:
            return

        leaked: list[dict[str, Any]] = []
        missing_sources: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            cands = _record_candidates(rec)
            cand_feats = _extract_candidate_features(rec)
            cand_sources = rec.get("candidate_sources") or {}
            for cid in cands:
                cf = cand_feats.get(cid, {}) if isinstance(cand_feats, dict) else {}
                src = cf.get("candidate_source") if isinstance(cf, dict) else None
                if src is None:
                    src = cand_sources.get(cid)
                is_override = (
                    bool(cf.get("is_human_override_hint")) or bool(cf.get("is_human_custom_hint"))
                ) if isinstance(cf, dict) else False
                if src == "human_authored" or is_override:
                    leaked.append({"record_idx": idx, "candidate_id": cid, "source": src or "human_override_hint"})
                elif src is None or not str(src).strip():
                    missing_sources.append({"record_idx": idx, "candidate_id": cid})

        if leaked or missing_sources:
            parts: list[str] = []
            if leaked:
                parts.append(f"{len(leaked)} human-authored / override-hint candidate(s)")
            if missing_sources:
                parts.append(f"{len(missing_sources)} candidate(s) missing candidate_source")
            violations.append(
                PreflightViolation(
                    code="CANDIDATE_SOURCE_LEAKAGE",
                    summary=f"Bare-pipeline candidate provenance failed: {'; '.join(parts)}.",
                    culprit={
                        "leaked_candidates": leaked[:10],
                        "missing_source_candidates": missing_sources[:10],
                    },
                    remediation=(
                        "Regenerate candidates solely from raw operator graph (CandidateStrategyProposer) with "
                        "explicit candidate_source='strategy_proposer' and strip human_authored entries."
                    ),
                )
            )

    @staticmethod
    def _normalize_node_sets(raw: Any) -> list[frozenset[str]]:
        if raw is None:
            return []
        if isinstance(raw, dict):
            return [frozenset(str(x) for x in v) for v in raw.values() if v]
        if isinstance(raw, (list, tuple, set)):
            items = list(raw)
            if not items:
                return []
            if any(isinstance(item, (list, tuple, set)) for item in items):
                return [frozenset(str(x) for x in item) for item in items if item]
            return [frozenset(str(x) for x in items)]
        return []

    def _check_bare_pipeline_snapshot_leakage(
        self,
        records: list[dict[str, Any]],
        config: dict[str, Any],
        bare_pipeline: bool,
        violations: list[PreflightViolation],
    ) -> None:
        is_bare = bool(bare_pipeline) or config.get("evaluation_mode") in ("bare_pipeline", "bare_program")
        if not is_bare:
            return

        allow_oracle_ablation = config.get("allow_oracle_ablation") is True
        provenance_issues: list[dict[str, Any]] = []

        cfg_prov = config.get("input_provenance") if isinstance(config.get("input_provenance"), dict) else {}
        merged_cfg_prov = dict(cfg_prov)
        for key in (
            "grouping_source",
            "stripped_human_stages",
            "stripped_human_hints",
            "stripped_human_jobs",
            "upstream_source",
            "eval_join_key",
            "grouping_verified_from_raw_graph",
        ):
            if key in config:
                merged_cfg_prov[key] = config[key]

        def inspect_prov(scope: str, prov: dict[str, Any]) -> None:
            if not prov:
                return
            if prov.get("grouping_source") == "human_snapshot":
                provenance_issues.append({"scope": scope, "field": "grouping_source", "value": "human_snapshot"})
            if prov.get("stripped_human_stages") is False or prov.get("stripped_human_jobs") is False:
                provenance_issues.append({"scope": scope, "field": "stripped_human_stages", "value": False})
            if prov.get("stripped_human_hints") is False:
                provenance_issues.append({"scope": scope, "field": "stripped_human_hints", "value": False})
            if prov.get("upstream_source") == "human_snapshot" and not allow_oracle_ablation:
                provenance_issues.append({"scope": scope, "field": "upstream_source", "value": "human_snapshot"})
            if prov.get("eval_join_key") == "job_id":
                provenance_issues.append({"scope": scope, "field": "eval_join_key", "value": "job_id"})

        inspect_prov("config", merged_cfg_prov)

        part_auto: dict[str, list[frozenset[str]]] = defaultdict(list)
        part_human: dict[str, list[frozenset[str]]] = {}
        part_verified: dict[str, bool] = {}
        cfg_verified = bool(merged_cfg_prov.get("grouping_verified_from_raw_graph", False))

        cfg_has_provenance = bool(
            merged_cfg_prov.get("grouping_source")
            and ("stripped_human_stages" in merged_cfg_prov or "stripped_human_jobs" in merged_cfg_prov)
            and "stripped_human_hints" in merged_cfg_prov
            and merged_cfg_prov.get("eval_join_key")
        )
        for idx, rec in enumerate(records):
            rec_prov = dict(rec.get("input_provenance")) if isinstance(rec.get("input_provenance"), dict) else {}
            if "eval_join_key" in rec and "eval_join_key" not in rec_prov:
                rec_prov["eval_join_key"] = rec["eval_join_key"]
            if not rec_prov and not cfg_has_provenance:
                provenance_issues.append({"scope": f"record:{idx}", "field": "input_provenance", "value": "missing"})
            else:
                inspect_prov(f"record:{idx}", rec_prov)

            auto_raw = rec.get("auto_node_ids") if rec.get("auto_node_ids") is not None else rec.get("node_ids")
            human_raw = rec.get("human_stage_node_sets")
            if auto_raw is not None and human_raw is not None:
                is_nested_auto = isinstance(auto_raw, (list, tuple)) and any(
                    isinstance(x, (list, tuple, set)) for x in auto_raw
                )
                if is_nested_auto:
                    part_key = str(
                        rec.get("workload_id") or rec.get("pipeline_id") or rec.get("case_id") or f"rec-{idx}"
                    )
                else:
                    part_key = str(
                        rec.get("workload_id") or rec.get("pipeline_id") or rec.get("group_id") or f"rec-{idx}"
                    )
                part_auto[part_key].extend(self._normalize_node_sets(auto_raw))
                part_human[part_key] = self._normalize_node_sets(human_raw)
                rec_verified = bool(
                    rec.get("grouping_verified_from_raw_graph")
                    or rec_prov.get("grouping_verified_from_raw_graph")
                    or cfg_verified
                )
                if part_key not in part_verified:
                    part_verified[part_key] = rec_verified
                else:
                    part_verified[part_key] = part_verified[part_key] and rec_verified

        multi_stage_workloads = 0
        unverified_exact_matches: list[str] = []
        for part_key, human_sets in part_human.items():
            if len(human_sets) < 2:
                continue
            multi_stage_workloads += 1
            auto_sets = part_auto.get(part_key, [])
            if Counter(auto_sets) == Counter(human_sets) and not part_verified.get(part_key, False):
                unverified_exact_matches.append(part_key)

        exact_match_rate = (len(unverified_exact_matches) / multi_stage_workloads) if multi_stage_workloads > 0 else 0.0
        canary_triggered = multi_stage_workloads > 0 and exact_match_rate >= 0.80

        if provenance_issues or canary_triggered:
            parts: list[str] = []
            if provenance_issues:
                parts.append(f"{len(provenance_issues)} snapshot provenance violation(s)")
            if canary_triggered:
                parts.append(
                    f"Jaccard canary flagged {len(unverified_exact_matches)}/{multi_stage_workloads} "
                    f"({exact_match_rate:.1%}) unverified 1.0 exact human-stage boundary matches"
                )
            violations.append(
                PreflightViolation(
                    code="BARE_PIPELINE_SNAPSHOT_LEAKAGE",
                    summary=f"Bare-pipeline Trap D hermeticity failed: {'; '.join(parts)}.",
                    culprit={
                        "provenance_issues": provenance_issues[:10],
                        "multi_stage_workloads": multi_stage_workloads,
                        "unverified_exact_match_workloads": unverified_exact_matches[:10],
                        "exact_match_rate": round(exact_match_rate, 6),
                    },
                    remediation=(
                        "Strip all human_snapshot groupings, stages, and hints in bare-pipeline mode; "
                        "join evaluation strictly on node_fingerprint/node_id (never job_id); and "
                        "set grouping_verified_from_raw_graph=True only when grouping runs from raw operator graph."
                    ),
                )
            )

    def _check_unscoped_stage_objective(
        self,
        records: list[dict[str, Any]],
        config: dict[str, Any],
        violations: list[PreflightViolation],
    ) -> None:
        current_stage = config.get("current_stage") or config.get("stage_name")
        audit_res = audit_objective_scope_leakage(records, current_stage=current_stage)
        if not audit_res["passed"]:
            violations.append(
                PreflightViolation(
                    code="UNSCOPED_STAGE_OBJECTIVE",
                    summary=(
                        f"Detected {audit_res['leaked_node_count']} out-of-stage objective node(s) "
                        f"across {len(audit_res['offending_records'])} record(s)."
                    ),
                    culprit={
                        "leaked_node_count": audit_res["leaked_node_count"],
                        "offending_records": audit_res["offending_records"][:10],
                    },
                    remediation=audit_res["remediation"],
                )
            )

    def _check_reference_sanity_gate(
        self,
        config: dict[str, Any],
        violations: list[PreflightViolation],
    ) -> None:
        ref_runs = config.get("reference_runs")
        if ref_runs is not None:
            validator = config.get("reference_validator")
            if validator is None:
                validator = lambda run: bool(run.get("passed", False)) if isinstance(run, dict) else bool(run)
            min_rate = float(config.get("min_reference_pass_rate", 0.90))
            report = Step0ReferenceSanityGate.evaluate_reference_pass_rate(
                ref_runs,
                validator,
                min_pass_rate=min_rate,
            )
            if not report["passed"]:
                violations.append(
                    PreflightViolation(
                        code="BROKEN_REFERENCE_THRESHOLD",
                        summary=(
                            f"Step-0 reference pass rate {report['pass_rate']:.1%} "
                            f"< min_pass_rate {min_rate:.1%} "
                            f"({report['passed_count']}/{report['total_count']})."
                        ),
                        culprit=report,
                        remediation=(
                            "Calibrate thresholds with Step0ReferenceSanityGate.fit_one_sided_conformal_envelope "
                            "and verify >= 90% reference pass rate before scoring candidates."
                        ),
                    )
                )

        ref_vals = config.get("reference_values")
        if ref_vals is not None and config.get("reference_threshold") is not None:
            env = Step0ReferenceSanityGate.fit_one_sided_conformal_envelope(
                ref_vals,
                group_keys=config.get("reference_group_keys"),
                alpha=float(config.get("reference_alpha", 0.05)),
            )
            thresh = float(config["reference_threshold"])
            if not env["conservative_inf"] and thresh + 1e-12 < env["upper_envelope"]:
                violations.append(
                    PreflightViolation(
                        code="BROKEN_REFERENCE_THRESHOLD",
                        summary=(
                            f"Configured reference_threshold ({thresh:.4g}) lies below the "
                            f"one-sided conformal envelope ({env['upper_envelope']:.4g})."
                        ),
                        culprit={"configured_threshold": thresh, **env},
                        remediation=(
                            "Raise threshold to at least the Step0ReferenceSanityGate conformal upper_envelope."
                        ),
                    )
                )

    def _check_metric_monotonicity(
        self,
        config: dict[str, Any],
        violations: list[PreflightViolation],
    ) -> None:
        conditioning = str(config.get("metric_conditioning", "")).lower()
        if conditioning in ("nonzero_only", "active_subset_only") or config.get("conditioned_subset_only") is True:
            violations.append(
                PreflightViolation(
                    code="NON_MONOTONE_EVALUATION_METRIC",
                    summary=(
                        "Evaluation metric conditions on surviving non-zero subset only, which "
                        "violates dominance monotonicity when small backlog items are cleared."
                    ),
                    culprit={
                        "metric_conditioning": conditioning or "nonzero_only",
                        "conditioned_subset_only": bool(config.get("conditioned_subset_only", False)),
                    },
                    remediation=(
                        "Switch to FixedScopeQuantileScorer or ExceedanceBudgetScorer over fixed W_total."
                    ),
                )
            )
            return

        metric_fn = config.get("metric_fn")
        if callable(metric_fn):
            report = verify_metric_monotonicity(
                metric_fn,
                rng_seed=int(config.get("metric_seed", 0)),
                n_trials=int(config.get("metric_trials", 64)),
            )
            if not report["passed"]:
                violations.append(
                    PreflightViolation(
                        code="NON_MONOTONE_EVALUATION_METRIC",
                        summary=(
                            f"Metric failed randomized dominance monotonicity check "
                            f"({report['violation_count']} violation(s) in {report['trials']} trials)."
                        ),
                        culprit=report,
                        remediation=(
                            "Replace conditioned-subset quantiles with FixedScopeQuantileScorer, "
                            "ExceedanceBudgetScorer, or ReferenceOutcomeDiffScorer."
                        ),
                    )
                )

    def _check_claim_order_hygiene(
        self,
        config: dict[str, Any],
        violations: list[PreflightViolation],
    ) -> None:
        claim_mode = str(config.get("claim_mode", "")).lower()
        if claim_mode in ("execution_order", "stage_order") or config.get("claimers_ordered_by_stage") is True:
            violations.append(
                PreflightViolation(
                    code="EXECUTION_ORDER_PATTERN_CLAIMING",
                    summary=(
                        "Subgraph pattern claiming is configured in runtime execution order instead of "
                        "specificity_rank order."
                    ),
                    culprit={
                        "claim_mode": claim_mode or "stage_order",
                        "claimers_ordered_by_stage": bool(config.get("claimers_ordered_by_stage", False)),
                    },
                    remediation=(
                        "Claim disjoint node ownership with SpecificityClaimPlanner (narrowest invariants "
                        "first) and schedule separately with TopologicalExecutionSorter."
                    ),
                )
            )

        claim_plan = config.get("claim_plan")
        if isinstance(claim_plan, dict) and "nodes" in claim_plan and "claimers" in claim_plan:
            planner = SpecificityClaimPlanner()
            res = planner.claim(
                claim_plan["nodes"],
                claim_plan["claimers"],
                edges=claim_plan.get("edges", ()),
            )
            if not res["disjoint_verified"]:
                violations.append(
                    PreflightViolation(
                        code="OVERLAPPING_CLAIM_OWNERSHIP",
                        summary="Claimed subgraph node ownership is not disjoint.",
                        culprit={"disjoint_verified": False},
                        remediation="Ensure SpecificityClaimPlanner assigns every node to at most one claimer.",
                    )
                )

    def audit(
        self,
        records: list[dict[str, Any]],
        *,
        config: dict[str, Any] | None = None,
        guard: ConstraintGuard | None = None,
        bare_pipeline: bool = False,
        bare_program: bool = False,
        predictions: list[dict[str, Any]] | None = None,
        raise_on_refusal: bool = True,
    ) -> dict[str, Any]:
        cfg = dict(config or {})
        is_bare = bool(bare_pipeline or bare_program)
        active_guard = self._resolve_guard(guard, cfg)
        violations: list[PreflightViolation] = []

        if not records:
            violations.append(
                PreflightViolation(
                    code="EMPTY_RECORDS",
                    summary="Refusing empty dataset (0 records).",
                    culprit={"cases": 0},
                    remediation="Supply a non-empty list of decision records before running preflight.",
                )
            )
            if raise_on_refusal:
                raise PreflightRefusalError(violations)
            return {
                "passed": False,
                "cases": 0,
                "groups": 0,
                "jobs": 0,
                "per_candidate_varying_features": 0,
                "max_guard_false_veto_rate": 0.0,
                "violations": [v.to_dict() for v in violations],
            }

        self._check_reference_sanity_gate(cfg, violations)
        self._check_metric_monotonicity(cfg, violations)
        self._check_claim_order_hygiene(cfg, violations)
        self._check_inverted_cascade_order(cfg, violations)
        varying_features = self._check_candidate_blind_features(records, violations)
        max_fv_rate = self._check_over_zealous_guard(records, active_guard, violations)
        job_count = self._check_correlated_sub_unit_splitting(records, cfg, predictions, violations)
        self._check_uncollapsed_equivalence_classes(records, cfg, violations)
        self._check_tiny_dev_margin_overfitting(records, cfg, violations)
        self._check_information_ceiling_escalation(cfg, violations)
        self._check_candidate_source_leakage(records, cfg, is_bare, violations)
        self._check_bare_pipeline_snapshot_leakage(records, cfg, is_bare, violations)
        self._check_unscoped_stage_objective(records, cfg, violations)

        if violations and raise_on_refusal:
            raise PreflightRefusalError(violations)

        group_ids = {_record_group(r, idx) for idx, r in enumerate(records)}
        return {
            "passed": len(violations) == 0,
            "cases": len(records),
            "groups": len(group_ids),
            "jobs": job_count,
            "per_candidate_varying_features": varying_features,
            "max_guard_false_veto_rate": round(max_fv_rate, 6),
            "violations": [v.to_dict() for v in violations],
        }

    def mine_failure_slices(
        self,
        records: list[dict[str, Any]],
        *,
        predictions: Sequence[Any] | dict[Any, Any] | None = None,
        top_k: int = 5,
        min_support: int = 5,
        min_groups_affected: int = 2,
        min_error_lift: float = 1.25,
        max_depth: int = 3,
    ) -> list[FailureSlice]:
        """Delegate residual failure & ambiguity slice discovery to ResidualFailureSliceMiner."""
        miner = ResidualFailureSliceMiner(
            max_depth=max_depth,
            min_support=min_support,
            min_groups_affected=min_groups_affected,
            min_error_lift=min_error_lift,
        )
        return miner.mine(records, predictions=predictions, top_k=top_k)


def _average_dict_fields(dicts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool numeric/boolean fields by averaging across rows; keep first non-numeric value."""
    if not dicts:
        return {}
    all_keys = list(dict.fromkeys(k for d in dicts for k in d.keys()))
    pooled: dict[str, Any] = {}
    for k in all_keys:
        vals = [d[k] for d in dicts if k in d]
        if not vals:
            continue
        if all(isinstance(v, bool) for v in vals):
            pooled[k] = (sum(1 for v in vals if v) / len(vals)) >= 0.5
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            pooled[k] = sum(float(v) for v in vals) / len(vals)
        else:
            pooled[k] = copy.deepcopy(vals[0])
    return pooled


def _pool_job_rows(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Pool multi-row job_id records down to 1 record per job_id."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[tuple[str, Any]] = []
    for idx, rec in enumerate(records):
        jid = rec.get("job_id")
        if jid is not None and str(jid).strip():
            key = str(jid)
            if key not in grouped:
                grouped[key] = []
                order.append(("job", key))
            grouped[key].append(rec)
        else:
            order.append(("row", rec))

    pooled_records: list[dict[str, Any]] = []
    pooled_jobs_count = 0
    for kind, item in order:
        if kind == "row":
            pooled_records.append(copy.deepcopy(item))
            continue
        rows = grouped[item]
        if len(rows) == 1:
            pooled_records.append(copy.deepcopy(rows[0]))
            continue
        pooled_jobs_count += 1
        base = copy.deepcopy(rows[0])

        # Pool state / context numeric fields
        state_dicts = [_record_state(r) for r in rows]
        pooled_state = _average_dict_fields(state_dicts)
        if "state" in base or pooled_state:
            base["state"] = pooled_state

        # Union node_ids if present
        node_union: list[str] = []
        seen_nodes: set[str] = set()
        for r in rows:
            for nid in (r.get("node_ids") or r.get("operator_ids") or []):
                s = str(nid)
                if s not in seen_nodes:
                    seen_nodes.add(s)
                    node_union.append(s)
        if node_union:
            base["node_ids"] = node_union

        # Pool per-candidate features across rows
        cands = _record_candidates(base)
        per_row_cf = [_extract_candidate_features(r) for r in rows]
        pooled_cf: dict[str, dict[str, Any]] = {}
        for cid in cands:
            cid_dicts = [cf[cid] for cf in per_row_cf if cid in cf and isinstance(cf[cid], dict)]
            if cid_dicts:
                pooled_cf[cid] = _average_dict_fields(cid_dicts)

        if isinstance(base.get("candidates"), list) and any(isinstance(c, dict) for c in base["candidates"]):
            new_cands: list[Any] = []
            for c in base["candidates"]:
                if isinstance(c, dict):
                    rid = c.get("id") if "id" in c else c.get("candidate_id")
                    cid = str(rid) if rid is not None else None
                    if cid and cid in pooled_cf:
                        new_cands.append({"id": cid, **pooled_cf[cid]})
                    else:
                        new_cands.append(c)
                else:
                    new_cands.append(c)
            base["candidates"] = new_cands
        if isinstance(base.get("candidate_features"), dict) or (
            pooled_cf and not (isinstance(base.get("candidates"), list) and any(isinstance(c, dict) for c in base["candidates"]))
        ):
            base["candidate_features"] = pooled_cf

        pooled_records.append(base)
    return pooled_records, pooled_jobs_count


def auto_remediate_records(
    records: list[dict[str, Any]],
    guard: ConstraintGuard | None = None,
    *,
    max_false_veto_rate: float = 0.02,
    equivalence_map: dict[str, str] | None = None,
    angle_tolerance_deg: float = 1.0,
) -> tuple[list[dict[str, Any]], ConstraintGuard | None, dict[str, Any]]:
    """Pool correlated job rows, collapse equivalent candidates, and demote >2% false-veto rules."""
    rows_before = len(records)
    pooled, pooled_jobs_count = _pool_job_rows(records)
    collapsed = collapse_equivalent_candidates(
        pooled,
        equivalence_map=equivalence_map,
        angle_tolerance_deg=angle_tolerance_deg,
    )

    demoted_rules: list[str] = []
    clean_guard = guard
    if guard is not None:
        eval_rows = [
            (_record_state(rec), _record_target(rec))
            for rec in collapsed
            if _record_target(rec) is not None
        ]

        def filter_rules(rule_list: list[DeclarativeRule]) -> list[DeclarativeRule]:
            kept: list[DeclarativeRule] = []
            for rule in rule_list:
                if eval_rows:
                    fv = sum(1 for st, tgt in eval_rows if tgt in rule.forbid_actions and rule.matches(st))
                    rate = fv / len(eval_rows)
                else:
                    rate = 0.0
                if rate > float(max_false_veto_rate):
                    demoted_rules.append(rule.name)
                    feat_key = f"rule_{rule.name}_matched"
                    for rec in collapsed:
                        matched = bool(rule.matches(_record_state(rec)))
                        if isinstance(rec.get("state"), dict):
                            rec["state"][feat_key] = matched
                        else:
                            rec["state"] = {**_record_state(rec), feat_key: matched}
                else:
                    kept.append(rule)
            return kept

        kept_rules = filter_rules(list(guard.rules))
        kept_post = filter_rules(list(guard.post_invariants))
        clean_guard = ConstraintGuard(
            rules=kept_rules,
            post_invariants=kept_post,
            post_verifier=guard.post_verifier,
        )

    summary = {
        "rows_before": rows_before,
        "rows_after": len(collapsed),
        "pooled_jobs_count": pooled_jobs_count,
        "equivalences_collapsed": True,
        "demoted_rules": demoted_rules,
    }
    return collapsed, clean_guard, summary


def _load_records(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    payload = json.loads(raw_text)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if "records" in payload and isinstance(payload["records"], list):
            return payload["records"]
        if "cases" in payload and isinstance(payload["cases"], list):
            return payload["cases"]
    raise ValueError(f"unsupported records JSON layout in {path}")


def _run_self_test() -> int:
    clean_records = [
        {
            "case_id": f"c-{i}",
            "group_id": f"g-{i // 2}",
            "job_id": f"job-{i}",
            "candidates": ["HASH_LOCAL", "BROADCAST_READ"],
            "target": "HASH_LOCAL" if i % 2 == 0 else "BROADCAST_READ",
            "state": {"latency_budget_ms": 8.0 + i},
            "input_provenance": {
                "grouping_source": "subgoal_grouper",
                "stripped_human_stages": True,
                "stripped_human_hints": True,
                "upstream_source": "strategy_proposer",
                "eval_join_key": "node_fingerprint",
            },
            "candidate_features": {
                "HASH_LOCAL": {
                    "uncontended_share": 1.0 if i % 2 == 0 else 0.2,
                    "skew_score": 0.0,
                    "contention_count": 0,
                    "headroom_margin": 5.0,
                    "candidate_source": "strategy_proposer",
                },
                "BROADCAST_READ": {
                    "uncontended_share": 0.2 if i % 2 == 0 else 0.9,
                    "skew_score": 90.0,
                    "contention_count": 1 if i % 2 == 0 else 0,
                    "headroom_margin": 3.5,
                    "candidate_source": "strategy_proposer",
                },
            },
        }
        for i in range(6)
    ]
    auditor = CascadePreflightAuditor()
    summary = auditor.audit(clean_records, config={"decision_unit": "job"}, bare_pipeline=True)
    assert summary["passed"] is True

    bad_records = copy.deepcopy(clean_records)
    bad_records[0]["candidate_features"]["HASH_LOCAL"]["candidate_source"] = "human_authored"
    refused = False
    try:
        auditor.audit(bad_records, config={"decision_unit": "job"}, bare_pipeline=True)
    except PreflightRefusalError as exc:
        refused = any(v.code == "CANDIDATE_SOURCE_LEAKAGE" for v in exc.violations)
    assert refused is True
    print("PREFLIGHT SELF-TEST PASS (clean pass + refusal verified)")
    return 0


def _load_predictions(path: Path) -> list[Any] | dict[Any, Any]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    payload = json.loads(raw_text)
    if isinstance(payload, (list, dict)):
        if isinstance(payload, dict) and isinstance(payload.get("predictions"), list):
            return payload["predictions"]
        return payload
    raise ValueError(f"unsupported predictions JSON layout in {path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CascadePreflightAuditor on candidate dataset.")
    parser.add_argument("records_path", nargs="?", help="Path to .jsonl or .json records file")
    parser.add_argument("--config", dest="config_path", help="JSON config path")
    parser.add_argument("--bare-pipeline", action="store_true", help="Enable bare-pipeline leakage checks")
    parser.add_argument("--bare-program", action="store_true", help="Alias for --bare-pipeline")
    parser.add_argument("--write-sanitized", dest="sanitized_path", help="Auto-remediate and write sanitized records")
    parser.add_argument(
        "--report-slices",
        action="store_true",
        help="Print top residual failure and ambiguity slices after preflight passes",
    )
    parser.add_argument(
        "--predictions",
        dest="predictions_path",
        help="Predictions JSON/JSONL path used when --report-slices is enabled",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in preflight self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if not args.records_path:
        parser.error("records_path is required unless --self-test is passed")

    records = _load_records(Path(args.records_path))
    config = json.loads(Path(args.config_path).read_text(encoding="utf-8")) if args.config_path else {}
    predictions = _load_predictions(Path(args.predictions_path)) if args.predictions_path else None
    pre_remediation_records = (
        copy.deepcopy(records) if (args.sanitized_path and args.report_slices) else None
    )

    auditor = CascadePreflightAuditor()
    active_guard = auditor._resolve_guard(None, config)
    if args.sanitized_path:
        records, active_guard, rem_summary = auto_remediate_records(
            records,
            guard=active_guard,
            max_false_veto_rate=auditor.max_false_veto_rate,
            equivalence_map=config.get("equivalence_map"),
            angle_tolerance_deg=auditor.angle_tolerance_deg,
        )
        out_path = Path(args.sanitized_path)
        with atomic_writer(out_path) as stream:
            if out_path.suffix.lower() == ".jsonl":
                for row in records:
                    stream.write(json.dumps(row) + "\n")
            else:
                stream.write(json.dumps(records, indent=2) + "\n")
        print(
            f"SANITIZED WRITTEN: {out_path} "
            f"(rows {rem_summary['rows_before']}->{rem_summary['rows_after']}, "
            f"pooled_jobs={rem_summary['pooled_jobs_count']}, "
            f"demoted_rules={rem_summary['demoted_rules']})"
        )

    try:
        summary = auditor.audit(
            records,
            config=config,
            guard=active_guard,
            bare_pipeline=(args.bare_pipeline or args.bare_program),
        )
    except PreflightRefusalError as exc:
        print(exc.format_report(), file=sys.stderr)
        return 1

    print("PREFLIGHT PASS")
    print(f"  cases                          : {summary['cases']}")
    print(f"  groups                         : {summary['groups']}")
    print(f"  jobs                           : {summary['jobs']}")
    print(f"  per_candidate_varying_features : {summary['per_candidate_varying_features']}")
    print(f"  max_guard_false_veto_rate      : {summary['max_guard_false_veto_rate']:.4f}")
    if args.report_slices:
        slice_records = records
        if (
            pre_remediation_records is not None
            and isinstance(predictions, list)
            and len(predictions) == len(pre_remediation_records)
            and len(records) != len(pre_remediation_records)
        ):
            slice_records = pre_remediation_records
        slices = auditor.mine_failure_slices(slice_records, predictions=predictions, top_k=5)
        print("RESIDUAL FAILURE & AMBIGUITY SLICES")
        print(format_table(slices))
    return 0


if __name__ == "__main__":
    with safe_stdio():
        raise SystemExit(main())
