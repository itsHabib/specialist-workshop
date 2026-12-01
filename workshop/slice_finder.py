"""Residual failure & ambiguity slice miner with state-aliasing diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence


_RESERVED_HIGH_CARDINALITY_MIN = 12


def _is_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _is_nonfinite_float(val: Any) -> bool:
    return isinstance(val, float) and not math.isfinite(val)


def _freeze_value(val: Any) -> Any:
    """Recursively convert nested containers into deterministic hashable tuples."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return tuple(
            (str(k), _freeze_value(v))
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        )
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_value(v) for v in val)
    if isinstance(val, (set, frozenset)):
        return tuple(sorted((_freeze_value(v) for v in val), key=repr))
    return repr(val)


def _midpoint(low: float, high: float) -> float:
    """Compute exact midpoint matching decision_workshop.tree._midpoint."""
    try:
        middle = low / 2.0 + high / 2.0
    except OverflowError:
        return float(low)
    return middle if low <= middle < high else float(low)


def _format_num(val: float) -> str:
    if abs(val) < 1e6:
        rounded = round(float(val), 4)
        if rounded == int(rounded):
            return str(int(rounded))
        return f"{rounded:g}"
    return f"{float(val):.4g}"


def _format_clause(clause: dict[str, Any]) -> str:
    feat = clause["feature"]
    op = clause["op"]
    val = clause["value"]
    if op in ("<=", ">"):
        return f"{feat} {op} {_format_num(float(val))}"
    if isinstance(val, bool):
        return f"{feat} {op} {val}"
    return f"{feat} {op} {val!r}"


def _record_state(rec: dict[str, Any]) -> dict[str, Any]:
    st = rec.get("state")
    if st is None:
        st = rec.get("context")
    return dict(st) if isinstance(st, dict) else {}


def _record_group(rec: dict[str, Any], idx: int) -> str:
    for key in ("group_id", "family_id", "group"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val)
    return f"group-{idx}"


def _record_target(rec: dict[str, Any]) -> str | None:
    for key in ("target", "shipped_choice", "best_action"):
        val = rec.get(key)
        if val is not None:
            return str(val)
    expected = rec.get("expected")
    if isinstance(expected, dict) and expected.get("action") is not None:
        return str(expected["action"])
    return None


def _record_candidates(rec: dict[str, Any]) -> list[str]:
    raw = rec.get("candidates")
    if raw is None:
        raw = rec.get("legal_actions")
    if not raw:
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            cid = item.get("id") if "id" in item else item.get("candidate_id")
            out.append(str(cid if cid is not None else item))
        else:
            out.append(str(item))
    return out


def _normalized_shannon_entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0 or len(counts) <= 1:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    max_h = math.log2(len(counts))
    return float(max(0.0, min(1.0, h / max_h))) if max_h > 0 else 0.0


def _candidate_score_summary(rec: dict[str, Any], candidates: list[str]) -> dict[str, float]:
    scores: list[float] = []
    raw_scores = rec.get("candidate_scores") or rec.get("candidate_probs") or rec.get("scores")
    if isinstance(raw_scores, dict) and candidates:
        vals = [raw_scores.get(c) for c in candidates]
        if all(_is_number(v) for v in vals):
            scores = [float(v) for v in vals]
    if not scores:
        cf = rec.get("candidate_features")
        if isinstance(cf, dict) and candidates:
            for key in ("prob", "score", "logit", "prior_score"):
                vals = [
                    cf.get(c, {}).get(key) if isinstance(cf.get(c), dict) else None
                    for c in candidates
                ]
                if all(_is_number(v) for v in vals):
                    scores = [float(v) for v in vals]
                    break
    if not scores and isinstance(rec.get("candidates"), list):
        inline_dicts = [c for c in rec["candidates"] if isinstance(c, dict)]
        if len(inline_dicts) == len(candidates) and len(candidates) >= 2:
            for key in ("prob", "score", "logit"):
                vals = [c.get(key) for c in inline_dicts]
                if all(_is_number(v) for v in vals):
                    scores = [float(v) for v in vals]
                    break

    if len(scores) < 2:
        return {}

    total = sum(scores)
    if all(0.0 <= s <= 1.0 for s in scores) and abs(total - 1.0) <= 1e-3 and total > 0.0:
        probs = [s / total for s in scores]
    else:
        max_s = max(scores)
        exps = [math.exp(max(-50.0, min(50.0, s - max_s))) for s in scores]
        exp_sum = sum(exps)
        probs = [e / exp_sum for e in exps]

    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    max_h = math.log2(len(probs))
    norm_entropy = float(max(0.0, min(1.0, h / max_h))) if max_h > 0 else 0.0
    sorted_p = sorted(probs, reverse=True)
    margin = float(sorted_p[0] - sorted_p[1])
    return {
        "candidate_score_entropy": norm_entropy,
        "top2_score_margin": margin,
    }


def _resolve_prediction_item(
    rec: dict[str, Any],
    idx: int,
    predictions: Sequence[Any] | dict[Any, Any] | None,
) -> tuple[str | None, bool | None]:
    pred_action: str | None = None
    verified_passed: bool | None = None

    if predictions is not None:
        item = None
        if isinstance(predictions, dict):
            cid = rec.get("case_id")
            if cid is not None and str(cid) in predictions:
                item = predictions[str(cid)]
            elif idx in predictions:
                item = predictions[idx]
            elif str(idx) in predictions:
                item = predictions[str(idx)]
        elif idx < len(predictions):
            item = predictions[idx]

        if isinstance(item, str):
            pred_action = item
        elif isinstance(item, dict):
            for key in ("action", "predicted", "prediction", "choice"):
                if item.get(key) is not None:
                    pred_action = str(item[key])
                    break
            for pkey in ("verified_passed", "passed"):
                if pkey in item and item[pkey] is not None:
                    verified_passed = bool(item[pkey])
                    break

    if pred_action is None:
        for key in ("predicted", "prediction", "incumbent_choice", "model_prediction"):
            if rec.get(key) is not None:
                pred_action = str(rec[key])
                break

    if verified_passed is None:
        for pkey in ("verified_passed", "passed"):
            if pkey in rec and rec[pkey] is not None:
                verified_passed = bool(rec[pkey])
                break

    return pred_action, verified_passed


def _matches_clause(feat_val: Any, op: str, threshold: Any) -> bool:
    if feat_val is None:
        return False
    if op == "<=":
        return _is_number(feat_val) and float(feat_val) <= float(threshold)
    if op == ">":
        return _is_number(feat_val) and float(feat_val) > float(threshold)
    if op == "==":
        return feat_val == threshold
    if op == "!=":
        return feat_val != threshold
    raise ValueError(f"unsupported clause operator: {op!r}")


@dataclass
class FailureSlice:
    """Interpretable failure or ambiguity slice discovered from cascade records."""

    predicate: str
    clauses: list[dict[str, Any]]
    support: int
    support_rate: float
    groups_affected: int
    slice_error_rate: float
    overall_error_rate: float
    lift_vs_overall: float
    excess_errors: float
    target_entropy: float
    aliasing_warning: bool
    recommended_action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FailureSlice":
        return cls(
            predicate=str(payload["predicate"]),
            clauses=[dict(c) for c in payload.get("clauses", [])],
            support=int(payload["support"]),
            support_rate=float(payload["support_rate"]),
            groups_affected=int(payload["groups_affected"]),
            slice_error_rate=float(payload["slice_error_rate"]),
            overall_error_rate=float(payload["overall_error_rate"]),
            lift_vs_overall=float(payload["lift_vs_overall"]),
            excess_errors=float(payload["excess_errors"]),
            target_entropy=float(payload["target_entropy"]),
            aliasing_warning=bool(payload["aliasing_warning"]),
            recommended_action=str(payload["recommended_action"]),
        )


def format_table(slices: Sequence[FailureSlice]) -> str:
    """Render a concise ASCII report card for discovered failure slices."""
    if not slices:
        return (
            "No residual failure slices met support/group/lift criteria "
            "(dataset has zero errors or errors are uniformly distributed)."
        )

    headers = [
        "Rank",
        "Slice Predicate",
        "Support",
        "Groups",
        "ErrRate",
        "Lift",
        "ExcessErr",
        "Entropy",
        "Aliasing",
        "Recommended Action",
    ]
    rows: list[list[str]] = []
    for idx, sl in enumerate(slices, start=1):
        rows.append(
            [
                str(idx),
                sl.predicate,
                f"{sl.support} ({sl.support_rate:.1%})",
                str(sl.groups_affected),
                f"{sl.slice_error_rate:.1%}",
                f"{sl.lift_vs_overall:.2f}x",
                f"{sl.excess_errors:.2f}",
                f"{sl.target_entropy:.2f}",
                "YES" if sl.aliasing_warning else "no",
                sl.recommended_action,
            ]
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for j, cell in enumerate(row):
            widths[j] = max(widths[j], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        return " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells))

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    for row in rows:
        lines.append(_fmt_row(row))
    return "\n".join(lines)


class ResidualFailureSliceMiner:
    """Shallow decision-tree residual failure & ambiguity slice miner with aliasing detection."""

    def __init__(
        self,
        *,
        max_depth: int = 3,
        min_support: int = 5,
        min_groups_affected: int = 2,
        min_error_lift: float = 1.25,
        high_entropy_threshold: float = 0.65,
    ) -> None:
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        if min_support < 1:
            raise ValueError(f"min_support must be >= 1, got {min_support}")
        if min_groups_affected < 1:
            raise ValueError(f"min_groups_affected must be >= 1, got {min_groups_affected}")
        if min_error_lift < 1.0:
            raise ValueError(f"min_error_lift must be >= 1.0, got {min_error_lift}")
        self.max_depth = int(max_depth)
        self.min_support = int(min_support)
        self.min_groups_affected = int(min_groups_affected)
        self.min_error_lift = float(min_error_lift)
        self.high_entropy_threshold = float(high_entropy_threshold)

    @staticmethod
    def format_table(slices: Sequence[FailureSlice]) -> str:
        return format_table(slices)

    def _prepare_rows(
        self,
        records: Sequence[dict[str, Any]],
        predictions: Sequence[Any] | dict[Any, Any] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        prepared: list[dict[str, Any]] = []
        raw_features: dict[str, list[Any]] = defaultdict(list)

        for idx, rec in enumerate(records):
            state = _record_state(rec)
            cands = _record_candidates(rec)
            cand_summary = _candidate_score_summary(rec, cands)
            features = {**cand_summary, **state}
            if cands and "candidate_count" not in features:
                features["candidate_count"] = len(cands)

            for k, v in features.items():
                if v is not None and not _is_nonfinite_float(v):
                    raw_features[k].append(v)

            pred_action, verified_passed = _resolve_prediction_item(rec, idx, predictions)
            target = _record_target(rec)
            valid_targets_raw = rec.get("valid_targets") or rec.get("acceptable_targets")
            valid_targets = {str(x) for x in valid_targets_raw} if valid_targets_raw else set()

            if pred_action is not None and (target is not None or valid_targets):
                if valid_targets:
                    is_error = 0 if pred_action in valid_targets else 1
                else:
                    is_error = 0 if pred_action == target else 1
                error_source = "label"
            elif verified_passed is not None:
                is_error = 0 if verified_passed else 1
                error_source = "verified"
            elif "candidate_score_entropy" in features:
                is_error = 1 if float(features["candidate_score_entropy"]) >= self.high_entropy_threshold else 0
                error_source = "entropy"
            else:
                is_error = 0
                error_source = "none"

            verified_tie = bool(
                rec.get("verified_tie")
                or rec.get("multi_valid")
                or len(valid_targets) >= 2
            )

            prepared.append(
                {
                    "idx": idx,
                    "group_id": _record_group(rec, idx),
                    "features": features,
                    "state": state,
                    "target": target,
                    "is_error": is_error,
                    "error_source": error_source,
                    "verified_tie": verified_tie,
                }
            )

        uses_entropy_target = any(r["error_source"] == "entropy" for r in prepared) and not any(
            r["error_source"] in ("label", "verified") for r in prepared
        )
        excluded_split_feats = {"candidate_score_entropy", "top2_score_margin"} if uses_entropy_target else set()

        feature_types: dict[str, str] = {}
        n_rows = len(prepared)
        for feat, vals in sorted(raw_features.items()):
            if feat in excluded_split_feats:
                continue
            if not vals:
                continue
            if all(isinstance(v, bool) for v in vals):
                if len(set(vals)) >= 2:
                    feature_types[feat] = "boolean"
            elif all(_is_number(v) for v in vals):
                fvals = [float(v) for v in vals]
                if max(fvals) - min(fvals) > 1e-12:
                    feature_types[feat] = "number"
            elif all(isinstance(v, str) for v in vals):
                distinct = len(set(vals))
                if 2 <= distinct and not (
                    distinct > _RESERVED_HIGH_CARDINALITY_MIN and distinct * 2 > n_rows
                ):
                    feature_types[feat] = "category"

        return prepared, feature_types

    @staticmethod
    def _best_splits_in_subset(
        subset: list[dict[str, Any]],
        feature_types: dict[str, str],
        min_leaf: int,
    ) -> list[tuple[float, str, str, Any, str, Any]]:
        """Return scored candidate splits sorted by Gini/variance reduction descending."""
        n = len(subset)
        if n < 2 * min_leaf:
            return []
        total_err = sum(r["is_error"] for r in subset)
        if total_err == 0 or total_err == n:
            return []
        parent_score = (total_err * total_err + (n - total_err) * (n - total_err)) / n

        scored: list[tuple[float, str, str, Any, str, Any]] = []
        for feat, kind in sorted(feature_types.items()):
            present = [
                r
                for r in subset
                if feat in r["features"]
                and r["features"][feat] is not None
                and not _is_nonfinite_float(r["features"][feat])
                and (kind != "number" or _is_number(r["features"][feat]))
            ]
            if len(present) < 2 * min_leaf:
                continue
            p_n = len(present)
            p_err = sum(r["is_error"] for r in present)
            if p_err == 0 or p_err == p_n:
                continue
            present_parent_score = (p_err * p_err + (p_n - p_err) * (p_n - p_err)) / p_n

            if kind == "number":
                ordered = sorted((float(r["features"][feat]), r["is_error"]) for r in present)
                left_err = 0
                for idx in range(p_n - min_leaf):
                    val, err = ordered[idx]
                    left_err += err
                    left_n = idx + 1
                    next_val = ordered[left_n][0]
                    if left_n >= min_leaf and val != next_val:
                        right_n = p_n - left_n
                        right_err = p_err - left_err
                        left_sq = left_err * left_err + (left_n - left_err) * (left_n - left_err)
                        right_sq = right_err * right_err + (right_n - right_err) * (right_n - right_err)
                        raw_gain = (left_sq / left_n + right_sq / right_n) - present_parent_score
                        gain = (p_n / n) * raw_gain
                        thresh = _midpoint(val, next_val)
                        scored.append((gain, feat, "<=", thresh, ">", thresh))
            else:
                groups: dict[Any, list[int]] = defaultdict(lambda: [0, 0])
                for r in present:
                    v = _freeze_value(r["features"][feat])
                    groups[v][0] += 1
                    groups[v][1] += r["is_error"]
                for val, (left_n, left_err) in sorted(groups.items(), key=lambda kv: str(kv[0])):
                    right_n = p_n - left_n
                    if min(left_n, right_n) < min_leaf:
                        continue
                    right_err = p_err - left_err
                    left_sq = left_err * left_err + (left_n - left_err) * (left_n - left_err)
                    right_sq = right_err * right_err + (right_n - right_err) * (right_n - right_err)
                    raw_gain = (left_sq / left_n + right_sq / right_n) - present_parent_score
                    gain = (p_n / n) * raw_gain
                    scored.append((gain, feat, "==", val, "!=", val))

        scored.sort(key=lambda item: (-item[0], item[1], str(item[3])))
        return scored

    def _collect_tree_conjunctions(
        self,
        rows: list[dict[str, Any]],
        feature_types: dict[str, str],
    ) -> list[list[dict[str, Any]]]:
        """Grow shallow Gini-reduction tree and collect candidate conjunctions (depth 1..max_depth)."""
        min_leaf = max(1, self.min_support)
        conjunctions: list[list[dict[str, Any]]] = []

        def grow(subset: list[dict[str, Any]], path: list[dict[str, Any]], depth: int) -> None:
            if depth > 0:
                conjunctions.append(list(path))
            if depth >= self.max_depth or len(subset) < 2 * min_leaf:
                return
            splits = self._best_splits_in_subset(subset, feature_types, min_leaf)
            if not splits or splits[0][0] <= 1e-12:
                return
            _, feat, op_left, val_left, op_right, val_right = splits[0]
            left = [r for r in subset if _matches_clause(r["features"].get(feat), op_left, val_left)]
            right = [r for r in subset if _matches_clause(r["features"].get(feat), op_right, val_right)]
            if left and right:
                grow(left, path + [{"feature": feat, "op": op_left, "value": val_left}], depth + 1)
                grow(right, path + [{"feature": feat, "op": op_right, "value": val_right}], depth + 1)

        grow(rows, [], 0)

        # Also inspect per-feature/per-category root atoms + 1-ply conditional splits inside each atom
        # so multi-feature interaction regimes (e.g. region == X AND fanout > Y) are never masked by
        # another global failure mode or a 1-group outlier.
        root_splits = self._best_splits_in_subset(rows, feature_types, min_leaf)
        top_atoms: list[dict[str, Any]] = []
        seen_atoms: set[tuple[str, str, str]] = set()
        per_feat_counts: dict[str, int] = defaultdict(int)
        for gain, feat, op_l, val_l, op_r, val_r in root_splits:
            if gain <= 1e-12:
                continue
            kind = feature_types.get(feat)
            limit = 6 if kind == "category" else 2
            if per_feat_counts[feat] >= limit:
                continue
            per_feat_counts[feat] += 1
            for op, val in ((op_l, val_l), (op_r, val_r)):
                sig = (feat, op, repr(val))
                if sig not in seen_atoms:
                    seen_atoms.add(sig)
                    clause = {"feature": feat, "op": op, "value": val}
                    top_atoms.append(clause)
                    conjunctions.append([clause])

        for atom in top_atoms:
            if atom["op"] == "!=":
                continue
            sub1 = self._matching_rows(rows, [atom])
            if len(sub1) < max(self.min_support, 2 * min_leaf):
                continue
            sub_splits = self._best_splits_in_subset(sub1, feature_types, min_leaf)
            for gain2, feat2, op2_l, val2_l, op2_r, val2_r in sub_splits[:3]:
                if gain2 <= 1e-12:
                    continue
                for op2, val2 in ((op2_l, val2_l), (op2_r, val2_r)):
                    conjunctions.append([atom, {"feature": feat2, "op": op2, "value": val2}])
                    # One more ply when max_depth >= 3
                    if self.max_depth >= 3 and op2 != "!=":
                        sub2 = self._matching_rows(sub1, [{"feature": feat2, "op": op2, "value": val2}])
                        if len(sub2) >= max(self.min_support, 2 * min_leaf):
                            sub2_splits = self._best_splits_in_subset(sub2, feature_types, min_leaf)
                            for gain3, feat3, op3_l, val3_l, op3_r, val3_r in sub2_splits[:2]:
                                if gain3 <= 1e-12:
                                    continue
                                for op3, val3 in ((op3_l, val3_l), (op3_r, val3_r)):
                                    conjunctions.append(
                                        [
                                            atom,
                                            {"feature": feat2, "op": op2, "value": val2},
                                            {"feature": feat3, "op": op3, "value": val3},
                                        ]
                                    )

        return conjunctions

    @staticmethod
    def _matching_rows(
        rows: list[dict[str, Any]],
        clauses: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        matched = rows
        for cl in clauses:
            feat = cl["feature"]
            op = cl["op"]
            val = cl["value"]
            matched = [r for r in matched if _matches_clause(r["features"].get(feat), op, val)]
            if not matched:
                break
        return matched

    def _compute_aliasing_and_action(
        self,
        slice_rows: list[dict[str, Any]],
        clauses: list[dict[str, Any]],
        all_rows: list[dict[str, Any]],
        feature_types: dict[str, str],
    ) -> tuple[float, bool, str]:
        target_counts = Counter(r["target"] for r in slice_rows if r["target"] is not None)
        target_entropy = _normalized_shannon_entropy(target_counts)

        verified_tie_rate = sum(1 for r in slice_rows if r["verified_tie"]) / len(slice_rows)
        if verified_tie_rate >= 0.30:
            return target_entropy, False, "calibrate_conformal_multi_choice"

        # Exclude features fixed via '==' in the slice predicate when measuring intra-slice dispersion
        fixed_feats = {cl["feature"] for cl in clauses if cl["op"] == "=="}
        state_keys = sorted({k for r in all_rows for k in r["state"].keys()})
        active_keys = [k for k in state_keys if k not in fixed_feats]
        if not active_keys:
            active_keys = state_keys

        global_stds: dict[str, float] = {}
        for k in active_keys:
            if feature_types.get(k) == "number":
                g_vals = [float(r["state"][k]) for r in all_rows if _is_number(r["state"].get(k))]
                if len(g_vals) >= 2:
                    mean_g = sum(g_vals) / len(g_vals)
                    var_g = sum((x - mean_g) ** 2 for x in g_vals) / len(g_vals)
                    global_stds[k] = math.sqrt(max(0.0, var_g))

        dispersions: list[float] = []
        for k in active_keys:
            kind = feature_types.get(k)
            if kind == "number" and k in global_stds and global_stds[k] > 1e-9:
                s_vals = [float(r["state"][k]) for r in slice_rows if _is_number(r["state"].get(k))]
                if len(s_vals) >= 2:
                    mean_s = sum(s_vals) / len(s_vals)
                    var_s = sum((x - mean_s) ** 2 for x in s_vals) / len(s_vals)
                    dispersions.append(min(1.0, math.sqrt(max(0.0, var_s)) / global_stds[k]))
                else:
                    dispersions.append(0.0)
            elif kind in ("boolean", "category"):
                c_vals = Counter(
                    _freeze_value(r["state"][k])
                    for r in slice_rows
                    if k in r["state"] and r["state"][k] is not None and not _is_nonfinite_float(r["state"][k])
                )
                if c_vals:
                    total_c = sum(c_vals.values())
                    dispersions.append(1.0 - max(c_vals.values()) / total_c)

        feature_dispersion = (sum(dispersions) / len(dispersions)) if dispersions else 0.0

        # Near-identical state vector collision check
        buckets: dict[tuple[Any, ...], list[str]] = defaultdict(list)
        for r in slice_rows:
            if r["target"] is None:
                continue
            sig_parts: list[Any] = []
            for k in active_keys:
                val = r["state"].get(k)
                if _is_number(val) and k in global_stds and global_stds[k] > 1e-9:
                    sig_parts.append(round(float(val) / global_stds[k], 1))
                elif _is_number(val):
                    sig_parts.append(round(float(val), 2))
                else:
                    sig_parts.append(_freeze_value(val))
            buckets[tuple(sig_parts)].append(r["target"])

        colliding_rows = sum(len(tgts) for tgts in buckets.values() if len(set(tgts)) >= 2)
        collision_rate = colliding_rows / len(slice_rows)

        aliasing_warning = bool(
            target_entropy >= 0.50 and (feature_dispersion <= 0.35 or collision_rate > 0.0)
        )
        recommended_action = (
            "extract_missing_feature"
            if aliasing_warning
            else "expand_specialist_training_coverage"
        )
        return target_entropy, aliasing_warning, recommended_action

    def mine(
        self,
        records: Sequence[dict[str, Any]],
        *,
        predictions: Sequence[Any] | dict[Any, Any] | None = None,
        top_k: int = 5,
    ) -> list[FailureSlice]:
        """Discover top-K interpretable failure/ambiguity slices passing support, group, and lift gates."""
        if not records:
            return []

        rows, feature_types = self._prepare_rows(records, predictions)
        n_total = len(rows)
        total_errors = sum(r["is_error"] for r in rows)
        if total_errors == 0 or not feature_types:
            return []

        overall_error_rate = total_errors / n_total
        raw_conjunctions = self._collect_tree_conjunctions(rows, feature_types)

        def _passes_gates(matched: list[dict[str, Any]]) -> tuple[bool, float, int, float]:
            support = len(matched)
            if support < self.min_support:
                return False, 0.0, 0, 0.0
            groups_affected = len({r["group_id"] for r in matched})
            if groups_affected < self.min_groups_affected:
                return False, 0.0, groups_affected, 0.0
            err_rate = sum(r["is_error"] for r in matched) / support
            lift = err_rate / overall_error_rate if overall_error_rate > 0.0 else 0.0
            if err_rate + 1e-12 < overall_error_rate * self.min_error_lift:
                return False, err_rate, groups_affected, lift
            return True, err_rate, groups_affected, lift

        # Simplify redundant prefix clauses and score valid candidate slices
        candidates: list[tuple[frozenset[int], list[dict[str, Any]], list[dict[str, Any]], float, int, float]] = []
        seen_predicates: set[str] = set()

        for raw_clauses in raw_conjunctions:
            clauses = list(raw_clauses)
            matched = self._matching_rows(rows, clauses)
            ok, err_rate, groups_aff, lift = _passes_gates(matched)
            if not ok:
                continue

            # Greedily drop any clause that does not materially improve slice_error_rate
            changed = True
            while changed and len(clauses) > 1:
                changed = False
                for drop_idx in range(len(clauses)):
                    trial_clauses = [c for k, c in enumerate(clauses) if k != drop_idx]
                    trial_matched = self._matching_rows(rows, trial_clauses)
                    t_ok, t_err, t_groups, t_lift = _passes_gates(trial_matched)
                    if t_ok and t_err + 0.02 >= err_rate:
                        clauses = trial_clauses
                        matched = trial_matched
                        err_rate = t_err
                        groups_aff = t_groups
                        lift = t_lift
                        changed = True
                        break

            # Canonicalize clause ordering for stable predicates
            clauses = sorted(clauses, key=lambda c: (c["feature"], c["op"], str(c["value"])))
            pred_str = " AND ".join(_format_clause(c) for c in clauses)
            if pred_str in seen_predicates:
                continue
            seen_predicates.add(pred_str)
            row_ids = frozenset(r["idx"] for r in matched)
            candidates.append((row_ids, clauses, matched, err_rate, groups_aff, lift))

        if not candidates:
            return []

        # Deduplicate nested redundant slices:
        # keep a child over its parent only when child slice_error_rate improves meaningfully (+0.05).
        candidates.sort(
            key=lambda c: (
                -len(c[0]),
                len(c[1]),
                sum(1 for cl in c[1] if cl["op"] == "!="),
                -c[3],
            )
        )
        kept: list[tuple[frozenset[int], list[dict[str, Any]], list[dict[str, Any]], float, int, float]] = []
        for cand in candidates:
            c_ids, c_clauses, _, c_err, _, _ = cand
            dominated = False
            for parent in kept:
                p_ids, p_clauses, _, p_err, _, _ = parent
                if c_ids == p_ids:
                    if len(c_clauses) >= len(p_clauses):
                        dominated = True
                        break
                elif c_ids.issubset(p_ids):
                    if c_err < p_err + 0.05:
                        dominated = True
                        break
                elif p_ids.issubset(c_ids):
                    if p_err >= c_err + 0.05:
                        dominated = True
                        break
                else:
                    inter = len(c_ids & p_ids)
                    union = len(c_ids | p_ids)
                    if union > 0 and (inter / union) >= 0.90:
                        if not (
                            c_err >= p_err + 0.05
                            or (abs(c_err - p_err) < 0.02 and len(c_clauses) < len(p_clauses))
                        ):
                            dominated = True
                            break
            if dominated:
                continue

            new_kept: list[Any] = []
            for parent in kept:
                p_ids, p_clauses, _, p_err, _, _ = parent
                if c_ids == p_ids and len(c_clauses) < len(p_clauses):
                    continue
                if c_ids.issubset(p_ids) and c_err >= p_err + 0.05:
                    continue
                if p_ids.issubset(c_ids) and p_err < c_err + 0.05:
                    continue
                inter = len(c_ids & p_ids)
                union = len(c_ids | p_ids)
                if union > 0 and (inter / union) >= 0.90:
                    if c_err >= p_err + 0.05 or (abs(c_err - p_err) < 0.02 and len(c_clauses) < len(p_clauses)):
                        continue
                new_kept.append(parent)
            new_kept.append(cand)
            kept = new_kept

        slices: list[FailureSlice] = []
        for row_ids, clauses, matched, err_rate, groups_aff, lift in kept:
            support = len(matched)
            excess_errors = support * (err_rate - overall_error_rate)
            target_entropy, aliasing_warning, rec_action = self._compute_aliasing_and_action(
                matched, clauses, rows, feature_types
            )
            slices.append(
                FailureSlice(
                    predicate=" AND ".join(_format_clause(c) for c in clauses),
                    clauses=clauses,
                    support=support,
                    support_rate=support / n_total,
                    groups_affected=groups_aff,
                    slice_error_rate=err_rate,
                    overall_error_rate=overall_error_rate,
                    lift_vs_overall=lift,
                    excess_errors=excess_errors,
                    target_entropy=target_entropy,
                    aliasing_warning=aliasing_warning,
                    recommended_action=rec_action,
                )
            )

        slices.sort(
            key=lambda s: (-s.excess_errors, -s.slice_error_rate, len(s.clauses), s.predicate)
        )
        return slices[: max(1, int(top_k))]
