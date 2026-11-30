"""Residual quota/concurrency ranking, transient jitter filtering, and resource equivalence scoring."""

from __future__ import annotations

from collections import defaultdict
import itertools
import math
from typing import Any, Sequence

import numpy as np

from decision_workshop.tree import fit as fit_decision_tree
from decision_workshop.tree import predict_counts as predict_tree_counts

RESIDUAL_CLASSES: tuple[str, ...] = (
    "KEEP_DEFAULT",
    "STEP_DOWN_CONCURRENCY",
    "EXPAND_MEMORY_QUOTA",
)

RESIDUAL_FEATURE_NAMES: tuple[str, ...] = (
    "primary_threads",
    "structural_skew_floor",
    "threads_to_floor_ratio",
    "required_memory_mb",
    "primary_memory_mb",
    "memory_to_quota_ratio",
    "fanout_factor",
)


def effective_structural_floor(
    jitter_samples: Sequence[float] | None,
    *,
    min_structural_floor: float = 0.6,
) -> float | None:
    """Filter transient sub-threshold telemetry jitter spikes (< 0.6) and return tightest structural floor."""
    if not jitter_samples:
        return None
    structural = [
        float(r)
        for r in jitter_samples
        if not isinstance(r, bool)
        and math.isfinite(float(r))
        and float(r) >= float(min_structural_floor)
    ]
    if not structural:
        return None
    return min(structural)


def extract_residual_features(
    sample: dict[str, Any],
    *,
    min_structural_floor: float = 0.6,
) -> dict[str, float]:
    """Compute relative invariant features for residual secondary-stage resource sizing."""
    primary = sample.get("primary_resource") or {}
    profile = sample.get("workload_profile") or sample.get("stage_profile") or sample

    primary_threads = float(
        sample.get("primary_threads")
        if sample.get("primary_threads") is not None
        else primary.get("worker_threads", 10.0)
    )
    primary_memory_mb = float(
        sample.get("primary_memory_mb")
        if sample.get("primary_memory_mb") is not None
        else primary.get("memory_quota_mb", 30.0)
    )
    required_memory_mb = float(profile.get("required_memory_mb", sample.get("required_memory_mb", 10.0)))
    fanout_factor = float(profile.get("fanout_factor", sample.get("fanout_factor", required_memory_mb)))

    jitter_samples = profile.get("skew_jitter_samples")
    if jitter_samples is None:
        jitter_samples = sample.get("skew_jitter_samples")

    if jitter_samples is not None:
        eff_floor = effective_structural_floor(
            jitter_samples, min_structural_floor=min_structural_floor
        )
    else:
        raw_sf = profile.get("structural_skew_floor", sample.get("structural_skew_floor"))
        eff_floor = float(raw_sf) if raw_sf is not None and float(raw_sf) >= min_structural_floor else None

    structural_floor = float(eff_floor) if eff_floor is not None else 99.0
    t_to_floor = primary_threads / (2.0 * structural_floor) if eff_floor is not None else 0.0
    mem_ratio = required_memory_mb / max(primary_memory_mb, 1e-6)

    return {
        "primary_threads": primary_threads,
        "structural_skew_floor": structural_floor,
        "threads_to_floor_ratio": t_to_floor,
        "required_memory_mb": required_memory_mb,
        "primary_memory_mb": primary_memory_mb,
        "memory_to_quota_ratio": mem_ratio,
        "fanout_factor": fanout_factor,
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class ResidualDeltaRanker:
    """Predict structured concurrency/quota residual adjustments relative to an upstream allocation."""

    def __init__(
        self,
        *,
        min_structural_floor: float = 0.6,
        max_depth: int = 4,
        min_leaf: int = 2,
        min_tree_support: int = 2,
        min_tree_margin: float = 0.25,
        l2_reg: float = 0.05,
        epochs: int = 250,
        lr: float = 0.25,
        seed: int = 29,
    ) -> None:
        self.min_structural_floor = float(min_structural_floor)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.min_tree_support = int(min_tree_support)
        self.min_tree_margin = float(min_tree_margin)
        self.l2_reg = float(l2_reg)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)

        self.labels: list[str] = list(RESIDUAL_CLASSES)
        self.tree: dict[str, Any] | None = None
        self.means: list[float] | None = None
        self.stds: list[float] | None = None
        self.weights: list[list[float]] | None = None
        self.bias: list[float] | None = None

    def fit(self, samples: Sequence[dict[str, Any]]) -> "ResidualDeltaRanker":
        if not samples:
            raise ValueError("samples must be non-empty")

        tree_rows: list[dict[str, Any]] = []
        x_rows: list[list[float]] = []
        y_indices: list[int] = []
        label_to_idx = {lbl: i for i, lbl in enumerate(self.labels)}

        for sample in samples:
            target = sample.get("delta_class") or sample.get("target")
            if target not in label_to_idx:
                raise ValueError(f"unsupported residual delta target: {target!r}")
            feats = extract_residual_features(
                sample, min_structural_floor=self.min_structural_floor
            )
            tree_rows.append({"state": feats, "target": str(target)})
            x_rows.append([feats[name] for name in RESIDUAL_FEATURE_NAMES])
            y_indices.append(label_to_idx[str(target)])

        feature_schema = {name: "number" for name in RESIDUAL_FEATURE_NAMES}
        self.tree = fit_decision_tree(
            feature_schema,
            tree_rows,
            self.labels,
            max_depth=self.max_depth,
            min_leaf=self.min_leaf,
            balanced_ties=True,
        )

        # Fit regularized multinomial linear fallback in numpy
        x_arr = np.asarray(x_rows, dtype=np.float64)
        mean_arr = x_arr.mean(axis=0)
        std_arr = x_arr.std(axis=0)
        std_arr = np.where(std_arr >= 1e-8, std_arr, 1.0)
        x_norm = (x_arr - mean_arr) / std_arr

        n_samples, n_feats = x_norm.shape
        n_classes = len(self.labels)
        y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
        for i, cls_idx in enumerate(y_indices):
            y_onehot[i, cls_idx] = 1.0

        rng = np.random.default_rng(self.seed)
        w = rng.normal(0.0, 0.01, size=(n_feats, n_classes))
        b = np.zeros(n_classes, dtype=np.float64)

        for _ in range(self.epochs):
            logits = x_norm @ w + b
            probs = _softmax(logits)
            diff = (probs - y_onehot) / n_samples
            grad_w = x_norm.T @ diff + self.l2_reg * w
            grad_b = diff.sum(axis=0)
            w -= self.lr * grad_w
            b -= self.lr * grad_b

        self.means = [float(v) for v in mean_arr]
        self.stds = [float(v) for v in std_arr]
        self.weights = [[float(c) for c in row] for row in w]
        self.bias = [float(v) for v in b]
        return self

    def _predict_linear_probs(self, feats: dict[str, float]) -> dict[str, float]:
        if self.weights is None or self.bias is None or self.means is None or self.stds is None:
            if feats["memory_to_quota_ratio"] > 1.0 + 1e-6:
                return {"KEEP_DEFAULT": 0.05, "STEP_DOWN_CONCURRENCY": 0.05, "EXPAND_MEMORY_QUOTA": 0.90}
            if feats["threads_to_floor_ratio"] > 1.0 + 1e-6:
                return {"KEEP_DEFAULT": 0.05, "STEP_DOWN_CONCURRENCY": 0.90, "EXPAND_MEMORY_QUOTA": 0.05}
            return {"KEEP_DEFAULT": 0.90, "STEP_DOWN_CONCURRENCY": 0.05, "EXPAND_MEMORY_QUOTA": 0.05}

        x = np.asarray(
            [(feats[name] - self.means[i]) / self.stds[i] for i, name in enumerate(RESIDUAL_FEATURE_NAMES)],
            dtype=np.float64,
        )
        w = np.asarray(self.weights, dtype=np.float64)
        b = np.asarray(self.bias, dtype=np.float64)
        probs = _softmax((x @ w + b).reshape(1, -1))[0]
        return {lbl: float(probs[i]) for i, lbl in enumerate(self.labels)}

    def predict_delta(self, sample: dict[str, Any]) -> dict[str, Any]:
        feats = extract_residual_features(
            sample, min_structural_floor=self.min_structural_floor
        )
        if self.tree is not None:
            counts = predict_tree_counts(self.tree, feats)
            support = sum(int(counts.get(lbl, 0)) for lbl in self.labels)
            if support >= self.min_tree_support:
                probs = {lbl: int(counts.get(lbl, 0)) / support for lbl in self.labels}
                ranked = sorted(self.labels, key=lambda lbl: (-probs[lbl], self.labels.index(lbl)))
                p1 = probs[ranked[0]]
                p2 = probs[ranked[1]] if len(ranked) > 1 else 0.0
                margin = p1 - p2
                if margin >= self.min_tree_margin:
                    return {
                        "delta_class": ranked[0],
                        "confidence": p1,
                        "margin": margin,
                        "source": "tree",
                        "probs": probs,
                        "features": feats,
                    }

        lin_probs = self._predict_linear_probs(feats)
        ranked = sorted(self.labels, key=lambda lbl: (-lin_probs[lbl], self.labels.index(lbl)))
        p1 = lin_probs[ranked[0]]
        p2 = lin_probs[ranked[1]] if len(ranked) > 1 else 0.0
        return {
            "delta_class": ranked[0],
            "confidence": p1,
            "margin": max(0.0, p1 - p2),
            "source": "linear_fallback" if self.weights is not None else "policy_fallback",
            "probs": lin_probs,
            "features": feats,
        }

    def resolve_catalog_candidate(
        self,
        delta_class: str,
        primary_resource: dict[str, Any],
        catalog_candidates: Sequence[dict[str, Any]],
        workload_profile: dict[str, Any],
        *,
        default_max_fanout_ratio: float = 6.0,
        enforce_sla_floor: bool = True,
    ) -> dict[str, Any]:
        """Deterministically resolve residual class onto SLA-admissible resource profiles."""
        if not catalog_candidates:
            raise ValueError("catalog_candidates must be non-empty")

        req_mem = float(workload_profile.get("required_memory_mb", 0.0))
        jitter = workload_profile.get("skew_jitter_samples")
        if jitter is not None:
            eff_floor = effective_structural_floor(
                jitter, min_structural_floor=self.min_structural_floor
            )
        else:
            raw_sf = workload_profile.get("structural_skew_floor")
            eff_floor = float(raw_sf) if raw_sf is not None and float(raw_sf) >= self.min_structural_floor else None

        primary_threads = float(primary_resource["worker_threads"])
        primary_mem = float(primary_resource["memory_quota_mb"])

        def is_capable(cand: dict[str, Any]) -> bool:
            mem_ok = float(cand["memory_quota_mb"]) >= req_mem - 1e-9
            t = float(cand["worker_threads"])
            floor_ok = True
            if enforce_sla_floor and eff_floor is not None:
                floor_ok = (t / 2.0) <= eff_floor + 1e-6 and float(cand.get("skew_overhead", 0.0)) <= eff_floor + 1e-6
            max_ratio = float(cand.get("max_fanout_ratio", default_max_fanout_ratio))
            ratio_ok = (req_mem / max(t, 1e-6)) <= max_ratio + 1e-6
            return mem_ok and floor_ok and ratio_ok

        capable = [dict(c) for c in catalog_candidates if is_capable(c)]
        pool = capable if capable else [dict(c) for c in catalog_candidates]
        verified = bool(capable)

        chosen: dict[str, Any]
        if delta_class == "KEEP_DEFAULT":
            exact_primary = [c for c in pool if c["id"] == primary_resource.get("id")]
            if exact_primary:
                chosen = exact_primary[0]
            else:
                chosen = min(
                    pool,
                    key=lambda c: (
                        abs(float(c["worker_threads"]) - primary_threads),
                        abs(float(c["memory_quota_mb"]) - primary_mem),
                        str(c["id"]),
                    ),
                )
        elif delta_class == "STEP_DOWN_CONCURRENCY":
            smaller = [c for c in pool if float(c["worker_threads"]) < primary_threads - 1e-6]
            if smaller:
                chosen = max(
                    smaller,
                    key=lambda c: (
                        float(c["worker_threads"]),
                        -float(c["memory_quota_mb"]),
                        str(c["id"]),
                    ),
                )
            else:
                chosen = min(
                    pool,
                    key=lambda c: (float(c["worker_threads"]), float(c["memory_quota_mb"]), str(c["id"])),
                )
        elif delta_class == "EXPAND_MEMORY_QUOTA":
            extended = [c for c in pool if float(c["memory_quota_mb"]) > primary_mem + 1e-6]
            if extended:
                chosen = min(
                    extended,
                    key=lambda c: (
                        abs(float(c["worker_threads"]) - primary_threads),
                        float(c["memory_quota_mb"]),
                        str(c["id"]),
                    ),
                )
            else:
                chosen = max(
                    pool,
                    key=lambda c: (
                        float(c["memory_quota_mb"]),
                        -abs(float(c["worker_threads"]) - primary_threads),
                        str(c["id"]),
                    ),
                )
        else:
            raise ValueError(f"unsupported delta_class: {delta_class!r}")

        return {
            "candidate": chosen,
            "candidate_id": str(chosen["id"]),
            "delta_class": delta_class,
            "verified": verified,
            "structural_skew_floor": eff_floor,
            "capable_count": len(capable),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_structural_floor": self.min_structural_floor,
            "max_depth": self.max_depth,
            "min_leaf": self.min_leaf,
            "min_tree_support": self.min_tree_support,
            "min_tree_margin": self.min_tree_margin,
            "l2_reg": self.l2_reg,
            "epochs": self.epochs,
            "lr": self.lr,
            "seed": self.seed,
            "labels": list(self.labels),
            "tree": self.tree,
            "means": self.means,
            "stds": self.stds,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResidualDeltaRanker":
        obj = cls(
            min_structural_floor=payload.get("min_structural_floor", 0.6),
            max_depth=payload.get("max_depth", 4),
            min_leaf=payload.get("min_leaf", 2),
            min_tree_support=payload.get("min_tree_support", 2),
            min_tree_margin=payload.get("min_tree_margin", 0.25),
            l2_reg=payload.get("l2_reg", 0.05),
            epochs=payload.get("epochs", 250),
            lr=payload.get("lr", 0.25),
            seed=payload.get("seed", 29),
        )
        obj.tree = payload.get("tree")
        obj.means = payload.get("means")
        obj.stds = payload.get("stds")
        obj.weights = payload.get("weights")
        obj.bias = payload.get("bias")
        return obj


def score_resource_equivalence(
    predicted_resource: dict[str, Any],
    shipped_resource: dict[str, Any],
    workload_profile: dict[str, Any],
    *,
    min_structural_floor: float = 0.6,
    default_max_fanout_ratio: float = 6.0,
) -> dict[str, Any]:
    """Score exact ID match and SLA/quota equivalence (memory, skew floor, fanout, and band ratio)."""
    req_mem = float(workload_profile.get("required_memory_mb", 0.0))
    jitter = workload_profile.get("skew_jitter_samples")
    if jitter is not None:
        eff_floor = effective_structural_floor(
            jitter, min_structural_floor=min_structural_floor
        )
    else:
        raw_sf = workload_profile.get("structural_skew_floor")
        eff_floor = float(raw_sf) if raw_sf is not None and float(raw_sf) >= min_structural_floor else None

    def check(res: dict[str, Any]) -> dict[str, bool]:
        t = float(res["worker_threads"])
        mem = float(res["memory_quota_mb"])
        overhead = float(res.get("skew_overhead", 0.0))
        max_ratio = float(res.get("max_fanout_ratio", default_max_fanout_ratio))
        mem_ok = mem >= req_mem - 1e-9
        floor_ok = True if eff_floor is None else ((t / 2.0) <= eff_floor + 1e-6 and overhead <= eff_floor + 1e-6)
        fanout_ok = (req_mem / max(t, 1e-6)) <= max_ratio + 1e-6
        return {
            "memory_ok": mem_ok,
            "floor_ok": floor_ok,
            "fanout_ok": fanout_ok,
            "valid": mem_ok and floor_ok and fanout_ok,
        }

    pred_check = check(predicted_resource)
    ship_check = check(shipped_resource)
    pred_t = float(predicted_resource["worker_threads"])
    ship_t = float(shipped_resource["worker_threads"])
    band_ratio = pred_t / max(ship_t, 1e-6)
    allocation_band_ok = (0.55 - 1e-9) <= band_ratio <= (1.35 + 1e-9)

    exact_id = str(predicted_resource["id"]) == str(shipped_resource["id"])
    res_equiv = exact_id or (pred_check["valid"] and ship_check["valid"] and allocation_band_ok)

    return {
        "exact_id_match": exact_id,
        "resource_equivalence_match": res_equiv,
        "allocation_band_ok": allocation_band_ok,
        "allocation_band_ratio": band_ratio,
        "predicted_valid": pred_check["valid"],
        "shipped_valid": ship_check["valid"],
        "predicted_checks": pred_check,
        "structural_skew_floor": eff_floor,
    }


def compute_inter_reviewer_agreement_ceiling(
    records: Sequence[dict[str, Any]],
    *,
    min_structural_floor: float = 0.6,
    default_max_fanout_ratio: float = 6.0,
) -> dict[str, Any]:
    """Compute cross-reviewer exact-ID and SLA-equivalence agreement ceilings on twin workloads."""
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        profile = rec.get("workload_profile") or rec.get("stage_profile") or {}
        sig = rec.get("workload_signature")
        if sig is None:
            eff_floor = effective_structural_floor(
                profile.get("skew_jitter_samples"), min_structural_floor=min_structural_floor
            )
            role = str(rec.get("role") or profile.get("role") or "stage")
            mem = round(float(profile.get("required_memory_mb", 0.0)), 1)
            fanout = round(float(profile.get("fanout_factor", mem)), 1)
            sig = f"{role}|m={mem}|f={eff_floor}|k={fanout}"
        clusters[str(sig)].append(rec)

    twin_clusters = 0
    total_pairs = 0
    exact_agreements = 0
    equiv_agreements = 0

    for sig, rows in sorted(clusters.items()):
        if len(rows) < 2:
            continue
        twin_clusters += 1
        for a, b in itertools.combinations(rows, 2):
            res_a = a.get("shipped_resource") or a.get("resource")
            res_b = b.get("shipped_resource") or b.get("resource")
            profile = a.get("workload_profile") or a.get("stage_profile") or {}
            if not res_a or not res_b:
                continue
            total_pairs += 1
            scored = score_resource_equivalence(
                res_a,
                res_b,
                profile,
                min_structural_floor=min_structural_floor,
                default_max_fanout_ratio=default_max_fanout_ratio,
            )
            if scored["exact_id_match"]:
                exact_agreements += 1
            if scored["resource_equivalence_match"]:
                equiv_agreements += 1

    return {
        "twin_clusters": twin_clusters,
        "pairwise_pairs": total_pairs,
        "exact_id_agreement_ceiling": (exact_agreements / total_pairs) if total_pairs else 1.0,
        "resource_equivalence_ceiling": (equiv_agreements / total_pairs) if total_pairs else 1.0,
    }
