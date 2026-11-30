"""T0.5 TwinRevisionMemory with causal time enforcement and dual LOFO/stream evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Sequence

import numpy as np


def _extract_descriptor(obj: dict[str, Any]) -> dict[str, float]:
    """Extract finite numeric/boolean descriptor fields from a state or episode dict."""
    raw = obj.get("descriptor")
    if isinstance(raw, dict):
        source = raw
    elif isinstance(raw, (list, tuple)):
        return {f"d_{idx}": float(val) for idx, val in enumerate(raw) if isinstance(val, (int, float)) and not isinstance(val, bool)}
    else:
        source = obj.get("state") if isinstance(obj.get("state"), dict) else obj

    out: dict[str, float] = {}
    for key, val in sorted(source.items()):
        if isinstance(val, bool):
            out[key] = 1.0 if val else 0.0
        elif isinstance(val, (int, float)) and math.isfinite(float(val)):
            out[key] = float(val)
    return out


def _is_unit_embedding_key(key: str, values: Sequence[float]) -> bool:
    lk = key.lower()
    if lk.startswith(("embed_", "vec_")) or lk in ("uncontended_share", "local_share", "skew_ratio", "e0", "e1", "e2"):
        return True
    if lk.endswith(("_ms", "_mb", "_deg", "_count", "_code", "_rows", "_threads")):
        return False
    return bool(values) and max(abs(v) for v in values) <= 1.0 + 1e-6


def _compute_descriptor_scales(
    episodes: Sequence[TwinEpisode],
    query_desc: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute per-dimension (rms_scale, cos_scale) across causal episodes."""
    by_key: dict[str, list[float]] = defaultdict(list)
    for ep in episodes:
        for k, v in ep.descriptor.items():
            by_key[k].append(float(v))
    for k, v in query_desc.items():
        if k not in by_key:
            by_key[k].append(float(v))

    rms_scales: dict[str, float] = {}
    cos_scales: dict[str, float] = {}
    for k, vals in by_key.items():
        arr = np.asarray(vals, dtype=np.float64)
        std = float(arr.std()) if len(arr) >= 2 else 0.0
        abs_mean = float(np.abs(arr).mean()) if len(arr) >= 1 else 0.0
        if _is_unit_embedding_key(k, vals):
            rms_scales[k] = max(std, 0.25)
            cos_scales[k] = max(std, 0.25)
        else:
            rms_scales[k] = max(std, 0.2 * abs_mean, 1.0)
            cos_scales[k] = max(std, abs_mean, 1.0)
    return rms_scales, cos_scales


def _cosine_similarity(
    vec_a: dict[str, float],
    vec_b: dict[str, float],
    scales: dict[str, float] | None = None,
) -> float:
    keys = sorted(set(vec_a.keys()) & set(vec_b.keys()))
    if not keys:
        return 0.0
    if scales:
        a_vals = [vec_a[k] / scales.get(k, 1.0) for k in keys]
        b_vals = [vec_b[k] / scales.get(k, 1.0) for k in keys]
    else:
        a_vals = [vec_a[k] for k in keys]
        b_vals = [vec_b[k] for k in keys]
    dot = sum(a * b for a, b in zip(a_vals, b_vals))
    na = math.sqrt(sum(a * a for a in a_vals))
    nb = math.sqrt(sum(b * b for b in b_vals))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0 if na <= 1e-12 and nb <= 1e-12 else 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _relative_rms_distance(
    vec_a: dict[str, float],
    vec_b: dict[str, float],
    scales: dict[str, float] | None = None,
) -> float:
    keys = sorted(set(vec_a.keys()) & set(vec_b.keys()))
    if not keys:
        return float("inf")
    sq_sum = 0.0
    for k in keys:
        a = vec_a[k]
        b = vec_b[k]
        scale = scales.get(k, max(1.0, abs(a), abs(b))) if scales else max(1.0, abs(a), abs(b))
        diff = (a - b) / scale
        sq_sum += diff * diff
    return math.sqrt(sq_sum / len(keys))


@dataclass
class TwinEpisode:
    """Historical verified episode stored in T0.5 TwinRevisionMemory."""

    episode_id: str
    family_id: str
    captured_at: float
    verified_choice: str
    descriptor: dict[str, float] = field(default_factory=dict)
    part_signature: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TwinEpisode":
        return cls(
            episode_id=str(payload["episode_id"]),
            family_id=str(payload["family_id"]),
            captured_at=float(payload["captured_at"]),
            verified_choice=str(payload["verified_choice"]),
            descriptor={str(k): float(v) for k, v in payload.get("descriptor", {}).items()},
            part_signature=payload.get("part_signature"),
            metadata=dict(payload.get("metadata", {})),
        )


class TwinRevisionMemory:
    """T0.5 causal historical memory for prior family revisions and cross-family twin k-NN."""

    def __init__(
        self,
        *,
        min_family_similarity: float = 0.92,
        min_purity: float = 0.90,
        k_neighbors: int = 3,
        max_twin_distance: float = 0.50,
    ) -> None:
        self.min_family_similarity = float(min_family_similarity)
        self.min_purity = float(min_purity)
        self.k_neighbors = int(k_neighbors)
        self.max_twin_distance = float(max_twin_distance)
        self.episodes: list[TwinEpisode] = []

    def add(self, episode: TwinEpisode | dict[str, Any]) -> None:
        if isinstance(episode, TwinEpisode):
            self.episodes.append(episode)
            return

        ep_id = str(episode.get("episode_id") or episode.get("case_id") or episode.get("id") or f"ep-{len(self.episodes)}")
        fam_id = str(episode.get("family_id") or episode.get("group_id") or episode.get("group") or ep_id)
        ts = episode.get("captured_at")
        if ts is None:
            ts = episode.get("timestamp", 0.0)
        choice = (
            episode.get("verified_choice")
            or episode.get("target")
            or episode.get("shipped_choice")
            or episode.get("best_action")
        )
        if choice is None:
            raise ValueError(f"episode {ep_id!r} missing verified_choice/target")
        desc = _extract_descriptor(episode)
        self.episodes.append(
            TwinEpisode(
                episode_id=ep_id,
                family_id=fam_id,
                captured_at=float(ts),
                verified_choice=str(choice),
                descriptor=desc,
                part_signature=episode.get("part_signature"),
                metadata=dict(episode.get("metadata", {})),
            )
        )

    def fit(self, records: Sequence[TwinEpisode | dict[str, Any]]) -> "TwinRevisionMemory":
        self.episodes = []
        for rec in records:
            self.add(rec)
        return self

    def lookup(
        self,
        state: dict[str, Any],
        legal_candidates: Sequence[str],
        *,
        family_id: str | None = None,
        query_ts: float | None = None,
        part_signature: str | None = None,
    ) -> dict[str, Any]:
        legal = [str(c) for c in legal_candidates]
        if not legal or not self.episodes:
            return {
                "abstained": True,
                "action": None,
                "confidence": 0.0,
                "match_kind": "none",
                "neighbor_count": 0,
                "similarity": 0.0,
            }

        q_desc = _extract_descriptor(state)
        q_ts = float(query_ts) if query_ts is not None else None
        q_sig = part_signature if part_signature is not None else state.get("part_signature")

        # Strictly enforce causal time & part_signature match when both are present
        causal_eps = [
            ep for ep in self.episodes
            if (q_ts is None or ep.captured_at < q_ts)
            and (q_sig is None or ep.part_signature is None or ep.part_signature == q_sig)
        ]
        if not causal_eps:
            return {
                "abstained": True,
                "action": None,
                "confidence": 0.0,
                "match_kind": "none",
                "neighbor_count": 0,
                "similarity": 0.0,
            }

        rms_scales, cos_scales = _compute_descriptor_scales(causal_eps, q_desc)

        # 1. Exact family_id prior revision match
        if family_id is not None:
            fam_matches: list[tuple[TwinEpisode, float, float]] = []
            for ep in causal_eps:
                if ep.family_id != family_id:
                    continue
                if q_desc and ep.descriptor:
                    sim = _cosine_similarity(q_desc, ep.descriptor, cos_scales)
                    dist = _relative_rms_distance(q_desc, ep.descriptor, rms_scales)
                elif q_sig is not None and ep.part_signature == q_sig:
                    sim = 1.0
                    dist = 0.0
                else:
                    sim = 0.0
                    dist = float("inf")
                if sim >= self.min_family_similarity and dist <= self.max_twin_distance:
                    fam_matches.append((ep, sim, dist))

            if fam_matches:
                counts = Counter(ep.verified_choice for ep, _, _ in fam_matches)
                top_action, top_count = counts.most_common(1)[0]
                purity = top_count / len(fam_matches)
                best_sim = max(sim for _, sim, _ in fam_matches)
                if purity >= self.min_purity and top_action in legal:
                    return {
                        "abstained": False,
                        "action": top_action,
                        "confidence": purity,
                        "match_kind": "exact_family_revision",
                        "neighbor_count": len(fam_matches),
                        "similarity": best_sim,
                    }

        # 2. Cross-family nearest-twin k-NN
        scored_neighbors: list[tuple[float, float, TwinEpisode]] = []
        for ep in causal_eps:
            if not q_desc or not ep.descriptor:
                continue
            dist = _relative_rms_distance(q_desc, ep.descriptor, rms_scales)
            if dist <= self.max_twin_distance:
                sim = _cosine_similarity(q_desc, ep.descriptor, cos_scales)
                scored_neighbors.append((dist, -sim, ep))

        if scored_neighbors:
            scored_neighbors.sort(key=lambda item: (item[0], item[1], item[2].episode_id))
            top_k = scored_neighbors[: max(1, self.k_neighbors)]
            counts = Counter(ep.verified_choice for _, _, ep in top_k)
            top_action, top_count = counts.most_common(1)[0]
            purity = top_count / len(top_k)
            top_sim = -top_k[0][1]
            if purity >= self.min_purity and top_action in legal:
                return {
                    "abstained": False,
                    "action": top_action,
                    "confidence": purity,
                    "match_kind": "nearest_twin_knn",
                    "neighbor_count": len(top_k),
                    "similarity": top_sim,
                }

        return {
            "abstained": True,
            "action": None,
            "confidence": 0.0,
            "match_kind": "none",
            "neighbor_count": 0,
            "similarity": 0.0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_family_similarity": self.min_family_similarity,
            "min_purity": self.min_purity,
            "k_neighbors": self.k_neighbors,
            "max_twin_distance": self.max_twin_distance,
            "episodes": [ep.to_dict() for ep in self.episodes],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TwinRevisionMemory":
        mem = cls(
            min_family_similarity=payload.get("min_family_similarity", 0.92),
            min_purity=payload.get("min_purity", 0.90),
            k_neighbors=payload.get("k_neighbors", 3),
            max_twin_distance=payload.get("max_twin_distance", 0.50),
        )
        for ep in payload.get("episodes", []):
            mem.add(TwinEpisode.from_dict(ep))
        return mem


def bootstrap_family_ci(
    family_scores: Sequence[float] | dict[str, float],
    *,
    n_resamples: int = 2000,
    seed: int = 29,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute a deterministic family-level bootstrap confidence interval."""
    if isinstance(family_scores, dict):
        values = [float(family_scores[k]) for k in sorted(family_scores.keys())]
    else:
        values = [float(v) for v in family_scores]
    if not values:
        raise ValueError("family_scores must be non-empty")

    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = arr[indices].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": float(arr.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "n_families": n,
        "n_resamples": int(n_resamples),
    }


def _invoke_policy(policy: Any, rec: dict[str, Any]) -> dict[str, Any]:
    if hasattr(policy, "decide"):
        out = policy.decide(rec)
    elif hasattr(policy, "predict"):
        out = policy.predict(rec)
    elif callable(policy):
        out = policy(rec)
    else:
        raise TypeError(f"unsupported policy type: {type(policy).__name__}")

    if isinstance(out, str):
        return {"action": out, "used_twin_memory": False}
    if isinstance(out, dict):
        return out
    raise ValueError(f"policy returned unsupported output: {out!r}")


def _rec_family(rec: dict[str, Any], idx: int) -> str:
    for k in ("family_id", "group_id", "group"):
        val = rec.get(k)
        if val is not None and str(val).strip():
            return str(val)
    return f"family-{idx}"


def _rec_target(rec: dict[str, Any]) -> str | None:
    for k in ("target", "shipped_choice", "verified_choice", "best_action"):
        if rec.get(k) is not None:
            return str(rec[k])
    return None


def _rec_ts(rec: dict[str, Any]) -> float:
    ts = rec.get("captured_at")
    if ts is None:
        ts = rec.get("timestamp", 0.0)
    return float(ts)


def evaluate_dual_benchmarks(
    records: list[dict[str, Any]],
    build_policy_fn: Callable[[list[dict[str, Any]], TwinRevisionMemory], Any],
    *,
    seed: int = 29,
    n_resamples: int = 2000,
) -> dict[str, Any]:
    """Run mandatory Dual Evaluation: Unseen-Family LOFO vs Chronological Twin-Memory Stream."""
    if not records:
        raise ValueError("records must be non-empty")

    # Benchmark 1: Unseen-Family LOFO (same-family twin memory blinded by construction)
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        families[_rec_family(rec, idx)].append(rec)

    if len(families) < 2:
        raise ValueError("evaluate_dual_benchmarks requires at least 2 distinct families/groups")

    lofo_correct = 0
    lofo_total = 0
    lofo_per_family: dict[str, float] = {}

    for fam in sorted(families.keys()):
        train_rows = [
            r for other_fam, rows in families.items() if other_fam != fam for r in rows
        ]
        test_rows = families[fam]
        # Same-family memory is blinded by construction because fam is absent from train_rows
        blinded_memory = TwinRevisionMemory().fit(train_rows)
        policy = build_policy_fn(train_rows, blinded_memory)

        fam_hits = 0
        for rec in test_rows:
            pred = _invoke_policy(policy, rec)
            target = _rec_target(rec)
            if target is not None and pred.get("action") == target:
                fam_hits += 1
                lofo_correct += 1
            lofo_total += 1
        lofo_per_family[fam] = fam_hits / len(test_rows)

    lofo_acc = lofo_correct / lofo_total
    lofo_ci = bootstrap_family_ci(lofo_per_family, n_resamples=n_resamples, seed=seed)

    # Benchmark 2: Chronological expanding stream with causal T0.5 TwinRevisionMemory
    ordered = sorted(
        enumerate(records),
        key=lambda item: (_rec_ts(item[1]), str(item[1].get("case_id") or item[1].get("part_id") or item[0])),
    )
    by_ts: dict[float, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, rec in ordered:
        by_ts[_rec_ts(rec)].append((idx, rec))

    history_rows: list[dict[str, Any]] = []
    stream_memory = TwinRevisionMemory()
    stream_correct = 0
    stream_total = 0
    twin_hits = 0
    stream_family_hits: dict[str, list[int]] = defaultdict(list)

    for ts in sorted(by_ts.keys()):
        batch = [rec for _, rec in by_ts[ts]]
        policy = build_policy_fn(list(history_rows), stream_memory)
        for orig_idx, rec in by_ts[ts]:
            pred = _invoke_policy(policy, rec)
            target = _rec_target(rec)
            hit = 1 if (target is not None and pred.get("action") == target) else 0
            stream_correct += hit
            stream_total += 1
            if pred.get("used_twin_memory"):
                twin_hits += 1
            stream_family_hits[_rec_family(rec, orig_idx)].append(hit)

        # After evaluating the entire timestamp batch, fold verified ground truth into causal memory
        for rec in batch:
            history_rows.append(rec)
            if _rec_target(rec) is not None:
                stream_memory.add(rec)

    stream_per_family = {
        fam: sum(hits) / len(hits) for fam, hits in sorted(stream_family_hits.items())
    }
    stream_acc = stream_correct / stream_total
    stream_ci = bootstrap_family_ci(stream_per_family, n_resamples=n_resamples, seed=seed)

    paired_deltas = [
        stream_per_family[fam] - lofo_per_family[fam]
        for fam in sorted(families.keys())
        if fam in stream_per_family
    ]
    lift_ci = bootstrap_family_ci(paired_deltas, n_resamples=n_resamples, seed=seed)

    return {
        "unseen_family_lofo": {
            "accuracy": lofo_acc,
            "correct": lofo_correct,
            "total": lofo_total,
            "per_family": lofo_per_family,
            "bootstrap_ci": lofo_ci,
        },
        "chronological_stream_with_twin_memory": {
            "accuracy": stream_acc,
            "correct": stream_correct,
            "total": stream_total,
            "twin_hit_rate": twin_hits / stream_total,
            "per_family": stream_per_family,
            "bootstrap_ci": stream_ci,
        },
        "twin_memory_lift": stream_acc - lofo_acc,
        "twin_memory_lift_ci": lift_ci,
    }
