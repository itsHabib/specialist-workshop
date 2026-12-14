"""Feasibility-gated preference suggester, Step-0 catalog auditor, and coverage diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
import math
from typing import Any, Mapping, Sequence


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _non_negative_float(value: Any, name: str) -> float:
    fval = _finite_float(value, name)
    if fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fval!r}")
    return fval


def _parse_allowed_hosts(raw: Any, label: str) -> frozenset[str] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"{label} must be a sequence/set of host IDs, not a string")
    return frozenset(str(h) for h in raw)


def _normalize_catalog_assets(
    catalog_assets: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    normalized: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for idx, raw in enumerate(catalog_assets):
        if not isinstance(raw, Mapping):
            raise TypeError(f"catalog_assets[{idx}] must be a Mapping")
        asset_id = str(raw.get("asset_id") or "")
        if not asset_id:
            raise ValueError(f"catalog_assets[{idx}].asset_id must be a non-empty string")
        if asset_id in by_id:
            raise ValueError(f"duplicate asset_id in catalog_assets: {asset_id!r}")
        min_span = _finite_float(raw["min_span"], f"catalog_assets[{asset_id!r}].min_span")
        max_span = _finite_float(raw["max_span"], f"catalog_assets[{asset_id!r}].max_span")
        if min_span > max_span + 1e-12:
            raise ValueError(
                f"catalog_assets[{asset_id!r}] has min_span={min_span} > max_span={max_span}"
            )
        allowed_hosts = _parse_allowed_hosts(
            raw.get("allowed_hosts"), f"catalog_assets[{asset_id!r}].allowed_hosts"
        )
        variants_out: list[dict[str, Any]] = []
        for v_idx, v_raw in enumerate(raw.get("variants") or ()):
            if not isinstance(v_raw, Mapping):
                raise TypeError(f"catalog_assets[{asset_id!r}].variants[{v_idx}] must be a Mapping")
            vid = str(v_raw.get("variant_id") or f"{asset_id}-v{v_idx}")
            vmin = _finite_float(v_raw["min_span"], f"variant[{vid!r}].min_span")
            vmax = _finite_float(v_raw["max_span"], f"variant[{vid!r}].max_span")
            if vmin > vmax + 1e-12:
                raise ValueError(f"variant[{vid!r}] has min_span={vmin} > max_span={vmax}")
            v_hosts = _parse_allowed_hosts(
                v_raw.get("allowed_hosts"), f"variant[{vid!r}].allowed_hosts"
            )
            variants_out.append(
                {
                    "variant_id": vid,
                    "min_span": vmin,
                    "max_span": vmax,
                    "allowed_hosts": v_hosts,
                }
            )
        entry = {
            "asset_id": asset_id,
            "min_span": min_span,
            "max_span": max_span,
            "allowed_hosts": allowed_hosts,
            "variants": variants_out,
        }
        normalized.append(entry)
        by_id[asset_id] = entry
    return normalized, by_id


def audit_catalog_bounds(
    catalog_assets: Sequence[Mapping[str, Any]],
    historical_usages: Sequence[Mapping[str, Any]],
    *,
    max_false_veto_rate: float = 0.02,
) -> dict[str, Any]:
    """Audit Step-0 catalog nominal bounds, variant rescues, and host allowlists."""
    bar = _non_negative_float(max_false_veto_rate, "max_false_veto_rate")
    if bar > 1.0:
        raise ValueError(f"max_false_veto_rate must be <= 1.0, got {bar!r}")
    _, asset_by_id = _normalize_catalog_assets(catalog_assets)

    total_usages = 0
    total_weight = 0.0
    nominal_veto_count = 0
    nominal_veto_weight = 0.0
    variant_veto_count = 0
    variant_veto_weight = 0.0
    variant_rescued_count = 0
    host_excl_count = 0
    host_excl_weight = 0.0

    per_asset_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "usages": 0,
            "nominal_vetoes": 0,
            "variant_vetoes": 0,
            "rescued": 0,
            "host_exclusions": 0,
        }
    )

    for idx, usage in enumerate(historical_usages):
        if not isinstance(usage, Mapping):
            raise TypeError(f"historical_usages[{idx}] must be a Mapping")
        aid = str(usage.get("asset_id") or "")
        if aid not in asset_by_id:
            raise ValueError(f"historical_usages[{idx}] references unknown asset_id {aid!r}")
        asset = asset_by_id[aid]
        span = _finite_float(usage["observed_span"], f"historical_usages[{idx}].observed_span")
        host_raw = usage.get("host_id")
        host_id = None if host_raw is None else str(host_raw)
        weight = _non_negative_float(usage.get("weight", 1.0), f"historical_usages[{idx}].weight")

        total_usages += 1
        total_weight += weight
        st = per_asset_stats[aid]
        st["usages"] += 1

        nominal_ok = (asset["min_span"] - 1e-12) <= span <= (asset["max_span"] + 1e-12)
        variant_ok = nominal_ok or any(
            (v["min_span"] - 1e-12) <= span <= (v["max_span"] + 1e-12)
            for v in asset["variants"]
        )
        if not nominal_ok:
            nominal_veto_count += 1
            nominal_veto_weight += weight
            st["nominal_vetoes"] += 1
        if not variant_ok:
            variant_veto_count += 1
            variant_veto_weight += weight
            st["variant_vetoes"] += 1
        elif not nominal_ok:
            variant_rescued_count += 1
            st["rescued"] += 1

        if host_id is not None and asset["allowed_hosts"] is not None:
            if host_id not in asset["allowed_hosts"]:
                host_excl_count += 1
                host_excl_weight += weight
                st["host_exclusions"] += 1

    denom = total_weight if total_weight > 0.0 else float(max(1, total_usages))
    nominal_rate = 0.0 if total_usages == 0 else nominal_veto_weight / denom
    variant_rate = 0.0 if total_usages == 0 else variant_veto_weight / denom
    host_rate = 0.0 if total_usages == 0 else host_excl_weight / denom

    per_asset_diagnostics: dict[str, dict[str, Any]] = {}
    all_codes: set[str] = set()
    for aid in sorted(per_asset_stats.keys()):
        st = per_asset_stats[aid]
        codes: list[str] = []
        if st["variant_vetoes"] > 0:
            codes.append("CATALOG_BOUND_TOO_NARROW")
        if st["rescued"] > 0:
            codes.append("VARIANT_UNMODELED_RESCUE")
        if st["host_exclusions"] > 0:
            codes.append("STALE_HOST_EXCLUSION")
        all_codes.update(codes)
        per_asset_diagnostics[aid] = {
            "codes": codes,
            **st,
        }

    clears_step0_bar = (
        variant_rate <= bar + 1e-12 and host_rate <= bar + 1e-12
    )
    return {
        "total_usages": total_usages,
        "nominal_false_veto_count": nominal_veto_count,
        "variant_expanded_false_veto_count": variant_veto_count,
        "variant_rescued_count": variant_rescued_count,
        "host_exclusion_veto_count": host_excl_count,
        "nominal_false_veto_rate": float(nominal_rate),
        "variant_expanded_false_veto_rate": float(variant_rate),
        "host_exclusion_rate": float(host_rate),
        "per_asset_diagnostics": per_asset_diagnostics,
        "diagnostic_codes": sorted(all_codes),
        "clears_step0_bar": clears_step0_bar,
    }


class FeasibilityGatedSuggester:
    """Separates hard variant-aware catalog legality from k-NN + host-habit preference ranking."""

    def __init__(self) -> None:
        self._dim: int = 0
        self._means: list[float] = []
        self._stds: list[float] = []
        self._records: list[tuple[list[float], str, str | None, float]] = []
        self._host_asset_counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._host_totals: dict[str, float] = defaultdict(float)
        self._global_asset_counts: dict[str, float] = defaultdict(float)
        self._global_total: float = 0.0
        self._known_assets: set[str] = set()
        self._fitted: bool = False

    def fit(self, historical_records: Sequence[Mapping[str, Any]]) -> "FeasibilityGatedSuggester":
        """Fit standardized k-NN feature space and Laplace-smoothed host habit priors."""
        if not historical_records:
            raise ValueError("historical_records must be non-empty")

        raw_vectors: list[list[float]] = []
        parsed_meta: list[tuple[str, str | None, float]] = []
        dim: int | None = None

        for idx, rec in enumerate(historical_records):
            if not isinstance(rec, Mapping):
                raise TypeError(f"historical_records[{idx}] must be a Mapping")
            fv_raw = rec.get("feature_vector")
            if fv_raw is None or isinstance(fv_raw, (str, bytes)):
                raise ValueError(f"historical_records[{idx}].feature_vector must be a numeric sequence")
            fv = [_finite_float(x, f"historical_records[{idx}].feature_vector") for x in fv_raw]
            if not fv:
                raise ValueError(f"historical_records[{idx}].feature_vector must be non-empty")
            if dim is None:
                dim = len(fv)
            elif len(fv) != dim:
                raise ValueError(
                    f"historical_records[{idx}] feature_vector length {len(fv)} != {dim}"
                )
            aid = str(rec.get("asset_id") or "")
            if not aid:
                raise ValueError(f"historical_records[{idx}].asset_id must be non-empty")
            host_raw = rec.get("host_id")
            host_id = None if host_raw is None else str(host_raw)
            weight = _non_negative_float(rec.get("weight", 1.0), f"historical_records[{idx}].weight")
            if weight <= 0.0:
                raise ValueError(f"historical_records[{idx}].weight must be > 0")
            raw_vectors.append(fv)
            parsed_meta.append((aid, host_id, weight))

        assert dim is not None
        n = float(len(raw_vectors))
        means = [sum(vec[j] for vec in raw_vectors) / n for j in range(dim)]
        stds: list[float] = []
        for j in range(dim):
            var = sum((vec[j] - means[j]) ** 2 for vec in raw_vectors) / n
            sd = math.sqrt(var)
            stds.append(sd if sd > 1e-12 else 1.0)

        self._dim = dim
        self._means = means
        self._stds = stds
        self._records = []
        self._host_asset_counts = defaultdict(lambda: defaultdict(float))
        self._host_totals = defaultdict(float)
        self._global_asset_counts = defaultdict(float)
        self._global_total = 0.0
        self._known_assets = set()

        for fv, (aid, host_id, weight) in zip(raw_vectors, parsed_meta):
            norm_fv = [(fv[j] - means[j]) / stds[j] for j in range(dim)]
            self._records.append((norm_fv, aid, host_id, weight))
            self._known_assets.add(aid)
            self._global_asset_counts[aid] += weight
            self._global_total += weight
            if host_id is not None:
                self._host_asset_counts[host_id][aid] += weight
                self._host_totals[host_id] += weight

        self._fitted = True
        return self

    def suggest(
        self,
        query_features: Sequence[float],
        *,
        host_id: str | None = None,
        observed_span: float | None = None,
        catalog_assets: Sequence[Mapping[str, Any]],
        k_neighbors: int = 15,
        habit_weight: float = 0.25,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Rank hard-feasible catalog assets by k-NN similarity vote + host habit prior."""
        if not self._fitted:
            raise RuntimeError("FeasibilityGatedSuggester must be fitted before calling suggest()")
        if isinstance(query_features, (str, bytes)):
            raise ValueError("query_features must be a numeric sequence")
        q_raw = [_finite_float(x, "query_features") for x in query_features]
        if len(q_raw) != self._dim:
            raise ValueError(f"query_features length {len(q_raw)} != fitted dim {self._dim}")
        if isinstance(k_neighbors, bool) or not isinstance(k_neighbors, int) or k_neighbors < 1:
            raise ValueError(f"k_neighbors must be int >= 1, got {k_neighbors!r}")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be int >= 1, got {top_k!r}")
        hw = _non_negative_float(habit_weight, "habit_weight")
        if hw > 1.0:
            raise ValueError(f"habit_weight must be in [0, 1], got {hw!r}")
        span_val = (
            None
            if observed_span is None
            else _finite_float(observed_span, "observed_span")
        )
        host_str = None if host_id is None else str(host_id)

        norm_assets, _ = _normalize_catalog_assets(catalog_assets)
        feasible: list[tuple[str, list[str]]] = []
        vetoed_assets: dict[str, str] = {}

        for asset in norm_assets:
            aid = asset["asset_id"]
            if host_str is not None and asset["allowed_hosts"] is not None:
                if host_str not in asset["allowed_hosts"]:
                    vetoed_assets[aid] = "HOST_EXCLUDED"
                    continue

            compat_variants: list[str] = []
            if asset["variants"]:
                for v in asset["variants"]:
                    if host_str is not None and v["allowed_hosts"] is not None:
                        if host_str not in v["allowed_hosts"]:
                            continue
                    if span_val is None or (
                        (v["min_span"] - 1e-12) <= span_val <= (v["max_span"] + 1e-12)
                    ):
                        compat_variants.append(v["variant_id"])
            nominal_ok = span_val is None or (
                (asset["min_span"] - 1e-12) <= span_val <= (asset["max_span"] + 1e-12)
            )
            if not compat_variants and nominal_ok:
                compat_variants.append("nominal")

            if not compat_variants:
                vetoed_assets[aid] = "SPAN_OUT_OF_BOUNDS"
                continue
            feasible.append((aid, compat_variants))

        if not feasible:
            return {
                "ranked_options": [],
                "feasible_count": 0,
                "vetoed_assets": vetoed_assets,
            }

        q_norm = [(q_raw[j] - self._means[j]) / self._stds[j] for j in range(self._dim)]
        distances: list[tuple[float, int, str, float]] = []
        for idx, (r_vec, r_aid, _r_host, r_weight) in enumerate(self._records):
            dist = math.sqrt(sum((q_norm[j] - r_vec[j]) ** 2 for j in range(self._dim)))
            distances.append((dist, idx, r_aid, r_weight))
        distances.sort(key=lambda item: (item[0], item[1]))
        neighbors = distances[: min(k_neighbors, len(distances))]

        vote_by_asset: dict[str, float] = defaultdict(float)
        total_sim = 0.0
        for dist, _idx, r_aid, r_weight in neighbors:
            sim = r_weight / (1.0 + dist)
            vote_by_asset[r_aid] += sim
            total_sim += sim

        feasible_ids = {aid for aid, _ in feasible}
        vocab_size = float(max(1, len(self._known_assets | feasible_ids)))

        scored: list[dict[str, Any]] = []
        for aid, compat_variants in feasible:
            knn_vote = vote_by_asset.get(aid, 0.0) / max(1e-12, total_sim)
            if host_str is not None and host_str in self._host_totals:
                habit_prior = (
                    self._host_asset_counts[host_str].get(aid, 0.0) + 1.0
                ) / (self._host_totals[host_str] + vocab_size)
            else:
                habit_prior = (
                    self._global_asset_counts.get(aid, 0.0) + 1.0
                ) / (self._global_total + vocab_size)
            score = (1.0 - hw) * knn_vote + hw * habit_prior
            scored.append(
                {
                    "asset_id": aid,
                    "compatible_variants": compat_variants,
                    "score": float(score),
                    "knn_vote": float(knn_vote),
                    "host_habit_prior": float(habit_prior),
                }
            )

        scored.sort(key=lambda item: (-item["score"], item["asset_id"]))
        return {
            "ranked_options": scored[:top_k],
            "feasible_count": len(feasible),
            "vetoed_assets": vetoed_assets,
        }


def split_derived_vs_chosen_fields(
    records: Sequence[Mapping[str, Any]],
    field_names: Sequence[str],
    *,
    derive_threshold: float = 0.90,
    card_top_k: int = 2,
    card_coverage_threshold: float = 0.90,
) -> dict[str, dict[str, Any]]:
    """Partition parameter fields into derived conventions vs operator top-k cards vs high entropy."""
    if not records:
        raise ValueError("records must be non-empty")
    if isinstance(field_names, (str, bytes)):
        raise ValueError("field_names must be a sequence of field names, not a string")
    d_thresh = _non_negative_float(derive_threshold, "derive_threshold")
    c_thresh = _non_negative_float(card_coverage_threshold, "card_coverage_threshold")
    if d_thresh > 1.0 or c_thresh > 1.0:
        raise ValueError("thresholds must be <= 1.0")
    if isinstance(card_top_k, bool) or not isinstance(card_top_k, int) or card_top_k < 1:
        raise ValueError(f"card_top_k must be int >= 1, got {card_top_k!r}")

    out: dict[str, dict[str, Any]] = {}
    for fname in field_names:
        field = str(fname)
        counts: Counter[Any] = Counter()
        for rec in records:
            if field in rec:
                val = rec[field]
                try:
                    hash(val)
                except TypeError:
                    val = repr(val)
                counts[val] += 1
        total = sum(counts.values())
        if total == 0:
            raise ValueError(f"No records contain field {field!r}")
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
        entropy_bits = -sum(
            (c / total) * math.log2(c / total) for _, c in ordered if c > 0
        )
        top1_share = ordered[0][1] / total
        top_slice = ordered[:card_top_k]
        top_k_share = sum(c for _, c in top_slice) / total
        top_k_values = [v for v, _ in top_slice]

        if top1_share >= d_thresh - 1e-12:
            classification = "DERIVED_CONVENTION"
        elif top_k_share >= c_thresh - 1e-12:
            classification = "OPERATOR_TOP_K_CARD"
        else:
            classification = "HIGH_ENTROPY_CHOICE"

        out[field] = {
            "classification": classification,
            "entropy_bits": float(max(0.0, entropy_bits)),
            "top1_share": float(top1_share),
            "top_k_share": float(top_k_share),
            "top_k_values": top_k_values,
            "distinct_count": len(ordered),
            "total_count": total,
        }
    return out


def _normalize_expected_unit_stages(
    expected_unit_stages: Mapping[str, Sequence[str]] | Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    expected_pairs: list[tuple[str, str]] = []
    seen_expected: set[tuple[str, str]] = set()

    if isinstance(expected_unit_stages, Mapping):
        for uid, stages in expected_unit_stages.items():
            if type(uid) is not str or not uid.strip():
                raise ValueError("expected_unit_stages unit_id must be a non-empty string")
            if isinstance(stages, (str, bytes, Mapping)) or not isinstance(stages, Iterable):
                raise ValueError(f"expected_unit_stages[{uid!r}] must be an iterable of stage_id strings")
            stage_list = sorted(stages) if isinstance(stages, (set, frozenset)) else list(stages)
            if not stage_list:
                raise ValueError(f"expected_unit_stages[{uid!r}] must contain at least one stage_id")
            for sid in stage_list:
                if type(sid) is not str or not sid.strip():
                    raise ValueError(
                        f"expected_unit_stages[{uid!r}] stage_id must be a non-empty string"
                    )
                pair = (uid, sid)
                if pair not in seen_expected:
                    seen_expected.add(pair)
                    expected_pairs.append(pair)
        return expected_pairs

    if isinstance(expected_unit_stages, (str, bytes)) or not isinstance(expected_unit_stages, Iterable):
        raise ValueError(
            "expected_unit_stages must be a Mapping or Iterable of (unit_id, stage_id) pairs"
        )

    for idx, pair in enumerate(expected_unit_stages):
        if (
            isinstance(pair, (str, bytes, Mapping))
            or not isinstance(pair, Sequence)
            or len(pair) != 2
        ):
            raise ValueError(f"expected_unit_stages[{idx}] must be a (unit_id, stage_id) pair")
        uid, sid = pair[0], pair[1]
        if type(uid) is not str or not uid.strip() or type(sid) is not str or not sid.strip():
            raise ValueError(
                f"expected_unit_stages[{idx}] requires non-empty string unit_id and stage_id"
            )
        norm_pair = (uid, sid)
        if norm_pair not in seen_expected:
            seen_expected.add(norm_pair)
            expected_pairs.append(norm_pair)
    return expected_pairs


def conjunctive_unit_coverage(
    unit_stages: Sequence[Mapping[str, Any]],
    *,
    expected_unit_stages: Mapping[str, Sequence[str]] | Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute stage vs strict conjunctive unit coverage and rank blockers by units unlocked."""
    expected_pairs = (
        None
        if expected_unit_stages is None
        else _normalize_expected_unit_stages(expected_unit_stages)
    )

    if isinstance(unit_stages, (str, bytes, Mapping)) or not isinstance(unit_stages, Iterable):
        raise ValueError("unit_stages must be an iterable of row mappings")

    empty_out: dict[str, Any] = {
        "total_units": 0,
        "covered_units": 0,
        "total_stages": 0,
        "covered_stages": 0,
        "stage_coverage_rate": 1.0,
        "unit_coverage_rate": 1.0,
        "stage_overstatement_gap": 0.0,
        "blocking_reasons": [],
    }
    if expected_unit_stages is not None:
        empty_out["omitted_obligations"] = 0

    units_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    present_pairs: set[tuple[str, str]] = set()
    total_stages = 0
    covered_stages = 0

    for idx, row in enumerate(unit_stages):
        if not isinstance(row, Mapping):
            raise TypeError(f"unit_stages[{idx}] must be a Mapping")
        raw_uid = row.get("unit_id")
        raw_sid = row.get("stage_id")
        uid = "" if raw_uid is None else str(raw_uid)
        sid = "" if raw_sid is None else str(raw_sid)
        if not uid.strip() or not sid.strip():
            raise ValueError(f"unit_stages[{idx}] requires non-empty unit_id and stage_id")
        if (uid, sid) in present_pairs:
            raise ValueError(f"duplicate (unit_id, stage_id) in unit_stages: {(uid, sid)!r}")
        cov = row.get("covered")
        if not isinstance(cov, bool):
            raise ValueError(f"unit_stages[{idx}].covered must be a bool, got {cov!r}")
        missing_raw = row.get("missing_asset")
        missing_asset = None if missing_raw is None else str(missing_raw)
        entry = {
            "unit_id": uid,
            "stage_id": sid,
            "covered": cov,
            "missing_asset": missing_asset,
        }
        units_map[uid].append(entry)
        present_pairs.add((uid, sid))
        total_stages += 1
        if cov:
            covered_stages += 1

    omitted_obligations_count = 0
    if expected_pairs is not None:
        for uid, sid in expected_pairs:
            if (uid, sid) not in present_pairs:
                units_map[uid].append(
                    {
                        "unit_id": uid,
                        "stage_id": sid,
                        "covered": False,
                        "missing_asset": "OMITTED_OBLIGATION",
                    }
                )
                present_pairs.add((uid, sid))
                total_stages += 1
                omitted_obligations_count += 1

    if total_stages == 0:
        return empty_out

    total_units = len(units_map)
    covered_units = 0
    uncovered_by_unit: dict[str, list[dict[str, Any]]] = {}
    stages_by_asset: Counter[str] = Counter()

    for uid, stages in units_map.items():
        uncovered = [s for s in stages if not s["covered"]]
        if not uncovered:
            covered_units += 1
        else:
            uncovered_by_unit[uid] = uncovered
            for s in uncovered:
                if s["missing_asset"]:
                    stages_by_asset[s["missing_asset"]] += 1

    stage_coverage_rate = covered_stages / total_stages
    unit_coverage_rate = covered_units / total_units
    gap = stage_coverage_rate - unit_coverage_rate

    blocking_reasons: list[dict[str, Any]] = []
    for asset_name in sorted(stages_by_asset.keys()):
        unlocked_units = sorted(
            uid
            for uid, uncov_list in uncovered_by_unit.items()
            if all(s["missing_asset"] == asset_name for s in uncov_list)
        )
        blocking_reasons.append(
            {
                "missing_asset": asset_name,
                "units_unlocked": len(unlocked_units),
                "stages_unlocked": stages_by_asset[asset_name],
                "unit_ids_unlocked": unlocked_units,
            }
        )
    blocking_reasons.sort(
        key=lambda item: (-item["units_unlocked"], -item["stages_unlocked"], item["missing_asset"])
    )

    out: dict[str, Any] = {
        "total_units": total_units,
        "covered_units": covered_units,
        "total_stages": total_stages,
        "covered_stages": covered_stages,
        "stage_coverage_rate": float(stage_coverage_rate),
        "unit_coverage_rate": float(unit_coverage_rate),
        "stage_overstatement_gap": float(gap),
        "blocking_reasons": blocking_reasons,
    }
    if expected_unit_stages is not None:
        out["omitted_obligations"] = omitted_obligations_count
    return out


def audit_caller_candidate_parity(eval_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify eval candidate pools match caller candidate pools identically."""
    if not eval_records:
        return {
            "passed": True,
            "code": None,
            "total_records": 0,
            "mismatched_count": 0,
            "mismatched_record_rate": 0.0,
            "mean_missing_caller_candidates": 0.0,
            "mean_extra_eval_candidates": 0.0,
        }

    mismatched = 0
    total_missing = 0
    total_extra = 0
    for idx, rec in enumerate(eval_records):
        if not isinstance(rec, Mapping):
            raise TypeError(f"eval_records[{idx}] must be a Mapping")
        raw_eval = rec.get("eval_candidate_ids")
        raw_caller = rec.get("caller_candidate_ids")
        if raw_eval is None or isinstance(raw_eval, (str, bytes)):
            raise ValueError(f"eval_records[{idx}].eval_candidate_ids must be a sequence/set")
        if raw_caller is None or isinstance(raw_caller, (str, bytes)):
            raise ValueError(f"eval_records[{idx}].caller_candidate_ids must be a sequence/set")
        eval_set = {str(x) for x in raw_eval}
        caller_set = {str(x) for x in raw_caller}
        if eval_set != caller_set:
            mismatched += 1
            total_missing += len(caller_set - eval_set)
            total_extra += len(eval_set - caller_set)

    n = len(eval_records)
    if mismatched == 0:
        code = None
    elif total_missing > 0 and total_extra == 0:
        code = "EVAL_POOL_SUBSET_OF_CALLER"
    elif total_extra > 0 and total_missing == 0:
        code = "EVAL_POOL_SUPERSET_OF_CALLER"
    else:
        code = "EVAL_CALLER_POOL_MISMATCH"
    return {
        "passed": mismatched == 0,
        "code": code,
        "total_records": n,
        "mismatched_count": mismatched,
        "mismatched_record_rate": float(mismatched / n),
        "mean_missing_caller_candidates": float(total_missing / n),
        "mean_extra_eval_candidates": float(total_extra / n),
    }


def check_cluster_concentration(
    records: Sequence[Mapping[str, Any]],
    *,
    group_key: str = "group_id",
    weight_key: str = "weight",
    max_single_group_share: float = 0.40,
    min_effective_clusters: float = 5.0,
) -> dict[str, Any]:
    """Check Herfindahl effective cluster count and single-group dominance for LOPO validity."""
    max_share = _non_negative_float(max_single_group_share, "max_single_group_share")
    min_eff = _non_negative_float(min_effective_clusters, "min_effective_clusters")
    if not records:
        return {
            "passed": False,
            "lopo_reliable": False,
            "code": "SINGLE_CLUSTER_DOMINANCE",
            "group_count": 0,
            "effective_clusters": 0.0,
            "n_eff": 0.0,
            "dominant_group_id": None,
            "dominant_group_share": 0.0,
            "group_shares": {},
        }

    group_weights: dict[str, float] = defaultdict(float)
    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise TypeError(f"records[{idx}] must be a Mapping")
        if group_key not in rec or rec[group_key] is None or str(rec[group_key]) == "":
            raise ValueError(f"records[{idx}] missing non-empty {group_key!r}")
        gid = str(rec[group_key])
        w = _non_negative_float(rec.get(weight_key, 1.0), f"records[{idx}].{weight_key}")
        group_weights[gid] += w

    total_weight = sum(group_weights.values())
    if total_weight <= 0.0:
        raise ValueError("Total weight across groups must be > 0")

    shares = {gid: w / total_weight for gid, w in group_weights.items()}
    herfindahl = sum(p * p for p in shares.values())
    n_eff = 1.0 / herfindahl
    dominant_group_id, dominant_share = max(
        shares.items(), key=lambda kv: (kv[1], kv[0])
    )
    lopo_reliable = (dominant_share <= max_share + 1e-12) and (n_eff >= min_eff - 1e-12)
    return {
        "passed": lopo_reliable,
        "lopo_reliable": lopo_reliable,
        "code": None if lopo_reliable else "SINGLE_CLUSTER_DOMINANCE",
        "group_count": len(shares),
        "effective_clusters": float(n_eff),
        "n_eff": float(n_eff),
        "dominant_group_id": dominant_group_id,
        "dominant_group_share": float(dominant_share),
        "group_shares": {k: float(shares[k]) for k in sorted(shares.keys())},
    }
