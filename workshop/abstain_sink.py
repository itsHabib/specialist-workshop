"""Separate exact infeasibility of a complete menu from calibrated abstention."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from statistics import fmean
from typing import Any

from .conformal import (
    ConformalPowerAudit,
    _validate_score_value,
    _weighted_quantile,
    conformal_group_power_audit,
)


def _sequence(values: Any) -> bool:
    return isinstance(values, Sequence) and not isinstance(values, (str, bytes))


def _identifier(value: Any, label: str) -> str | int:
    if type(value) is int or (isinstance(value, str) and value.strip()):
        return value
    raise ValueError(f"{label} must be an integer or nonempty string")


def _legal_menu(values: Mapping, candidates: Sequence | None, label: str) -> list[str | int]:
    if candidates is None:
        candidates = list(values)
    if not _sequence(candidates) or not candidates:
        raise ValueError("a nonempty legal menu is required")
    legal = list(dict.fromkeys(_identifier(c, "candidate") for c in candidates))
    if not set(legal).issubset(values):
        raise ValueError(f"{label} must cover every legal candidate")
    return legal


def _minimum(value: Any) -> float:
    if isinstance(value, Mapping):
        value = value.get("margins", value.get("min_margin"))
    if _sequence(value):
        if not value:
            raise ValueError("a candidate must have at least one margin")
        return min(_validate_score_value("margin", m) for m in value)
    return _validate_score_value("min_margin", value)


@dataclass(frozen=True)
class EnvelopeVetoCertificate:
    abstain: bool
    certificate_kind: str
    zero_false_abstain_guaranteed: bool
    envelope_upper_bound: float
    best_candidate: str | int
    min_margins: dict[str | int, float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NecessaryEnvelopeVeto:
    """Each supplied margin must be non-negative for a candidate to be valid.

    The proof applies only to the complete supplied menu and sound necessary
    constraints. A non-negative bound does not establish feasibility.
    """

    def __init__(self, tol: float = 0.0) -> None:
        self.tol = _validate_score_value("tol", tol)
        if self.tol < 0:
            raise ValueError("tol must be non-negative")

    def evaluate(
        self,
        candidate_margins: Mapping | Sequence,
        *,
        legal_candidates: Sequence[str | int] | None = None,
    ) -> EnvelopeVetoCertificate:
        if isinstance(candidate_margins, Mapping):
            items = candidate_margins.items()
        elif _sequence(candidate_margins):
            items = enumerate(candidate_margins)
        else:
            raise ValueError("candidate_margins must be a mapping or sequence")
        minima = {}
        for candidate, value in items:
            if isinstance(value, Mapping) and not isinstance(candidate_margins, Mapping):
                candidate = value.get("candidate_id", value.get("id", candidate))
            candidate = _identifier(candidate, "candidate")
            if candidate in minima:
                raise ValueError("duplicate candidate in margins")
            minima[candidate] = _minimum(value)
        legal = _legal_menu(minima, legal_candidates, "margins")
        minima = {key: minima[key] for key in legal}
        best = max(minima, key=minima.get)
        bound = minima[best]
        veto = bound < -self.tol
        return EnvelopeVetoCertificate(
            abstain=veto,
            certificate_kind="STRUCTURAL_IMPOSSIBLE" if veto else "ENVELOPE_FEASIBLE_OR_UNKNOWN",
            zero_false_abstain_guaranteed=veto,
            envelope_upper_bound=bound,
            best_candidate=best,
            min_margins=minima,
            reason=(
                "Every legal candidate violates a necessary constraint beyond tolerance."
                if veto else "At least one candidate remains possible within tolerance."
            ),
        )

    certify = evaluate


@dataclass(frozen=True)
class AbstainSinkPrediction:
    decision: str
    abstain: bool
    selected_candidate: str | int | None
    score_mode: str
    selection_score: float
    s_abstain: float
    certificate: EnvelopeVetoCertificate | None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if not math.isfinite(self.s_abstain):
            result["s_abstain"] = None
        return result


@dataclass(frozen=True)
class AbstainSinkEvalReport:
    solvable_count: int
    unsolvable_count: int
    solvable_false_abstain_rate: float | None
    unsolvable_recall: float | None
    structural_veto_recall: float | None
    statistical_abstain_recall: float | None
    group_equal_false_abstain_rate: float | None
    baseline_no_sink_unsolvable_recall: float
    score_mode: str
    s_abstain: float
    power_audit: ConformalPowerAudit

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["power_audit"] = self.power_audit.to_dict()
        if not math.isfinite(self.s_abstain):
            result["s_abstain"] = None
        return result


@dataclass(frozen=True)
class _Menu:
    best: str | int
    top: float
    gap: float
    normalized: bool
    feature_margin: float
    certificate: EnvelopeVetoCertificate | None

    def confidence(self, mode: str, auto: bool) -> float:
        base = self.gap if mode == "margin_gap" else self.top
        # A positive external margin reduces the virtual sink logit by the
        # same amount. Keep the score on one side for consistent tie handling.
        if auto:
            base += self.feature_margin
        if self.certificate and (auto or mode == "margin_gap"):
            base += self.certificate.envelope_upper_bound
        return _validate_score_value("selection", base)


class AbstainSinkCalibrator:
    """Calibrate a virtual __ABSTAIN__ candidate with equal weight per solvable group.

    Auto uses the top-two gap on simplex or centered scores and the maximum
    otherwise. Choose margin_gap explicitly for arbitrary per-menu offsets.
    A singleton has gap zero. In auto, optional score_features or context_features
    are signed margins in score units. Their mean and the envelope bound adjust
    the comparison linearly. Explicit raw_max ignores these adjustments.

    The inflated quantile controls group-equal calibration error. Transfer to
    fresh groups requires exchangeability and a fixed scoring rule. Use an
    explicit mode for a prespecified statistical comparison.
    """

    def __init__(
        self,
        alpha_max: float = 0.05,
        *,
        score_mode: str = "auto",
        target_rel_se: float = 0.25,
        tol: float = 0.0,
    ) -> None:
        if score_mode not in ("auto", "raw_max", "margin_gap"):
            raise ValueError("score_mode must be auto, raw_max, or margin_gap")
        self.alpha_max = alpha_max
        self.target_rel_se = target_rel_se
        self.auto = score_mode == "auto"
        self.score_mode = score_mode
        self.veto = NecessaryEnvelopeVeto(tol)
        self.power_audit = conformal_group_power_audit(0, alpha_max, target_rel_se)
        self.s_abstain: float | None = None

    def _menu(
        self,
        scores: Mapping | Sequence,
        candidate_margins: Mapping | Sequence | None,
        legal_candidates: Sequence | None,
        score_features: Mapping | Sequence | None,
    ) -> _Menu:
        if isinstance(scores, Mapping):
            items = scores.items()
        elif _sequence(scores):
            if _sequence(legal_candidates) and all(isinstance(c, str) for c in legal_candidates):
                if len(legal_candidates) != len(scores) or len(set(legal_candidates)) != len(scores):
                    raise ValueError("named candidates must match each positional score exactly once")
                items = zip(legal_candidates, scores)
            else:
                items = enumerate(scores)
        else:
            raise ValueError("scores must be a mapping or sequence")
        clean = {_identifier(c, "candidate"): _validate_score_value(str(c), s) for c, s in items}
        if "__ABSTAIN__" in clean:
            raise ValueError("__ABSTAIN__ is reserved for the virtual candidate")
        legal = _legal_menu(clean, legal_candidates, "scores")
        best = max(legal, key=clean.get)
        top = clean[best]
        gap = top - max((clean[c] for c in legal if c != best), default=top)
        total = sum(clean.values())
        normalized = abs(total) < 1e-8 or (min(clean.values()) >= 0 and abs(total - 1) < 1e-8)

        cert = None
        if candidate_margins is not None:
            if _sequence(candidate_margins) and not any(
                isinstance(v, Mapping) and ("id" in v or "candidate_id" in v)
                for v in candidate_margins
            ):
                # Positional margins align with the full menu in score insertion order.
                if len(candidate_margins) != len(clean):
                    raise ValueError("positional margins must cover the full score menu")
                candidate_margins = dict(zip(clean, candidate_margins))
            cert = self.veto.evaluate(candidate_margins, legal_candidates=legal)

        adjustment = 0.0
        if self.auto and score_features is not None:
            if not isinstance(score_features, Mapping) and not _sequence(score_features):
                raise ValueError("score_features must be a mapping or sequence")
            values = score_features.values() if isinstance(score_features, Mapping) else score_features
            if values:
                adjustment = fmean(_validate_score_value("score_feature", v) for v in values)
        return _Menu(best, top, gap, normalized, adjustment, cert)

    def _record(self, row: Mapping[str, Any]) -> tuple[str, bool, _Menu]:
        if not isinstance(row, Mapping):
            raise ValueError("each menu record must be a mapping")
        group = str(_identifier(row.get("group_id"), "group_id")).strip()
        label = row.get("solvable")
        if type(label) not in (bool, int) or label not in (0, 1):
            raise ValueError("solvable must be boolean or 0/1")
        margins = next((row[k] for k in (
            "candidate_margins", "margins", "envelope_min_margins", "envelope_margins"
        ) if row.get(k) is not None), None)
        menu = self._menu(row.get("scores"), margins, row.get("legal_candidates"),
                          row.get("score_features", row.get("context_features")))
        return group, bool(label), menu

    def fit(self, calibration_records: Sequence[Mapping[str, Any]]) -> "AbstainSinkCalibrator":
        groups = defaultdict(list)
        normalized = True
        for row in calibration_records:
            group, solvable, menu = self._record(row)
            normalized &= menu.normalized
            if solvable:
                if menu.certificate and menu.certificate.abstain:
                    raise ValueError("structural impossibility contradicts a solvable calibration label")
                groups[group].append(menu)

        mode = self.score_mode
        if self.auto:
            mode = "margin_gap" if normalized else "raw_max"
        count = len(groups)
        audit = conformal_group_power_audit(count, self.alpha_max, self.target_rel_se)
        threshold = -math.inf
        if not audit.degenerate_full_set:
            # Negative confidence is nonconformity. The largest safe threshold
            # maximizes unsolvable recall since abstentions are nested in it.
            weighted = [
                (-menu.confidence(mode, self.auto), 1.0 / (count * len(menus)))
                for menus in groups.values() for menu in menus
            ]
            threshold = -_weighted_quantile(weighted, audit.tau)
        self.score_mode = mode
        self.power_audit = audit
        self.s_abstain = threshold
        return self

    calibrate = fit

    def _predict(self, menu: _Menu) -> AbstainSinkPrediction:
        if self.s_abstain is None:
            raise ValueError("fit the sink before prediction")
        score = menu.confidence(self.score_mode, self.auto)
        if menu.certificate and menu.certificate.abstain:
            decision = "STRUCTURAL_IMPOSSIBLE"
        elif self.s_abstain > score:
            decision = "STATISTICAL_ABSTAIN"
        else:
            decision = "SELECT_CANDIDATE"
        abstain = decision != "SELECT_CANDIDATE"
        return AbstainSinkPrediction(
            decision, abstain, None if abstain else menu.best, self.score_mode,
            score, self.s_abstain, menu.certificate,
        )

    def predict(
        self,
        scores: Sequence[float] | Mapping[str, float],
        *,
        candidate_margins: Mapping | Sequence | None = None,
        legal_candidates: Sequence[str | int] | None = None,
        score_features: Mapping[str, float] | Sequence[float] | None = None,
    ) -> AbstainSinkPrediction:
        """Filter by legal IDs, or give each positional score a unique string name."""
        return self._predict(self._menu(scores, candidate_margins, legal_candidates, score_features))

    def evaluate(self, eval_records: Sequence[Mapping[str, Any]]) -> AbstainSinkEvalReport:
        """Report group and row rates separately. Missing denominators return None."""
        by_group = defaultdict(list)
        solvable_count = unsolvable_count = false_abstains = structural = statistical = 0
        for row in eval_records:
            group, solvable, menu = self._record(row)
            pred = self._predict(menu)
            if solvable:
                by_group[group].append(pred.abstain)
                solvable_count += 1
                false_abstains += pred.abstain
            else:
                unsolvable_count += 1
                structural += pred.decision == "STRUCTURAL_IMPOSSIBLE"
                statistical += pred.decision == "STATISTICAL_ABSTAIN"
        if not (solvable_count or unsolvable_count):
            raise ValueError("eval_records must be nonempty")
        return AbstainSinkEvalReport(
            solvable_count=solvable_count,
            unsolvable_count=unsolvable_count,
            solvable_false_abstain_rate=false_abstains / solvable_count if solvable_count else None,
            unsolvable_recall=(structural + statistical) / unsolvable_count if unsolvable_count else None,
            structural_veto_recall=structural / unsolvable_count if unsolvable_count else None,
            statistical_abstain_recall=statistical / unsolvable_count if unsolvable_count else None,
            group_equal_false_abstain_rate=fmean(map(fmean, by_group.values())) if by_group else None,
            baseline_no_sink_unsolvable_recall=0.0,
            score_mode=self.score_mode,
            s_abstain=self.s_abstain,
            power_audit=self.power_audit,
        )


def build_demo_abstain_sink_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return disjoint calibration and evaluation groups of synthetic route menus."""
    def rows(split: str, count: int) -> list[dict[str, Any]]:
        records = []
        for i in range(count):
            group = f"{split}-{i}"
            gap = 0.25 + (i % 10) / 50
            records.append({"group_id": group, "scores": [gap, -gap], "solvable": True})
            if i % 2:
                records.append({"group_id": group, "scores": [0.01, -0.01], "solvable": False})
            else:
                records.append({"group_id": group, "scores": [0.45, -0.45], "solvable": False,
                                "envelope_min_margins": [-0.1, -0.3]})
        return records

    return rows("calibration", 320), rows("evaluation", 80)
