"""Tactile Physical-Instrument Lab UI Kit, Pre-Commit Receipt Ledger & Thin-Client IP Lockdown.

Complements `workshop/lab_ui.py` with generalized, 100% domain-neutral `#FAF8F4` research and
decision instrument primitives:
  1. Cryptographic SHA-256 (+ optional HMAC-SHA256) pre-commit prediction receipts locked at `t <= 0`
     using canonical half-up integer quantization (`math.floor(x * scale + 0.5)`) matching JS
     `Math.floor(x * scale + 0.5)` byte-for-byte (`build_prediction_receipt`, `verify_prediction_receipt`)
  2. Pass-1 (Baseline/Static) vs Counterfactual Pass-2 (Intervention/Shift) delta attribution bars
     (`compute_pass_delta_attribution`: signed deltas, L1 shift, Shannon entropy reduction in bits)
  3. Calibrated conformal interval bands (`build_conformal_band_spec`: empirical q80/q90 bands +
     `|empirical_cov - target_cov| <= 0.03` calibration badge)
  4. Zero-leakage pre/post-event timeline scrubber & `postEventReveal` segregation + poisoning proof
     (`segregate_post_event_reveal`, `verify_zero_post_event_leakage`, `compile_instrument_lab_html`)
  5. `<= 4,096 B` thin-client IP-lockdown shell generator & fail-closed anti-slop/anti-leak auditor
     (`compile_thin_client_bundle`, `verify_thin_client_lockdown`, `verify_instrument_lab_html`)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import hmac
import html as html_lib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

INSTRUMENT_BG_HEX: str = "#FAF8F4"
MAX_THIN_CLIENT_JS_BYTES: int = 4096
DEFAULT_BASIS_POINT_SCALE: int = 10_000
DEFAULT_CONFORMAL_MAX_GAP: float = 0.03
PRECOMMIT_RECEIPT_SCHEMA: str = "workshop-precommit-receipt/v1"
INSTRUMENT_SPEC_SCHEMA: str = "workshop-instrument-lab/v1"

_STANDALONE_CSP = (
    '<meta http-equiv="Content-Security-Policy" '
    'content="default-src \'none\'; script-src \'unsafe-inline\'; '
    'style-src \'unsafe-inline\'; img-src data:; connect-src \'none\'; '
    'base-uri \'none\'; form-action \'none\'" />'
)

_THIN_CLIENT_CSP = (
    '<meta http-equiv="Content-Security-Policy" '
    'content="default-src \'none\'; script-src \'self\'; '
    'style-src \'self\' \'unsafe-inline\'; img-src \'self\' data:; connect-src \'self\'; '
    'base-uri \'none\'; form-action \'none\'" />'
)

_FORBIDDEN_PRECOMMIT_KEYS = frozenset(
    {
        "postEventReveal",
        "post_event_reveal",
        "ground_truth",
        "actual_outcome",
        "realized_outcome",
        "realized_value",
        "realized_series",
        "future_series",
        "post_event_series",
    }
)

_LEAKED_WEIGHT_AND_PAYWALL_TOKENS: tuple[str, ...] = (
    "in_proj_w",
    "in_proj.weight",
    "qkv_w",
    "qkv_weight",
    "attn_out_w",
    "ffn1_w",
    "ffn1_weight",
    "ffn2_w",
    "ffn2_weight",
    "head_w",
    "ln1_gamma",
    "Float64Array",
    "Float32Array",
    "safetensors",
    "cblas_dgemm",
    "localStorage",
)

_DARK_SLOP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("DARK_MEDIA_QUERY", re.compile(r"prefers-color-scheme\s*:\s*dark", re.I)),
    (
        "DARK_BG_TOKEN",
        re.compile(
            r"(?:--bg|background(?:-color)?)\s*:\s*(?:#000(?:000)?|#0a0a0a|#0d1117|#0f172a|#111827|#121212|#1a1a2e|rgb\(\s*0\s*,\s*0\s*,\s*0\s*\))\b",
            re.I,
        ),
    ),
    ("NEON_CYBER_SLOP", re.compile(r"#(?:00ffcc|39ff14|ff00ff)\b", re.I)),
)

_EXTERNAL_URL_RE = re.compile(
    r"(?:src|href)\s*=\s*[\"'](?:https?:)?//|(?:https?://(?:cdn\.|unpkg\.com|cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com|fonts\.googleapis\.com))",
    re.I,
)
_EMPTY_CATCH_RE = re.compile(r"\bcatch\s*(?:\([^)]*\))?\s*\{\s*(?://[^\n]*\s*|/\*[\s\S]*?\*/\s*)*\}")
_SPEECH_SYNTH_RE = re.compile(r"\b(?:speechSynthesis|SpeechSynthesisUtterance)\b")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PredictionReceipt:
    schema: str
    case_id: str
    hypothesis_id: str
    pass_id: str
    model_revision: str
    commit_time_t: float
    commit_t_ms: int
    scale: int
    probs_bp: tuple[int, ...]
    scalars_q: dict[str, int]
    canonical_json: str
    sha256: str
    auth_mode: str
    hmac_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "case_id": self.case_id,
            "hypothesis_id": self.hypothesis_id,
            "pass_id": self.pass_id,
            "model_revision": self.model_revision,
            "commit_time_t": self.commit_time_t,
            "commit_t_ms": self.commit_t_ms,
            "scale": self.scale,
            "probs_bp": list(self.probs_bp),
            "scalars_q": dict(sorted(self.scalars_q.items())),
            "canonical_json": self.canonical_json,
            "sha256": self.sha256,
            "auth_mode": self.auth_mode,
            "hmac_sha256": self.hmac_sha256,
        }


@dataclass(frozen=True)
class ReceiptVerificationReport:
    passed: bool
    sha256_match: bool
    hmac_match: bool | None
    precommit_locked: bool
    expected_sha256: str
    actual_sha256: str
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "sha256_match": self.sha256_match,
            "hmac_match": self.hmac_match,
            "precommit_locked": self.precommit_locked,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class PassDeltaAttribution:
    labels: tuple[str, ...]
    per_label_deltas: tuple[dict[str, Any], ...]
    metric_deltas: dict[str, dict[str, float]]
    l1_shift: float
    total_variation: float
    pass1_entropy_bits: float
    pass2_entropy_bits: float
    entropy_reduction_bits: float
    top_choice_flipped: bool
    dominant_driver_label: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels": list(self.labels),
            "per_label_deltas": [dict(d) for d in self.per_label_deltas],
            "metric_deltas": {k: dict(v) for k, v in sorted(self.metric_deltas.items())},
            "l1_shift": round(self.l1_shift, 8),
            "total_variation": round(self.total_variation, 8),
            "pass1_entropy_bits": round(self.pass1_entropy_bits, 8),
            "pass2_entropy_bits": round(self.pass2_entropy_bits, 8),
            "entropy_reduction_bits": round(self.entropy_reduction_bits, 8),
            "top_choice_flipped": self.top_choice_flipped,
            "dominant_driver_label": self.dominant_driver_label,
        }


@dataclass(frozen=True)
class ConformalBandSpec:
    q80: float
    q90: float
    quantiles: dict[str, float]
    empirical_coverages: dict[str, float]
    primary_target: float
    primary_empirical_coverage: float
    calibration_gap: float
    max_calibration_gap: float
    calibrated: bool
    badge_status: str
    badge_label: str
    unit: str
    intervals: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "q80": round(self.q80, 6),
            "q90": round(self.q90, 6),
            "quantiles": dict(sorted(self.quantiles.items())),
            "empirical_coverages": dict(sorted(self.empirical_coverages.items())),
            "primary_target": self.primary_target,
            "primary_empirical_coverage": round(self.primary_empirical_coverage, 6),
            "calibration_gap": round(self.calibration_gap, 6),
            "max_calibration_gap": self.max_calibration_gap,
            "calibrated": self.calibrated,
            "badge_status": self.badge_status,
            "badge_label": self.badge_label,
            "unit": self.unit,
            "intervals": [dict(iv) for iv in self.intervals],
        }


@dataclass(frozen=True)
class ZeroLeakageAuditReport:
    passed: bool
    case_count: int
    max_prediction_diff: float
    receipt_hashes_identical: bool
    poisoned_hashes_match: bool
    redacted_hashes_match: bool
    precommit_keys_clean: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "case_count": self.case_count,
            "max_prediction_diff": self.max_prediction_diff,
            "receipt_hashes_identical": self.receipt_hashes_identical,
            "poisoned_hashes_match": self.poisoned_hashes_match,
            "redacted_hashes_match": self.redacted_hashes_match,
            "precommit_keys_clean": self.precommit_keys_clean,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class InstrumentHTMLAuditReport:
    passed: bool
    mode: str
    html_bytes: int
    client_js_bytes: int | None
    case_count: int
    spec_sha256: str
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "mode": self.mode,
            "html_bytes": self.html_bytes,
            "client_js_bytes": self.client_js_bytes,
            "case_count": self.case_count,
            "spec_sha256": self.spec_sha256,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class ThinClientBundle:
    html: str
    client_js: str
    client_js_bytes: int
    max_js_bytes: int
    api_endpoint: str
    html_sha256: str
    client_js_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_js_bytes": self.client_js_bytes,
            "max_js_bytes": self.max_js_bytes,
            "api_endpoint": self.api_endpoint,
            "html_bytes": len(self.html.encode("utf-8")),
            "html_sha256": self.html_sha256,
            "client_js_sha256": self.client_js_sha256,
        }


# ---------------------------------------------------------------------------
# 1. Half-Up Quantization & Pre-Commit Cryptographic SHA-256 / HMAC Receipts
# ---------------------------------------------------------------------------


def _require_finite_number(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{label} must be int/float (bool rejected), got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return fv


def quantize_half_up(value: float, scale: int = DEFAULT_BASIS_POINT_SCALE) -> int:
    """Signed half-up quantization `math.floor(x * scale + 0.5)` matching JS `Math.floor(x * scale + 0.5)`."""
    if type(scale) is not int or scale <= 0:
        raise ValueError(f"scale must be a positive int, got {scale!r}")
    fv = _require_finite_number(value, "value")
    return int(math.floor(fv * float(scale) + 0.5))


def _safe_json(data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return raw.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")


def _normalize_hmac_key(hmac_key: str | bytes | None) -> bytes | None:
    if hmac_key is None:
        return None
    if isinstance(hmac_key, bytes):
        if len(hmac_key) == 0:
            raise ValueError("hmac_key cannot be empty")
        return hmac_key
    if isinstance(hmac_key, str):
        if not hmac_key:
            raise ValueError("hmac_key cannot be empty")
        return hmac_key.encode("utf-8")
    raise TypeError("hmac_key must be str, bytes, or None")


def build_prediction_receipt(
    *,
    case_id: str,
    probabilities: Sequence[float],
    commit_time_t: float = 0.0,
    hypothesis_id: str = "top1",
    pass_id: str = "pass2",
    model_revision: str = "specialist-v14.1",
    scalars: Mapping[str, float] | None = None,
    scale: int = DEFAULT_BASIS_POINT_SCALE,
    hmac_key: str | bytes | None = None,
) -> PredictionReceipt:
    """Build a canonical SHA-256 (+ optional HMAC-SHA256) prediction receipt locked strictly at `t <= 0`."""
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id must be a non-empty string")
    t_val = _require_finite_number(commit_time_t, "commit_time_t")
    if t_val > 0.0:
        raise ValueError(
            f"PRECOMMIT_VIOLATION: prediction receipt must be locked at t <= 0 before post-event reveal (got t={t_val})"
        )
    if isinstance(probabilities, (str, bytes)) or not isinstance(probabilities, Sequence) or len(probabilities) == 0:
        raise ValueError("probabilities must be a non-empty numeric sequence")

    probs_bp: list[int] = []
    for idx, p in enumerate(probabilities):
        pv = _require_finite_number(p, f"probabilities[{idx}]")
        if pv < -1e-9 or pv > 1.0 + 1e-9:
            raise ValueError(f"probabilities[{idx}]={pv} outside [0, 1]")
        probs_bp.append(quantize_half_up(pv, scale))

    scalars_q: dict[str, int] = {}
    if scalars is not None:
        if not isinstance(scalars, Mapping):
            raise TypeError("scalars must be a mapping")
        for k, v in scalars.items():
            ks = str(k)
            if ks in _FORBIDDEN_PRECOMMIT_KEYS or ks.startswith(("post_event_", "realized_", "future_")):
                raise ValueError(f"PRECOMMIT_LEAK_KEY_FORBIDDEN: {ks!r}")
            scalars_q[ks] = quantize_half_up(_require_finite_number(v, f"scalars[{ks}]"), scale)

    commit_t_ms = quantize_half_up(t_val, 1000)
    if commit_t_ms > 0:
        raise ValueError(f"PRECOMMIT_VIOLATION: quantized commit_t_ms={commit_t_ms} > 0")

    preimage = {
        "case_id": case_id,
        "commit_t_ms": commit_t_ms,
        "hypothesis_id": str(hypothesis_id),
        "model_revision": str(model_revision),
        "pass_id": str(pass_id),
        "probs_bp": probs_bp,
        "scalars_q": dict(sorted(scalars_q.items())),
        "scale": int(scale),
        "schema": PRECOMMIT_RECEIPT_SCHEMA,
    }
    canonical_json = json.dumps(preimage, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    canonical_bytes = canonical_json.encode("utf-8")
    digest = hashlib.sha256(canonical_bytes).hexdigest()

    key_bytes = _normalize_hmac_key(hmac_key)
    hmac_hex: str | None = None
    auth_mode = "sha256"
    if key_bytes is not None:
        hmac_hex = hmac.new(key_bytes, canonical_bytes, hashlib.sha256).hexdigest()
        auth_mode = "hmac-sha256"

    return PredictionReceipt(
        schema=PRECOMMIT_RECEIPT_SCHEMA,
        case_id=case_id,
        hypothesis_id=str(hypothesis_id),
        pass_id=str(pass_id),
        model_revision=str(model_revision),
        commit_time_t=t_val,
        commit_t_ms=commit_t_ms,
        scale=int(scale),
        probs_bp=tuple(probs_bp),
        scalars_q=dict(sorted(scalars_q.items())),
        canonical_json=canonical_json,
        sha256=digest,
        auth_mode=auth_mode,
        hmac_sha256=hmac_hex,
    )


def verify_prediction_receipt(
    receipt: Mapping[str, Any] | PredictionReceipt,
    *,
    probabilities: Sequence[float] | None = None,
    scalars: Mapping[str, float] | None = None,
    hmac_key: str | bytes | None = None,
) -> ReceiptVerificationReport:
    """Verify pre-commit `t <= 0` timestamp lock, quantized preimage integrity, SHA-256, and HMAC-SHA256."""
    rec = receipt.to_dict() if isinstance(receipt, PredictionReceipt) else dict(receipt)
    violations: list[str] = []

    commit_t = float(rec.get("commit_time_t", 0.0))
    commit_t_ms = int(rec.get("commit_t_ms", 0))
    precommit_locked = (commit_t <= 0.0) and (commit_t_ms <= 0)
    if not precommit_locked:
        violations.append("PRECOMMIT_TIMESTAMP_AFTER_EVENT")

    scale = int(rec.get("scale", DEFAULT_BASIS_POINT_SCALE))
    if probabilities is not None:
        probs_bp = [quantize_half_up(p, scale) for p in probabilities]
        if probs_bp != list(rec.get("probs_bp", ())):
            violations.append("PROBS_BP_TAMPERED")
    else:
        probs_bp = [int(v) for v in rec.get("probs_bp", ())]

    if scalars is not None:
        scalars_q = {str(k): quantize_half_up(v, scale) for k, v in sorted(scalars.items())}
        if scalars_q != dict(rec.get("scalars_q", {})):
            violations.append("SCALARS_Q_TAMPERED")
    else:
        scalars_q = {str(k): int(v) for k, v in sorted(dict(rec.get("scalars_q", {})).items())}

    for sk in scalars_q:
        if sk in _FORBIDDEN_PRECOMMIT_KEYS or sk.startswith(("post_event_", "realized_", "future_")):
            violations.append(f"FORBIDDEN_PRECOMMIT_KEY:{sk}")

    preimage = {
        "case_id": str(rec.get("case_id", "")),
        "commit_t_ms": commit_t_ms,
        "hypothesis_id": str(rec.get("hypothesis_id", "")),
        "model_revision": str(rec.get("model_revision", "")),
        "pass_id": str(rec.get("pass_id", "")),
        "probs_bp": probs_bp,
        "scalars_q": scalars_q,
        "scale": scale,
        "schema": str(rec.get("schema", PRECOMMIT_RECEIPT_SCHEMA)),
    }
    expected_canonical = json.dumps(preimage, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    if rec.get("canonical_json") and str(rec["canonical_json"]) != expected_canonical:
        violations.append("CANONICAL_JSON_MISMATCH")

    expected_sha = hashlib.sha256(expected_canonical.encode("utf-8")).hexdigest()
    actual_sha = str(rec.get("sha256", ""))
    sha_ok = hmac.compare_digest(expected_sha, actual_sha)
    if not sha_ok:
        violations.append("SHA256_DIGEST_MISMATCH")

    key_bytes = _normalize_hmac_key(hmac_key)
    claimed_hmac = rec.get("hmac_sha256")
    auth_mode = str(rec.get("auth_mode", "sha256"))
    hmac_ok: bool | None = None
    if auth_mode == "hmac-sha256" or key_bytes is not None or claimed_hmac is not None:
        if key_bytes is None:
            hmac_ok = False
            violations.append("HMAC_KEY_REQUIRED_FOR_VERIFICATION")
        elif not isinstance(claimed_hmac, str) or not claimed_hmac:
            hmac_ok = False
            violations.append("MISSING_HMAC_SIGNATURE")
        else:
            expected_hmac = hmac.new(key_bytes, expected_canonical.encode("utf-8"), hashlib.sha256).hexdigest()
            hmac_ok = hmac.compare_digest(expected_hmac, claimed_hmac)
            if not hmac_ok:
                violations.append("HMAC_SIGNATURE_MISMATCH")

    return ReceiptVerificationReport(
        passed=len(violations) == 0,
        sha256_match=sha_ok,
        hmac_match=hmac_ok,
        precommit_locked=precommit_locked,
        expected_sha256=expected_sha,
        actual_sha256=actual_sha,
        violations=tuple(violations),
    )


def get_js_receipt_engine_source() -> str:
    """Return the self-contained pure-JS FIPS 180-4 SHA-256 + HMAC + half-up receipt engine."""
    return r"""
const SW_SHA256_K = [
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
];

function swUtf8Bytes(str) {
  const out = [];
  for (let i = 0; i < str.length; i++) {
    let c = str.charCodeAt(i);
    if (c < 0x80) out.push(c);
    else if (c < 0x800) out.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
    else if (c >= 0xd800 && c <= 0xdbff && i + 1 < str.length) {
      const c2 = str.charCodeAt(++i);
      const cp = 0x10000 + (((c & 0x3ff) << 10) | (c2 & 0x3ff));
      out.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 0x3f), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
    } else out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
  }
  return out;
}

function swSha256Bytes(msgBytes) {
  const H = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
  const bitLen = msgBytes.length * 8;
  const padded = msgBytes.slice();
  padded.push(0x80);
  while ((padded.length % 64) !== 56) padded.push(0);
  const hi = Math.floor(bitLen / 0x100000000);
  const lo = bitLen >>> 0;
  padded.push((hi>>>24)&255,(hi>>>16)&255,(hi>>>8)&255,hi&255,(lo>>>24)&255,(lo>>>16)&255,(lo>>>8)&255,lo&255);
  const W = new Array(64);
  const rotr = (x, n) => (x >>> n) | (x << (32 - n));
  for (let off = 0; off < padded.length; off += 64) {
    for (let i = 0; i < 16; i++) {
      const j = off + i * 4;
      W[i] = ((padded[j]<<24) | (padded[j+1]<<16) | (padded[j+2]<<8) | padded[j+3]) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const s0 = (rotr(W[i-15],7) ^ rotr(W[i-15],18) ^ (W[i-15]>>>3)) >>> 0;
      const s1 = (rotr(W[i-2],17) ^ rotr(W[i-2],19) ^ (W[i-2]>>>10)) >>> 0;
      W[i] = (W[i-16] + s0 + W[i-7] + s1) >>> 0;
    }
    let a=H[0],b=H[1],c=H[2],d=H[3],e=H[4],f=H[5],g=H[6],h=H[7];
    for (let i = 0; i < 64; i++) {
      const S1 = (rotr(e,6) ^ rotr(e,11) ^ rotr(e,25)) >>> 0;
      const ch = ((e & f) ^ ((~e) & g)) >>> 0;
      const t1 = (h + S1 + ch + SW_SHA256_K[i] + W[i]) >>> 0;
      const S0 = (rotr(a,2) ^ rotr(a,13) ^ rotr(a,22)) >>> 0;
      const maj = ((a & b) ^ (a & c) ^ (b & c)) >>> 0;
      const t2 = (S0 + maj) >>> 0;
      h=g; g=f; f=e; e=(d+t1)>>>0; d=c; c=b; b=a; a=(t1+t2)>>>0;
    }
    H[0]=(H[0]+a)>>>0; H[1]=(H[1]+b)>>>0; H[2]=(H[2]+c)>>>0; H[3]=(H[3]+d)>>>0;
    H[4]=(H[4]+e)>>>0; H[5]=(H[5]+f)>>>0; H[6]=(H[6]+g)>>>0; H[7]=(H[7]+h)>>>0;
  }
  const digest = [];
  for (let i = 0; i < 8; i++) {
    digest.push((H[i]>>>24)&255, (H[i]>>>16)&255, (H[i]>>>8)&255, H[i]&255);
  }
  return digest;
}

function swBytesToHex(bytes) {
  return bytes.map(b => b.toString(16).padStart(2, "0")).join("");
}

function swSha256Hex(str) {
  return swBytesToHex(swSha256Bytes(swUtf8Bytes(str)));
}

function swHmacSha256Hex(keyStr, msgStr) {
  let k = swUtf8Bytes(keyStr);
  if (k.length > 64) k = swSha256Bytes(k);
  while (k.length < 64) k.push(0);
  const oPad = k.map(b => b ^ 0x5c);
  const iPad = k.map(b => b ^ 0x36);
  const inner = swSha256Bytes(iPad.concat(swUtf8Bytes(msgStr)));
  return swBytesToHex(swSha256Bytes(oPad.concat(inner)));
}

function quantizeHalfUp(val, scale) {
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new Error("non-finite number rejected in quantizeHalfUp");
  }
  return Math.floor(val * scale + 0.5);
}

function swCanonicalJson(val) {
  if (val === null || typeof val !== "object") return JSON.stringify(val);
  if (Array.isArray(val)) return "[" + val.map(swCanonicalJson).join(",") + "]";
  const keys = Object.keys(val).sort();
  return "{" + keys.map(k => JSON.stringify(k) + ":" + swCanonicalJson(val[k])).join(",") + "}";
}

function buildPredictionReceiptJs(opts) {
  const scale = opts.scale || 10000;
  const commitT = (opts.commitTimeT === undefined) ? 0.0 : opts.commitTimeT;
  if (typeof commitT !== "number" || !Number.isFinite(commitT) || commitT > 0.0) {
    throw new Error("PRECOMMIT_VIOLATION: t must be <= 0");
  }
  const commitTMs = quantizeHalfUp(commitT, 1000);
  if (commitTMs > 0) throw new Error("PRECOMMIT_VIOLATION: commit_t_ms > 0");
  const probsBp = opts.probabilities.map(p => quantizeHalfUp(p, scale));
  const scalarsQ = {};
  if (opts.scalars) {
    Object.keys(opts.scalars).sort().forEach(k => {
      scalarsQ[k] = quantizeHalfUp(opts.scalars[k], scale);
    });
  }
  const preimage = {
    case_id: String(opts.caseId),
    commit_t_ms: commitTMs,
    hypothesis_id: String(opts.hypothesisId || "top1"),
    model_revision: String(opts.modelRevision || "specialist-v14.1"),
    pass_id: String(opts.passId || "pass2"),
    probs_bp: probsBp,
    scalars_q: scalarsQ,
    scale: scale,
    schema: "workshop-precommit-receipt/v1"
  };
  const canonical = swCanonicalJson(preimage);
  const sha = swSha256Hex(canonical);
  const hmac = opts.hmacKey ? swHmacSha256Hex(String(opts.hmacKey), canonical) : null;
  return {
    canonical_json: canonical,
    sha256: sha,
    auth_mode: opts.hmacKey ? "hmac-sha256" : "sha256",
    hmac_sha256: hmac,
    probs_bp: probsBp,
    scalars_q: scalarsQ,
    commit_t_ms: commitTMs
  };
}
""".strip()


# ---------------------------------------------------------------------------
# 2. Pass-1 vs Counterfactual Pass-2 Delta Attribution
# ---------------------------------------------------------------------------


def _shannon_entropy_bits(probs: Sequence[float]) -> float:
    ent = 0.0
    for p in probs:
        if p > 0.0:
            ent -= p * math.log2(p)
    return ent


def _validate_prob_vector(probs: Sequence[float], name: str) -> list[float]:
    if isinstance(probs, (str, bytes)) or not isinstance(probs, Sequence) or len(probs) == 0:
        raise ValueError(f"{name} must be a non-empty probability sequence")
    clean = [_require_finite_number(v, f"{name}[{i}]") for i, v in enumerate(probs)]
    if any(v < 0.0 for v in clean):
        raise ValueError(f"{name} contains negative probability")
    total = sum(clean)
    if abs(total - 1.0) > 1e-3:
        raise ValueError(f"{name} must sum to 1.0 (+/- 1e-3), got {total:.6f}")
    return [v / total for v in clean]


def compute_pass_delta_attribution(
    pass1_probs: Sequence[float],
    pass2_probs: Sequence[float],
    *,
    labels: Sequence[str] | None = None,
    pass1_metrics: Mapping[str, float] | None = None,
    pass2_metrics: Mapping[str, float] | None = None,
    scale: int = DEFAULT_BASIS_POINT_SCALE,
) -> PassDeltaAttribution:
    """Compute signed Pass-1 (Baseline/Static) -> Pass-2 (Intervention/Shift) probability & entropy deltas."""
    p1 = _validate_prob_vector(pass1_probs, "pass1_probs")
    p2 = _validate_prob_vector(pass2_probs, "pass2_probs")
    if len(p1) != len(p2):
        raise ValueError(f"pass1_probs length {len(p1)} != pass2_probs length {len(p2)}")

    if labels is not None:
        if len(labels) != len(p1):
            raise ValueError(f"labels length {len(labels)} != probability count {len(p1)}")
        lbls = tuple(str(x) for x in labels)
    else:
        lbls = tuple(f"H{i}" for i in range(len(p1)))

    rows: list[dict[str, Any]] = []
    l1_shift = 0.0
    best_abs_delta = -1.0
    dominant_label = lbls[0]

    for lbl, v1, v2 in zip(lbls, p1, p2):
        delta = v2 - v1
        abs_d = abs(delta)
        l1_shift += abs_d
        if abs_d > best_abs_delta:
            best_abs_delta = abs_d
            dominant_label = lbl
        rows.append(
            {
                "label": lbl,
                "pass1": round(v1, 8),
                "pass2": round(v2, 8),
                "delta": round(delta, 8),
                "delta_bp": quantize_half_up(delta, scale),
            }
        )

    metric_deltas: dict[str, dict[str, float]] = {}
    if pass1_metrics is not None or pass2_metrics is not None:
        m1 = dict(pass1_metrics or {})
        m2 = dict(pass2_metrics or {})
        if set(m1.keys()) != set(m2.keys()):
            raise ValueError("pass1_metrics and pass2_metrics must define identical metric keys")
        for mk in sorted(m1.keys()):
            mv1 = _require_finite_number(m1[mk], f"pass1_metrics[{mk}]")
            mv2 = _require_finite_number(m2[mk], f"pass2_metrics[{mk}]")
            metric_deltas[str(mk)] = {
                "pass1": round(mv1, 8),
                "pass2": round(mv2, 8),
                "delta": round(mv2 - mv1, 8),
            }

    h1 = _shannon_entropy_bits(p1)
    h2 = _shannon_entropy_bits(p2)
    top1_idx = max(range(len(p1)), key=lambda i: p1[i])
    top2_idx = max(range(len(p2)), key=lambda i: p2[i])

    return PassDeltaAttribution(
        labels=lbls,
        per_label_deltas=tuple(rows),
        metric_deltas=metric_deltas,
        l1_shift=l1_shift,
        total_variation=0.5 * l1_shift,
        pass1_entropy_bits=h1,
        pass2_entropy_bits=h2,
        entropy_reduction_bits=h1 - h2,
        top_choice_flipped=(top1_idx != top2_idx),
        dominant_driver_label=dominant_label,
    )


# ---------------------------------------------------------------------------
# 3. Calibrated Conformal Interval Bands (q80, q90 + <= 0.03 Calibration Badge)
# ---------------------------------------------------------------------------


def _conformal_quantile(sorted_residuals: Sequence[float], target_cov: float) -> float:
    n = len(sorted_residuals)
    rank = min(n, max(1, int(math.ceil((n + 1) * target_cov))))
    return float(sorted_residuals[rank - 1])


def build_conformal_band_spec(
    calibration_residuals: Sequence[float],
    *,
    point_estimates: Sequence[float] = (),
    eval_residuals: Sequence[float] | None = None,
    target_coverages: Sequence[float] = (0.80, 0.90),
    primary_target: float = 0.90,
    max_calibration_gap: float = DEFAULT_CONFORMAL_MAX_GAP,
    unit: str = "",
) -> ConformalBandSpec:
    """Compute finite-sample conformal q80/q90 bands and `|empirical_cov - target_cov| <= 0.03` badge."""
    if isinstance(calibration_residuals, (str, bytes)) or not isinstance(calibration_residuals, Sequence) or len(calibration_residuals) < 2:
        raise ValueError("calibration_residuals must contain at least 2 non-negative finite residuals")

    cal = sorted(_require_finite_number(r, f"calibration_residuals[{i}]") for i, r in enumerate(calibration_residuals))
    if cal[0] < 0.0:
        raise ValueError("calibration_residuals must be non-negative")

    eval_res = (
        [_require_finite_number(r, f"eval_residuals[{i}]") for i, r in enumerate(eval_residuals)]
        if eval_residuals is not None
        else cal
    )
    if len(eval_res) == 0 or any(r < 0.0 for r in eval_res):
        raise ValueError("eval_residuals must be non-empty and non-negative")

    pt_target = _require_finite_number(primary_target, "primary_target")
    if not (0.0 < pt_target < 1.0):
        raise ValueError("primary_target must lie strictly in (0, 1)")
    max_gap = _require_finite_number(max_calibration_gap, "max_calibration_gap")
    if max_gap < 0.0 or max_gap >= 0.5:
        raise ValueError("max_calibration_gap must lie in [0, 0.5)")

    cov_targets = sorted({0.80, 0.90, pt_target, *(float(c) for c in target_coverages)})
    for c in cov_targets:
        if not (0.0 < c < 1.0):
            raise ValueError(f"target coverage {c} must lie in (0, 1)")

    quantiles: dict[str, float] = {}
    emp_covs: dict[str, float] = {}
    for c in cov_targets:
        key = f"q{int(round(c * 100))}"
        qv = _conformal_quantile(cal, c)
        quantiles[key] = round(qv, 6)
        covered = sum(1 for r in eval_res if r <= qv + 1e-12)
        emp_covs[key] = round(covered / float(len(eval_res)), 6)

    q80 = quantiles["q80"]
    q90 = quantiles["q90"]
    primary_key = f"q{int(round(pt_target * 100))}"
    primary_emp = emp_covs[primary_key]
    gap = abs(primary_emp - pt_target)
    calibrated = gap <= (max_gap + 1e-12)
    status = "CALIBRATED" if calibrated else "DRIFT_ALERT"
    signed_pct = (primary_emp - pt_target) * 100.0
    unit_suffix = f" {unit}" if unit else ""
    badge_label = (
        f"{int(round(pt_target * 100))}% Band (±{quantiles[primary_key]:.2f}{unit_suffix}) · "
        f"Emp {primary_emp * 100.0:.1f}% (Δ {signed_pct:+.1f}%, {status})"
    )

    intervals: list[dict[str, Any]] = []
    for idx, y_raw in enumerate(point_estimates):
        yv = _require_finite_number(y_raw, f"point_estimates[{idx}]")
        intervals.append(
            {
                "index": idx,
                "point": round(yv, 6),
                "band_80": [round(yv - q80, 6), round(yv + q80, 6)],
                "band_90": [round(yv - q90, 6), round(yv + q90, 6)],
            }
        )

    return ConformalBandSpec(
        q80=q80,
        q90=q90,
        quantiles=quantiles,
        empirical_coverages=emp_covs,
        primary_target=pt_target,
        primary_empirical_coverage=primary_emp,
        calibration_gap=gap,
        max_calibration_gap=max_gap,
        calibrated=calibrated,
        badge_status=status,
        badge_label=badge_label,
        unit=unit,
        intervals=tuple(intervals),
    )


# ---------------------------------------------------------------------------
# 4. Zero-Leakage Timeline Segregation (`preCommitInput` vs `postEventReveal`)
# ---------------------------------------------------------------------------


def _scan_forbidden_precommit_keys(obj: Any, path: str = "preCommitInput") -> list[str]:
    issues: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in _FORBIDDEN_PRECOMMIT_KEYS or ks.startswith(("post_event_", "realized_", "future_")):
                issues.append(f"LEAK_KEY_IN_PRECOMMIT:{path}.{ks}")
            issues.extend(_scan_forbidden_precommit_keys(v, f"{path}.{ks}"))
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        for idx, item in enumerate(obj):
            issues.extend(_scan_forbidden_precommit_keys(item, f"{path}[{idx}]"))
    return issues


def segregate_post_event_reveal(spec_or_case: Mapping[str, Any]) -> dict[str, Any]:
    """Partition timeline frames (`t <= 0` vs `t > 0`) and outcomes into `preCommitInput` and `postEventReveal`."""
    if "cases" in spec_or_case:
        cloned = dict(copy.deepcopy(spec_or_case))
        cloned["cases"] = [segregate_post_event_reveal(c) for c in spec_or_case["cases"]]
        return cloned

    raw = copy.deepcopy(dict(spec_or_case))
    case_id = str(raw.get("id", raw.get("case_id", "case_0")))

    if "preCommitInput" in raw:
        pre = dict(raw["preCommitInput"])
        post = dict(raw.get("postEventReveal") or {})
    else:
        timeline = list(raw.get("timeline", ()))
        pre_frames = []
        post_frames = []
        for frame in timeline:
            t_val = _require_finite_number(frame["t"], f"{case_id}.timeline.t")
            if t_val <= 0.0:
                pre_frames.append({"t": t_val, "value": _require_finite_number(frame["value"], f"{case_id}.value")})
            else:
                post_frames.append({"t": t_val, "value": _require_finite_number(frame["value"], f"{case_id}.value")})

        pre = {
            " observed_series".strip(): pre_frames,
            "labels": list(raw["labels"]),
            "pass1_label": str(raw.get("pass1_label", "Pass-1 · Static Baseline")),
            "pass2_label": str(raw.get("pass2_label", "Pass-2 · Counterfactual Shift")),
            "pass1_probs": [float(x) for x in raw["pass1_probs"]],
            "pass2_probs": [float(x) for x in raw["pass2_probs"]],
            "forecast_point": _require_finite_number(raw.get("forecast_point", 0.0), f"{case_id}.forecast_point"),
            "band_80": [float(x) for x in raw.get("band_80", (-1.0, 1.0))],
            "band_90": [float(x) for x in raw.get("band_90", (-1.5, 1.5))],
        }
        if "context_features" in raw:
            pre["context_features"] = copy.deepcopy(raw["context_features"])

        post = {
            "realized_series": post_frames,
            "ground_truth_label": str(raw.get("ground_truth_label", "")),
            "realized_endpoint": float(raw.get("realized_endpoint", post_frames[-1]["value"] if post_frames else 0.0)),
        }

    leak_issues = _scan_forbidden_precommit_keys(pre)
    if leak_issues:
        raise ValueError("Pre-commit input contains post-event leak keys: " + "; ".join(leak_issues))

    for idx, fr in enumerate(pre.get("observed_series", ())):
        if _require_finite_number(fr["t"], f"{case_id}.preCommitInput.observed_series[{idx}].t") > 0.0:
            raise ValueError(f"{case_id}: preCommitInput.observed_series[{idx}] has post-event timestamp t={fr['t']} > 0")

    for idx, fr in enumerate(post.get("realized_series", ())):
        if _require_finite_number(fr["t"], f"{case_id}.postEventReveal.realized_series[{idx}].t") <= 0.0:
            raise ValueError(
                f"{case_id}: postEventReveal.realized_series[{idx}] must have strictly positive timestamp t > 0"
            )

    delta_attr = compute_pass_delta_attribution(
        pre["pass1_probs"],
        pre["pass2_probs"],
        labels=pre["labels"],
    )
    pre["delta_attribution"] = delta_attr.to_dict()

    return {
        "id": case_id,
        "title": str(raw.get("title", case_id)),
        "summary": str(raw.get("summary", "")),
        "slice": str(raw.get("slice", "nominal")),
        "preCommitInput": pre,
        "postEventReveal": post,
    }


def _default_precommit_predictor(case: Mapping[str, Any]) -> dict[str, Any]:
    pre = case["preCommitInput"]
    return {
        "probabilities": [float(p) for p in pre["pass2_probs"]],
        "scalars": {
            "forecast_point": float(pre["forecast_point"]),
            "l1_shift": float(pre["delta_attribution"]["l1_shift"]),
        },
    }


def verify_zero_post_event_leakage(
    spec: Mapping[str, Any],
    *,
    predictor_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    hmac_key: str | bytes | None = None,
) -> ZeroLeakageAuditReport:
    """Prove via adversarial poisoning and deletion that `postEventReveal` has 0.0 effect on pre-commit outputs."""
    violations: list[str] = []
    try:
        segregated = segregate_post_event_reveal(spec)
    except ValueError as exc:
        return ZeroLeakageAuditReport(
            passed=False,
            case_count=0,
            max_prediction_diff=float("inf"),
            receipt_hashes_identical=False,
            poisoned_hashes_match=False,
            redacted_hashes_match=False,
            precommit_keys_clean=False,
            violations=(str(exc),),
        )

    cases = segregated.get("cases", ())
    if not cases:
        return ZeroLeakageAuditReport(
            passed=False,
            case_count=0,
            max_prediction_diff=0.0,
            receipt_hashes_identical=False,
            poisoned_hashes_match=False,
            redacted_hashes_match=False,
            precommit_keys_clean=True,
            violations=("EMPTY_CASES",),
        )

    eval_fn = predictor_fn or _default_precommit_predictor
    poisoned_spec = copy.deepcopy(segregated)
    redacted_spec = copy.deepcopy(segregated)

    for c in poisoned_spec["cases"]:
        c["postEventReveal"] = {
            "realized_series": [{"t": 0.5, "value": 999999.25}, {"t": 1.0, "value": -888888.75}],
            "ground_truth_label": "__POISONED_ADVERSARIAL_OUTCOME__",
            "realized_endpoint": 999999.25,
        }
    for c in redacted_spec["cases"]:
        c.pop("postEventReveal", None)

    max_diff = 0.0
    poison_hashes_ok = True
    redact_hashes_ok = True
    keys_clean = True

    for base_c, pois_c, red_c in zip(segregated["cases"], poisoned_spec["cases"], redacted_spec["cases"]):
        cid = str(base_c["id"])
        leak_keys = _scan_forbidden_precommit_keys(base_c["preCommitInput"])
        if leak_keys:
            keys_clean = False
            violations.extend(leak_keys)

        pred_base = eval_fn(base_c)
        pred_pois = eval_fn(pois_c)
        pred_red = eval_fn(red_c)

        p_base = [float(x) for x in pred_base["probabilities"]]
        p_pois = [float(x) for x in pred_pois["probabilities"]]
        p_red = [float(x) for x in pred_red["probabilities"]]
        for a, b, d in zip(p_base, p_pois, p_red):
            max_diff = max(max_diff, abs(a - b), abs(a - d))

        s_base = {str(k): float(v) for k, v in dict(pred_base.get("scalars") or {}).items()}
        s_pois = {str(k): float(v) for k, v in dict(pred_pois.get("scalars") or {}).items()}
        s_red = {str(k): float(v) for k, v in dict(pred_red.get("scalars") or {}).items()}
        for k in set(s_base) | set(s_pois) | set(s_red):
            vb = s_base.get(k, 0.0)
            max_diff = max(max_diff, abs(vb - s_pois.get(k, float("inf"))), abs(vb - s_red.get(k, float("inf"))))

        rec_base = build_prediction_receipt(
            case_id=cid,
            probabilities=p_base,
            scalars=s_base,
            commit_time_t=0.0,
            hmac_key=hmac_key,
        )
        rec_pois = build_prediction_receipt(
            case_id=cid,
            probabilities=p_pois,
            scalars=s_pois,
            commit_time_t=0.0,
            hmac_key=hmac_key,
        )
        rec_red = build_prediction_receipt(
            case_id=cid,
            probabilities=p_red,
            scalars=s_red,
            commit_time_t=0.0,
            hmac_key=hmac_key,
        )
        if rec_base.sha256 != rec_pois.sha256 or rec_base.hmac_sha256 != rec_pois.hmac_sha256:
            poison_hashes_ok = False
            violations.append(f"POST_EVENT_LEAKAGE_ON_POISON:{cid}")
        if rec_base.sha256 != rec_red.sha256 or rec_base.hmac_sha256 != rec_red.hmac_sha256:
            redact_hashes_ok = False
            violations.append(f"POST_EVENT_LEAKAGE_ON_DELETE:{cid}")

    if max_diff > 0.0:
        violations.append(f"NONZERO_PRECOMMIT_SENSITIVITY:{max_diff:.3e}")

    hashes_identical = poison_hashes_ok and redact_hashes_ok
    return ZeroLeakageAuditReport(
        passed=(len(violations) == 0 and max_diff == 0.0 and hashes_identical and keys_clean),
        case_count=len(cases),
        max_prediction_diff=max_diff,
        receipt_hashes_identical=hashes_identical,
        poisoned_hashes_match=poison_hashes_ok,
        redacted_hashes_match=redact_hashes_ok,
        precommit_keys_clean=keys_clean,
        violations=tuple(dict.fromkeys(violations)),
    )


# ---------------------------------------------------------------------------
# Demo Builder, Standalone `#FAF8F4` Instrument Compiler & Thin-Client Bundle
# ---------------------------------------------------------------------------


def build_demo_instrument_spec() -> dict[str, Any]:
    """Build a 100% domain-neutral physical-instrument pre-commit & counterfactual replay spec."""
    calibration_residuals = [
        0.12, 0.18, 0.22, 0.25, 0.29, 0.31, 0.35, 0.39, 0.44, 0.48,
        0.52, 0.57, 0.61, 0.66, 0.72, 0.79, 0.84, 0.91, 1.04, 1.28,
    ]
    eval_residuals = [
        0.15, 0.21, 0.28, 0.33, 0.37, 0.42, 0.46, 0.51, 0.55, 0.60,
        0.64, 0.69, 0.74, 0.81, 0.86, 0.89, 0.93, 0.98, 1.15, 1.34,
    ]
    forecasts = [14.20, 18.60, 11.40, 16.05]
    conformal = build_conformal_band_spec(
        calibration_residuals,
        point_estimates=forecasts,
        eval_residuals=eval_residuals,
        primary_target=0.90,
        max_calibration_gap=0.03,
        unit="kPa",
    )

    labels = ["Hold Nominal Valve", "Stage Auxiliary Bypass", "Shed Load Immediate"]
    raw_cases = [
        {
            "id": "inst_01",
            "title": "Case 01 · Upstream Pressure Surge Under Sensor Dropout",
            "summary": "Observe t = -1.0..0.0s manifold pressure, compare Static Pass-1 vs Counterfactual Pass-2 bypass attribution, and lock a SHA-256 pre-commit receipt before t > 0 reveal.",
            "slice": "shifted_sensor",
            "labels": labels,
            "pass1_probs": [0.58, 0.30, 0.12],
            "pass2_probs": [0.14, 0.74, 0.12],
            "forecast_point": forecasts[0],
            "band_80": conformal.intervals[0]["band_80"],
            "band_90": conformal.intervals[0]["band_90"],
            "ground_truth_label": "Stage Auxiliary Bypass",
            "realized_endpoint": 14.52,
            "timeline": [
                {"t": -1.0, "value": 10.4},
                {"t": -0.75, "value": 11.1},
                {"t": -0.5, "value": 12.0},
                {"t": -0.25, "value": 12.9},
                {"t": 0.0, "value": 13.6},
                {"t": 0.25, "value": 13.95},
                {"t": 0.5, "value": 14.22},
                {"t": 0.75, "value": 14.40},
                {"t": 1.0, "value": 14.52},
            ],
        },
        {
            "id": "inst_02",
            "title": "Case 02 · Rapid Crest Requiring Load Shed",
            "summary": "Counterfactual acoustic channel resolves Pass-1 ambiguity and reduces Shannon entropy by 0.69 bits prior to t = 0 commit.",
            "slice": "high_gradient",
            "labels": labels,
            "pass1_probs": [0.36, 0.38, 0.26],
            "pass2_probs": [0.06, 0.15, 0.79],
            "forecast_point": forecasts[1],
            "band_80": conformal.intervals[1]["band_80"],
            "band_90": conformal.intervals[1]["band_90"],
            "ground_truth_label": "Shed Load Immediate",
            "realized_endpoint": 18.12,
            "timeline": [
                {"t": -1.0, "value": 12.2},
                {"t": -0.75, "value": 13.5},
                {"t": -0.5, "value": 14.9},
                {"t": -0.25, "value": 16.1},
                {"t": 0.0, "value": 17.2},
                {"t": 0.25, "value": 17.6},
                {"t": 0.5, "value": 17.88},
                {"t": 0.75, "value": 18.04},
                {"t": 1.0, "value": 18.12},
            ],
        },
        {
            "id": "inst_03",
            "title": "Case 03 · Steady Laminar Equilibrium",
            "summary": "Both Pass-1 and Counterfactual Pass-2 remain invariant under probe perturbation; nominal valve hold preserved.",
            "slice": "nominal",
            "labels": labels,
            "pass1_probs": [0.81, 0.14, 0.05],
            "pass2_probs": [0.84, 0.12, 0.04],
            "forecast_point": forecasts[2],
            "band_80": conformal.intervals[2]["band_80"],
            "band_90": conformal.intervals[2]["band_90"],
            "ground_truth_label": "Hold Nominal Valve",
            "realized_endpoint": 11.28,
            "timeline": [
                {"t": -1.0, "value": 11.1},
                {"t": -0.75, "value": 11.2},
                {"t": -0.5, "value": 11.25},
                {"t": -0.25, "value": 11.30},
                {"t": 0.0, "value": 11.34},
                {"t": 0.25, "value": 11.33},
                {"t": 0.5, "value": 11.30},
                {"t": 0.75, "value": 11.29},
                {"t": 1.0, "value": 11.28},
            ],
        },
        {
            "id": "inst_04",
            "title": "Case 04 · Disguised Oscillation Reversal",
            "summary": "Static snapshot favors nominal hold, while counterfactual damping probe shifts +5400 bp toward auxiliary bypass.",
            "slice": "shifted_sensor",
            "labels": labels,
            "pass1_probs": [0.62, 0.24, 0.14],
            "pass2_probs": [0.12, 0.78, 0.10],
            "forecast_point": forecasts[3],
            "band_80": conformal.intervals[3]["band_80"],
            "band_90": conformal.intervals[3]["band_90"],
            "ground_truth_label": "Stage Auxiliary Bypass",
            "realized_endpoint": 15.74,
            "timeline": [
                {"t": -1.0, "value": 14.8},
                {"t": -0.75, "value": 14.3},
                {"t": -0.5, "value": 14.6},
                {"t": -0.25, "value": 15.1},
                {"t": 0.0, "value": 15.55},
                {"t": 0.25, "value": 15.66},
                {"t": 0.5, "value": 15.70},
                {"t": 0.75, "value": 15.72},
                {"t": 1.0, "value": 15.74},
            ],
        },
    ]

    spec = {
        "schema": INSTRUMENT_SPEC_SCHEMA,
        "title": "Pre-Commit Counterfactual & Conformal Decision Instrument",
        "subtitle": "Inspect t <= 0 observations, audit Pass-1 -> Pass-2 attribution & q80/q90 conformal bands, and seal a SHA-256 receipt before post-event reveal.",
        "unit": "kPa",
        "model_revision": "ibm-granite-specialist-v14.1",
        "conformal": conformal.to_dict(),
        "cases": raw_cases,
    }
    return segregate_post_event_reveal(spec)


def validate_instrument_spec(spec: Mapping[str, Any]) -> list[str]:
    """Validate an InstrumentLabSpec mapping and return any structural or leak violations."""
    errors: list[str] = []
    if not isinstance(spec, Mapping):
        return ["spec must be a mapping"]
    for req in ("title", "subtitle", "unit", "conformal", "cases"):
        if req not in spec:
            errors.append(f"missing top-level field {req!r}")
    cases = spec.get("cases")
    if not isinstance(cases, Sequence) or len(cases) == 0:
        errors.append("cases must be a non-empty sequence")
        return errors

    for idx, c in enumerate(cases):
        if not isinstance(c, Mapping):
            errors.append(f"cases[{idx}] must be a mapping")
            continue
        if "preCommitInput" not in c or "postEventReveal" not in c:
            errors.append(f"cases[{idx}] must be segregated into preCommitInput and postEventReveal")
            continue
        pre = c["preCommitInput"]
        errors.extend(_scan_forbidden_precommit_keys(pre, f"cases[{idx}].preCommitInput"))
        for fr in pre.get("observed_series", ()):
            if float(fr.get("t", 1.0)) > 0.0:
                errors.append(f"cases[{idx}].preCommitInput contains post-event frame t={fr.get('t')}")
        for fr in c["postEventReveal"].get("realized_series", ()):
            if float(fr.get("t", 0.0)) <= 0.0:
                errors.append(f"cases[{idx}].postEventReveal contains non-positive frame t={fr.get('t')}")
    return errors


_INSTRUMENT_CSS = """
:root {
  --bg: #FAF8F4;
  --panel: #F3EFE7;
  --surface: #FFFFFF;
  --ink: #181715;
  --muted: #5C574F;
  --line: #D8D0C1;
  --line-strong: #ABA18F;
  --cobalt: #1D4ED8;
  --emerald: #0F766E;
  --vermilion: #C83E2B;
  --amber: #B45309;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 15px;
  line-height: 1.45;
  font-variant-numeric: tabular-nums;
}
.shell { max-width: 1320px; margin: 0 auto; padding: 16px 18px 36px; }
.masthead {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
  gap: 12px; padding-bottom: 12px; border-bottom: 1.5px solid var(--ink); margin-bottom: 14px;
}
.eyebrow {
  font-family: var(--mono); font-size: 11px; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--muted);
}
h1 { font-size: clamp(19px, 2.3vw, 26px); margin: 3px 0; letter-spacing: -0.02em; }
.subtitle { margin: 0; color: var(--muted); font-size: 13px; max-width: 76ch; }
.badge {
  font-family: var(--mono); font-size: 12px; padding: 6px 10px;
  border-radius: 5px; border: 1px solid var(--line-strong); background: var(--surface);
}
.badge.ok { border-color: var(--emerald); color: var(--emerald); }
.badge.warn { border-color: var(--vermilion); color: var(--vermilion); }
.grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; }
@media (max-width: 920px) { .grid { grid-template-columns: 1fr; } }
.card {
  background: var(--surface); border: 1px solid var(--line);
  border-radius: 8px; padding: 14px;
}
.section-title {
  font-family: var(--mono); font-size: 11px; text-transform: uppercase;
  letter-spacing: 0.07em; color: var(--muted); margin: 0 0 10px;
}
button, select {
  font-family: var(--sans); font-size: 13px; font-weight: 600;
  color: var(--ink); background: var(--surface);
  border: 1px solid var(--line-strong); border-radius: 6px;
  min-height: 44px; padding: 0 12px; cursor: pointer;
}
button.primary { background: var(--ink); color: var(--bg); border-color: var(--ink); }
button:disabled { opacity: 0.48; cursor: not-allowed; }
.toolbar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
.scrubber { display: flex; gap: 10px; align-items: center; margin-top: 10px; }
.scrubber input[type="range"] { flex: 1; min-height: 44px; }
.receipt-box {
  font-family: var(--mono); font-size: 12px; background: var(--panel);
  border: 1px solid var(--line-strong); border-radius: 6px; padding: 10px;
  word-break: break-all; margin-top: 10px;
}
.delta-row { margin-bottom: 10px; }
.delta-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 3px; }
.bar-track {
  position: relative; height: 12px; background: var(--panel);
  border: 1px solid var(--line); border-radius: 4px; overflow: hidden;
}
.bar-fill { position: absolute; top: 0; bottom: 0; }
.meta-strip {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
  margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--line);
  font-family: var(--mono); font-size: 12px;
}
"""


def compile_instrument_lab_html(spec: Mapping[str, Any]) -> str:
    """Compile a segregated InstrumentLabSpec into a single offline `#FAF8F4` CSP-locked HTML instrument."""
    segregated = segregate_post_event_reveal(spec)
    errs = validate_instrument_spec(segregated)
    if errs:
        raise ValueError("Invalid InstrumentLabSpec:\n  - " + "\n  - ".join(errs))

    conf = segregated["conformal"]
    badge_cls = "ok" if conf.get("calibrated", False) else "warn"
    spec_json = _safe_json(segregated)
    receipt_js = get_js_receipt_engine_source()
    title_esc = html_lib.escape(str(segregated["title"]))
    subtitle_esc = html_lib.escape(str(segregated["subtitle"]))
    badge_esc = html_lib.escape(str(conf.get("badge_label", "Conformal Band")))
    first_title = html_lib.escape(str(segregated["cases"][0]["title"]))

    ui_js = r"""
(function() {
  const SPEC = JSON.parse(document.getElementById("instrument-lab-spec").textContent);
  const caseSelect = document.getElementById("case-select");
  const prevBtn = document.getElementById("prev-btn");
  const nextBtn = document.getElementById("next-btn");
  const lockBtn = document.getElementById("lock-receipt-btn");
  const resetBtn = document.getElementById("reset-lock-btn");
  const hypSelect = document.getElementById("hypothesis-select");
  const scrubber = document.getElementById("timeline-scrubber");
  const timeLabel = document.getElementById("time-readout");
  const phaseBadge = document.getElementById("phase-badge");
  const receiptBox = document.getElementById("receipt-ledger");
  const deltaContainer = document.getElementById("delta-bars");
  const metaStrip = document.getElementById("delta-meta");
  const bandReadout = document.getElementById("conformal-readout");
  const summaryEl = document.getElementById("case-summary");
  const canvas = document.getElementById("timeline-canvas");
  const ctx = canvas.getContext("2d");

  let caseIdx = 0;
  const receiptsByCase = {};

  SPEC.cases.forEach((c, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = c.title;
    caseSelect.appendChild(opt);
  });

  function activeCase() { return SPEC.cases[caseIdx]; }

  function escHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (ch) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[ch]
    ));
  }

  function allFrames(c, unlocked) {
    const obs = c.preCommitInput.observed_series;
    return unlocked ? obs.concat(c.postEventReveal.realized_series) : obs.slice();
  }

  function rebuildHypotheses() {
    const c = activeCase();
    const pre = c.preCommitInput;
    hypSelect.textContent = "";
    let bestI = 0;
    pre.pass2_probs.forEach((p, i) => { if (p > pre.pass2_probs[bestI]) bestI = i; });
    pre.labels.forEach((lbl, i) => {
      const opt = document.createElement("option");
      opt.value = lbl;
      opt.textContent = lbl + " (Pass-2: " + (pre.pass2_probs[i] * 100).toFixed(1) + "%)";
      if (i === bestI) opt.selected = true;
      hypSelect.appendChild(opt);
    });
  }

  function drawStage() {
    const c = activeCase();
    const pre = c.preCommitInput;
    const lockedRec = receiptsByCase[c.id] || null;
    const unlocked = Boolean(lockedRec);
    const fullTotal = pre.observed_series.length + c.postEventReveal.realized_series.length;
    const cutIdx = pre.observed_series.length - 1;
    scrubber.max = String(unlocked ? (fullTotal - 1) : cutIdx);
    if (Number(scrubber.value) > Number(scrubber.max)) scrubber.value = scrubber.max;

    const frameIdx = Number(scrubber.value);
    const visible = allFrames(c, unlocked);
    const curFrame = visible[Math.min(frameIdx, visible.length - 1)];
    const tNow = curFrame ? curFrame.t : 0.0;
    timeLabel.textContent = "t = " + (tNow >= 0 ? "+" : "") + tNow.toFixed(2) + "s";

    if (!unlocked) {
      phaseBadge.textContent = (tNow < 0) ? "t < 0 · PRE-EVENT ANALYSIS" : "t = 0 · AWAITING SHA-256 LOCK";
      phaseBadge.className = "badge";
    } else {
      phaseBadge.textContent = (tNow <= 0) ? "t <= 0 · RECEIPT SEALED" : "t > 0 · POST-EVENT REVEALED";
      phaseBadge.className = "badge ok";
    }

    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#FAF8F4";
    ctx.fillRect(0, 0, w, h);

    const vals = pre.observed_series.map(f => f.value).concat(pre.band_90);
    if (unlocked) c.postEventReveal.realized_series.forEach(f => vals.push(f.value));
    const yMin = Math.min.apply(null, vals) - 0.8;
    const yMax = Math.max.apply(null, vals) + 0.8;
    const padL = 54, padR = 24, padT = 20, padB = 34;
    const xOfT = (t) => padL + ((t + 1.0) / 2.0) * (w - padL - padR);
    const yOfV = (v) => h - padB - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * (h - padT - padB);

    const xZero = xOfT(0.0);
    const xEnd = xOfT(1.0);
    ctx.fillStyle = "rgba(29, 78, 216, 0.08)";
    ctx.fillRect(xZero, yOfV(pre.band_90[1]), xEnd - xZero, yOfV(pre.band_90[0]) - yOfV(pre.band_90[1]));
    ctx.fillStyle = "rgba(29, 78, 216, 0.16)";
    ctx.fillRect(xZero, yOfV(pre.band_80[1]), xEnd - xZero, yOfV(pre.band_80[0]) - yOfV(pre.band_80[1]));

    ctx.strokeStyle = "#ABA18F";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, h - padB); ctx.lineTo(w - padR, h - padB);
    ctx.moveTo(padL, padT); ctx.lineTo(padL, h - padB);
    ctx.stroke();

    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#181715";
    ctx.beginPath(); ctx.moveTo(xZero, padT); ctx.lineTo(xZero, h - padB); ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = "#181715";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    pre.observed_series.forEach((f, i) => {
      if (i > frameIdx) return;
      const px = xOfT(f.t), py = yOfV(f.value);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    ctx.fillStyle = "#1D4ED8";
    ctx.beginPath();
    ctx.arc(xEnd, yOfV(pre.forecast_point), 4.5, 0, Math.PI * 2);
    ctx.fill();

    if (unlocked && frameIdx > cutIdx) {
      ctx.strokeStyle = "#0F766E";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      const lastPre = pre.observed_series[cutIdx];
      ctx.moveTo(xOfT(lastPre.t), yOfV(lastPre.value));
      c.postEventReveal.realized_series.forEach((f, rIdx) => {
        if (cutIdx + 1 + rIdx <= frameIdx) ctx.lineTo(xOfT(f.t), yOfV(f.value));
      });
      ctx.stroke();
    }

    ctx.fillStyle = "#5C574F";
    ctx.font = "11px monospace";
    ctx.fillText(yMax.toFixed(1) + " " + SPEC.unit, 6, padT + 10);
    ctx.fillText(yMin.toFixed(1) + " " + SPEC.unit, 6, h - padB);
    ctx.fillText("t = -1.0s", padL, h - 10);
    ctx.fillText("t = 0.0s (LOCK)", xZero - 42, h - 10);
    ctx.fillText("t = +1.0s", xEnd - 48, h - 10);
  }

  function renderPanels() {
    const c = activeCase();
    const pre = c.preCommitInput;
    const da = pre.delta_attribution;
    const lockedRec = receiptsByCase[c.id] || null;
    summaryEl.textContent = c.summary;

    deltaContainer.textContent = "";
    da.per_label_deltas.forEach(row => {
      const wrap = document.createElement("div");
      wrap.className = "delta-row";
      const sign = row.delta_bp >= 0 ? "+" : "";
      const head = document.createElement("div");
      head.className = "delta-head";
      const lblSpan = document.createElement("span");
      lblSpan.textContent = String(row.label == null ? "" : row.label);
      const valSpan = document.createElement("span");
      valSpan.style.fontFamily = "var(--mono)";
      valSpan.textContent =
        (row.pass1 * 100).toFixed(1) + "% → " + (row.pass2 * 100).toFixed(1) + "% (" + sign + row.delta_bp + " bp)";
      head.appendChild(lblSpan);
      head.appendChild(valSpan);
      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      const widthPct = Math.min(50, Math.abs(row.delta) * 50);
      fill.style.width = widthPct + "%";
      fill.style.left = row.delta >= 0 ? "50%" : (50 - widthPct) + "%";
      fill.style.background = row.delta >= 0 ? "#0F766E" : "#C83E2B";
      track.appendChild(fill);
      wrap.appendChild(head);
      wrap.appendChild(track);
      deltaContainer.appendChild(wrap);
    });

    metaStrip.textContent = "";
    const makeMetaItem = (prefixText, strongText) => {
      const cell = document.createElement("div");
      cell.appendChild(document.createTextNode(prefixText));
      const st = document.createElement("strong");
      st.textContent = String(strongText == null ? "" : strongText);
      cell.appendChild(st);
      return cell;
    };
    metaStrip.appendChild(makeMetaItem("L1 Shift: ", da.l1_shift.toFixed(3)));
    metaStrip.appendChild(
      makeMetaItem(
        "ΔEntropy: ",
        (da.entropy_reduction_bits >= 0 ? "-" : "+") + Math.abs(da.entropy_reduction_bits).toFixed(3) + " bits"
      )
    );
    metaStrip.appendChild(makeMetaItem("Driver: ", da.dominant_driver_label));

    bandReadout.textContent =
      "Forecast: " + pre.forecast_point.toFixed(2) + " " + SPEC.unit +
      " | 80% [" + pre.band_80[0].toFixed(2) + ", " + pre.band_80[1].toFixed(2) + "]" +
      " | 90% [" + pre.band_90[0].toFixed(2) + ", " + pre.band_90[1].toFixed(2) + "]";

    lockBtn.disabled = Boolean(lockedRec);
    hypSelect.disabled = Boolean(lockedRec);
    resetBtn.disabled = !lockedRec;

    if (!lockedRec) {
      receiptBox.textContent = "UNSEALED · Post-event ground truth (t > 0) is locked until you commit a SHA-256 receipt at t <= 0.";
    } else {
      const post = c.postEventReveal;
      receiptBox.textContent =
        "SHA-256 RECEIPT (t=" + (lockedRec.commit_t_ms / 1000).toFixed(2) + "s): " + lockedRec.sha256 +
        " | Committed: " + lockedRec.hypothesis +
        " | Post-Event Outcome: " + post.ground_truth_label +
        " (" + post.realized_endpoint.toFixed(2) + " " + SPEC.unit + ")";
    }
    drawStage();
  }

  function loadCase(idx) {
    caseIdx = (idx + SPEC.cases.length) % SPEC.cases.length;
    caseSelect.value = String(caseIdx);
    rebuildHypotheses();
    const c = activeCase();
    scrubber.value = String(c.preCommitInput.observed_series.length - 1);
    renderPanels();
  }

  lockBtn.addEventListener("click", () => {
    const c = activeCase();
    const pre = c.preCommitInput;
    const frameIdx = Math.min(Number(scrubber.value), pre.observed_series.length - 1);
    const commitT = pre.observed_series[frameIdx].t;
    const rec = buildPredictionReceiptJs({
      caseId: c.id,
      probabilities: pre.pass2_probs,
      commitTimeT: commitT,
      hypothesisId: hypSelect.value,
      modelRevision: SPEC.model_revision || "specialist-v14.1",
      passId: "pass2",
      scalars: { forecast_point: pre.forecast_point, l1_shift: pre.delta_attribution.l1_shift }
    });
    rec.hypothesis = hypSelect.value;
    receiptsByCase[c.id] = rec;
    scrubber.max = String(pre.observed_series.length + c.postEventReveal.realized_series.length - 1);
    scrubber.value = scrubber.max;
    renderPanels();
  });

  resetBtn.addEventListener("click", () => {
    const c = activeCase();
    delete receiptsByCase[c.id];
    scrubber.value = String(c.preCommitInput.observed_series.length - 1);
    renderPanels();
  });

  scrubber.addEventListener("input", () => drawStage());
  caseSelect.addEventListener("change", () => loadCase(Number(caseSelect.value)));
  prevBtn.addEventListener("click", () => loadCase(caseIdx - 1));
  nextBtn.addEventListener("click", () => loadCase(caseIdx + 1));

  loadCase(0);
})();
""".strip()

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  {_STANDALONE_CSP}
  <title>{title_esc} · Specialist Workshop</title>
  <style>{_INSTRUMENT_CSS}</style>
</head>
<body>
  <div class="shell">
    <header class="masthead">
      <div>
        <div class="eyebrow">SPECIALIST WORKSHOP · PRE-COMMIT &amp; CONFORMAL INSTRUMENT</div>
        <h1>{title_esc}</h1>
        <p class="subtitle">{subtitle_esc}</p>
      </div>
      <div class="badge {badge_cls}" id="calibration-badge">{badge_esc}</div>
    </header>

    <noscript>
      <div class="card">
        <strong>{first_title}</strong> — Offline CSP-locked pre-commit &amp; conformal research instrument
        ({len(segregated["cases"])} segregated cases). Enable JavaScript to lock SHA-256 receipts and scrub timelines.
      </div>
    </noscript>

    <main class="grid">
      <section class="card">
        <div class="toolbar">
          <button type="button" id="prev-btn" aria-label="Previous case">←</button>
          <select id="case-select" aria-label="Select case" style="flex:1;min-width:180px"></select>
          <button type="button" id="next-btn" aria-label="Next case">→</button>
          <span id="phase-badge" class="badge">t = 0 · AWAITING SHA-256 LOCK</span>
        </div>
        <p id="case-summary" style="margin:0 0 10px;font-size:13px;color:var(--muted)"></p>

        <canvas id="timeline-canvas" width="760" height="340" style="width:100%;border:1px solid var(--line);border-radius:6px"></canvas>

        <div class="scrubber">
          <input type="range" id="timeline-scrubber" min="0" max="4" value="4" aria-label="Pre/post-event timeline scrubber" />
          <span id="time-readout" style="font-family:var(--mono);font-size:13px;min-width:86px;text-align:right">t = +0.00s</span>
        </div>

        <div class="toolbar" style="margin-top:10px;margin-bottom:0">
          <select id="hypothesis-select" aria-label="Pre-commit hypothesis selection" style="flex:1;min-width:180px"></select>
          <button type="button" id="lock-receipt-btn" class="primary">Lock SHA-256 Receipt (t &lt;= 0)</button>
          <button type="button" id="reset-lock-btn" disabled>Reset Lock</button>
        </div>

        <div id="receipt-ledger" class="receipt-box"></div>
      </section>

      <aside style="display:flex;flex-direction:column;gap:14px">
        <section class="card">
          <h2 class="section-title">Pass-1 (Static) → Counterfactual Pass-2 Attribution</h2>
          <div id="delta-bars"></div>
          <div id="delta-meta" class="meta-strip"></div>
        </section>

        <section class="card">
          <h2 class="section-title">Calibrated Conformal Interval Bands (q80 / q90)</h2>
          <div id="conformal-readout" style="font-family:var(--mono);font-size:12.5px;color:var(--ink)"></div>
        </section>
      </aside>
    </main>
  </div>
  <script id="instrument-lab-spec" type="application/json">{spec_json}</script>
  <script>
{receipt_js}
{ui_js}
  </script>
</body>
</html>
"""


def compile_thin_client_bundle(
    spec: Mapping[str, Any] | None = None,
    *,
    api_endpoint: str = "/api/v1/instrument/evaluate",
) -> ThinClientBundle:
    """Compile a `<= 4,096 B` IP-lockdown `#FAF8F4` thin-client HTML + `engine-client.js` viewport shell."""
    active_spec = spec if spec is not None else build_demo_instrument_spec()
    title = html_lib.escape(str(active_spec.get("title", "Specialist Decision Instrument")))
    subtitle = html_lib.escape(str(active_spec.get("subtitle", "Server-authorized thin viewport shell.")))
    ep_attr = html_lib.escape(str(api_endpoint))
    cases = active_spec.get("cases", ())
    options_html = "".join(
        f'<option value="{html_lib.escape(str(c["id"]))}">{html_lib.escape(str(c["title"]))}</option>'
        for c in cases
    )

    client_js = """(() => {
  "use strict";
  const root = document.getElementById("thin-instrument-root");
  if (!root) return;
  const endpoint = root.getAttribute("data-endpoint") || "/api/v1/instrument/evaluate";
  const caseSel = document.getElementById("thin-case-select");
  const evalBtn = document.getElementById("thin-eval-btn");
  const commitBtn = document.getElementById("thin-commit-btn");
  const statusEl = document.getElementById("thin-status");
  const viewportEl = document.getElementById("thin-viewport");
  let lastReceiptSha = "";

  function setStatus(msg, isError) {
    statusEl.textContent = msg;
    statusEl.className = isError ? "badge warn" : "badge ok";
  }

  function renderFrame(frame) {
    viewportEl.textContent = "";
    const dl = document.createElement("div");
    dl.className = "receipt-box";
    lastReceiptSha = String(frame.precommit_sha256 || "");
    dl.textContent =
      "Case: " + String(frame.case_id || "") +
      " | Action: " + String(frame.recommended_label || "pending") +
      " | 90% Band: " + JSON.stringify(frame.band_90 || []) +
      (lastReceiptSha ? (" | Server SHA-256: " + lastReceiptSha) : "");
    viewportEl.appendChild(dl);
    commitBtn.disabled = !lastReceiptSha;
  }

  async function requestServer(action) {
    setStatus("Contacting authorized worker...", false);
    try {
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({ action, case_id: caseSel.value, receipt_sha256: lastReceiptSha })
      });
      if (!resp.ok) {
        setStatus("Server entitlement/gate HTTP " + resp.status, true);
        return;
      }
      const payload = await resp.json();
      renderFrame(payload);
      setStatus(action === "reveal" ? "Post-event reveal verified" : "Pre-commit frame ready", false);
    } catch (err) {
      const detail = err && err.message ? err.message : "network unavailable";
      setStatus("Request failed: " + detail, true);
    }
  }

  evalBtn.addEventListener("click", () => { void requestServer("precommit"); });
  commitBtn.addEventListener("click", () => { void requestServer("reveal"); });
})();
"""
    js_bytes = len(client_js.encode("utf-8"))
    if js_bytes > MAX_THIN_CLIENT_JS_BYTES:
        raise ValueError(f"engine-client.js size {js_bytes} exceeds {MAX_THIN_CLIENT_JS_BYTES} B budget")

    thin_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  {_THIN_CLIENT_CSP}
  <title>{title} · Thin Viewport</title>
  <style>{_INSTRUMENT_CSS}</style>
</head>
<body>
  <div class="shell" id="thin-instrument-root" data-endpoint="{ep_attr}">
    <header class="masthead">
      <div>
        <div class="eyebrow">SPECIALIST WORKSHOP · THIN-CLIENT VIEWPORT SHELL</div>
        <h1>{title}</h1>
        <p class="subtitle">{subtitle}</p>
      </div>
      <span id="thin-status" class="badge">Ready (Server-Evaluated)</span>
    </header>
    <noscript>
      <div class="card">Thin viewport shell requires JavaScript and an authorized server endpoint.</div>
    </noscript>
    <section class="card">
      <div class="toolbar">
        <select id="thin-case-select" aria-label="Select scenario" style="flex:1">{options_html}</select>
        <button type="button" id="thin-eval-btn" class="primary">Request Pre-Commit Evaluation</button>
        <button type="button" id="thin-commit-btn" disabled>Unlock Post-Event Reveal</button>
      </div>
      <div id="thin-viewport"></div>
    </section>
  </div>
  <script src="./engine-client.js" defer></script>
</body>
</html>
"""

    return ThinClientBundle(
        html=thin_html,
        client_js=client_js,
        client_js_bytes=js_bytes,
        max_js_bytes=MAX_THIN_CLIENT_JS_BYTES,
        api_endpoint=api_endpoint,
        html_sha256=hashlib.sha256(thin_html.encode("utf-8")).hexdigest(),
        client_js_sha256=hashlib.sha256(client_js.encode("utf-8")).hexdigest(),
    )


# ---------------------------------------------------------------------------
# 5. Fail-Closed Instrument HTML & Thin-Client IP-Lockdown Auditors
# ---------------------------------------------------------------------------


def _audit_common_ui_hygiene(text: str, label: str) -> list[str]:
    violations: list[str] = []
    for tag, pat in _DARK_SLOP_PATTERNS:
        if pat.search(text):
            violations.append(f"{tag}:{label}")
    if _EXTERNAL_URL_RE.search(text):
        violations.append(f"EXTERNAL_CDN_OR_HTTP_URL:{label}")
    if _EMPTY_CATCH_RE.search(text):
        violations.append(f"EMPTY_CATCH_BLOCK:{label}")
    if _SPEECH_SYNTH_RE.search(text):
        violations.append(f"ROBOTIC_SPEECH_SYNTHESIS_FORBIDDEN:{label}")
    return violations


def verify_thin_client_lockdown(html: str, client_js: str) -> InstrumentHTMLAuditReport:
    """Fail closed on >4 KB JS, dark/neon slop, CDNs, empty catch, speechSynthesis, inline JS, or leaked weights."""
    return verify_instrument_lab_html(html, mode="thin_client", client_js=client_js)


def verify_instrument_lab_html(
    html: str,
    *,
    mode: str = "standalone",
    client_js: str | None = None,
) -> InstrumentHTMLAuditReport:
    """Programmatically verify `#FAF8F4` instrument HTML & optional `<= 4,096 B` thin-client bundle."""
    if mode not in ("standalone", "thin_client"):
        raise ValueError(f"mode must be 'standalone' or 'thin_client', got {mode!r}")

    violations: list[str] = []
    if INSTRUMENT_BG_HEX not in html:
        violations.append("MISSING_FAF8F4_LIGHT_PAPER_TOKEN")
    if "min-height: 44px" not in html:
        violations.append("MISSING_44PX_TOUCH_TARGET_RULE")
    if "<noscript>" not in html:
        violations.append("MISSING_NOSCRIPT_FALLBACK")

    violations.extend(_audit_common_ui_hygiene(html, "html"))

    case_count = 0
    spec_sha = ""
    js_bytes: int | None = None

    if mode == "standalone":
        if "connect-src 'none'" not in html:
            violations.append("MISSING_OFFLINE_CSP_CONNECT_NONE")
        m = re.search(r'<script id="instrument-lab-spec" type="application/json">(.*?)</script>', html, flags=re.S)
        if not m:
            violations.append("MISSING_EMBEDDED_INSTRUMENT_SPEC")
        else:
            raw_spec = m.group(1)
            if any(tok in raw_spec for tok in ("NaN", "Infinity", "undefined")):
                violations.append("NONFINITE_TOKEN_IN_SPEC_JSON")
            try:
                parsed = json.loads(raw_spec)
                for err in validate_instrument_spec(parsed):
                    violations.append(f"SPEC_INVALID:{err}")
                leak_rep = verify_zero_post_event_leakage(parsed)
                if not leak_rep.passed:
                    violations.extend(leak_rep.violations)
                case_count = len(parsed.get("cases", ()))
                spec_sha = hashlib.sha256(raw_spec.encode("utf-8")).hexdigest()
            except ValueError as exc:
                violations.append(f"SPEC_JSON_PARSE_ERROR:{exc}")
    else:
        sc_directives = re.findall(r"script-src[^;\"]+", html)
        if not sc_directives or "script-src 'self'" not in sc_directives[0] or "'unsafe-inline'" in sc_directives[0]:
            violations.append("THIN_CLIENT_CSP_MUST_LOCK_SCRIPT_SRC_SELF")

        # Every <script ...>...</script> tag in thin-client HTML must be external (`src=...`) with empty body
        for sm in re.finditer(r"<script\b([^>]*)>(.*?)</script>", html, flags=re.S | re.I):
            attrs, body = sm.group(1), sm.group(2)
            if "src=" not in attrs.lower() or body.strip():
                violations.append("INLINE_SCRIPT_FORBIDDEN_IN_THIN_CLIENT")
                break

        if client_js is None:
            violations.append("MISSING_ENGINE_CLIENT_JS")
        else:
            js_bytes = len(client_js.encode("utf-8"))
            if js_bytes > MAX_THIN_CLIENT_JS_BYTES:
                violations.append(f"THIN_CLIENT_JS_SIZE_EXCEEDED:{js_bytes}>{MAX_THIN_CLIENT_JS_BYTES}")
            violations.extend(_audit_common_ui_hygiene(client_js, "engine-client.js"))

            combined = html + "\n" + client_js
            for leak_tok in _LEAKED_WEIGHT_AND_PAYWALL_TOKENS:
                if leak_tok in combined:
                    violations.append(f"THIN_CLIENT_IP_OR_PAYWALL_LEAK:{leak_tok}")

    dedup = tuple(dict.fromkeys(violations))
    return InstrumentHTMLAuditReport(
        passed=len(dedup) == 0,
        mode=mode,
        html_bytes=len(html.encode("utf-8")),
        client_js_bytes=js_bytes,
        case_count=case_count,
        spec_sha256=spec_sha,
        violations=dedup,
    )


def export_instrument_lab(
    spec: Mapping[str, Any],
    out_path: Path | str,
) -> dict[str, Any]:
    """Compile, verify, and write a standalone `#FAF8F4` Pre-Commit Instrument HTML file."""
    html = compile_instrument_lab_html(spec)
    audit = verify_instrument_lab_html(html, mode="standalone")
    if not audit.passed:
        raise ValueError("Compiled instrument HTML failed verification: " + "; ".join(audit.violations))
    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding="utf-8")
    return {"out_path": str(dest), **audit.to_dict()}


def export_thin_client_bundle(
    out_dir: Path | str,
    *,
    spec: Mapping[str, Any] | None = None,
    api_endpoint: str = "/api/v1/instrument/evaluate",
) -> dict[str, Any]:
    """Compile, verify, and write a `<= 4,096 B` IP-lockdown thin-client HTML + `engine-client.js` bundle."""
    bundle = compile_thin_client_bundle(spec, api_endpoint=api_endpoint)
    audit = verify_thin_client_lockdown(bundle.html, bundle.client_js)
    if not audit.passed:
        raise ValueError("Thin-client bundle failed IP-lockdown audit: " + "; ".join(audit.violations))
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    index_path = dest / "index.html"
    js_path = dest / "engine-client.js"
    index_path.write_text(bundle.html, encoding="utf-8")
    js_path.write_text(bundle.client_js, encoding="utf-8")
    return {
        "out_dir": str(dest),
        "index_html": str(index_path),
        "engine_client_js": str(js_path),
        **bundle.to_dict(),
        "audit": audit.to_dict(),
    }
