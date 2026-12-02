"""Transient observation guard, corroborated abort policy, and zero-dependency edge compiler."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence


MAX_TRANSIENT_EDGE_BYTES = 15_000


def _ensure_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _fmt_float(value: float) -> str:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite float: {value!r}")
    s = repr(fval)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _normalize_observation(
    observation: Any,
    elapsed_seconds: float | None = None,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    degradation_signal: bool | None = None,
    primary_driver_corroborated: bool = False,
    catastrophic_invariant_failed: bool = False,
) -> dict[str, Any]:
    if isinstance(observation, dict):
        raw_step = observation["step_index"]
        raw_elapsed = observation["elapsed_seconds"]
        raw_lo = observation["lower_bound"]
        raw_hi = observation["upper_bound"]
        raw_deg = observation["degradation_signal"]
        raw_corrob = observation.get("primary_driver_corroborated", False)
        raw_cat = observation.get("catastrophic_invariant_failed", False)
    elif isinstance(observation, (int, float)) and not isinstance(observation, bool):
        if elapsed_seconds is None or lower_bound is None or upper_bound is None or degradation_signal is None:
            raise ValueError(
                "positional inspect/step requires (step_index, elapsed_seconds, lower_bound, upper_bound, degradation_signal)"
            )
        raw_step = observation
        raw_elapsed = elapsed_seconds
        raw_lo = lower_bound
        raw_hi = upper_bound
        raw_deg = degradation_signal
        raw_corrob = primary_driver_corroborated
        raw_cat = catastrophic_invariant_failed
    else:
        raw_step = getattr(observation, "step_index")
        raw_elapsed = getattr(observation, "elapsed_seconds")
        raw_lo = getattr(observation, "lower_bound")
        raw_hi = getattr(observation, "upper_bound")
        raw_deg = getattr(observation, "degradation_signal")
        raw_corrob = getattr(observation, "primary_driver_corroborated", False)
        raw_cat = getattr(observation, "catastrophic_invariant_failed", False)

    step_f = _ensure_finite(raw_step, "step_index")
    if step_f != int(step_f):
        raise ValueError(f"step_index must be an integer, got {raw_step!r}")
    step_idx = int(step_f)
    elapsed_f = _ensure_finite(raw_elapsed, "elapsed_seconds")
    lo_f = _ensure_finite(raw_lo, "lower_bound")
    hi_f = _ensure_finite(raw_hi, "upper_bound")
    if hi_f < lo_f:
        raise ValueError(f"upper_bound ({hi_f}) must be >= lower_bound ({lo_f})")

    return {
        "step_index": step_idx,
        "elapsed_seconds": elapsed_f,
        "lower_bound": lo_f,
        "upper_bound": hi_f,
        "degradation_signal": bool(raw_deg),
        "primary_driver_corroborated": bool(raw_corrob),
        "catastrophic_invariant_failed": bool(raw_cat),
    }


class TransientObservationGuard:
    """Filters warmup blackouts and wide-interval telemetry spikes before policy evaluation."""

    def __init__(
        self,
        warmup_steps: int = 3,
        warmup_seconds: float = 10.0,
        max_relative_interval_width: float = 0.15,
        min_midpoint_eps: float = 1e-6,
    ) -> None:
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
            raise ValueError(f"warmup_steps must be an int >= 0, got {warmup_steps!r}")
        ws = _ensure_finite(warmup_seconds, "warmup_seconds")
        if ws < 0.0:
            raise ValueError(f"warmup_seconds must be >= 0, got {ws!r}")
        mriw = _ensure_finite(max_relative_interval_width, "max_relative_interval_width")
        if mriw <= 0.0:
            raise ValueError(f"max_relative_interval_width must be > 0, got {mriw!r}")
        eps = _ensure_finite(min_midpoint_eps, "min_midpoint_eps")
        if eps <= 0.0:
            raise ValueError(f"min_midpoint_eps must be > 0, got {eps!r}")

        self.warmup_steps = int(warmup_steps)
        self.warmup_seconds = ws
        self.max_relative_interval_width = mriw
        self.min_midpoint_eps = eps

    def inspect(
        self,
        observation: Any,
        elapsed_seconds: float | None = None,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
        degradation_signal: bool | None = None,
        primary_driver_corroborated: bool = False,
        catastrophic_invariant_failed: bool = False,
    ) -> dict[str, Any]:
        obs = _normalize_observation(
            observation,
            elapsed_seconds=elapsed_seconds,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            degradation_signal=degradation_signal,
            primary_driver_corroborated=primary_driver_corroborated,
            catastrophic_invariant_failed=catastrophic_invariant_failed,
        )

        midpoint = 0.5 * (obs["lower_bound"] + obs["upper_bound"])
        denom = abs(midpoint) if abs(midpoint) > self.min_midpoint_eps else self.min_midpoint_eps
        rel_width = (obs["upper_bound"] - obs["lower_bound"]) / denom

        if obs["catastrophic_invariant_failed"]:
            classification = "CATASTROPHIC_INVARIANT_FAILURE"
            eligible = True
            immediate_abort = True
        elif obs["step_index"] < self.warmup_steps or obs["elapsed_seconds"] < self.warmup_seconds:
            classification = "WARMUP_BLACKOUT"
            eligible = False
            immediate_abort = False
        elif rel_width > self.max_relative_interval_width:
            classification = "UNRELIABLE_OBSERVATION"
            eligible = False
            immediate_abort = False
        else:
            classification = "RELIABLE_OBSERVATION"
            eligible = True
            immediate_abort = False

        return {
            **obs,
            "midpoint": midpoint,
            "rel_width": rel_width,
            "classification": classification,
            "eligible_for_abort_window": eligible,
            "immediate_abort": immediate_abort,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "warmup_steps": self.warmup_steps,
            "warmup_seconds": self.warmup_seconds,
            "max_relative_interval_width": self.max_relative_interval_width,
            "min_midpoint_eps": self.min_midpoint_eps,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TransientObservationGuard":
        return cls(
            warmup_steps=int(payload.get("warmup_steps", 3)),
            warmup_seconds=float(payload.get("warmup_seconds", 10.0)),
            max_relative_interval_width=float(payload.get("max_relative_interval_width", 0.15)),
            min_midpoint_eps=float(payload.get("min_midpoint_eps", 1e-6)),
        )


class CorroboratedAbortPolicy:
    """Stateful k-of-m corroborated abort controller backed by TransientObservationGuard."""

    FORMAT = "specialist-workshop/transient-guard-v1"

    def __init__(
        self,
        guard: TransientObservationGuard | None = None,
        required_k: int = 3,
        window_m: int = 5,
        require_primary_corroboration: bool = True,
    ) -> None:
        if guard is None:
            guard = TransientObservationGuard()
        if not isinstance(guard, TransientObservationGuard):
            raise TypeError(f"guard must be TransientObservationGuard, got {type(guard).__name__}")
        if isinstance(window_m, bool) or not isinstance(window_m, int) or window_m < 1:
            raise ValueError(f"window_m must be an int >= 1, got {window_m!r}")
        if isinstance(required_k, bool) or not isinstance(required_k, int) or not (1 <= required_k <= window_m):
            raise ValueError(f"required_k must satisfy 1 <= required_k <= window_m ({window_m}), got {required_k!r}")

        self.guard = guard
        self.required_k = int(required_k)
        self.window_m = int(window_m)
        self.require_primary_corroboration = bool(require_primary_corroboration)

        self._window: list[int] = [0] * self.window_m
        self._head: int = 0
        self._count: int = 0
        self._sum: int = 0

    def reset(self) -> None:
        self._window = [0] * self.window_m
        self._head = 0
        self._count = 0
        self._sum = 0

    def step(
        self,
        observation: Any,
        elapsed_seconds: float | None = None,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
        degradation_signal: bool | None = None,
        primary_driver_corroborated: bool = False,
        catastrophic_invariant_failed: bool = False,
    ) -> dict[str, Any]:
        inspected = self.guard.inspect(
            observation,
            elapsed_seconds=elapsed_seconds,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            degradation_signal=degradation_signal,
            primary_driver_corroborated=primary_driver_corroborated,
            catastrophic_invariant_failed=catastrophic_invariant_failed,
        )

        cls_name = inspected["classification"]
        if inspected["immediate_abort"]:
            return {
                "action": "ABORT",
                "reason": "CATASTROPHIC_INVARIANT_FAILURE",
                "classification": cls_name,
                "hit": 0,
                "window_hits": self._sum,
                "window_filled": self._count,
                "rel_width": inspected["rel_width"],
            }

        if cls_name in ("WARMUP_BLACKOUT", "UNRELIABLE_OBSERVATION"):
            return {
                "action": "HOLD",
                "reason": cls_name,
                "classification": cls_name,
                "hit": 0,
                "window_hits": self._sum,
                "window_filled": self._count,
                "rel_width": inspected["rel_width"],
            }

        corroborated_ok = inspected["primary_driver_corroborated"] or (not self.require_primary_corroboration)
        hit = 1 if (inspected["degradation_signal"] and corroborated_ok) else 0

        if self._count == self.window_m:
            self._sum -= self._window[self._head]
        else:
            self._count += 1
        self._window[self._head] = hit
        self._sum += hit
        self._head = (self._head + 1) % self.window_m

        if self._sum >= self.required_k:
            action = "ABORT"
            reason = "CORROBORATED_PERSISTENT_DEGRADATION"
        else:
            action = "CONTINUE"
            reason = "OK"

        return {
            "action": action,
            "reason": reason,
            "classification": cls_name,
            "hit": hit,
            "window_hits": self._sum,
            "window_filled": self._count,
            "rel_width": inspected["rel_width"],
        }

    def evaluate_stream(
        self,
        observations: Sequence[Any],
        *,
        reset: bool = True,
    ) -> list[dict[str, Any]]:
        if reset:
            self.reset()
        return [self.step(obs) for obs in observations]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.FORMAT,
            "guard": self.guard.to_dict(),
            "required_k": self.required_k,
            "window_m": self.window_m,
            "require_primary_corroboration": self.require_primary_corroboration,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CorroboratedAbortPolicy":
        fmt = payload.get("format")
        if fmt is not None and fmt != cls.FORMAT:
            raise ValueError(f"unsupported transient guard format: {fmt!r}")
        guard = TransientObservationGuard.from_dict(payload.get("guard", {}))
        return cls(
            guard=guard,
            required_k=int(payload.get("required_k", 3)),
            window_m=int(payload.get("window_m", 5)),
            require_primary_corroboration=bool(payload.get("require_primary_corroboration", True)),
        )


def _compile_transient_py(policy: CorroboratedAbortPolicy) -> str:
    g = policy.guard
    return f'''"""Standalone pure-stdlib TransientObservationGuard + CorroboratedAbortPolicy."""

WARMUP_STEPS = {g.warmup_steps}
WARMUP_SECONDS = {_fmt_float(g.warmup_seconds)}
MAX_RELATIVE_INTERVAL_WIDTH = {_fmt_float(g.max_relative_interval_width)}
MIN_MIDPOINT_EPS = {_fmt_float(g.min_midpoint_eps)}
REQUIRED_K = {policy.required_k}
WINDOW_M = {policy.window_m}
REQUIRE_PRIMARY_CORROBORATION = {bool(policy.require_primary_corroboration)!r}


class TransientGuardEdge:
    def __init__(self):
        self.reset()

    def reset(self):
        self._window = [0] * WINDOW_M
        self._head = 0
        self._count = 0
        self._sum = 0

    def step(self, obs):
        step_index = int(obs["step_index"])
        elapsed_seconds = float(obs["elapsed_seconds"])
        lower_bound = float(obs["lower_bound"])
        upper_bound = float(obs["upper_bound"])
        degradation_signal = bool(obs["degradation_signal"])
        primary_corrob = bool(obs.get("primary_driver_corroborated", False))
        catastrophic = bool(obs.get("catastrophic_invariant_failed", False))

        midpoint = 0.5 * (lower_bound + upper_bound)
        denom = abs(midpoint) if abs(midpoint) > MIN_MIDPOINT_EPS else MIN_MIDPOINT_EPS
        rel_width = (upper_bound - lower_bound) / denom

        if catastrophic:
            return {{
                "action": "ABORT",
                "reason": "CATASTROPHIC_INVARIANT_FAILURE",
                "classification": "CATASTROPHIC_INVARIANT_FAILURE",
                "hit": 0,
                "window_hits": self._sum,
                "window_filled": self._count,
                "rel_width": rel_width,
            }}

        if step_index < WARMUP_STEPS or elapsed_seconds < WARMUP_SECONDS:
            return {{
                "action": "HOLD",
                "reason": "WARMUP_BLACKOUT",
                "classification": "WARMUP_BLACKOUT",
                "hit": 0,
                "window_hits": self._sum,
                "window_filled": self._count,
                "rel_width": rel_width,
            }}

        if rel_width > MAX_RELATIVE_INTERVAL_WIDTH:
            return {{
                "action": "HOLD",
                "reason": "UNRELIABLE_OBSERVATION",
                "classification": "UNRELIABLE_OBSERVATION",
                "hit": 0,
                "window_hits": self._sum,
                "window_filled": self._count,
                "rel_width": rel_width,
            }}

        corrob_ok = primary_corrob or (not REQUIRE_PRIMARY_CORROBORATION)
        hit = 1 if (degradation_signal and corrob_ok) else 0
        if self._count == WINDOW_M:
            self._sum -= self._window[self._head]
        else:
            self._count += 1
        self._window[self._head] = hit
        self._sum += hit
        self._head = (self._head + 1) % WINDOW_M

        if self._sum >= REQUIRED_K:
            action = "ABORT"
            reason = "CORROBORATED_PERSISTENT_DEGRADATION"
        else:
            action = "CONTINUE"
            reason = "OK"

        return {{
            "action": action,
            "reason": reason,
            "classification": "RELIABLE_OBSERVATION",
            "hit": hit,
            "window_hits": self._sum,
            "window_filled": self._count,
            "rel_width": rel_width,
        }}

    def evaluate_stream(self, stream):
        self.reset()
        return [self.step(obs) for obs in stream]


def evaluate_stream(stream):
    return TransientGuardEdge().evaluate_stream(stream)
'''


def _compile_transient_js(policy: CorroboratedAbortPolicy) -> str:
    g = policy.guard
    req_corrob_js = "true" if policy.require_primary_corroboration else "false"
    return f"""// Generated by workshop.transient_guard — zero-import ES module
export const WARMUP_STEPS = {g.warmup_steps};
export const WARMUP_SECONDS = {_fmt_float(g.warmup_seconds)};
export const MAX_RELATIVE_INTERVAL_WIDTH = {_fmt_float(g.max_relative_interval_width)};
export const MIN_MIDPOINT_EPS = {_fmt_float(g.min_midpoint_eps)};
export const REQUIRED_K = {policy.required_k};
export const WINDOW_M = {policy.window_m};
export const REQUIRE_PRIMARY_CORROBORATION = {req_corrob_js};

export class TransientGuardEdge {{
  constructor() {{
    this.reset();
  }}

  reset() {{
    this._window = new Array(WINDOW_M).fill(0);
    this._head = 0;
    this._count = 0;
    this._sum = 0;
  }}

  step(obs) {{
    const stepIndex = Number(obs.step_index);
    const elapsedSeconds = Number(obs.elapsed_seconds);
    const lowerBound = Number(obs.lower_bound);
    const upperBound = Number(obs.upper_bound);
    const degradationSignal = Boolean(obs.degradation_signal);
    const primaryCorrob = Boolean(obs.primary_driver_corroborated);
    const catastrophic = Boolean(obs.catastrophic_invariant_failed);

    const midpoint = 0.5 * (lowerBound + upperBound);
    const absMid = Math.abs(midpoint);
    const denom = absMid > MIN_MIDPOINT_EPS ? absMid : MIN_MIDPOINT_EPS;
    const relWidth = (upperBound - lowerBound) / denom;

    if (catastrophic) {{
      return {{
        action: "ABORT",
        reason: "CATASTROPHIC_INVARIANT_FAILURE",
        classification: "CATASTROPHIC_INVARIANT_FAILURE",
        hit: 0,
        window_hits: this._sum,
        window_filled: this._count,
        rel_width: relWidth,
      }};
    }}

    if (stepIndex < WARMUP_STEPS || elapsedSeconds < WARMUP_SECONDS) {{
      return {{
        action: "HOLD",
        reason: "WARMUP_BLACKOUT",
        classification: "WARMUP_BLACKOUT",
        hit: 0,
        window_hits: this._sum,
        window_filled: this._count,
        rel_width: relWidth,
      }};
    }}

    if (relWidth > MAX_RELATIVE_INTERVAL_WIDTH) {{
      return {{
        action: "HOLD",
        reason: "UNRELIABLE_OBSERVATION",
        classification: "UNRELIABLE_OBSERVATION",
        hit: 0,
        window_hits: this._sum,
        window_filled: this._count,
        rel_width: relWidth,
      }};
    }}

    const corrobOk = primaryCorrob || (!REQUIRE_PRIMARY_CORROBORATION);
    const hit = (degradationSignal && corrobOk) ? 1 : 0;
    if (this._count === WINDOW_M) {{
      this._sum -= this._window[this._head];
    }} else {{
      this._count += 1;
    }}
    this._window[this._head] = hit;
    this._sum += hit;
    this._head = (this._head + 1) % WINDOW_M;

    const action = this._sum >= REQUIRED_K ? "ABORT" : "CONTINUE";
    const reason = this._sum >= REQUIRED_K ? "CORROBORATED_PERSISTENT_DEGRADATION" : "OK";
    return {{
      action,
      reason,
      classification: "RELIABLE_OBSERVATION",
      hit,
      window_hits: this._sum,
      window_filled: this._count,
      rel_width: relWidth,
    }};
  }}

  evaluateStream(stream) {{
    this.reset();
    return stream.map((obs) => this.step(obs));
  }}
}}

export function evaluateStream(stream) {{
  return new TransientGuardEdge().evaluateStream(stream);
}}
"""


def _compile_transient_c(policy: CorroboratedAbortPolicy) -> str:
    g = policy.guard
    req_corrob_c = 1 if policy.require_primary_corroboration else 0
    return f"""/* Generated by workshop.transient_guard — standalone C99 ring-buffer guard */
#ifndef WORKSHOP_TRANSIENT_GUARD_H
#define WORKSHOP_TRANSIENT_GUARD_H

#include <math.h>

#define TG_WARMUP_STEPS {g.warmup_steps}
#define TG_WARMUP_SECONDS {_fmt_float(g.warmup_seconds)}
#define TG_MAX_RELATIVE_INTERVAL_WIDTH {_fmt_float(g.max_relative_interval_width)}
#define TG_MIN_MIDPOINT_EPS {_fmt_float(g.min_midpoint_eps)}
#define TG_REQUIRED_K {policy.required_k}
#define TG_WINDOW_M {policy.window_m}
#define TG_REQUIRE_PRIMARY_CORROBORATION {req_corrob_c}

typedef struct {{
    int step_index;
    double elapsed_seconds;
    double lower_bound;
    double upper_bound;
    int degradation_signal;
    int primary_driver_corroborated;
    int catastrophic_invariant_failed;
}} TransientObs;

typedef struct {{
    int window[TG_WINDOW_M];
    int head;
    int count;
    int sum;
}} TransientGuardPolicy;

typedef struct {{
    const char *action;
    const char *reason;
    const char *classification;
    int hit;
    int window_hits;
    int window_filled;
    double rel_width;
}} TransientStepResult;

static inline void transient_guard_init(TransientGuardPolicy *p) {{
    int i;
    for (i = 0; i < TG_WINDOW_M; i++) {{
        p->window[i] = 0;
    }}
    p->head = 0;
    p->count = 0;
    p->sum = 0;
}}

static inline TransientStepResult transient_guard_step(
    TransientGuardPolicy *p,
    const TransientObs *obs
) {{
    TransientStepResult res;
    double midpoint = 0.5 * (obs->lower_bound + obs->upper_bound);
    double abs_mid = fabs(midpoint);
    double denom = (abs_mid > TG_MIN_MIDPOINT_EPS) ? abs_mid : TG_MIN_MIDPOINT_EPS;
    double rel_width = (obs->upper_bound - obs->lower_bound) / denom;
    int corrob_ok;
    int hit;

    res.rel_width = rel_width;

    if (obs->catastrophic_invariant_failed) {{
        res.action = "ABORT";
        res.reason = "CATASTROPHIC_INVARIANT_FAILURE";
        res.classification = "CATASTROPHIC_INVARIANT_FAILURE";
        res.hit = 0;
        res.window_hits = p->sum;
        res.window_filled = p->count;
        return res;
    }}

    if (obs->step_index < TG_WARMUP_STEPS || obs->elapsed_seconds < TG_WARMUP_SECONDS) {{
        res.action = "HOLD";
        res.reason = "WARMUP_BLACKOUT";
        res.classification = "WARMUP_BLACKOUT";
        res.hit = 0;
        res.window_hits = p->sum;
        res.window_filled = p->count;
        return res;
    }}

    if (rel_width > TG_MAX_RELATIVE_INTERVAL_WIDTH) {{
        res.action = "HOLD";
        res.reason = "UNRELIABLE_OBSERVATION";
        res.classification = "UNRELIABLE_OBSERVATION";
        res.hit = 0;
        res.window_hits = p->sum;
        res.window_filled = p->count;
        return res;
    }}

    corrob_ok = obs->primary_driver_corroborated || (!TG_REQUIRE_PRIMARY_CORROBORATION);
    hit = (obs->degradation_signal && corrob_ok) ? 1 : 0;

    if (p->count == TG_WINDOW_M) {{
        p->sum -= p->window[p->head];
    }} else {{
        p->count += 1;
    }}
    p->window[p->head] = hit;
    p->sum += hit;
    p->head = (p->head + 1) % TG_WINDOW_M;

    res.classification = "RELIABLE_OBSERVATION";
    res.hit = hit;
    res.window_hits = p->sum;
    res.window_filled = p->count;
    if (p->sum >= TG_REQUIRED_K) {{
        res.action = "ABORT";
        res.reason = "CORROBORATED_PERSISTENT_DEGRADATION";
    }} else {{
        res.action = "CONTINUE";
        res.reason = "OK";
    }}
    return res;
}}

#endif /* WORKSHOP_TRANSIENT_GUARD_H */
"""


def compile_transient_guard_edge(
    policy: CorroboratedAbortPolicy,
    *,
    target: str = "py",
) -> str:
    """Compile CorroboratedAbortPolicy into standalone Python, JS ES module, C99 header, or JSON."""
    t = target.lower().strip()
    if t in ("py", "python"):
        return _compile_transient_py(policy)
    if t in ("js", "mjs", "javascript"):
        return _compile_transient_js(policy)
    if t in ("c", "h", "c99"):
        return _compile_transient_c(policy)
    if t == "json":
        return json.dumps(policy.to_dict(), separators=(",", ":"), allow_nan=False)
    raise ValueError(f"unsupported edge target: {target!r}")


def verify_transient_guard_parity(
    policy: CorroboratedAbortPolicy,
    stream: Sequence[dict[str, Any]],
    *,
    max_bytes: int = MAX_TRANSIENT_EDGE_BYTES,
    rel_width_tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify 100% step-for-step parity across Python, Node.js, and C99 (-std=c99 -O2 -Wall -Wextra -Werror)."""
    py_src = compile_transient_guard_edge(policy, target="py")
    js_src = compile_transient_guard_edge(policy, target="js")
    c_src = compile_transient_guard_edge(policy, target="c")
    json_src = compile_transient_guard_edge(policy, target="json")

    py_bytes = len(py_src.encode("utf-8"))
    js_bytes = len(js_src.encode("utf-8"))
    c_bytes = len(c_src.encode("utf-8"))
    json_bytes = len(json_src.encode("utf-8"))

    for label, sz in (("py", py_bytes), ("js", js_bytes), ("c", c_bytes)):
        if sz >= max_bytes:
            raise AssertionError(f"compiled {label} transient guard artifact {sz} >= {max_bytes} bytes")

    node_bin = shutil.which("node")
    clang_bin = shutil.which("xcrun") or shutil.which("clang")
    if node_bin is None:
        raise RuntimeError("node executable not found for JS parity verification")
    if clang_bin is None:
        raise RuntimeError("clang executable not found for C99 parity verification")

    norm_stream = [_normalize_observation(obs) for obs in stream]
    py_baseline = policy.evaluate_stream(norm_stream, reset=True)
    reloaded_out = CorroboratedAbortPolicy.from_dict(json.loads(json_src)).evaluate_stream(
        norm_stream,
        reset=True,
    )

    with tempfile.TemporaryDirectory(prefix="transient-edge-parity-") as tmp:
        tmp_dir = Path(tmp)
        py_path = tmp_dir / "transient_edge.py"
        js_path = tmp_dir / "transient_edge.mjs"
        c_hdr_path = tmp_dir / "transient_edge.h"
        stream_path = tmp_dir / "stream.json"

        py_path.write_text(py_src, encoding="utf-8")
        js_path.write_text(js_src, encoding="utf-8")
        c_hdr_path.write_text(c_src, encoding="utf-8")
        stream_path.write_text(json.dumps(norm_stream), encoding="utf-8")

        py_runner = tmp_dir / "run_py.py"
        py_runner.write_text(
            "import json, sys\n"
            f"sys.path.insert(0, {repr(str(tmp_dir))})\n"
            "import transient_edge\n"
            "stream = json.loads(open(sys.argv[1]).read())\n"
            "print(json.dumps(transient_edge.evaluate_stream(stream)))\n",
            encoding="utf-8",
        )
        py_proc = subprocess.run(
            [sys.executable, str(py_runner), str(stream_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        compiled_py_out = json.loads(py_proc.stdout)

        js_runner = tmp_dir / "run_js.mjs"
        js_runner.write_text(
            "import fs from 'node:fs';\n"
            "import { evaluateStream } from './transient_edge.mjs';\n"
            "const stream = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
            "process.stdout.write(JSON.stringify(evaluateStream(stream)));\n",
            encoding="utf-8",
        )
        js_proc = subprocess.run(
            [node_bin, str(js_runner), str(stream_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        compiled_js_out = json.loads(js_proc.stdout)

        c_driver = tmp_dir / "run_c.c"
        c_bin = tmp_dir / "run_c"
        c_lines = [
            "#include <stdio.h>",
            '#include "transient_edge.h"',
            "int main(void) {",
            "    TransientGuardPolicy pol;",
            "    transient_guard_init(&pol);",
        ]
        for obs in norm_stream:
            c_lines.extend(
                [
                    "    {",
                    "        TransientObs obs;",
                    f"        obs.step_index = {obs['step_index']};",
                    f"        obs.elapsed_seconds = {_fmt_float(obs['elapsed_seconds'])};",
                    f"        obs.lower_bound = {_fmt_float(obs['lower_bound'])};",
                    f"        obs.upper_bound = {_fmt_float(obs['upper_bound'])};",
                    f"        obs.degradation_signal = {1 if obs['degradation_signal'] else 0};",
                    f"        obs.primary_driver_corroborated = {1 if obs['primary_driver_corroborated'] else 0};",
                    f"        obs.catastrophic_invariant_failed = {1 if obs['catastrophic_invariant_failed'] else 0};",
                    "        TransientStepResult r = transient_guard_step(&pol, &obs);",
                    '        printf("%s|%s|%s|%d|%d|%d|%.17g\\n", r.action, r.reason, r.classification, r.hit, r.window_hits, r.window_filled, r.rel_width);',
                    "    }",
                ]
            )
        c_lines.extend(["    return 0;", "}"])
        c_driver.write_text("\n".join(c_lines), encoding="utf-8")

        compile_cmd = (
            ["xcrun", "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
            if Path(clang_bin).name == "xcrun"
            else [clang_bin, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
        )
        subprocess.run(compile_cmd, capture_output=True, text=True, check=True)
        c_proc = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
        compiled_c_out: list[dict[str, Any]] = []
        for line in c_proc.stdout.strip().splitlines():
            act, rsn, cls_s, hit_s, hits_s, filled_s, rw_s = line.split("|", 6)
            compiled_c_out.append(
                {
                    "action": act,
                    "reason": rsn,
                    "classification": cls_s,
                    "hit": int(hit_s),
                    "window_hits": int(hits_s),
                    "window_filled": int(filled_s),
                    "rel_width": float(rw_s),
                }
            )

    max_rel_diff = 0.0
    for idx, base in enumerate(py_baseline):
        for target_name, row in (
            ("json", reloaded_out[idx]),
            ("py", compiled_py_out[idx]),
            ("js", compiled_js_out[idx]),
            ("c", compiled_c_out[idx]),
        ):
            for key in ("action", "reason", "classification", "hit", "window_hits", "window_filled"):
                if row[key] != base[key]:
                    raise AssertionError(
                        f"transient guard parity mismatch at step {idx} target={target_name} key={key}: "
                        f"expected {base[key]!r}, got {row[key]!r}"
                    )
            diff = abs(float(row["rel_width"]) - float(base["rel_width"]))
            if diff > max_rel_diff:
                max_rel_diff = diff
            if diff > rel_width_tol:
                raise AssertionError(
                    f"transient guard rel_width mismatch at step {idx} target={target_name}: diff={diff}"
                )

    return {
        "steps_tested": len(norm_stream),
        "py_bytes": py_bytes,
        "js_bytes": js_bytes,
        "c_bytes": c_bytes,
        "json_bytes": json_bytes,
        "max_bytes_limit": max_bytes,
        "max_rel_width_diff": max_rel_diff,
        "parity_ok": True,
    }
