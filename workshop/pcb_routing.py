"""Deterministic 2D PCB / high-speed network trace routing environment and benchmark generator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any

from workshop.cascade import ConstraintGuard, DeclarativeRule
from workshop.multimodal import extract_patch_descriptors
from workshop.packages import Package

PCB_ACTIONS: tuple[str, ...] = (
    "direct_north",
    "shielded_east_jog",
    "perimeter_south_bypass",
    "dual_via_underpass",
    "differential_guard_channel",
    "split_west_detour",
)

SIGNAL_CLASSES: tuple[str, ...] = (
    "clock_diff",
    "high_speed_bus",
    "power_rail",
    "sensor_line",
)

DIAGNOSTIC_CODES: tuple[str, ...] = (
    "ERR_IMPEDANCE_SKEW",
    "ERR_THERMAL_HOTSPOT",
    "ERR_CONGESTION_TRAP",
    "ERR_VIA_BUDGET",
    "ERR_CLEARANCE_SHORT",
)


def build_pcb_rules() -> list[DeclarativeRule]:
    """Build JSON-serializable declarative admissibility mask rules for PCB routing."""
    return [
        DeclarativeRule(
            name="north_clearance_floor",
            all_of=[{"field": "clearance_north", "op": "<", "value": 0.35}],
            forbid_actions=["direct_north"],
            code="ERR_CLEARANCE_SHORT",
            message="North clearance below 0.35mm minimum trace spacing",
        ),
        DeclarativeRule(
            name="south_clearance_floor",
            all_of=[{"field": "clearance_south", "op": "<", "value": 0.35}],
            forbid_actions=["perimeter_south_bypass"],
            code="ERR_CLEARANCE_SHORT",
            message="South clearance below 0.35mm minimum trace spacing",
        ),
        DeclarativeRule(
            name="east_clearance_floor",
            all_of=[{"field": "clearance_east", "op": "<", "value": 0.35}],
            forbid_actions=["shielded_east_jog"],
            code="ERR_CLEARANCE_SHORT",
            message="East clearance below 0.35mm minimum trace spacing",
        ),
        DeclarativeRule(
            name="west_clearance_floor",
            all_of=[{"field": "clearance_west", "op": "<", "value": 0.35}],
            forbid_actions=["split_west_detour"],
            code="ERR_CLEARANCE_SHORT",
            message="West clearance below 0.35mm minimum trace spacing",
        ),
        DeclarativeRule(
            name="via_budget_floor",
            all_of=[{"field": "via_budget", "op": "<", "value": 2}],
            forbid_actions=["dual_via_underpass"],
            code="ERR_VIA_BUDGET",
            message="Dual-via underpass requires via_budget >= 2",
        ),
        DeclarativeRule(
            name="clock_high_crosstalk_direct_ban",
            all_of=[
                {"field": "signal_class", "op": "==", "value": "clock_diff"},
                {"field": "crosstalk_index", "op": ">", "value": 0.65},
            ],
            forbid_actions=["direct_north", "split_west_detour"],
            code="ERR_IMPEDANCE_SKEW",
            message="Differential clock cannot take unshielded direct or west split at crosstalk > 0.65",
        ),
        DeclarativeRule(
            name="power_rail_guard_ban",
            all_of=[{"field": "signal_class", "op": "==", "value": "power_rail"}],
            forbid_actions=["differential_guard_channel"],
            code="ERR_IMPEDANCE_SKEW",
            message="Power rail cannot route through narrow differential guard channel",
        ),
    ]


def verify_pcb_action(state: dict[str, Any], action: str) -> dict[str, Any]:
    """Post-output deterministic multi-constraint PCB routing verifier."""
    if action not in PCB_ACTIONS:
        return {
            "passed": False,
            "code": "ERR_CONGESTION_TRAP",
            "message": f"Unknown routing action: {action!r}",
            "repair_hint": {"avoid_action": action},
        }

    sig = str(state["signal_class"])
    c_n = float(state["clearance_north"])
    c_s = float(state["clearance_south"])
    c_e = float(state["clearance_east"])
    c_w = float(state["clearance_west"])
    vias = int(state["via_budget"])
    xtalk = float(state["crosstalk_index"])
    cong = float(state["congestion_ratio"])
    therm = float(state["thermal_load"])

    corr_n = float(state.get("corridor_north", cong * 0.6))
    corr_s = float(state.get("corridor_south", cong * 0.5))
    corr_e = float(state.get("corridor_east", cong * 0.55))
    corr_w = float(state.get("corridor_west", cong * 0.55))
    corr_c = float(state.get("corridor_center", cong * 0.6))
    quad_ne = float(state.get("quad_ne", cong * 0.5))
    quad_sw = float(state.get("quad_sw", cong * 0.5))

    if action == "direct_north":
        if c_n < 0.35:
            return {
                "passed": False,
                "code": "ERR_CLEARANCE_SHORT",
                "message": "North clearance violation (<0.35mm)",
                "repair_hint": {"prefer_corridor": "east_or_south"},
            }
        if corr_n >= 0.46 or (cong > 0.66 and corr_n >= 0.34):
            return {
                "passed": False,
                "code": "ERR_CONGESTION_TRAP",
                "message": "North corridor congested beyond trace pitch capacity",
                "repair_hint": {"prefer": "dual_via_underpass_or_south"},
            }
        if therm > 0.68 and sig in ("power_rail", "high_speed_bus"):
            return {
                "passed": False,
                "code": "ERR_THERMAL_HOTSPOT",
                "message": "Direct north trace crosses elevated thermal zone",
                "repair_hint": {"prefer": "perimeter_south_bypass"},
            }
        if sig == "clock_diff" and xtalk > 0.52 and c_n < 0.75:
            return {
                "passed": False,
                "code": "ERR_IMPEDANCE_SKEW",
                "message": "Differential pair impedance skew on narrow north span",
                "repair_hint": {"prefer": "differential_guard_channel"},
            }

    elif action == "shielded_east_jog":
        if c_e < 0.35:
            return {
                "passed": False,
                "code": "ERR_CLEARANCE_SHORT",
                "message": "East clearance violation (<0.35mm)",
                "repair_hint": {"prefer_corridor": "west_or_via"},
            }
        if corr_e >= 0.48 or (cong > 0.72 and corr_e >= 0.36):
            return {
                "passed": False,
                "code": "ERR_CONGESTION_TRAP",
                "message": "East jog corridor blocked by dense bus bundle",
                "repair_hint": {"prefer": "dual_via_underpass"},
            }
        if sig == "clock_diff" and xtalk > 0.56 and quad_ne > 0.40:
            return {
                "passed": False,
                "code": "ERR_IMPEDANCE_SKEW",
                "message": "East jog induces differential skew near noisy NE quadrant",
                "repair_hint": {"prefer": "differential_guard_channel"},
            }
        if therm > 0.76 and sig == "power_rail":
            return {
                "passed": False,
                "code": "ERR_THERMAL_HOTSPOT",
                "message": "East jog exceeds thermal envelope for power rail",
                "repair_hint": {"prefer": "perimeter_south_bypass"},
            }

    elif action == "perimeter_south_bypass":
        if c_s < 0.35:
            return {
                "passed": False,
                "code": "ERR_CLEARANCE_SHORT",
                "message": "South clearance violation (<0.35mm)",
                "repair_hint": {"prefer_corridor": "underpass"},
            }
        if corr_s >= 0.50:
            return {
                "passed": False,
                "code": "ERR_CONGESTION_TRAP",
                "message": "South perimeter trace channel saturated",
                "repair_hint": {"prefer": "split_west_detour"},
            }
        if sig == "clock_diff" and xtalk > 0.74 and cong > 0.65:
            return {
                "passed": False,
                "code": "ERR_IMPEDANCE_SKEW",
                "message": "Long south perimeter violates differential skew budget",
                "repair_hint": {"prefer": "differential_guard_channel"},
            }

    elif action == "dual_via_underpass":
        if vias < 2:
            return {
                "passed": False,
                "code": "ERR_VIA_BUDGET",
                "message": "Dual-via underpass requires at least 2 vias",
                "repair_hint": {"prefer": "surface_detour"},
            }
        if sig == "clock_diff" and vias < 4 and xtalk > 0.68:
            return {
                "passed": False,
                "code": "ERR_VIA_BUDGET",
                "message": "Differential clock underpass needs 4 matched return vias at high crosstalk",
                "repair_hint": {"prefer": "differential_guard_channel"},
            }
        if therm > 0.78 and corr_c > 0.48:
            return {
                "passed": False,
                "code": "ERR_THERMAL_HOTSPOT",
                "message": "Central via cluster overheats under thermal load > 0.78",
                "repair_hint": {"prefer": "perimeter_south_bypass"},
            }
        if corr_c >= 0.62:
            return {
                "passed": False,
                "code": "ERR_CONGESTION_TRAP",
                "message": "Central underpass layer blocked by existing via farm",
                "repair_hint": {"prefer": "perimeter_south_bypass"},
            }

    elif action == "differential_guard_channel":
        if sig == "power_rail":
            return {
                "passed": False,
                "code": "ERR_IMPEDANCE_SKEW",
                "message": "Power rail incompatible with differential guard channel",
                "repair_hint": {"prefer": "perimeter_south_bypass"},
            }
        if sig == "sensor_line" and therm > 0.74 and cong > 0.60:
            return {
                "passed": False,
                "code": "ERR_THERMAL_HOTSPOT",
                "message": "Guard channel thermal drift exceeds analog sensor tolerance",
                "repair_hint": {"prefer": "split_west_detour"},
            }
        if corr_c >= 0.56 and corr_e >= 0.44:
            return {
                "passed": False,
                "code": "ERR_CONGESTION_TRAP",
                "message": "Guard channel entry occluded across center and east corridors",
                "repair_hint": {"prefer": "dual_via_underpass"},
            }

    elif action == "split_west_detour":
        if c_w < 0.35:
            return {
                "passed": False,
                "code": "ERR_CLEARANCE_SHORT",
                "message": "West clearance violation (<0.35mm)",
                "repair_hint": {"prefer_corridor": "south_bypass"},
            }
        if corr_w >= 0.48:
            return {
                "passed": False,
                "code": "ERR_CONGESTION_TRAP",
                "message": "West split channel congested",
                "repair_hint": {"prefer": "perimeter_south_bypass"},
            }
        if therm > 0.75 and quad_sw > 0.42:
            return {
                "passed": False,
                "code": "ERR_THERMAL_HOTSPOT",
                "message": "West split passes adjacent to SW power regulator hotspot",
                "repair_hint": {"prefer": "dual_via_underpass"},
            }
        if sig == "clock_diff" and xtalk > 0.55:
            return {
                "passed": False,
                "code": "ERR_IMPEDANCE_SKEW",
                "message": "Split west leg skews differential clock pair",
                "repair_hint": {"prefer": "differential_guard_channel"},
            }

    return {"passed": True, "code": None, "message": None, "repair_hint": None}


def build_pcb_constraint_guard() -> ConstraintGuard:
    """Construct the PCB routing ConstraintGuard with declarative pre-masks + post-verifier."""
    return ConstraintGuard(
        rules=build_pcb_rules(),
        post_verifier=verify_pcb_action,
    )


def evaluate_pcb_action(state: dict[str, Any], action: str) -> dict[str, Any]:
    """Deterministic exact outcome reward in [-1.0, +1.0] and verifier diagnostic."""
    ver = verify_pcb_action(state, action)
    sig = str(state["signal_class"])
    xtalk = float(state["crosstalk_index"])
    cong = float(state["congestion_ratio"])
    therm = float(state["thermal_load"])
    vias = int(state["via_budget"])
    corr_n = float(state.get("corridor_north", 0.3))
    corr_e = float(state.get("corridor_east", 0.3))
    corr_s = float(state.get("corridor_south", 0.3))
    corr_w = float(state.get("corridor_west", 0.3))
    corr_c = float(state.get("corridor_center", 0.3))

    if not ver["passed"]:
        penalty_map = {
            "ERR_CLEARANCE_SHORT": -0.95,
            "ERR_VIA_BUDGET": -0.85,
            "ERR_IMPEDANCE_SKEW": -0.78,
            "ERR_THERMAL_HOTSPOT": -0.72,
            "ERR_CONGESTION_TRAP": -0.68,
        }
        return {
            "reward": penalty_map.get(ver["code"], -0.70),
            "passed": False,
            "code": ver["code"],
            "message": ver["message"],
            "repair_hint": ver["repair_hint"],
        }

    # Base utility reflects trace length, signal integrity, thermal margin, and via cost
    if action == "direct_north":
        score = 0.94 - 0.35 * corr_n - 0.15 * xtalk - 0.10 * therm
    elif action == "shielded_east_jog":
        score = 0.84 - 0.30 * corr_e - 0.08 * xtalk + (0.06 if sig == "high_speed_bus" else 0.0)
    elif action == "differential_guard_channel":
        bonus = 0.24 if sig == "clock_diff" else (0.12 if sig == "high_speed_bus" else -0.05)
        score = 0.72 + bonus - 0.22 * corr_c + 0.12 * xtalk
    elif action == "dual_via_underpass":
        via_bonus = 0.08 if vias >= 4 else 0.0
        score = 0.74 + via_bonus + 0.14 * cong - 0.25 * corr_c - 0.10 * therm
    elif action == "perimeter_south_bypass":
        therm_bonus = 0.15 if therm > 0.65 else 0.0
        score = 0.66 + therm_bonus - 0.22 * corr_s
    elif action == "split_west_detour":
        sense_bonus = 0.16 if sig in ("power_rail", "sensor_line") else -0.05
        score = 0.68 + sense_bonus - 0.25 * corr_w - 0.10 * therm
    else:
        score = -0.5

    reward = max(-1.0, min(1.0, round(score, 6)))
    return {
        "reward": reward,
        "passed": True,
        "code": None,
        "message": None,
        "repair_hint": None,
    }


def _make_pcb_patch(
    rng: random.Random,
    *,
    north_load: float,
    south_load: float,
    east_load: float,
    west_load: float,
    center_load: float,
) -> list[list[float]]:
    """Synthesize a deterministic 16x16 PCB trace occupancy grid in [0.0, 1.0]."""
    grid: list[list[float]] = []
    for r in range(16):
        row: list[float] = []
        for c in range(16):
            base = 0.08 + rng.uniform(0.0, 0.12)
            if r < 4:
                base += north_load * (0.75 + rng.uniform(0.0, 0.30))
            elif r >= 12:
                base += south_load * (0.75 + rng.uniform(0.0, 0.30))
            if c < 4:
                base += west_load * (0.70 + rng.uniform(0.0, 0.30))
            elif c >= 12:
                base += east_load * (0.70 + rng.uniform(0.0, 0.30))
            if 4 <= r < 12 and 4 <= c < 12:
                base += center_load * (0.75 + rng.uniform(0.0, 0.28))
            row.append(round(max(0.0, min(1.0, base)), 4))
        grid.append(row)
    return grid


def _sample_pcb_case(
    rng: random.Random,
    *,
    case_id: str,
    group_id: str,
    split: str,
    regime: int,
    guard: ConstraintGuard,
) -> dict[str, Any]:
    """Generate one deterministic PCB routing case with realistic multi-constraint interactions."""
    sig = SIGNAL_CLASSES[regime % len(SIGNAL_CLASSES)]

    # Base clearances, budgets, and loads keyed to regime so all 6 actions get rich coverage
    c_n = round(rng.uniform(0.45, 1.10), 3)
    c_s = round(rng.uniform(0.45, 1.10), 3)
    c_e = round(rng.uniform(0.45, 1.10), 3)
    c_w = round(rng.uniform(0.45, 1.10), 3)
    via_budget = rng.choice([1, 2, 3, 4, 5])
    xtalk = round(rng.uniform(0.15, 0.85), 3)
    cong = round(rng.uniform(0.20, 0.86), 3)
    therm = round(rng.uniform(0.20, 0.88), 3)

    # Overlapping corridor loads + multi-constraint traps so naive linear imitation hits
    # post-verifier violations and requires diagnostic-conditioned repair.
    north_load = rng.uniform(0.28, 0.62)
    south_load = rng.uniform(0.28, 0.62)
    east_load = rng.uniform(0.28, 0.62)
    west_load = rng.uniform(0.28, 0.62)
    center_load = rng.uniform(0.32, 0.65)

    mode = regime % 6
    if mode == 0:
        # Nominal north preference, but 50% of cases hit subtle congestion/thermal/skew trap
        c_n = round(rng.uniform(0.45, 0.95), 3)
        if regime % 12 == 6:
            # Trap: north corridor slightly over threshold -> repair to east or south
            north_load = rng.uniform(0.56, 0.68)
            east_load = rng.uniform(0.18, 0.34)
            south_load = rng.uniform(0.16, 0.32)
            cong = round(rng.uniform(0.58, 0.72), 3)
        else:
            north_load = rng.uniform(0.12, 0.30)
            cong = round(rng.uniform(0.24, 0.52), 3)
        therm = round(rng.uniform(0.28, 0.58), 3)
        xtalk = round(rng.uniform(0.22, 0.50), 3)
    elif mode == 1:
        # East jog vs thermal/skew trap
        if rng.random() < 0.35:
            c_n = round(rng.uniform(0.18, 0.32), 3)
        else:
            north_load = rng.uniform(0.55, 0.76)
        if regime % 12 == 7:
            east_load = rng.uniform(0.56, 0.70)
            south_load = rng.uniform(0.14, 0.30)
            c_s = round(rng.uniform(0.65, 1.05), 3)
        else:
            east_load = rng.uniform(0.14, 0.30)
        c_e = round(rng.uniform(0.55, 1.05), 3)
        therm = round(rng.uniform(0.25, 0.60), 3)
    elif mode == 2:
        # Clock_diff / high_speed_bus crosstalk regime -> differential_guard_channel
        sig = "clock_diff" if rng.random() < 0.7 else "high_speed_bus"
        xtalk = round(rng.uniform(0.58, 0.86), 3)
        north_load = rng.uniform(0.48, 0.72)
        east_load = rng.uniform(0.42, 0.68)
        south_load = rng.uniform(0.44, 0.68)
        west_load = rng.uniform(0.46, 0.70)
        center_load = rng.uniform(0.14, 0.34)
        via_budget = rng.choice([1, 2, 3])
    elif mode == 3:
        # High surface congestion -> dual_via_underpass (or perimeter_south if thermal high)
        via_budget = rng.choice([2, 3, 4, 5])
        north_load = rng.uniform(0.52, 0.76)
        east_load = rng.uniform(0.52, 0.76)
        south_load = rng.uniform(0.48, 0.72)
        west_load = rng.uniform(0.52, 0.76)
        center_load = rng.uniform(0.12, 0.32)
        cong = round(rng.uniform(0.62, 0.86), 3)
        therm = round(rng.uniform(0.30, 0.72), 3)
    elif mode == 4:
        # Thermal hotspot -> perimeter_south_bypass
        therm = round(rng.uniform(0.74, 0.90), 3)
        north_load = rng.uniform(0.46, 0.72)
        east_load = rng.uniform(0.48, 0.74)
        west_load = rng.uniform(0.48, 0.74)
        center_load = rng.uniform(0.50, 0.76)
        south_load = rng.uniform(0.12, 0.30)
        c_s = round(rng.uniform(0.60, 1.05), 3)
        if sig == "clock_diff":
            sig = "power_rail"
    else:
        # Power/sensor split_west_detour vs thermal/south fallback
        sig = rng.choice(["power_rail", "sensor_line"])
        north_load = rng.uniform(0.50, 0.74)
        east_load = rng.uniform(0.50, 0.74)
        south_load = rng.uniform(0.48, 0.72)
        center_load = rng.uniform(0.52, 0.76)
        west_load = rng.uniform(0.12, 0.30)
        c_w = round(rng.uniform(0.60, 1.05), 3)
        therm = round(rng.uniform(0.30, 0.65), 3)

    patch = _make_pcb_patch(
        rng,
        north_load=north_load,
        south_load=south_load,
        east_load=east_load,
        west_load=west_load,
        center_load=center_load,
    )
    descriptors = extract_patch_descriptors(patch)

    state: dict[str, Any] = {
        "signal_class": sig,
        "clearance_north": c_n,
        "clearance_south": c_s,
        "clearance_east": c_e,
        "clearance_west": c_w,
        "via_budget": via_budget,
        "crosstalk_index": xtalk,
        "congestion_ratio": cong,
        "thermal_load": therm,
        **{k: round(float(v), 6) for k, v in descriptors.items()},
    }

    legal = guard.legal_actions(state, list(PCB_ACTIONS))
    outcomes = {a: evaluate_pcb_action(state, a) for a in legal}
    passing = [a for a in legal if outcomes[a]["passed"]]
    if not passing:
        # Guarantee every generated board has at least one valid route
        state["clearance_south"] = 0.85
        state["corridor_south"] = 0.15
        state["crosstalk_index"] = min(state["crosstalk_index"], 0.50)
        legal = guard.legal_actions(state, list(PCB_ACTIONS))
        outcomes = {a: evaluate_pcb_action(state, a) for a in legal}
        passing = [a for a in legal if outcomes[a]["passed"]]

    best_action = max(passing, key=lambda a: (outcomes[a]["reward"], -legal.index(a)))
    return {
        "case_id": case_id,
        "group_id": group_id,
        "split": split,
        "state": state,
        "patch": patch,
        "candidates": list(PCB_ACTIONS),
        "target": best_action,
        "best_reward": outcomes[best_action]["reward"],
    }


def generate_pcb_splits(
    *,
    seed: int = 29,
    train_count: int = 60,
    dev_count: int = 20,
    final_count: int = 24,
) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic PCB routing train/development/final splits with disjoint board families."""
    rng = random.Random(seed)
    guard = build_pcb_constraint_guard()

    def _build_split(split_name: str, count: int, n_families: int, offset: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in range(count):
            fam_idx = idx % n_families
            family = f"{split_name}_board_{fam_idx:02d}"
            case_id = f"pcb-{split_name}-{idx:03d}"
            row = _sample_pcb_case(
                rng,
                case_id=case_id,
                group_id=family,
                split=split_name,
                regime=idx + offset,
                guard=guard,
            )
            rows.append(row)
        return rows

    return {
        "train": _build_split("train", train_count, 15, 0),
        "development": _build_split("development", dev_count, 5, 1),
        "final": _build_split("final", final_count, 6, 2),
    }


def build_pcb_package(*, seed: int = 29) -> Package:
    """Build a validated Package object for examples/pcb-clearance-routing.package.json."""
    splits = generate_pcb_splits(seed=seed)

    def _to_case_dict(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["case_id"],
            "family": row["group_id"],
            "input": {
                "board_family": row["group_id"],
                "state": row["state"],
                "patch": row["patch"],
                "candidates": row["candidates"],
            },
            "expected": {"action": row["target"]},
            "provenance": f"deterministic pcb routing generator seed={seed} family={row['group_id']}",
        }

    payload = {
        "version": 1,
        "id": "pcb-clearance-routing",
        "name": "PCB Trace Clearance & Constraint Routing",
        "instructions": (
            "Select the optimal constraint-admissible PCB routing strategy from the 6 candidate corridors "
            "(direct_north, shielded_east_jog, perimeter_south_bypass, dual_via_underpass, "
            "differential_guard_channel, split_west_detour) respecting clearance floors, via budget, "
            "crosstalk skew limits, corridor congestion, and thermal envelopes. Return JSON {\"action\": ...}."
        ),
        "output_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "enum": list(PCB_ACTIONS),
                }
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        "grader": "json-exact-v1",
        "unordered_fields": [],
        "abstain_field": "action",
        "abstain_values": [],
        "train": [_to_case_dict(r) for r in splits["train"]],
        "development": [_to_case_dict(r) for r in splits["development"]],
        "final": [_to_case_dict(r) for r in splits["final"]],
        "provenance": {
            "generator": "workshop.pcb_routing.build_pcb_package",
            "seed": str(seed),
            "domain": "pcb-trace-routing",
        },
        "environment": None,
        "episodes": [],
    }
    return Package.model_validate(payload)


def write_pcb_package(
    out_path: str | Path = "examples/pcb-clearance-routing.package.json",
    *,
    seed: int = 29,
) -> Path:
    """Generate and validate examples/pcb-clearance-routing.package.json on disk."""
    pkg = build_pcb_package(seed=seed)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(pkg.model_dump(), indent=2) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    written = write_pcb_package()
    print(f"Wrote validated package: {written}")
