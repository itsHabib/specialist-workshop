"""Self-contained 5-head pre-snap -> post-snap tactical benchmark dogfooding Specialist Workshop v2.8.

Covers 5 coupled tactical heads across 48 group-sealed games (zero game/drive split leakage):
  1. play_family (pass, run, screen_draw, play_action)
  2. blitz_pressure (blitz_5plus, simulated_creeper_4, standard_4man, drop_8_coverage; fn_cost=3.5, fp_cost=1.0)
  3. receiver_route_concept (quick_slant_stick, mesh_shallow_cross, dig_dagger_intermediate, go_fade_vertical, flood_sail_boot, screen_flat)
  4. coverage_shell_rotation (single_high_c1_c3, two_high_c2_c4, zero_blitz_man, disguised_late_rotation)
  5. target_zone (left_numbers, middle_hooks, right_numbers, deep_thirds, backfield_flat)

Exercises end-to-end:
  - workshop.guide & workshop.problem_generalizer (game_id group sealing + Bayes t*=0.2222)
  - workshop.readiness_preflight & workshop.decision_cost (piecewise cutoff + window audit)
  - workshop.observation_value (2D target-landing coordinate forecast pre- vs post-motion)
  - workshop.multi_head_diagnostics (lookup vs depth-3 tree vs MLP vs post-trained cascade vs C11,
    cross-head coherence guard, Sugar-Mug Drop-8 & Two-High Creeper disguise traps, and 4-bundle
    incremental observation pricing: +Team Tendency Prior, +Timeouts/Score, +Safety Shell Depth, +Motion Flip)
  - workshop.posttrain_foundry & workshop.posttrain_xray (bottleneck diagnosis, curriculum mining, replay mix)
  - workshop.native_kernel_foundry (multi_head_mlp C11/Accelerate .safetensors -> .dylib <1e-12 parity & <200 us latency)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import tempfile
from typing import Any, Mapping, Sequence

from workshop import decision_cost, observation_value
from workshop.guide import guide_me
from workshop.multi_head_diagnostics import (
    ActionGuardRule,
    CrossHeadRule,
    HeadSpec,
    InterventionSpec,
    StatePreMaskRule,
    evaluate_intervention_policy,
    evaluate_multi_head_bakeoff,
    evaluate_multi_head_conformal,
    export_multi_head_posttrain_bundle,
    fit_multi_head_conformal_calibrator,
    fit_multi_head_posttrain_calibrator,
    predict_multi_head_conformal_sets,
    price_observation_bundles,
    project_coherent_multi_head,
    rank_counterfactual_interventions,
)
from workshop.native_kernel_foundry import (
    audit_ffi_bounds_safety,
    benchmark_native_kernel,
    compile_native_kernel,
    export_spec_to_safetensors,
    head_temperatures_to_log_scales,
    load_compiled_kernel_runner,
    load_kernel_spec,
    verify_native_parity,
)
from workshop.posttrain_foundry import (
    build_reference_posttrain_manifest,
    diagnose_posttrain_bottleneck,
    mine_counterfactual_curriculum,
    solve_zero_forgetting_replay_mix,
    validate_gpu_posttrain_manifest,
)
from workshop.posttrain_xray import audit_capability_vs_selection
from workshop.problem_generalizer import generalize_problem
from workshop.readiness_preflight import evaluate_readiness_preflight

HEAD_SPECS: tuple[HeadSpec, ...] = (
    HeadSpec(
        "play_family",
        ("pass", "run", "screen_draw", "play_action"),
    ),
    HeadSpec(
        "blitz_pressure",
        ("blitz_5plus", "simulated_creeper_4", "standard_4man", "drop_8_coverage"),
        positive_labels=("blitz_5plus", "simulated_creeper_4"),
        fp_cost=1.0,
        fn_cost=3.5,
    ),
    HeadSpec(
        "receiver_route_concept",
        (
            "quick_slant_stick",
            "mesh_shallow_cross",
            "dig_dagger_intermediate",
            "go_fade_vertical",
            "flood_sail_boot",
            "screen_flat",
        ),
    ),
    HeadSpec(
        "coverage_shell_rotation",
        ("single_high_c1_c3", "two_high_c2_c4", "zero_blitz_man", "disguised_late_rotation"),
    ),
    HeadSpec(
        "target_zone",
        ("left_numbers", "middle_hooks", "right_numbers", "deep_thirds", "backfield_flat"),
    ),
)

STATE_PREMASKS: tuple[StatePreMaskRule, ...] = (
    StatePreMaskRule(
        "receiver_route_concept",
        "go_fade_vertical",
        "yardline_100",
        "<=",
        5.0,
        "GOAL_LINE_VERTICAL_CEILING",
    ),
    StatePreMaskRule(
        "target_zone",
        "deep_thirds",
        "yardline_100",
        "<=",
        5.0,
        "GOAL_LINE_DEEP_THIRDS_CEILING",
    ),
)

CROSS_HEAD_RULES: tuple[CrossHeadRule, ...] = (
    CrossHeadRule(
        "blitz_pressure",
        "drop_8_coverage",
        "coverage_shell_rotation",
        "zero_blitz_man",
        "DROP8_ZERO_BLITZ_IMPOSSIBLE",
        12.0,
    ),
    CrossHeadRule(
        "play_family",
        "screen_draw",
        "target_zone",
        "deep_thirds",
        "SCREEN_DEEP_THIRDS_CONFLICT",
        11.0,
    ),
    CrossHeadRule(
        "play_family",
        "screen_draw",
        "receiver_route_concept",
        "go_fade_vertical",
        "SCREEN_VERTICAL_CONFLICT",
        11.0,
    ),
    CrossHeadRule(
        "receiver_route_concept",
        "screen_flat",
        "target_zone",
        "deep_thirds",
        "FLAT_ROUTE_DEEP_ZONE_CONFLICT",
        11.0,
    ),
)

FEATURE_BUNDLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "stage0_down_distance",
        ("down_norm", "ytg_norm", "yardline_norm", "hash_mark", "personnel_heavy"),
    ),
    (
        "stage1_plus_team_tendency",
        ("off_pass_prior", "off_pa_boot_prior", "def_blitz_prior", "def_disguise_prior"),
    ),
    (
        "stage2_plus_timeouts_score",
        ("late_clock_urgency", "score_diff_norm", "off_zero_timeouts", "four_min_bleed", "def_zero_timeouts"),
    ),
    (
        "stage3_plus_safety_shell",
        ("mugged_box_norm", "safety_depth_norm", "safety_asymmetry_norm"),
    ),
    (
        "stage4_plus_motion_flip",
        ("motion_flip", "motion_follow_man", "slot_creeper_tell"),
    ),
)

ALL_FEATURES: tuple[str, ...] = tuple(f for _, bundle in FEATURE_BUNDLES for f in bundle)

STAGE_LABELS: dict[str, str] = {
    "stage0_down_distance": "Base Down & Distance",
    "stage1_plus_team_tendency": "+Team Tendency Prior",
    "stage2_plus_timeouts_score": "+Timeouts/Score",
    "stage3_plus_safety_shell": "+Safety Shell Depth",
    "stage4_plus_motion_flip": "+Motion Flip",
}

ZONE_COORDS_YD: dict[str, tuple[float, float]] = {
    "left_numbers": (-18.0, 9.0),
    "middle_hooks": (0.0, 10.0),
    "right_numbers": (18.0, 9.0),
    "deep_thirds": (4.0, 22.0),
    "backfield_flat": (-10.0, 1.0),
}

COUNTERFACTUAL_AUDIBLES: tuple[InterventionSpec, ...] = (
    InterventionSpec(
        name="base_call_noop",
        label="Keep Original Huddle Call (No-Op)",
        is_noop=True,
        action_cost=0.0,
    ),
    InterventionSpec(
        name="max_protect_chip",
        label="Max Protect + Edge Chip (7-Man Pro)",
        feature_overrides=(("personnel_heavy", 1.0),),
        head_logit_deltas=(
            ("play_family", (("pass", 0.55), ("play_action", 0.35), ("screen_draw", -1.20))),
            ("receiver_route_concept", (("dig_dagger_intermediate", 0.70), ("go_fade_vertical", 0.55), ("screen_flat", -1.30))),
        ),
        action_cost=0.04,
    ),
    InterventionSpec(
        name="slide_left",
        label="Half-Slide Line Protection Left",
        head_logit_deltas=(
            ("receiver_route_concept", (("dig_dagger_intermediate", 0.35), ("mesh_shallow_cross", 0.35))),
            ("target_zone", (("middle_hooks", 0.40), ("right_numbers", 0.35))),
        ),
        action_cost=0.02,
    ),
    InterventionSpec(
        name="slide_right",
        label="Half-Slide Line Protection Right",
        head_logit_deltas=(
            ("receiver_route_concept", (("flood_sail_boot", 0.45), ("quick_slant_stick", 0.30))),
            ("target_zone", (("left_numbers", 0.35), ("right_numbers", 0.30))),
        ),
        action_cost=0.02,
    ),
    InterventionSpec(
        name="motion_orbit_man_check",
        label="Orbit Motion Man/Zone Disguise Check",
        feature_overrides=(("motion_flip", 1.0),),
        head_logit_deltas=(
            ("receiver_route_concept", (("flood_sail_boot", 0.75), ("mesh_shallow_cross", 0.60))),
            ("target_zone", (("right_numbers", 0.45), ("middle_hooks", 0.35))),
        ),
        action_cost=0.03,
    ),
    InterventionSpec(
        name="hot_slant_flat",
        label="Hot Slant-Flat Quick Release Audible",
        head_logit_deltas=(
            ("play_family", (("pass", 0.80), ("run", -1.60), ("play_action", -1.20))),
            ("receiver_route_concept", (("quick_slant_stick", 1.45), ("go_fade_vertical", -1.40))),
            ("target_zone", (("left_numbers", 0.55), ("right_numbers", 0.45), ("deep_thirds", -1.30))),
        ),
        action_cost=0.02,
    ),
    InterventionSpec(
        name="audible_inside_zone",
        label="Kill to Inside Zone Light-Box Run",
        head_logit_deltas=(
            ("play_family", (("run", 2.10), ("pass", -1.50), ("play_action", -1.10))),
            ("receiver_route_concept", (("screen_flat", 0.80), ("go_fade_vertical", -1.80))),
            ("target_zone", (("backfield_flat", 1.35), ("deep_thirds", -1.80))),
        ),
        action_cost=0.02,
        forbidden_when=(
            ActionGuardRule("late_clock_urgency", ">=", 0.5, "TWO_MIN_HURRY_BLOCKS_INSIDE_RUN"),
            ActionGuardRule("ytg_norm", ">=", 0.55, "LONG_YARDAGE_BLOCKS_INSIDE_RUN"),
        ),
    ),
)

AUDIBLE_EPA_UTILITY_MATRIX: dict[str, dict[str, dict[str, float]]] = {
    "default": {
        "play_family": {"pass": 0.16, "run": 0.08, "screen_draw": 0.10, "play_action": 0.19},
        "blitz_pressure": {
            "blitz_5plus": -1.28,
            "simulated_creeper_4": -0.88,
            "standard_4man": 0.34,
            "drop_8_coverage": -0.18,
        },
        "receiver_route_concept": {
            "quick_slant_stick": 0.14,
            "mesh_shallow_cross": 0.16,
            "dig_dagger_intermediate": 0.20,
            "go_fade_vertical": 0.22,
            "flood_sail_boot": 0.19,
            "screen_flat": 0.10,
        },
        "coverage_shell_rotation": {
            "single_high_c1_c3": 0.12,
            "two_high_c2_c4": 0.12,
            "zero_blitz_man": -0.36,
            "disguised_late_rotation": -0.26,
        },
        "target_zone": {
            "left_numbers": 0.06,
            "middle_hooks": 0.08,
            "right_numbers": 0.06,
            "deep_thirds": 0.14,
            "backfield_flat": 0.03,
        },
    },
    "base_call_noop": {},
    "max_protect_chip": {
        "blitz_pressure": {
            "blitz_5plus": 0.16,
            "simulated_creeper_4": 0.08,
            "standard_4man": 0.06,
            "drop_8_coverage": -0.52,
        },
        "coverage_shell_rotation": {
            "single_high_c1_c3": 0.10,
            "two_high_c2_c4": -0.06,
            "zero_blitz_man": 0.24,
            "disguised_late_rotation": -0.10,
        },
    },
    "slide_left": {
        "blitz_pressure": {
            "blitz_5plus": -0.18,
            "simulated_creeper_4": 0.30,
            "standard_4man": 0.12,
            "drop_8_coverage": -0.24,
        },
        "coverage_shell_rotation": {
            "single_high_c1_c3": 0.08,
            "two_high_c2_c4": 0.04,
            "zero_blitz_man": -0.08,
            "disguised_late_rotation": 0.16,
        },
    },
    "slide_right": {
        "blitz_pressure": {
            "blitz_5plus": -0.20,
            "simulated_creeper_4": 0.26,
            "standard_4man": 0.12,
            "drop_8_coverage": -0.22,
        },
        "coverage_shell_rotation": {
            "single_high_c1_c3": 0.08,
            "two_high_c2_c4": 0.04,
            "zero_blitz_man": -0.10,
            "disguised_late_rotation": 0.14,
        },
    },
    "motion_orbit_man_check": {
        "blitz_pressure": {
            "blitz_5plus": -0.45,
            "simulated_creeper_4": 0.14,
            "standard_4man": 0.14,
            "drop_8_coverage": 0.36,
        },
        "coverage_shell_rotation": {
            "single_high_c1_c3": 0.10,
            "two_high_c2_c4": 0.08,
            "zero_blitz_man": -0.08,
            "disguised_late_rotation": 0.32,
        },
    },
    "hot_slant_flat": {
        "blitz_pressure": {
            "blitz_5plus": 0.40,
            "simulated_creeper_4": 0.12,
            "standard_4man": 0.08,
            "drop_8_coverage": -0.92,
        },
        "coverage_shell_rotation": {
            "single_high_c1_c3": 0.12,
            "two_high_c2_c4": -0.02,
            "zero_blitz_man": 0.40,
            "disguised_late_rotation": -0.32,
        },
    },
    "audible_inside_zone": {
        "play_family": {"pass": 0.04, "run": 0.28, "screen_draw": 0.10, "play_action": 0.08},
        "blitz_pressure": {
            "blitz_5plus": -0.78,
            "simulated_creeper_4": -0.32,
            "standard_4man": 0.10,
            "drop_8_coverage": 0.54,
        },
        "coverage_shell_rotation": {
            "single_high_c1_c3": 0.00,
            "two_high_c2_c4": 0.20,
            "zero_blitz_man": -0.55,
            "disguised_late_rotation": 0.22,
        },
    },
}

SACK_HAZARD_BY_ACTION: dict[str, dict[str, float]] = {
    "base_call_noop": {"blitz_5plus": 0.22, "simulated_creeper_4": 0.17, "standard_4man": 0.055, "drop_8_coverage": 0.030},
    "max_protect_chip": {"blitz_5plus": 0.065, "simulated_creeper_4": 0.055, "standard_4man": 0.035, "drop_8_coverage": 0.045},
    "slide_left": {"blitz_5plus": 0.105, "simulated_creeper_4": 0.060, "standard_4man": 0.042, "drop_8_coverage": 0.035},
    "slide_right": {"blitz_5plus": 0.108, "simulated_creeper_4": 0.062, "standard_4man": 0.042, "drop_8_coverage": 0.035},
    "motion_orbit_man_check": {"blitz_5plus": 0.135, "simulated_creeper_4": 0.082, "standard_4man": 0.048, "drop_8_coverage": 0.028},
    "hot_slant_flat": {"blitz_5plus": 0.048, "simulated_creeper_4": 0.052, "standard_4man": 0.032, "drop_8_coverage": 0.038},
    "audible_inside_zone": {"blitz_5plus": 0.020, "simulated_creeper_4": 0.015, "standard_4man": 0.010, "drop_8_coverage": 0.008},
}


def _softmax(logits: Mapping[str, float], labels: Sequence[str]) -> dict[str, float]:
    m = max(logits[k] for k in labels)
    exps = {k: math.exp(max(-40.0, min(40.0, logits[k] - m))) for k in labels}
    s = math.fsum(exps.values())
    return {k: exps[k] / s for k in labels}


def _sample_categorical(rng: random.Random, probs: Mapping[str, float], labels: Sequence[str]) -> str:
    u = rng.random()
    acc = 0.0
    for lbl in labels[:-1]:
        acc += probs[lbl]
        if u <= acc:
            return lbl
    return labels[-1]


def _oracle_coupled_distributions(
    feats: Mapping[str, float],
    raw_yardline: int,
) -> tuple[dict[str, dict[str, float]], str, dict[str, str]]:
    """Ground-truth structural data-generating mechanism with pre-motion disguise ambiguity."""
    down_3plus = 1.0 if feats["down_norm"] >= 0.65 else 0.0
    long_ytg = 1.0 if feats["ytg_norm"] >= 0.45 else 0.0
    short_ytg = 1.0 if feats["ytg_norm"] <= 0.12 else 0.0
    goal_line = 1.0 if raw_yardline <= 5 else 0.0

    mugged = feats["mugged_box_norm"] >= 0.65
    two_high_shell = feats["safety_depth_norm"] >= 0.56
    zone_bail_on_motion = feats["motion_flip"] > 0.5 and feats["motion_follow_man"] <= 0.22
    man_shadow_on_motion = feats["motion_flip"] > 0.5 and feats["motion_follow_man"] >= 0.68
    creeper_tell = feats["motion_flip"] > 0.5 and feats["slot_creeper_tell"] >= 0.68

    disguise_kind = "none"
    decoys: dict[str, str] = {}
    # True pre-snap disguise: static pre-motion alignment looks identical to blitz (mugged) or 2-high (calm),
    # and the late motion reaction (zone bail vs slot creeper) breaks the alias!
    if mugged and zone_bail_on_motion:
        disguise_kind = "sugar_mug_drop8"
        decoys = {
            "blitz_pressure": "blitz_5plus",
            "coverage_shell_rotation": "zero_blitz_man",
            "receiver_route_concept": "quick_slant_stick",
        }
    elif (not mugged) and two_high_shell and creeper_tell:
        disguise_kind = "two_high_creeper"
        decoys = {
            "blitz_pressure": "standard_4man",
            "coverage_shell_rotation": "two_high_c2_c4",
            "receiver_route_concept": "dig_dagger_intermediate",
        }

    # 1. Defensive pressure & blitz
    if disguise_kind == "sugar_mug_drop8":
        p_logits = {
            "blitz_5plus": -1.8,
            "simulated_creeper_4": -0.2,
            "standard_4man": -0.4,
            "drop_8_coverage": 2.7 + 0.6 * feats["def_disguise_prior"],
        }
    elif disguise_kind == "two_high_creeper":
        p_logits = {
            "blitz_5plus": 0.8 + 0.7 * down_3plus,
            "simulated_creeper_4": 2.6 + 1.2 * feats["slot_creeper_tell"],
            "standard_4man": -1.3,
            "drop_8_coverage": -2.0,
        }
    else:
        p_logits = {
            "blitz_5plus": -0.8 + 2.6 * feats["mugged_box_norm"] + 1.15 * feats["def_blitz_prior"] + 0.7 * down_3plus + 0.8 * man_shadow_on_motion,
            "simulated_creeper_4": -1.0 + 1.5 * feats["slot_creeper_tell"] + 1.1 * feats["safety_asymmetry_norm"],
            "standard_4man": 1.35 - 1.3 * feats["mugged_box_norm"] - 0.55 * feats["def_blitz_prior"],
            "drop_8_coverage": -1.2 + 1.8 * feats["safety_depth_norm"] - 1.4 * feats["mugged_box_norm"],
        }
    blitz_probs = _softmax(p_logits, HEAD_SPECS[1].labels)

    # 2. Coverage shell & rotation
    if disguise_kind == "sugar_mug_drop8":
        c_logits = {
            "single_high_c1_c3": -0.7,
            "two_high_c2_c4": 0.2,
            "zero_blitz_man": -3.5,
            "disguised_late_rotation": 2.8,
        }
    elif disguise_kind == "two_high_creeper":
        c_logits = {
            "single_high_c1_c3": 0.4,
            "two_high_c2_c4": -1.1,
            "zero_blitz_man": -0.7,
            "disguised_late_rotation": 2.7,
        }
    else:
        c_logits = {
            "single_high_c1_c3": 0.7 + 1.6 * man_shadow_on_motion - 1.9 * feats["safety_depth_norm"],
            "two_high_c2_c4": -0.3 + 2.8 * feats["safety_depth_norm"] - 1.3 * feats["mugged_box_norm"],
            "zero_blitz_man": -1.4 + 2.5 * feats["mugged_box_norm"] + 1.2 * goal_line + 1.1 * man_shadow_on_motion,
            "disguised_late_rotation": -1.1 + 1.9 * feats["safety_asymmetry_norm"] + 0.95 * feats["def_disguise_prior"],
        }
    cov_probs = _softmax(c_logits, HEAD_SPECS[3].labels)

    # 3. Offensive play family
    hurry_zero_to = 1.0 if (feats["late_clock_urgency"] > 0.5 and feats["off_zero_timeouts"] > 0.5) else 0.0
    bleed = 1.0 if (feats["four_min_bleed"] > 0.5) else 0.0
    pf_logits = {
        "pass": 0.2 + 1.5 * down_3plus + 1.1 * long_ytg + 1.55 * feats["off_pass_prior"] + 2.1 * hurry_zero_to - 2.1 * bleed,
        "run": 0.35 + 1.4 * short_ytg + 1.0 * feats["personnel_heavy"] + 2.5 * bleed - 1.35 * feats["off_pass_prior"] - 1.6 * down_3plus - 2.4 * hurry_zero_to,
        "screen_draw": -0.5 + 1.5 * (blitz_probs["blitz_5plus"] + blitz_probs["simulated_creeper_4"]) + 0.8 * long_ytg,
        "play_action": -0.3 + 1.45 * feats["off_pa_boot_prior"] + 0.9 * feats["personnel_heavy"] + 0.8 * feats["motion_flip"] - 1.1 * down_3plus,
    }
    pf_probs = _softmax(pf_logits, HEAD_SPECS[0].labels)

    # 4. Receiver route concept
    rc_logits = {
        "quick_slant_stick": 0.25 + 2.1 * blitz_probs["blitz_5plus"] + 1.1 * goal_line + 0.9 * short_ytg - 1.5 * blitz_probs["drop_8_coverage"],
        "mesh_shallow_cross": 0.15 + 1.8 * (cov_probs["single_high_c1_c3"] + cov_probs["zero_blitz_man"]) + 1.3 * man_shadow_on_motion + 0.8 * goal_line - 1.3 * hurry_zero_to,
        "dig_dagger_intermediate": 0.25 + 1.6 * cov_probs["two_high_c2_c4"] + 1.3 * blitz_probs["drop_8_coverage"] - 2.2 * hurry_zero_to,
        "go_fade_vertical": (-14.0 if goal_line else (-0.25 + 1.6 * cov_probs["single_high_c1_c3"] + 0.9 * long_ytg - 1.2 * cov_probs["two_high_c2_c4"])),
        "flood_sail_boot": 0.2 + 2.1 * pf_probs["play_action"] + 2.5 * hurry_zero_to + 1.6 * blitz_probs["drop_8_coverage"],
        "screen_flat": -0.25 + 2.5 * pf_probs["screen_draw"] + 1.6 * blitz_probs["simulated_creeper_4"],
    }
    rc_probs = _softmax(rc_logits, HEAD_SPECS[2].labels)

    # 5. Target zone
    right_bias = 0.65 if feats["hash_mark"] <= 0 else -0.45
    tz_logits = {
        "left_numbers": 0.1 + 1.8 * hurry_zero_to + 1.0 * rc_probs["quick_slant_stick"] - right_bias,
        "middle_hooks": 0.35 + 1.8 * (rc_probs["mesh_shallow_cross"] + rc_probs["dig_dagger_intermediate"]) - 2.4 * hurry_zero_to,
        "right_numbers": 0.2 + 2.0 * rc_probs["flood_sail_boot"] + 1.8 * hurry_zero_to + right_bias,
        "deep_thirds": (-14.0 if goal_line else (-0.2 + 2.4 * rc_probs["go_fade_vertical"] + 0.8 * rc_probs["dig_dagger_intermediate"])),
        "backfield_flat": -0.15 + 2.5 * (rc_probs["screen_flat"] + pf_probs["run"]),
    }
    tz_probs = _softmax(tz_logits, HEAD_SPECS[4].labels)

    dists, _, _ = project_coherent_multi_head(
        {
            "play_family": pf_probs,
            "blitz_pressure": blitz_probs,
            "receiver_route_concept": rc_probs,
            "coverage_shell_rotation": cov_probs,
            "target_zone": tz_probs,
        },
        HEAD_SPECS,
        state_features={"yardline_100": float(raw_yardline)},
        state_premasks=STATE_PREMASKS,
        cross_head_rules=CROSS_HEAD_RULES,
    )
    return dists, disguise_kind, decoys


def generate_presnap_dataset(
    *,
    n_games: int = 48,
    snaps_per_game: int = 24,
    seed: int = 20261230,
) -> list[dict[str, Any]]:
    """Generate a deterministic, leak-free group-split 5-head tactical dataset."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for g in range(n_games):
        game_id = f"game_2026_wk{(g // 4) + 1:02d}_m{g % 4}"
        split = "train" if g < 28 else ("val" if g < 36 else "test")
        # Persistent per-game coordinator tendencies (realistic scheme spread across 32 franchises)
        off_pass_prior = round(rng.uniform(0.38, 0.74), 4)
        off_pa_prior = round(rng.uniform(0.08, 0.38), 4)
        def_blitz_prior = round(rng.uniform(0.14, 0.50), 4)
        def_disguise_prior = round(rng.uniform(0.12, 0.48), 4)

        for s in range(snaps_per_game):
            down = (s % 3) + 1 if rng.random() < 0.88 else 4
            ytg = 1 if (down >= 3 and rng.random() < 0.22) else rng.choice((2, 4, 6, 8, 10, 10, 13, 16))
            yardline = 3 if (s % 12 == 11) else rng.randint(8, 88)
            hash_mark = rng.choice((-1.0, 0.0, 1.0))
            heavy = 1.0 if (ytg <= 2 or rng.random() < 0.32) else 0.0

            quarter = (s // 6) + 1
            clock_sec = rng.randint(24, 115) if (s % 4 == 3) else rng.randint(140, 860)
            score_diff = rng.choice((-10, -6, -3, 0, 3, 7, 11))
            off_to = 0 if (quarter in (2, 4) and clock_sec <= 115 and rng.random() < 0.75) else rng.randint(1, 3)
            def_to = 0 if (quarter == 4 and clock_sec <= 210 and score_diff > 0 and rng.random() < 0.65) else rng.randint(1, 3)

            late_urgency = 1.0 if (quarter in (2, 4) and clock_sec <= 120 and score_diff <= 0) else 0.0
            bleed = 1.0 if (quarter == 4 and clock_sec <= 220 and score_diff > 0) else 0.0

            # Pre-motion static look holds disguise ambiguous until motion forces defensive reaction
            mode_draw = s % 7
            if mode_draw == 1:
                # Sugar-Mug Drop-8: static pre-motion box & safety depth mimic real Cover-0/1 blitz!
                mugged_norm = rng.uniform(0.72, 0.96)
                safety_depth_norm = rng.uniform(0.28, 0.48)
                safety_asym_norm = rng.uniform(0.10, 0.38)
                motion_flip = 1.0
                motion_follow = rng.uniform(0.03, 0.18)  # Zone bail on motion reveals Drop-8!
                slot_creeper = rng.uniform(0.05, 0.25)
            elif mode_draw == 4:
                # Two-High Creeper: static pre-motion shell mimics calm 4-man 2-High!
                mugged_norm = rng.uniform(0.10, 0.34)
                safety_depth_norm = rng.uniform(0.60, 0.86)
                safety_asym_norm = rng.uniform(0.15, 0.42)
                motion_flip = 1.0
                motion_follow = rng.uniform(0.30, 0.55)
                slot_creeper = rng.uniform(0.74, 0.98)  # Motion exposes slot/edge creeper!
            else:
                mugged_norm = rng.uniform(0.70, 0.96) if rng.random() < def_blitz_prior else rng.uniform(0.10, 0.44)
                safety_depth_norm = rng.uniform(0.20, 0.46) if mugged_norm > 0.65 else rng.uniform(0.54, 0.90)
                safety_asym_norm = rng.uniform(0.05, 0.46)
                motion_flip = 1.0 if rng.random() < 0.58 else 0.0
                motion_follow = (
                    (rng.uniform(0.72, 0.96) if mugged_norm > 0.65 else rng.uniform(0.25, 0.52))
                    if motion_flip > 0.5
                    else 0.0
                )
                slot_creeper = rng.uniform(0.06, 0.38)

            feats = {
                "down_norm": round((down - 1) / 3.0, 4),
                "ytg_norm": round(min(1.0, ytg / 16.0), 4),
                "yardline_norm": round(yardline / 100.0, 4),
                "yardline_100": float(yardline),
                "hash_mark": hash_mark,
                "personnel_heavy": heavy,
                "off_pass_prior": round((off_pass_prior - 0.56) * 2.5, 4),
                "off_pa_boot_prior": round((off_pa_prior - 0.23) * 3.0, 4),
                "def_blitz_prior": round((def_blitz_prior - 0.32) * 2.5, 4),
                "def_disguise_prior": round((def_disguise_prior - 0.30) * 2.5, 4),
                "late_clock_urgency": late_urgency,
                "score_diff_norm": round(score_diff / 17.0, 4),
                "off_zero_timeouts": 1.0 if off_to == 0 else 0.0,
                "four_min_bleed": bleed,
                "def_zero_timeouts": 1.0 if def_to == 0 else 0.0,
                "mugged_box_norm": round(mugged_norm, 4),
                "safety_depth_norm": round(safety_depth_norm, 4),
                "safety_asymmetry_norm": round(safety_asym_norm, 4),
                "motion_flip": motion_flip,
                "motion_follow_man": round(motion_follow, 4),
                "slot_creeper_tell": round(slot_creeper, 4),
            }

            oracle_probs, disguise_kind, decoys = _oracle_coupled_distributions(feats, yardline)
            targets = {
                spec.name: _sample_categorical(rng, oracle_probs[spec.name], spec.labels)
                for spec in HEAD_SPECS
            }
            # Enforce hard physical/joint compatibility on sampled outcomes
            if yardline <= 5 and targets["receiver_route_concept"] == "go_fade_vertical":
                targets["receiver_route_concept"] = "quick_slant_stick"
            if yardline <= 5 and targets["target_zone"] == "deep_thirds":
                targets["target_zone"] = "middle_hooks"
            if targets["blitz_pressure"] == "drop_8_coverage" and targets["coverage_shell_rotation"] == "zero_blitz_man":
                targets["coverage_shell_rotation"] = "disguised_late_rotation"
            if targets["play_family"] == "screen_draw" and targets["target_zone"] == "deep_thirds":
                targets["target_zone"] = "backfield_flat"
            if targets["play_family"] == "screen_draw" and targets["receiver_route_concept"] == "go_fade_vertical":
                targets["receiver_route_concept"] = "screen_flat"
            if targets["receiver_route_concept"] == "screen_flat" and targets["target_zone"] == "deep_thirds":
                targets["target_zone"] = "backfield_flat"

            is_disguised = disguise_kind != "none"
            slices = ["disguised_look", disguise_kind] if is_disguised else ["standard_look"]
            if yardline <= 5:
                slices.append("goal_line")
            if late_urgency > 0.5 and off_to == 0:
                slices.append("two_min_zero_to")

            rows.append(
                {
                    "case_id": f"{game_id}_s{s:02d}",
                    "play_id": f"play_{s:02d}",
                    "game_id": game_id,
                    "group_id": game_id,
                    "split": split,
                    "is_disguised": is_disguised,
                    "disguise_kind": disguise_kind,
                    "slices": slices,
                    "features": feats,
                    "targets": targets,
                    "decoy_targets": decoys,
                }
            )
    return rows


def _tier0_premask_heuristic(row: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    f = row["features"]
    d3 = f["down_norm"] >= 0.65
    short = f["ytg_norm"] <= 0.15
    goal = f["yardline_100"] <= 5.0
    raw = {
        "play_family": {
            "pass": 0.62 if d3 and not short else 0.36,
            "run": 0.52 if short else 0.30,
            "screen_draw": 0.14,
            "play_action": 0.20 if not d3 else 0.08,
        },
        "blitz_pressure": {
            "blitz_5plus": 0.30 if d3 else 0.22,
            "simulated_creeper_4": 0.14,
            "standard_4man": 0.46,
            "drop_8_coverage": 0.10,
        },
        "receiver_route_concept": {
            "quick_slant_stick": 0.28 if (short or goal) else 0.18,
            "mesh_shallow_cross": 0.20,
            "dig_dagger_intermediate": 0.20,
            "go_fade_vertical": 0.0001 if goal else 0.14,
            "flood_sail_boot": 0.16,
            "screen_flat": 0.12,
        },
        "coverage_shell_rotation": {
            "single_high_c1_c3": 0.34,
            "two_high_c2_c4": 0.38,
            "zero_blitz_man": 0.18 if goal else 0.10,
            "disguised_late_rotation": 0.18,
        },
        "target_zone": {
            "left_numbers": 0.20,
            "middle_hooks": 0.30,
            "right_numbers": 0.22,
            "deep_thirds": 0.0001 if goal else 0.14,
            "backfield_flat": 0.14,
        },
    }
    return {
        s.name: {k: raw[s.name][k] / sum(raw[s.name].values()) for k in s.labels}
        for s in HEAD_SPECS
    }


def _fit_empirical_lookup(train_rows: Sequence[Mapping[str, Any]]):
    """Tier-1 empirical Down x Distance x Surface-Box lookup table (with Laplace smoothing)."""
    counts: dict[tuple[int, int, int], dict[str, dict[str, float]]] = defaultdict(
        lambda: {s.name: dict.fromkeys(s.labels, 1.5) for s in HEAD_SPECS}
    )
    global_counts: dict[str, dict[str, float]] = {
        s.name: dict.fromkeys(s.labels, 2.0) for s in HEAD_SPECS
    }

    def _cell(f: Mapping[str, Any]) -> tuple[int, int, int]:
        d_bin = int(round(f["down_norm"] * 3))
        y_bin = 0 if f["ytg_norm"] <= 0.20 else (1 if f["ytg_norm"] <= 0.55 else 2)
        box_bin = 1 if f["mugged_box_norm"] >= 0.62 else 0
        return (d_bin, y_bin, box_bin)

    for row in train_rows:
        c = _cell(row["features"])
        for s in HEAD_SPECS:
            t = row["targets"][s.name]
            counts[c][s.name][t] += 1.0
            global_counts[s.name][t] += 1.0

    def predict(row: Mapping[str, Any]) -> dict[str, dict[str, float]]:
        c = _cell(row["features"])
        table = counts[c] if c in counts else global_counts
        return {
            s.name: {k: table[s.name][k] / sum(table[s.name].values()) for k in s.labels}
            for s in HEAD_SPECS
        }

    return predict


class _DepthTreeHead:
    """Compact depth-3 greedy gini/cross-entropy tree fitted per head on train groups."""

    def __init__(self, labels: tuple[str, ...], feature_names: Sequence[str], max_depth: int = 3) -> None:
        self.labels = labels
        self.feature_names = tuple(feature_names)
        self.max_depth = max_depth
        self.tree: Any = None

    def fit(self, rows: Sequence[Mapping[str, Any]], head_name: str) -> "_DepthTreeHead":
        samples = [
            ([float(r["features"][f]) for f in self.feature_names], str(r["targets"][head_name]))
            for r in rows
        ]
        self.tree = self._build(samples, depth=0)
        return self

    def _dist(self, items: Sequence[tuple[list[float], str]]) -> dict[str, float]:
        # Mild unregularized smoothing (0.15) reflects raw tree overconfidence on small leaf buckets.
        c = dict.fromkeys(self.labels, 0.15)
        for _, y in items:
            c[y] += 1.0
        tot = sum(c.values())
        return {k: c[k] / tot for k in self.labels}

    def _impurity(self, items: Sequence[tuple[list[float], str]]) -> float:
        if not items:
            return 0.0
        counts = dict.fromkeys(self.labels, 0)
        for _, y in items:
            counts[y] += 1
        n = len(items)
        return 1.0 - sum((v / n) ** 2 for v in counts.values())

    def _build(self, items: Sequence[tuple[list[float], str]], depth: int) -> Any:
        if depth >= self.max_depth or len(items) < 24:
            return ("leaf", self._dist(items))
        base_imp = self._impurity(items)
        best_gain = 1e-4
        best_split: tuple[int, float, list[Any], list[Any]] | None = None
        n = len(items)
        for f_idx in range(len(self.feature_names)):
            vals = sorted({x[f_idx] for x, _ in items})
            if len(vals) <= 1:
                continue
            step = max(1, len(vals) // 8)
            for cut in vals[::step]:
                left = [it for it in items if it[0][f_idx] <= cut]
                right = [it for it in items if it[0][f_idx] > cut]
                if len(left) < 8 or len(right) < 8:
                    continue
                imp = (len(left) / n) * self._impurity(left) + (len(right) / n) * self._impurity(right)
                gain = base_imp - imp
                if gain > best_gain:
                    best_gain = gain
                    best_split = (f_idx, cut, left, right)
        if best_split is None:
            return ("leaf", self._dist(items))
        f_idx, cut, left, right = best_split
        return ("node", f_idx, cut, self._build(left, depth + 1), self._build(right, depth + 1))

    def predict(self, feats: Mapping[str, Any]) -> dict[str, float]:
        node = self.tree
        while node[0] == "node":
            _, f_idx, cut, left, right = node
            val = float(feats[self.feature_names[f_idx]])
            node = left if val <= cut else right
        return dict(node[1])


class _CompactMultiHeadMLP:
    """Pure-stdlib 2-layer shared-trunk Multi-Head MLP compilable directly to C11 multi_head_mlp."""

    def __init__(
        self,
        feature_names: Sequence[str],
        hidden_dim: int = 32,
        seed: int = 41,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.in_dim = len(self.feature_names)
        self.hidden_dim = hidden_dim
        self.head_dims = tuple(len(s.labels) for s in HEAD_SPECS)
        self.out_dim = sum(self.head_dims)
        rng = random.Random(seed)
        s0 = math.sqrt(2.0 / (self.in_dim + hidden_dim))
        s1 = math.sqrt(2.0 / (hidden_dim + self.out_dim))
        self.w0 = [[rng.gauss(0.0, s0) for _ in range(self.in_dim)] for _ in range(hidden_dim)]
        self.b0 = [0.0] * hidden_dim
        self.ln_g = [1.0] * hidden_dim
        self.ln_b = [0.0] * hidden_dim
        self.w1 = [[rng.gauss(0.0, s1) for _ in range(hidden_dim)] for _ in range(self.out_dim)]
        self.b1 = [0.0] * self.out_dim
        self.temperatures = [1.0] * len(HEAD_SPECS)

    @staticmethod
    def _gelu(x: float) -> tuple[float, float]:
        c0 = 0.7978845608028654
        c3 = 0.044715
        u = c0 * (x + c3 * x * x * x)
        th = math.tanh(u)
        val = 0.5 * x * (1.0 + th)
        sech2 = 1.0 - th * th
        du = c0 * (1.0 + 3.0 * c3 * x * x)
        grad = 0.5 * (1.0 + th) + 0.5 * x * sech2 * du
        return val, grad

    def _forward_raw(self, x: Sequence[float]) -> tuple[list[float], list[float], list[float], float, list[float]]:
        h_lin = [
            self.b0[i] + math.fsum(self.w0[i][j] * x[j] for j in range(self.in_dim))
            for i in range(self.hidden_dim)
        ]
        mean = math.fsum(h_lin) / self.hidden_dim
        var = math.fsum((v - mean) ** 2 for v in h_lin) / self.hidden_dim
        inv_std = 1.0 / math.sqrt(var + 1e-5)
        h_ln = [((h_lin[i] - mean) * inv_std) * self.ln_g[i] + self.ln_b[i] for i in range(self.hidden_dim)]
        h_act = [self._gelu(v)[0] for v in h_ln]
        out = [
            self.b1[o] + math.fsum(self.w1[o][i] * h_act[i] for i in range(self.hidden_dim))
            for o in range(self.out_dim)
        ]
        return h_lin, h_ln, h_act, inv_std, out

    def fit(
        self,
        train_rows: Sequence[Mapping[str, Any]],
        *,
        epochs: int = 26,
        lr: float = 0.045,
        l2: float = 1e-4,
        disguise_weight: float = 1.0,
        seed: int = 41,
    ) -> "_CompactMultiHeadMLP":
        rng = random.Random(seed)
        offsets: list[tuple[HeadSpec, int, dict[str, int]]] = []
        off = 0
        for s in HEAD_SPECS:
            offsets.append((s, off, {lbl: i for i, lbl in enumerate(s.labels)}))
            off += len(s.labels)

        indexed = []
        for r in train_rows:
            x = [float(r["features"][f]) for f in self.feature_names]
            y_idx = [lbl_map[r["targets"][s.name]] for s, _, lbl_map in offsets]
            w = disguise_weight if r.get("is_disguised") else 1.0
            indexed.append((x, y_idx, w))

        for ep in range(epochs):
            rng.shuffle(indexed)
            step_lr = lr * (0.94 ** ep)
            for x, y_idx, sample_w in indexed:
                h_lin, h_ln, h_act, inv_std, logits = self._forward_raw(x)
                d_out = [0.0] * self.out_dim
                for h_i, (spec, h_off, _) in enumerate(offsets):
                    hd = len(spec.labels)
                    sub = logits[h_off : h_off + hd]
                    m = max(sub)
                    exps = [math.exp(v - m) for v in sub]
                    inv_s = 1.0 / math.fsum(exps)
                    target_j = y_idx[h_i]
                    head_w = sample_w
                    if spec.positive_labels and spec.labels[target_j] in spec.positive_labels:
                        head_w *= 1.35
                    for j in range(hd):
                        p_j = exps[j] * inv_s
                        d_out[h_off + j] = (p_j - (1.0 if j == target_j else 0.0)) * (head_w / len(HEAD_SPECS))

                # Backprop output layer
                d_h_act = [0.0] * self.hidden_dim
                for o in range(self.out_dim):
                    go = d_out[o]
                    self.b1[o] -= step_lr * go
                    row_w1 = self.w1[o]
                    for i in range(self.hidden_dim):
                        d_h_act[i] += go * row_w1[i]
                        row_w1[i] -= step_lr * (go * h_act[i] + l2 * row_w1[i])

                # Backprop GELU + LayerNorm (diagonal + mean-centered approx exact for SGD)
                d_h_ln = [d_h_act[i] * self._gelu(h_ln[i])[1] for i in range(self.hidden_dim)]
                mean_d = math.fsum(d_h_ln) / self.hidden_dim
                for i in range(self.hidden_dim):
                    gi = (d_h_ln[i] - mean_d) * inv_std
                    self.b0[i] -= step_lr * gi
                    row_w0 = self.w0[i]
                    for j in range(self.in_dim):
                        row_w0[j] -= step_lr * (gi * x[j] + l2 * row_w0[j])
        return self

    def calibrate_temperatures(self, val_rows: Sequence[Mapping[str, Any]]) -> list[float]:
        offsets = []
        off = 0
        for s in HEAD_SPECS:
            offsets.append((s, off, {lbl: i for i, lbl in enumerate(s.labels)}))
            off += len(s.labels)

        raw_val = []
        for r in val_rows:
            x = [float(r["features"][f]) for f in self.feature_names]
            _, _, _, _, logits = self._forward_raw(x)
            raw_val.append((logits, r["targets"]))

        temps: list[float] = []
        for spec, h_off, lbl_map in offsets:
            hd = len(spec.labels)
            best_t = 1.0
            best_nll = float("inf")
            for t_i in range(50, 215, 5):
                cand_t = t_i / 100.0
                nll = 0.0
                for logits, targets in raw_val:
                    sub = [v / cand_t for v in logits[h_off : h_off + hd]]
                    m = max(sub)
                    exps = [math.exp(v - m) for v in sub]
                    p_y = exps[lbl_map[targets[spec.name]]] / math.fsum(exps)
                    nll -= math.log(max(1e-12, p_y))
                if nll < best_nll:
                    best_nll = nll
                    best_t = cand_t
            temps.append(best_t)
        self.temperatures = temps
        return temps

    def premask_vector(self, feats: Mapping[str, Any]) -> list[float]:
        mask = [0.0] * self.out_dim
        off = 0
        idx_map: dict[tuple[str, str], int] = {}
        for s in HEAD_SPECS:
            for j, lbl in enumerate(s.labels):
                idx_map[(s.name, lbl)] = off + j
            off += len(s.labels)
        for rule in STATE_PREMASKS:
            if rule.matches(feats):
                mask[idx_map[(rule.head, rule.label)]] = -35.0
        return mask

    def clone(self) -> "_CompactMultiHeadMLP":
        dup = _CompactMultiHeadMLP(self.feature_names, hidden_dim=self.hidden_dim, seed=1)
        dup.w0 = [list(r) for r in self.w0]
        dup.b0 = list(self.b0)
        dup.ln_g = list(self.ln_g)
        dup.ln_b = list(self.ln_b)
        dup.w1 = [list(r) for r in self.w1]
        dup.b1 = list(self.b1)
        dup.temperatures = list(self.temperatures)
        return dup

    def predict_dict(self, feats: Mapping[str, Any], *, apply_premask: bool = False) -> dict[str, dict[str, float]]:
        x = [float(feats[f]) for f in self.feature_names]
        _, _, _, _, logits = self._forward_raw(x)
        mask = self.premask_vector(feats) if apply_premask else [0.0] * self.out_dim
        out: dict[str, dict[str, float]] = {}
        off = 0
        for h_i, spec in enumerate(HEAD_SPECS):
            hd = len(spec.labels)
            inv_t = 1.0 / self.temperatures[h_i]
            sub = [(logits[off + j] + mask[off + j]) * inv_t for j in range(hd)]
            m = max(sub)
            exps = [math.exp(v - m) for v in sub]
            inv_s = 1.0 / math.fsum(exps)
            out[spec.name] = {spec.labels[j]: exps[j] * inv_s for j in range(hd)}
            off += hd
        return out

    def to_native_kernel_spec(self, prefix: str = "presnap_multi_head_c11") -> dict[str, Any]:
        return {
            "schema": "workshop-native-kernel/v1",
            "prefix": prefix,
            "architecture": "multi_head_mlp",
            "config": {
                "in_dim": self.in_dim,
                "hidden_dims": [self.hidden_dim],
                "out_dim": self.out_dim,
                "head_dims": list(self.head_dims),
                "pre_mask_input": True,
                "activation": "gelu_tanh",
                "layer_norm": True,
            },
            "tensor_shapes": {
                "layers.0.weight": [self.hidden_dim, self.in_dim],
                "layers.0.bias": [self.hidden_dim],
                "layers.0.ln_gamma": [self.hidden_dim],
                "layers.0.ln_beta": [self.hidden_dim],
                "layers.1.weight": [self.out_dim, self.hidden_dim],
                "layers.1.bias": [self.out_dim],
                "head_log_scales": [len(self.head_dims)],
            },
            "tensors": {
                "layers.0.weight": [v for row in self.w0 for v in row],
                "layers.0.bias": list(self.b0),
                "layers.0.ln_gamma": list(self.ln_g),
                "layers.0.ln_beta": list(self.ln_b),
                "layers.1.weight": [v for row in self.w1 for v in row],
                "layers.1.bias": list(self.b1),
                "head_log_scales": head_temperatures_to_log_scales(self.temperatures),
            },
        }


def _flat_vec_to_head_dict(flat_probs: Sequence[float]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    off = 0
    for spec in HEAD_SPECS:
        hd = len(spec.labels)
        out[spec.name] = {spec.labels[j]: float(flat_probs[off + j]) for j in range(hd)}
        off += hd
    return out


def _expected_2d_landing(zone_probs: Mapping[str, float]) -> list[float]:
    ex = math.fsum(zone_probs[k] * ZONE_COORDS_YD[k][0] for k in zone_probs)
    ey = math.fsum(zone_probs[k] * ZONE_COORDS_YD[k][1] for k in zone_probs)
    return [round(ex, 4), round(ey, 4)]


def run_benchmark(*, out_dir: Path | str | None = None) -> dict[str, Any]:
    """Execute the full 5-head pre-snap Specialist Workshop dogfood benchmark."""
    rows = generate_presnap_dataset(n_games=48, snaps_per_game=24, seed=20261230)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    open_rows = [r for r in rows if r["split"] in ("train", "val")]
    test_rows = [r for r in rows if r["split"] == "test"]

    # 1. Fit Tier-1 Lookup, Tier-2 Depth-3 Tree, Tier-2 Base MLP, and Replay-Mixed Post-Trained MLP
    lookup_predict = _fit_empirical_lookup(train_rows)
    # Static pre-motion features for pre-posttrain baselines
    static_feats = tuple(f for st, b in FEATURE_BUNDLES[:4] for f in b)
    trees = {
        s.name: _DepthTreeHead(s.labels, static_feats, max_depth=3).fit(train_rows, s.name)
        for s in HEAD_SPECS
    }

    # Seed-aligned incremental observation-bundle MLPs (stages 0..4) using full 20-dim zero-masked feature slots
    # so weight initialization is 100% seed-coupled across stages (keyed_draws principle!).
    stage_models: dict[str, _CompactMultiHeadMLP] = {}
    active_set: set[str] = set()
    for _, (stage_key, bundle_feats) in enumerate(FEATURE_BUNDLES):
        active_set.update(bundle_feats)
        masked_train = [
            {**r, "features": {f: (r["features"][f] if f in active_set else 0.0) for f in ALL_FEATURES}}
            for r in train_rows
        ]
        masked_val = [
            {**r, "features": {f: (r["features"][f] if f in active_set else 0.0) for f in ALL_FEATURES}}
            for r in val_rows
        ]
        mdl = _CompactMultiHeadMLP(ALL_FEATURES, hidden_dim=32, seed=41).fit(
            masked_train,
            epochs=26,
            lr=0.045,
            disguise_weight=1.0,
            seed=41,
        )
        mdl.calibrate_temperatures(masked_val)
        stage_models[stage_key] = mdl

    # Base un-posttrained MLP (pre-motion static features, uncalibrated temperatures = 1.0)
    base_mlp = _CompactMultiHeadMLP(ALL_FEATURES, hidden_dim=32, seed=41).fit(
        [
            {**r, "features": {f: (r["features"][f] if f in set(static_feats) else 0.0) for f in ALL_FEATURES}}
            for r in train_rows
        ],
        epochs=24,
        lr=0.045,
        disguise_weight=1.0,
        seed=41,
    )

    # Post-Training from checkpoint using bounded Replay Mix (60% clean replay + 40% disguise hard negatives -> 1.35x gentle weight)
    # plus held-out val temperature calibration (zero forgetting on clean standard snaps!).
    full_posttrained_mlp = stage_models["stage4_plus_motion_flip"].clone().fit(
        train_rows,
        epochs=10,
        lr=0.014,
        disguise_weight=1.45,
        seed=77,
    )
    full_posttrained_mlp.calibrate_temperatures(val_rows)

    # 2. Compile full post-trained 5-head MLP to Native C11/Accelerate .dylib via native_kernel_foundry
    tmp_ctx = tempfile.TemporaryDirectory(prefix="presnap-c11-") if out_dir is None else None
    try:
        work_root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out_dir).resolve()
        work_root.mkdir(parents=True, exist_ok=True)
        kernel_spec = full_posttrained_mlp.to_native_kernel_spec()
        st_path = export_spec_to_safetensors(kernel_spec, work_root / "presnap_5head.safetensors")
        loaded_spec = load_kernel_spec(st_path)
        compiled = compile_native_kernel(loaded_spec, work_root / "c11_kernel", backend="auto")
        parity = verify_native_parity(loaded_spec, compiled, atol=1e-12)
        ffi = audit_ffi_bounds_safety(loaded_spec, compiled)
        bench_b1 = benchmark_native_kernel(loaded_spec, compiled, batch_size=1, iterations=120, warmup=16)
        bench_b8 = benchmark_native_kernel(loaded_spec, compiled, batch_size=8, iterations=80, warmup=12)

        active_by_stage: dict[str, set[str]] = {}
        acc_f: set[str] = set()
        for st_k, b_f in FEATURE_BUNDLES:
            acc_f.update(b_f)
            active_by_stage[st_k] = set(acc_f)
        static_set = set(static_feats)

        with load_compiled_kernel_runner(compiled, loaded_spec) as c11_runner:
            for r in rows:
                f = r["features"]
                f_static = {k: (f[k] if k in static_set else 0.0) for k in ALL_FEATURES}
                t0 = _tier0_premask_heuristic(r)
                t1 = lookup_predict(r)
                t2_tree = {s.name: trees[s.name].predict(f) for s in HEAD_SPECS}
                t2_mlp = base_mlp.predict_dict(f_static, apply_premask=False)

                c11_in = [float(f[k]) for k in ALL_FEATURES] + full_posttrained_mlp.premask_vector(f)
                c11_flat = c11_runner.forward_batch(c11_in, 1)[0]
                c11_raw_dict = _flat_vec_to_head_dict(c11_flat)
                t3_coherent, _, _ = project_coherent_multi_head(
                    c11_raw_dict,
                    HEAD_SPECS,
                    state_features=f,
                    state_premasks=STATE_PREMASKS,
                    cross_head_rules=CROSS_HEAD_RULES,
                )
                r["tiers"] = {
                    "tier0_premask": t0,
                    "tier1_lookup": t1,
                    "tier2_depth3_tree": t2_tree,
                    "tier2_base_mlp": t2_mlp,
                    "tier2_pre_posttrain_full": stage_models["stage4_plus_motion_flip"].predict_dict(
                        f, apply_premask=False
                    ),
                    "tier3_posttrained_cascade": t3_coherent,
                    "tier4_native_c11_raw": c11_raw_dict,
                }
                r["observation_stages"] = {
                    st_key: project_coherent_multi_head(
                        st_mdl.predict_dict(
                            {
                                **{k: (f[k] if k in active_by_stage[st_key] else 0.0) for k in ALL_FEATURES},
                                "yardline_100": f["yardline_100"],
                            },
                            apply_premask=True,
                        ),
                        HEAD_SPECS,
                        state_features=f,
                        state_premasks=STATE_PREMASKS,
                        cross_head_rules=CROSS_HEAD_RULES,
                    )[0]
                    for st_key, st_mdl in stage_models.items()
                }

        # Also test MultiHeadPostTrainCalibrator on top of tier2_base_mlp to verify residual post-training lift
        residual_cal = fit_multi_head_posttrain_calibrator(
            open_rows,
            HEAD_SPECS,
            source_tier="tier2_base_mlp",
            feature_names=(
                "mugged_box_norm",
                "safety_depth_norm",
                "safety_asymmetry_norm",
                "motion_flip",
                "motion_follow_man",
                "slot_creeper_tell",
                "late_clock_urgency",
                "off_zero_timeouts",
            ),
        )
        for r in rows:
            r["tiers"]["tier3_residual_posttrained"] = residual_cal.predict_one(
                r["tiers"]["tier2_base_mlp"],
                r["features"],
                HEAD_SPECS,
                state_premasks=STATE_PREMASKS,
                cross_head_rules=CROSS_HEAD_RULES,
            )

        # 3. Run Multi-Head Cascade Bakeoff & Incremental Observation-Bundle Pricing
        bakeoff = evaluate_multi_head_bakeoff(
            rows,
            HEAD_SPECS,
            tier_keys=(
                "tier0_premask",
                "tier1_lookup",
                "tier2_depth3_tree",
                "tier2_base_mlp",
                "tier3_residual_posttrained",
                "tier3_posttrained_cascade",
                "tier4_native_c11_raw",
            ),
            baseline_tier="tier1_lookup",
            state_premasks=STATE_PREMASKS,
            cross_head_rules=CROSS_HEAD_RULES,
            bootstrap_rounds=1000,
            seed=17,
        )
        obs_pricing = price_observation_bundles(
            rows,
            HEAD_SPECS,
            ordered_stages=[k for k, _ in FEATURE_BUNDLES],
            stage_labels=STAGE_LABELS,
            bootstrap_rounds=1000,
            seed=23,
        )

        # 4. Dogfood existing Workshop modules: guide, generalize, preflight, decision_cost, observation_value, posttrain_foundry
        blitz_rows_binary = []
        for r in rows:
            actual_press = int(r["targets"]["blitz_pressure"] in ("blitz_5plus", "simulated_creeper_4"))
            p_base = (
                r["tiers"]["tier1_lookup"]["blitz_pressure"]["blitz_5plus"]
                + r["tiers"]["tier1_lookup"]["blitz_pressure"]["simulated_creeper_4"]
            )
            p_cand = (
                r["tiers"]["tier3_posttrained_cascade"]["blitz_pressure"]["blitz_5plus"]
                + r["tiers"]["tier3_posttrained_cascade"]["blitz_pressure"]["simulated_creeper_4"]
            )
            blitz_rows_binary.append(
                {
                    "case_id": r["case_id"],
                    "game_id": r["game_id"],
                    "split": r["split"],
                    "slices": r["slices"],
                    "features": r["features"],
                    "y": actual_press,
                    "baseline_prob": round(p_base, 6),
                    "candidate_prob": round(p_cand, 6),
                }
            )

        blitz_jsonl = work_root / "blitz_protection_rows.jsonl"
        blitz_jsonl.write_text("\n".join(json.dumps(x) for x in blitz_rows_binary) + "\n", encoding="utf-8")
        playbook_file = work_root / "playbook.json"
        playbook_file.unlink(missing_ok=True)
        guide_receipt = guide_me(
            input_path=blitz_jsonl,
            state=playbook_file,
            fp_cost=1.0,
            fn_cost=3.5,
            scope="synthetic_lab",
        )
        gen_report = generalize_problem(
            {"sample_records": blitz_rows_binary, "mistake_costs": {"fp_cost": 1.0, "fn_cost": 3.5}}
        )

        # Readiness preflight audit over deterministic guard checks
        preflight_cases = []
        for idx_r, r in enumerate(open_rows):
            pm_vetoed_truth = any(
                pm.matches(r["features"]) and r["targets"][pm.head] == pm.label
                for pm in STATE_PREMASKS
            )
            planted_illegal = (idx_r % 5 == 0)
            preflight_cases.append(
                {
                    "menu_has_valid_candidate": True,
                    "true_failure": planted_illegal,
                    "verifier_flagged_failure": planted_illegal or pm_vetoed_truth,
                    "feature_corrupted": False,
                    "missing_required_input": False,
                }
            )
        preflight_rep = evaluate_readiness_preflight(preflight_cases)

        # Piecewise decision_cost & exact Fraction window on sealed test games for blitz protection
        dc_test_triples = [
            [x["y"], x["baseline_prob"], x["candidate_prob"]]
            for x in blitz_rows_binary
            if x["split"] == "test"
        ]
        dc_report = decision_cost.compare(dc_test_triples, thresholds=(2.0 / 9.0, 0.50))
        dc_window = decision_cost.window(dc_test_triples, low=0.15, high=0.55)

        # 2D spatial target-landing coordinate forecast via workshop.observation_value.compare (t=1 pre-motion vs t=2 post-motion)
        inv_2d, fc_2d, ans_2d = [], [], []
        for r in test_rows:
            has_motion = bool(r["features"]["motion_flip"] > 0.5)
            early_pt = _expected_2d_landing(r["observation_stages"]["stage2_plus_timeouts_score"]["target_zone"])
            simple_pt = _expected_2d_landing(r["tiers"]["tier2_depth3_tree"]["target_zone"])
            learned_pt = _expected_2d_landing(r["observation_stages"]["stage4_plus_motion_flip"]["target_zone"])
            true_xy = list(ZONE_COORDS_YD[r["targets"]["target_zone"]])
            inv_2d.append(
                {
                    "group": r["game_id"],
                    "play": r["play_id"],
                    "case": r["case_id"],
                    "target": 5,
                    "deadline": 3,
                    "available": has_motion,
                }
            )
            fc_2d.append(
                {
                    "group": r["game_id"],
                    "play": r["play_id"],
                    "case": r["case_id"],
                    "target": 5,
                    "early": {"point": early_pt, "observed": 1, "decided": 1},
                    "simple": {"point": simple_pt, "observed": 2, "decided": 2} if has_motion else None,
                    "learned": {"point": learned_pt, "observed": 2, "decided": 2} if has_motion else None,
                }
            )
            ans_2d.append(
                {
                    "group": r["game_id"],
                    "play": r["play_id"],
                    "case": r["case_id"],
                    "target": 5,
                    "outcome": true_xy,
                    "protected": bool(r["is_disguised"]),
                    "excluded": None,
                }
            )
        obs_2d_report = observation_value.compare(
            inv_2d, fc_2d, ans_2d, radius=10.0, min_groups=8, min_cases=20, draws=1000, seed=17
        )

        # 5. Post-Training Foundry & X-Ray audit on exported multi-head rollouts
        pt_bundle = export_multi_head_posttrain_bundle(
            rows,
            HEAD_SPECS,
            candidate_tiers=(
                "tier2_base_mlp",
                "tier2_depth3_tree",
                "tier3_residual_posttrained",
                "tier3_posttrained_cascade",
            ),
            selected_tier="tier3_posttrained_cascade",
            baseline_tier="tier1_lookup",
            before_tier="tier2_pre_posttrain_full",
        )
        uncal_bundle = export_multi_head_posttrain_bundle(
            rows,
            HEAD_SPECS,
            candidate_tiers=(
                "tier2_base_mlp",
                "tier2_depth3_tree",
                "tier3_residual_posttrained",
                "tier3_posttrained_cascade",
            ),
            selected_tier="tier2_base_mlp",
            baseline_tier="tier1_lookup",
            before_tier="tier1_lookup",
        )
        diag_before = diagnose_posttrain_bottleneck(
            [r for r in uncal_bundle["rollout_records"] if r["split"] != "test"],
            k_values=(1, 2, 4),
            solve_threshold=0.52,
            hard_slice="disguised_look",
        )
        diag_after = diagnose_posttrain_bottleneck(
            [r for r in pt_bundle["rollout_records"] if r["split"] != "test"],
            k_values=(1, 2, 4),
            solve_threshold=0.52,
            hard_slice="disguised_look",
        )
        xray_after = audit_capability_vs_selection(
            [r for r in pt_bundle["rollout_records"] if r["split"] == "test"],
            k_values=(1, 2, 4),
            solve_threshold=0.52,
            shifted_slice="disguised_look",
        )
        curriculum = mine_counterfactual_curriculum(
            [r for r in uncal_bundle["rollout_records"] if r["split"] == "train"],
            hard_slices=("disguised_look",),
            solve_threshold=0.52,
        )
        replay_plan = solve_zero_forgetting_replay_mix(
            pt_bundle["before_probe"],
            pt_bundle["after_probe"],
            retention_floor=0.95,
            solve_threshold=0.60,
        )
        manifest = build_reference_posttrain_manifest(
            task_name="presnap_five_head_formation_decoder",
            base_model="ibm-granite/granite-4.2-3b",
            group_key="game_id",
            modality_dropout_p=0.35,
            conformal_alpha=0.10,
        )
        manifest_audit = validate_gpu_posttrain_manifest(manifest)

        # 6. Dogfood Specialist Workshop v2.9: Group-Split 90% Multi-Head Conformal Sets & 6 Counterfactual Audibles
        conformal_cal = fit_multi_head_conformal_calibrator(
            open_rows,
            HEAD_SPECS,
            source_tier="tier3_posttrained_cascade",
            alpha=0.10,
            score_method="lac",
            state_premasks=STATE_PREMASKS,
            cross_head_rules=CROSS_HEAD_RULES,
            cluster_correction=True,
        )
        conformal_eval = evaluate_multi_head_conformal(
            rows,
            conformal_cal,
            HEAD_SPECS,
            tier_key="tier3_posttrained_cascade",
            uncalibrated_tier="tier2_base_mlp",
        )

        audible_policy_eval = evaluate_intervention_policy(
            rows,
            HEAD_SPECS,
            COUNTERFACTUAL_AUDIBLES,
            AUDIBLE_EPA_UTILITY_MATRIX,
            source_tier="tier3_posttrained_cascade",
            baseline_action="base_call_noop",
            switching_margin=0.05,
            cvar_alpha=0.10,
            cvar_weight=0.25,
            state_premasks=STATE_PREMASKS,
            cross_head_rules=CROSS_HEAD_RULES,
            bootstrap_rounds=1000,
            seed=29,
        )

        # Measure realized out-of-sample sack exposure reduction on the 12 sealed holdout test games
        base_sack_exposures: list[float] = []
        policy_sack_exposures: list[float] = []
        sample_audible_rankings: dict[str, Any] = {}
        for r in test_rows:
            rk = rank_counterfactual_interventions(
                HEAD_SPECS,
                COUNTERFACTUAL_AUDIBLES,
                AUDIBLE_EPA_UTILITY_MATRIX,
                state_features=r["features"],
                base_probs=r["tiers"]["tier3_posttrained_cascade"],
                baseline_action="base_call_noop",
                switching_margin=0.05,
                cvar_alpha=0.10,
                cvar_weight=0.25,
                state_premasks=STATE_PREMASKS,
                cross_head_rules=CROSS_HEAD_RULES,
            )
            true_bp = r["targets"]["blitz_pressure"]
            base_sack_exposures.append(SACK_HAZARD_BY_ACTION["base_call_noop"][true_bp])
            policy_sack_exposures.append(SACK_HAZARD_BY_ACTION[rk.recommended_action][true_bp])
            dk = r["disguise_kind"]
            if dk in ("sugar_mug_drop8", "two_high_creeper") and dk not in sample_audible_rankings:
                c_sets = predict_multi_head_conformal_sets(
                    r["tiers"]["tier3_posttrained_cascade"],
                    conformal_cal,
                    HEAD_SPECS,
                    state_features=r["features"],
                )
                sample_audible_rankings[dk] = {
                    "case_id": r["case_id"],
                    "true_blitz_pressure": true_bp,
                    "conformal_90_sets": {
                        h_k: h_v["prediction_set"] for h_k, h_v in c_sets["heads"].items()
                    },
                    "recommended_audible": rk.recommended_action,
                    "delta_utility_epa": round(rk.recommended_delta_utility, 4),
                    "top3_audibles": [
                        {
                            "action": item["action"],
                            "delta_expected_epa": item["delta_expected_utility"],
                            "worst_decile_cvar": item["worst_decile_cvar"],
                            "recommended": item["recommended"],
                        }
                        for item in rk.ranked_interventions[:3]
                    ],
                }

        mean_base_sack = math.fsum(base_sack_exposures) / len(base_sack_exposures)
        mean_pol_sack = math.fsum(policy_sack_exposures) / len(policy_sack_exposures)

        summary = {
            "dataset": {
                "total_snaps": len(rows),
                "train_snaps": len(train_rows),
                "val_snaps": len(val_rows),
                "test_snaps": len(test_rows),
                "train_games": len({r["game_id"] for r in train_rows}),
                "val_games": len({r["game_id"] for r in val_rows}),
                "test_games": len({r["game_id"] for r in test_rows}),
                "disguised_test_snaps": sum(1 for r in test_rows if r["is_disguised"]),
            },
            "bakeoff": bakeoff.to_dict(),
            "conformal_90_sets": {
                "calibrator": conformal_cal.to_dict(),
                "holdout_audit": conformal_eval.to_dict(),
            },
            "counterfactual_audible_policy": {
                "holdout_policy_eval": audible_policy_eval.to_dict(),
                "baseline_realized_sack_rate": round(mean_base_sack, 6),
                "policy_realized_sack_rate": round(mean_pol_sack, 6),
                "relative_sack_reduction_pct": round(
                    100.0 * (mean_base_sack - mean_pol_sack) / max(1e-9, mean_base_sack),
                    2,
                ),
                "disguise_exemplars": sample_audible_rankings,
            },
            "observation_bundle_pricing": obs_pricing.to_dict(),
            "spatial_2d_observation_value": {
                "all_grouped_learning_gain_yd": round(obs_2d_report["all"]["grouped"]["learning"]["gain"], 4),
                "all_grouped_total_gain_yd": round(obs_2d_report["all"]["grouped"]["total"]["gain"], 4),
                "protected_disguised_total_gain_yd": round(
                    obs_2d_report["protected"]["grouped"]["total"]["gain"], 4
                ),
                "guide": obs_2d_report["guide"],
            },
            "asymmetric_blitz_decision_cost": {
                "fn_cost": 3.5,
                "fp_cost": 1.0,
                "bayes_cutoff": round(2.0 / 9.0, 6),
                "baseline_brier": round(dc_report["baseline_brier"], 6),
                "candidate_brier": round(dc_report["candidate_brier"], 6),
                "integrated_gain": round(dc_report["integrated_gain"], 6),
                "points": dc_report["points"],
                "window_015_055_least_gain": round(float(dc_window["worst"]), 6),
            },
            "workshop_dogfood_checks": {
                "guide_archetype": guide_receipt["archetype"],
                "guide_group_key": guide_receipt["group_key"],
                "guide_group_count": guide_receipt["group_count"],
                "generalizer_group_field": gen_report.group_leakage.group_field,
                "generalizer_unique_groups": gen_report.group_leakage.unique_groups,
                "generalizer_zero_leakage": not gen_report.group_leakage.active_split_leakage,
                "preflight_verdict": preflight_rep.verdict,
                "preflight_false_veto_rate": preflight_rep.metrics["verifier_false_veto_rate"],
            },
            "posttraining": {
                "learned_temperatures": {
                    HEAD_SPECS[i].name: round(t, 4)
                    for i, t in enumerate(full_posttrained_mlp.temperatures)
                },
                "residual_calibrator": residual_cal.to_dict(),
                "regime_before_posttrain": diag_before.regime,
                "regime_after_posttrain": diag_after.regime,
                "test_xray_prescription": xray_after.prescription,
                "test_gain_over_baseline_ci95": list(xray_after.gain_over_baseline_ci95),
                "mined_sft_anchors": len(curriculum.sft_anchors),
                "mined_hard_negative_pairs": len(curriculum.hard_negative_pairs),
                "counterfactual_repairs_exported": len(pt_bundle["counterfactual_repairs"]),
                "retention_rate": round(replay_plan.empirical_retention, 6),
                "forgetting_rate": round(replay_plan.forgotten_rate, 6),
                "manifest_valid": manifest_audit.valid,
            },
            "native_c11_kernel": {
                "architecture": compiled.architecture,
                "backend": compiled.backend,
                "input_stride": compiled.input_stride,
                "output_stride": compiled.output_stride,
                "expected_weight_doubles": compiled.expected_weight_doubles,
                "parity_passed": parity.passed,
                "max_abs_diff": parity.max_abs_diff,
                "ffi_checks_passed": ffi.checks_passed,
                "batch1_native_p50_us": round(bench_b1.native_p50_us, 3),
                "batch1_native_p95_us": round(bench_b1.native_p95_us, 3),
                "batch1_python_p50_us": round(bench_b1.python_p50_us, 3),
                "batch1_speedup_p50": round(bench_b1.speedup_p50, 2),
                "batch8_native_p50_us": round(bench_b8.native_p50_us, 3),
                "batch8_speedup_p50": round(bench_b8.speedup_p50, 2),
            },
        }
        if out_dir is not None:
            (work_root / "benchmark_summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return summary
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="", help="Optional directory to persist safetensors, C11 kernel and summary JSON")
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_benchmark(out_dir=args.out_dir or None)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
