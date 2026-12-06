"""Unit and integration tests for pairwise cold-start speed interviews (workshop/pairwise_coldstart.py)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest
from typing import Any

import workshop
from workshop.pairwise_coldstart import (
    PHASE_1_SPACE_FILLING,
    PHASE_2_CONTROLLED_TWIN,
    PHASE_3_UNCERTAINTY_PROBE,
    CandidateCard,
    EmpiricalCategoryWinRateTable,
    InterviewEvent,
    InterviewPair,
    MicroTag,
    PairwiseColdStartEngine,
    RegularizedColdStartRanker,
    compile_interview_to_counterfactuals,
    compute_twin_invariance,
    evaluate_coldstart_bakeoff,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_workout_catalog() -> list[CandidateCard]:
    """Build a realistic catalog of plausible workout archetypes and controlled-twin variants."""
    cards: list[CandidateCard] = []
    specs = [
        # (id, archetype, duration_min, built_in_rest, intensity_level, high_grip, overhead_barbell, modality, load_lb)
        ("int_emom_24_mod", "interval_station", 24, True, 0.70, False, False, "kettlebell", 135.0),
        ("int_chipper_24_mod", "interval_station", 24, False, 0.70, False, False, "kettlebell", 135.0),
        ("int_emom_24_grip", "interval_station", 24, True, 0.70, True, False, "kettlebell", 135.0),
        ("int_emom_24_oh", "interval_station", 24, True, 0.70, False, True, "kettlebell", 135.0),
        ("int_emom_36_mod", "interval_station", 36, True, 0.70, False, False, "rower", 135.0),
        ("int_emom_24_rower", "interval_station", 24, True, 0.70, False, False, "rower", 135.0),
        ("sprint_12_fresh", "short_sprint", 12, True, 0.92, False, False, "bike", 115.0),
        ("sprint_12_unbroken", "short_sprint", 12, False, 0.92, True, False, "bike", 115.0),
        ("sprint_12_oh", "short_sprint", 12, True, 0.92, False, True, "barbell", 135.0),
        ("wave_28_opt", "heavy_wave", 28, True, 0.78, False, False, "barbell", 155.0),
        ("wave_28_heavy", "heavy_wave", 28, True, 0.78, False, False, "barbell", 225.0),
        ("wave_28_oh", "heavy_wave", 28, True, 0.78, False, True, "barbell", 155.0),
        ("engine_32_steady", "steady_engine", 32, True, 0.55, False, False, "rower", 95.0),
        ("engine_22_steady", "steady_engine", 22, True, 0.52, False, False, "bike", 95.0),
        ("engine_45_long", "steady_engine", 45, True, 0.55, False, False, "rower", 95.0),
        ("chipper_42_grind", "endurance_chipper", 42, False, 0.80, True, False, "barbell", 155.0),
        ("chipper_30_rest", "endurance_chipper", 30, True, 0.68, False, False, "kettlebell", 125.0),
        ("chipper_40_oh", "endurance_chipper", 40, False, 0.82, True, True, "barbell", 165.0),
    ]
    for cid, arch, dur, rest, inten, grip, oh, mod, load_lb in specs:
        cards.append(
            CandidateCard(
                candidate_id=cid,
                archetype=arch,
                descriptors={
                    "duration_min": dur,
                    "built_in_rest": rest,
                    "intensity_level": inten,
                    "high_grip": grip,
                    "overhead_barbell": oh,
                    "modality": mod,
                },
                dose_params={"load_lb": load_lb},
            )
        )
    return cards


def _build_workout_contexts() -> list[dict[str, Any]]:
    return [
        {
            "context_id": "ctx_tue_fresh_35",
            "group_id": "grp_fresh_mid",
            "available_min": 35,
            "fatigue_high": False,
            "session_focus": "conditioning",
        },
        {
            "context_id": "ctx_thu_fatigued_30",
            "group_id": "grp_fatigued",
            "available_min": 30,
            "fatigue_high": True,
            "session_focus": "recovery_pacing",
        },
        {
            "context_id": "ctx_fri_tight_20",
            "group_id": "grp_tight_clock",
            "available_min": 20,
            "fatigue_high": False,
            "session_focus": "express",
        },
    ]


def _synthetic_athlete_utility(context: dict[str, Any], card: CandidateCard) -> float:
    """Latent multi-factor athlete utility function with hard veto, personal load anchor, and state interactions."""
    d = card.descriptors
    load = card.dose_params.get("load_lb", 135.0)
    if d.get("overhead_barbell") is True:
        return -100.0

    score = 0.0
    # Structural preferences: strongly prefers structured interval rest over unbroken grinders
    score += 2.2 if d.get("built_in_rest") else -1.8

    # Archetype baseline taste
    arch_taste = {
        "interval_station": 1.6,
        "steady_engine": 1.1,
        "heavy_wave": 1.0,
        "short_sprint": 0.9,
        "endurance_chipper": -1.4,
    }
    score += arch_taste.get(card.archetype, 0.0)

    # Mild grip fatigue aversion (soft preference, NOT a true hard veto!)
    if d.get("high_grip"):
        score -= 0.7

    # Time-domain exceedance penalty against available_min
    avail = float(context.get("available_min", 30))
    dur = float(d.get("duration_min", 25))
    if dur > avail:
        score -= 0.32 * (dur - avail)
    else:
        score -= 0.05 * abs(avail - dur)

    # Conditional state interaction: when fatigued, dislikes high-intensity sprints, favors steady_engine
    if context.get("fatigue_high") is True:
        score -= 4.2 * (float(d.get("intensity_level", 0.6)) - 0.55)
        if card.archetype == "steady_engine":
            score += 1.5
        if card.archetype == "short_sprint":
            score -= 1.8
    else:
        score += 1.4 * (float(d.get("intensity_level", 0.6)) - 0.55)

    # Personal load calibration anchor around 150 lb for barbell movements
    if d.get("modality") == "barbell" or card.archetype == "heavy_wave":
        score -= 0.025 * abs(load - 150.0)

    return score


def _synthetic_athlete_oracle(pair: InterviewPair) -> tuple[str, list[MicroTag]]:
    ua = _synthetic_athlete_utility(pair.context, pair.card_a)
    ub = _synthetic_athlete_utility(pair.context, pair.card_b)
    tags: list[MicroTag] = []

    oh_a = pair.card_a.descriptors.get("overhead_barbell") is True
    oh_b = pair.card_b.descriptors.get("overhead_barbell") is True
    if oh_a:
        tags.append(
            MicroTag.hard_veto_candidate(
                feature="overhead_barbell",
                op="==",
                value=True,
                target_card="a",
            )
        )
    if oh_b:
        tags.append(
            MicroTag.hard_veto_candidate(
                feature="overhead_barbell",
                op="==",
                value=True,
                target_card="b",
            )
        )

    if ua < -50.0 and ub < -50.0:
        return "pass_both", tags
    if ua < -50.0 and ub >= -50.0:
        return "pick_b", tags
    if ub < -50.0 and ua >= -50.0:
        return "pick_a", tags

    # Attach state_mismatch when fatigued and rejecting a high-intensity sprint
    if pair.context.get("fatigue_high") is True:
        if ua > ub and pair.card_b.archetype == "short_sprint":
            tags.append(
                MicroTag.state_mismatch(
                    state_feature="fatigue_high",
                    state_value=True,
                    candidate_feature="archetype",
                    candidate_value="short_sprint",
                    target_card="b",
                )
            )
        elif ub > ua and pair.card_a.archetype == "short_sprint":
            tags.append(
                MicroTag.state_mismatch(
                    state_feature="fatigue_high",
                    state_value=True,
                    candidate_feature="archetype",
                    candidate_value="short_sprint",
                    target_card="a",
                )
            )

    # Attach dose_nudge when heavy_wave at 225 lb appears
    for slot, card in (("a", pair.card_a), ("b", pair.card_b)):
        if card.archetype == "heavy_wave" and card.dose_params.get("load_lb", 0.0) >= 200.0:
            tags.append(
                MicroTag.dose_nudge(
                    param="load_lb",
                    from_value=card.dose_params["load_lb"],
                    to_value=155.0,
                    target_card=slot,
                )
            )

    if abs(ua - ub) <= 0.12:
        return "tie", tags
    if ua < -2.2 and ub < -2.2:
        return "pass_both", tags
    return ("pick_a" if ua > ub else "pick_b"), tags


class PairwiseColdStartTests(unittest.TestCase):
    def test_01_lazy_exports_and_pure_stdlib_import(self) -> None:
        expected = {
            "CandidateCard",
            "ColdStartBakeoffReport",
            "CompiledInterviewBundle",
            "DoseAnchorOffset",
            "EmpiricalCategoryWinRateTable",
            "InterviewEvent",
            "InterviewPair",
            "MicroTag",
            "PairwiseColdStartEngine",
            "RegularizedColdStartRanker",
            "VetoAuditDecision",
            "compile_interview_to_counterfactuals",
            "compute_twin_invariance",
            "evaluate_coldstart_bakeoff",
        }
        self.assertTrue(expected.issubset(set(workshop.__all__)))
        for name in expected:
            self.assertIsNotNone(getattr(workshop, name))

        # Verify importing workshop.pairwise_coldstart in a fresh interpreter stays 100% pure stdlib (no numpy)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import workshop.pairwise_coldstart as m; "
                    "assert 'numpy' not in sys.modules, f'numpy leaked: {list(sys.modules)}'; "
                    "assert hasattr(m, 'PairwiseColdStartEngine')"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_02_skill_file_synced_and_complete(self) -> None:
        skill_path = REPO_ROOT / "skills" / "pairwise-coldstart-interview" / "SKILL.md"
        self.assertTrue(skill_path.is_file(), f"Missing skill file at {skill_path}")
        text = skill_path.read_text(encoding="utf-8")
        self.assertIn("name: pairwise-coldstart-interview", text)
        self.assertIn("Controlled Twins", text)
        self.assertIn("Pass Both", text)
        self.assertIn("zero_tie_penalty=True", text)
        self.assertIn("Leave-5-Pairs-Out", text)
        self.assertIn("workshop/pairwise_coldstart.py", text)

    def test_03_candidate_card_validation_and_roundtrip(self) -> None:
        card = CandidateCard(
            candidate_id="c_valid",
            archetype="interval_station",
            descriptors={"duration_min": 25, "built_in_rest": True, "modality": "rower"},
            dose_params={"load_lb": 135.0},
        )
        restored = CandidateCard.from_dict(card.to_dict())
        self.assertEqual(restored, card)

        nudged = card.with_dose_adjustment("load_lb", 155.0)
        self.assertEqual(nudged.dose_params["load_lb"], 155.0)
        self.assertEqual(card.dose_params["load_lb"], 135.0)

        with self.assertRaises(ValueError):
            CandidateCard(candidate_id="", archetype="interval_station")
        with self.assertRaises(ValueError):
            CandidateCard(
                candidate_id="bad_nan",
                archetype="interval_station",
                descriptors={"duration_min": float("nan")},
            )
        with self.assertRaises(ValueError):
            CandidateCard(
                candidate_id="bad_inf",
                archetype="interval_station",
                dose_params={"load_lb": float("inf")},
            )

    def test_04_phase_schedule_defaults_and_custom_splits(self) -> None:
        cards = _build_workout_catalog()
        eng30 = PairwiseColdStartEngine(cards, total_rounds=30)
        self.assertEqual((eng30.phase_1_rounds, eng30.phase_2_rounds, eng30.phase_3_rounds), (8, 12, 10))
        self.assertEqual(eng30.phase_for_round(1), PHASE_1_SPACE_FILLING)
        self.assertEqual(eng30.phase_for_round(8), PHASE_1_SPACE_FILLING)
        self.assertEqual(eng30.phase_for_round(9), PHASE_2_CONTROLLED_TWIN)
        self.assertEqual(eng30.phase_for_round(20), PHASE_2_CONTROLLED_TWIN)
        self.assertEqual(eng30.phase_for_round(21), PHASE_3_UNCERTAINTY_PROBE)
        self.assertEqual(eng30.phase_for_round(30), PHASE_3_UNCERTAINTY_PROBE)

        eng25 = PairwiseColdStartEngine(cards, total_rounds=25)
        self.assertEqual(eng25.phase_1_rounds + eng25.phase_2_rounds + eng25.phase_3_rounds, 25)
        self.assertGreaterEqual(eng25.phase_3_rounds, 1)

        with self.assertRaises(ValueError):
            PairwiseColdStartEngine(cards, total_rounds=2)
        with self.assertRaises(ValueError):
            PairwiseColdStartEngine(cards, total_rounds=10, phase_1_rounds=6, phase_2_rounds=5)

    def test_05_phase_1_space_filling_covers_all_archetypes_and_contexts(self) -> None:
        cards = _build_workout_catalog()
        contexts = _build_workout_contexts()
        engine = PairwiseColdStartEngine(cards, contexts=contexts, total_rounds=30, seed=11)

        seen_archetypes: set[str] = set()
        seen_contexts: set[str] = set()
        seen_pair_keys: set[tuple[str, tuple[str, str]]] = set()

        for r in range(1, 9):
            pair = engine.next_pair()
            assert pair is not None
            self.assertEqual(pair.round_index, r)
            self.assertEqual(pair.phase, PHASE_1_SPACE_FILLING)
            seen_archetypes.add(pair.card_a.archetype)
            seen_archetypes.add(pair.card_b.archetype)
            seen_contexts.add(pair.context_id)
            sig = (pair.context_id, tuple(sorted((pair.card_a.candidate_id, pair.card_b.candidate_id))))
            self.assertNotIn(sig, seen_pair_keys)
            seen_pair_keys.add(sig)
            engine.record_response(pair, "pick_a")

        all_catalog_archetypes = {c.archetype for c in cards}
        self.assertEqual(seen_archetypes, all_catalog_archetypes)
        self.assertEqual(seen_contexts, {c["context_id"] for c in contexts})

    def test_06_phase_2_controlled_twins_natural_catalog_invariance(self) -> None:
        cards = _build_workout_catalog()
        contexts = _build_workout_contexts()
        engine = PairwiseColdStartEngine(
            cards,
            contexts=contexts,
            total_rounds=15,
            phase_1_rounds=3,
            phase_2_rounds=6,
            min_twin_shared_fraction=0.75,
            allow_twin_synthesis=False,
            seed=23,
        )

        for _ in range(3):
            p = engine.next_pair()
            assert p is not None
            engine.record_response(p, "pick_a")

        for _ in range(6):
            p2 = engine.next_pair()
            assert p2 is not None
            self.assertEqual(p2.phase, PHASE_2_CONTROLLED_TWIN)
            inv = compute_twin_invariance(p2.card_a, p2.card_b)
            self.assertGreaterEqual(inv["shared_fraction"], 0.75)
            self.assertGreaterEqual(p2.shared_descriptor_fraction, 0.75)
            self.assertEqual(len(inv["differing_keys"]), 1)
            self.assertEqual(p2.target_contrast_feature, inv["differing_keys"][0])
            engine.record_response(p2, "pick_b")

    def test_07_phase_2_controlled_twins_synthesis_cycles_all_features(self) -> None:
        # Sparse catalog with 3 coarse cards that differ on EVERY descriptor simultaneously
        sparse_cards = [
            CandidateCard(
                candidate_id="coarse_1",
                archetype="interval_station",
                descriptors={
                    "duration_min": 15,
                    "built_in_rest": True,
                    "high_grip": False,
                    "intensity_level": 0.6,
                    "modality": "bike",
                },
            ),
            CandidateCard(
                candidate_id="coarse_2",
                archetype="endurance_chipper",
                descriptors={
                    "duration_min": 40,
                    "built_in_rest": False,
                    "high_grip": True,
                    "intensity_level": 0.85,
                    "modality": "rower",
                },
            ),
        ]
        engine = PairwiseColdStartEngine(
            sparse_cards,
            total_rounds=8,
            phase_1_rounds=1,
            phase_2_rounds=5,
            min_twin_shared_fraction=0.80,
            allow_twin_synthesis=True,
            seed=5,
        )
        p1 = engine.next_pair()
        assert p1 is not None
        engine.record_response(p1, "pick_a")

        contrasted_features: set[str] = set()
        for _ in range(5):
            p2 = engine.next_pair()
            assert p2 is not None
            self.assertEqual(p2.phase, PHASE_2_CONTROLLED_TWIN)
            inv = compute_twin_invariance(p2.card_a, p2.card_b)
            self.assertGreaterEqual(inv["shared_fraction"], 0.80)
            self.assertEqual(len(inv["differing_keys"]), 1)
            assert p2.target_contrast_feature is not None
            contrasted_features.add(p2.target_contrast_feature)
            engine.record_response(p2, "pick_a")

        # All 5 varied descriptors were individually isolated via 1-factor twins!
        self.assertEqual(
            contrasted_features,
            {"duration_min", "built_in_rest", "high_grip", "intensity_level", "modality"},
        )

    def test_08_phase_3_active_uncertainty_skips_hard_vetoed_cards(self) -> None:
        cards = _build_workout_catalog()
        contexts = _build_workout_contexts()
        engine = PairwiseColdStartEngine(cards, contexts=contexts, total_rounds=30, seed=19)

        for r in range(1, 21):
            pair = engine.next_pair()
            assert pair is not None
            choice, tags = _synthetic_athlete_oracle(pair)
            engine.record_response(pair, choice, tags=tags)

        # Ensure overhead_barbell hard veto was observed at least once before Phase 3
        has_oh_veto = any(
            t.tag_type == "hard_veto_candidate" and t.feature == "overhead_barbell"
            for ev in engine.events
            for t in ev.tags
        )
        self.assertTrue(has_oh_veto)

        for r in range(21, 31):
            p3 = engine.next_pair()
            assert p3 is not None
            self.assertEqual(p3.phase, PHASE_3_UNCERTAINTY_PROBE)
            # Promoted hard-veto candidates (overhead_barbell=True) must never waste Phase 3 active probes
            self.assertFalse(p3.card_a.descriptors.get("overhead_barbell", False))
            self.assertFalse(p3.card_b.descriptors.get("overhead_barbell", False))
            self.assertGreater(p3.uncertainty_score, 0.0)
            choice, tags = _synthetic_athlete_oracle(p3)
            engine.record_response(p3, choice, tags=tags)

        self.assertIsNone(engine.next_pair())

    def test_09_engine_determinism_under_fixed_seed(self) -> None:
        cards = _build_workout_catalog()
        contexts = _build_workout_contexts()

        eng_a = PairwiseColdStartEngine(cards, contexts=contexts, total_rounds=30, seed=42)
        events_a = eng_a.run_interview(_synthetic_athlete_oracle)

        eng_b = PairwiseColdStartEngine(cards, contexts=contexts, total_rounds=30, seed=42)
        events_b = eng_b.run_interview(_synthetic_athlete_oracle)

        self.assertEqual([e.to_dict() for e in events_a], [e.to_dict() for e in events_b])

    def test_10_interview_event_choices_and_validation(self) -> None:
        ca, cb = _build_workout_catalog()[:2]
        ev_tie = InterviewEvent(
            event_id="ev_1",
            pair_id="p_1",
            round_index=1,
            phase=PHASE_1_SPACE_FILLING,
            context_id="ctx_1",
            group_id="grp_1",
            context={"available_min": 30},
            card_a=ca,
            card_b=cb,
            choice="both_great",
        )
        self.assertEqual(ev_tie.choice, "tie")
        restored = InterviewEvent.from_dict(ev_tie.to_dict())
        self.assertEqual(restored.choice, "tie")

        with self.assertRaises(ValueError):
            InterviewEvent(
                event_id="ev_bad_choice",
                pair_id="p_1",
                round_index=1,
                phase=PHASE_1_SPACE_FILLING,
                context_id="ctx_1",
                group_id="grp_1",
                context={},
                card_a=ca,
                card_b=cb,
                choice="maybe_later",
            )
        with self.assertRaises(ValueError):
            InterviewEvent(
                event_id="ev_same_card",
                pair_id="p_1",
                round_index=1,
                phase=PHASE_1_SPACE_FILLING,
                context_id="ctx_1",
                group_id="grp_1",
                context={},
                card_a=ca,
                card_b=ca,
                choice="pick_a",
            )

    def test_11_tie_vs_pass_both_counterfactual_semantics(self) -> None:
        ca, cb, cc, cd = _build_workout_catalog()[:4]
        events = [
            InterviewEvent(
                event_id="ev_tie",
                pair_id="p_tie",
                round_index=1,
                phase=PHASE_1_SPACE_FILLING,
                context_id="ctx_1",
                group_id="grp_1",
                context={"available_min": 30},
                card_a=ca,
                card_b=cb,
                choice="tie",
            ),
            InterviewEvent(
                event_id="ev_pass",
                pair_id="p_pass",
                round_index=2,
                phase=PHASE_1_SPACE_FILLING,
                context_id="ctx_2",
                group_id="grp_2",
                context={"available_min": 15},
                card_a=cc,
                card_b=cd,
                choice="pass_both",
            ),
        ]
        bundle = compile_interview_to_counterfactuals(events)
        ep_tie, ep_pass = bundle.episodes

        self.assertEqual(ep_tie["chosen_actions"], [ca.candidate_id, cb.candidate_id])
        self.assertEqual(ep_tie["verified_clean_actions"], [ca.candidate_id, cb.candidate_id])
        self.assertEqual(ep_tie["objective_tie_actions"], [ca.candidate_id, cb.candidate_id])
        self.assertEqual(ep_tie["verified_illegal_actions"], [])
        self.assertTrue(ep_tie["zero_tie_penalty"])
        self.assertFalse(ep_tie["abstain_recommended"])
        self.assertAlmostEqual(
            ep_tie["group_advantages"][ca.candidate_id],
            ep_tie["group_advantages"][cb.candidate_id],
            places=9,
        )

        self.assertIsNone(ep_pass["target"])
        self.assertEqual(ep_pass["chosen_actions"], [])
        self.assertEqual(ep_pass["verified_clean_actions"], [])
        self.assertEqual(ep_pass["verified_illegal_actions"], [cc.candidate_id, cd.candidate_id])
        self.assertEqual(ep_pass["objective_tie_actions"], [])
        self.assertTrue(ep_pass["abstain_recommended"])
        self.assertFalse(bundle.counterfactual_records[1].candidate_outcomes[cc.candidate_id].passed)
        self.assertFalse(bundle.counterfactual_records[1].candidate_outcomes[cd.candidate_id].passed)

    def test_12_listwise_gbdt_zero_tie_penalty_integration(self) -> None:
        from workshop.listwise_gbdt import MultiValidListwiseBoostedRanker

        c1, c2, c3 = _build_workout_catalog()[:3]
        all_ids = [c1.candidate_id, c2.candidate_id, c3.candidate_id]
        events = [
            InterviewEvent(
                event_id=f"ev_{i}",
                pair_id=f"p_{i}",
                round_index=i + 1,
                phase=PHASE_1_SPACE_FILLING,
                context_id="ctx_a" if i % 2 == 0 else "ctx_b",
                group_id=f"grp_{i % 3}",
                context={"available_min": 25 if i % 2 == 0 else 40, "fatigue_high": bool(i % 2)},
                card_a=c1,
                card_b=c2 if i < 4 else c3,
                choice="tie" if i in (1, 3) else "pick_a",
            )
            for i in range(8)
        ]
        bundle = compile_interview_to_counterfactuals(events, candidates=[c1, c2, c3], zero_tie_penalty=True)
        ranker = MultiValidListwiseBoostedRanker(
            n_estimators=6,
            max_depth=2,
            min_leaf=2,
            zero_tie_penalty=True,
        ).fit(bundle.episodes, labels=all_ids)
        probs = ranker.predict_proba({"available_min": 25, "fatigue_high": False, "context_id": "ctx_a", "guard_enabled": True})
        self.assertEqual(set(probs.keys()), set(all_ids))
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)

    def test_13_hard_veto_promoted_when_zero_contradictions(self) -> None:
        from workshop.cascade import DeclarativeRule

        cards = _build_workout_catalog()
        safe_card = cards[0]  # overhead_barbell=False
        oh_card = cards[3]    # overhead_barbell=True

        events = [
            InterviewEvent(
                event_id="ev_1",
                pair_id="p_1",
                round_index=1,
                phase=PHASE_2_CONTROLLED_TWIN,
                context_id="ctx_1",
                group_id="grp_1",
                context={"available_min": 30},
                card_a=safe_card,
                card_b=oh_card,
                choice="pick_a",
                tags=[MicroTag.hard_veto_candidate(feature="overhead_barbell", value=True, target_card="b")],
            )
        ]
        bundle = compile_interview_to_counterfactuals(events, candidates=cards)
        self.assertEqual(len(bundle.promoted_guard_rules), 1)
        self.assertEqual(len(bundle.demoted_soft_penalties), 0)

        rule = DeclarativeRule.from_dict(bundle.promoted_guard_rules[0])
        self.assertIn(oh_card.candidate_id, rule.forbid_actions)
        self.assertNotIn(safe_card.candidate_id, rule.forbid_actions)

        # Verify masked_actions and RepairPair generation on the episode
        ep = bundle.episodes[0]
        self.assertEqual(ep["masked_actions"], [oh_card.candidate_id])
        self.assertEqual(ep["legal_actions"], [safe_card.candidate_id])
        self.assertEqual(len(bundle.counterfactual_records[0].repair_pairs), 1)
        rp = bundle.counterfactual_records[0].repair_pairs[0]
        self.assertEqual(rp.failed_action, oh_card.candidate_id)
        self.assertEqual(rp.repair_action, safe_card.candidate_id)

    def test_14_hard_veto_boundary_at_two_percent_threshold(self) -> None:
        cards = _build_workout_catalog()
        no_grip = cards[0]  # high_grip=False
        hi_grip = cards[2]  # high_grip=True
        alt_card = cards[4]  # high_grip=False

        # Case A: 1 contradiction out of 50 positive wins -> 2.0% <= 2.0% -> PROMOTED
        events_50: list[InterviewEvent] = []
        for i in range(49):
            events_50.append(
                InterviewEvent(
                    event_id=f"ev50_{i}",
                    pair_id=f"p50_{i}",
                    round_index=i + 1,
                    phase=PHASE_1_SPACE_FILLING,
                    context_id="ctx_1",
                    group_id=f"grp_{i % 5}",
                    context={"available_min": 30},
                    card_a=no_grip,
                    card_b=hi_grip,
                    choice="pick_a",
                    tags=(
                        [MicroTag.hard_veto_candidate(feature="high_grip", value=True, target_card="b")]
                        if i == 0
                        else []
                    ),
                )
            )
        # 50th win picks hi_grip once -> 1/50 = 0.02 exact boundary
        events_50.append(
            InterviewEvent(
                event_id="ev50_49",
                pair_id="p50_49",
                round_index=50,
                phase=PHASE_1_SPACE_FILLING,
                context_id="ctx_1",
                group_id="grp_4",
                context={"available_min": 30},
                card_a=hi_grip,
                card_b=alt_card,
                choice="pick_a",
            )
        )
        bundle_50 = compile_interview_to_counterfactuals(events_50, max_false_veto_rate=0.02)
        self.assertEqual(len(bundle_50.promoted_guard_rules), 1)
        self.assertEqual(bundle_50.veto_audit_decisions[0].contradiction_rate, 0.02)

        # Case B: 1 contradiction out of 25 positive wins -> 4.0% > 2.0% -> DEMOTED to soft penalty!
        events_25 = events_50[:24] + [events_50[-1]]
        bundle_25 = compile_interview_to_counterfactuals(events_25, max_false_veto_rate=0.02)
        self.assertEqual(len(bundle_25.promoted_guard_rules), 0)
        self.assertEqual(len(bundle_25.demoted_soft_penalties), 1)
        self.assertEqual(bundle_25.demoted_soft_penalties[0].status, "demoted_to_soft_penalty")
        self.assertAlmostEqual(bundle_25.demoted_soft_penalties[0].contradiction_rate, 0.04, places=6)

        # Confirm soft_veto ranking feature is attached to candidate_features instead of hard mask
        sample_cf = bundle_25.episodes[0]["candidate_features"][hi_grip.candidate_id]
        soft_keys = [k for k in sample_cf if k.startswith("soft_veto__")]
        self.assertEqual(len(soft_keys), 1)
        self.assertTrue(sample_cf[soft_keys[0]])
        self.assertEqual(bundle_25.episodes[0]["masked_actions"], [])

    def test_15_contradicted_veto_demotion_preserves_preflight_pass(self) -> None:
        from workshop.cascade import ConstraintGuard, DeclarativeRule
        from workshop.preflight import CascadePreflightAuditor, PreflightRefusalError

        cards = _build_workout_catalog()
        no_grip, hi_grip, alt_card = cards[0], cards[2], cards[4]

        # 2 contradictions out of 20 wins (10% false veto if promoted!)
        events: list[InterviewEvent] = []
        for i in range(18):
            events.append(
                InterviewEvent(
                    event_id=f"ev_{i}",
                    pair_id=f"p_{i}",
                    round_index=i + 1,
                    phase=PHASE_1_SPACE_FILLING,
                    context_id="ctx_1",
                    group_id=f"grp_{i % 4}",
                    context={"available_min": 30},
                    card_a=no_grip,
                    card_b=hi_grip,
                    choice="pick_a",
                    tags=(
                        [MicroTag.hard_veto_candidate(feature="high_grip", value=True, target_card="b")]
                        if i == 5
                        else []
                    ),
                )
            )
        for j in range(2):
            events.append(
                InterviewEvent(
                    event_id=f"ev_win_grip_{j}",
                    pair_id=f"p_win_grip_{j}",
                    round_index=19 + j,
                    phase=PHASE_2_CONTROLLED_TWIN,
                    context_id="ctx_1",
                    group_id=f"grp_{j}",
                    context={"available_min": 30},
                    card_a=hi_grip,
                    card_b=alt_card,
                    choice="pick_a",
                )
            )

        bundle = compile_interview_to_counterfactuals(events, candidates=cards)
        auditor = CascadePreflightAuditor()
        res = auditor.audit(bundle.episodes, config=bundle.preflight_config, bare_pipeline=True)
        self.assertTrue(res["passed"])
        self.assertEqual(res["max_guard_false_veto_rate"], 0.0)

        # Conversely, forcing that contradicted rule into ConstraintGuard triggers OVER_ZEALOUS_GUARD_FALSE_VETO
        bad_guard = ConstraintGuard(
            rules=[
                DeclarativeRule(
                    name="forced_bad_grip_ban",
                    forbid_actions=[hi_grip.candidate_id],
                    all_of=[{"field": "guard_enabled", "op": "==", "value": True}],
                )
            ]
        )
        with self.assertRaises(PreflightRefusalError) as ctx:
            auditor.audit(bundle.episodes, guard=bad_guard)
        self.assertTrue(any(v.code == "OVER_ZEALOUS_GUARD_FALSE_VETO" for v in ctx.exception.violations))

    def test_16_dose_nudge_on_chosen_card_updates_t05_anchor_and_twin_memory(self) -> None:
        from workshop.twin_memory import TwinRevisionMemory

        cards = _build_workout_catalog()
        wave_heavy = next(c for c in cards if c.candidate_id == "wave_28_heavy")  # 225 lb
        chipper = next(c for c in cards if c.candidate_id == "chipper_42_grind")

        ev = InterviewEvent(
            event_id="ev_dose_1",
            pair_id="p_dose_1",
            round_index=4,
            phase=PHASE_1_SPACE_FILLING,
            context_id="ctx_tue_fresh_35",
            group_id="grp_fresh_mid",
            context={"available_min": 35, "fatigue_high": False},
            card_a=wave_heavy,
            card_b=chipper,
            choice="pick_a",
            tags=[
                MicroTag.dose_nudge(
                    param="load_lb",
                    from_value=225.0,
                    to_value=155.0,
                    target_card="a",
                )
            ],
        )
        bundle = compile_interview_to_counterfactuals([ev], candidates=cards)
        self.assertIn("heavy_wave::load_lb", bundle.t05_anchor_offsets)
        anchor = bundle.t05_anchor_offsets["heavy_wave::load_lb"]
        self.assertAlmostEqual(anchor.mean_offset, -70.0, places=6)
        self.assertAlmostEqual(anchor.mean_target_value, 155.0, places=6)
        self.assertFalse(anchor.archetype_penalized)

        # Positive episode stores calibrated 155 lb while preserving raw 225 lb provenance
        cf_a = bundle.episodes[0]["candidate_features"][wave_heavy.candidate_id]
        self.assertAlmostEqual(cf_a["dose__load_lb"], 155.0, places=6)
        self.assertAlmostEqual(cf_a["raw_dose__load_lb"], 225.0, places=6)
        self.assertTrue(cf_a["dose_nudged"])

        # T0.5 twin episodes load cleanly into TwinRevisionMemory
        mem = TwinRevisionMemory(min_purity=0.8).fit(bundle.t05_twin_episodes)
        hit = mem.lookup(
            {"available_min": 35, "fatigue_high": False},
            [wave_heavy.candidate_id, chipper.candidate_id],
            family_id="heavy_wave",
            query_ts=10.0,
        )
        self.assertFalse(hit["abstained"])
        self.assertEqual(hit["action"], wave_heavy.candidate_id)

    def test_17_dose_nudge_on_rejected_card_prevents_archetype_penalization(self) -> None:
        cards = _build_workout_catalog()
        wave_225 = next(c for c in cards if c.candidate_id == "wave_28_heavy")  # 225 lb
        wave_155 = next(c for c in cards if c.candidate_id == "wave_28_opt")    # 155 lb
        steady = next(c for c in cards if c.candidate_id == "engine_32_steady")
        chipper = next(c for c in cards if c.candidate_id == "chipper_42_grind")

        # User repeatedly rejects wave_225 ONLY because 225 lb is too heavy (nudging -> 155 lb),
        # while hating chipper_42_grind outright without any dose excuse.
        events: list[InterviewEvent] = []
        for i in range(6):
            events.append(
                InterviewEvent(
                    event_id=f"ev_dose_miss_{i}",
                    pair_id=f"p_dm_{i}",
                    round_index=i + 1,
                    phase=PHASE_2_CONTROLLED_TWIN,
                    context_id="ctx_tue_fresh_35",
                    group_id="grp_1",
                    context={"available_min": 35, "fatigue_high": False},
                    card_a=wave_225,
                    card_b=steady,
                    choice="pick_b",
                    tags=[
                        MicroTag.dose_nudge(
                            param="load_lb",
                            from_value=225.0,
                            to_value=155.0,
                            target_card="a",
                        )
                    ],
                )
            )
            events.append(
                InterviewEvent(
                    event_id=f"ev_chip_loss_{i}",
                    pair_id=f"p_cl_{i}",
                    round_index=10 + i,
                    phase=PHASE_1_SPACE_FILLING,
                    context_id="ctx_tue_fresh_35",
                    group_id="grp_2",
                    context={"available_min": 35, "fatigue_high": False},
                    card_a=chipper,
                    card_b=steady,
                    choice="pick_b",
                )
            )

        t1 = EmpiricalCategoryWinRateTable().fit(events, candidates=cards)
        ctx = {"available_min": 35, "fatigue_high": False}
        # T1 did NOT count dose-nudged wave_225 losses against heavy_wave, whereas endurance_chipper got 0/6 wins!
        self.assertGreater(
            t1.score_card(ctx, wave_155, context_id="ctx_tue_fresh_35"),
            t1.score_card(ctx, chipper, context_id="ctx_tue_fresh_35"),
        )

        # T2 scores calibrated wave_155 strictly above uncalibrated wave_225 AND above chipper!
        t2 = RegularizedColdStartRanker().fit(events, candidates=cards)
        self.assertGreater(t2.score_card(ctx, wave_155), t2.score_card(ctx, wave_225))
        self.assertGreater(t2.score_card(ctx, wave_155), t2.score_card(ctx, chipper))

    def test_18_state_mismatch_tag_creates_conditional_interaction_without_global_ban(self) -> None:
        cards = _build_workout_catalog()
        sprint = next(c for c in cards if c.candidate_id == "sprint_12_fresh")
        steady = next(c for c in cards if c.candidate_id == "engine_22_steady")

        events: list[InterviewEvent] = []
        for i in range(6):
            # Fresh: user picks sprint over steady!
            events.append(
                InterviewEvent(
                    event_id=f"ev_fresh_{i}",
                    pair_id=f"pf_{i}",
                    round_index=2 * i + 1,
                    phase=PHASE_1_SPACE_FILLING,
                    context_id="ctx_fresh",
                    group_id="grp_fresh",
                    context={"available_min": 25, "fatigue_high": False},
                    card_a=sprint,
                    card_b=steady,
                    choice="pick_a",
                )
            )
            # Fatigued: user picks steady over sprint + tags state_mismatch!
            events.append(
                InterviewEvent(
                    event_id=f"ev_fatigued_{i}",
                    pair_id=f"pt_{i}",
                    round_index=2 * i + 2,
                    phase=PHASE_1_SPACE_FILLING,
                    context_id="ctx_fatigued",
                    group_id="grp_fatigued",
                    context={"available_min": 25, "fatigue_high": True},
                    card_a=sprint,
                    card_b=steady,
                    choice="pick_b",
                    tags=[
                        MicroTag.state_mismatch(
                            state_feature="fatigue_high",
                            state_value=True,
                            candidate_feature="archetype",
                            candidate_value="short_sprint",
                            target_card="a",
                        )
                    ],
                )
            )

        ranker = RegularizedColdStartRanker().fit(events, candidates=[sprint, steady])
        fresh_ctx = {"available_min": 25, "fatigue_high": False}
        fatigued_ctx = {"available_min": 25, "fatigue_high": True}

        self.assertGreater(ranker.score_card(fresh_ctx, sprint), ranker.score_card(fresh_ctx, steady))
        self.assertGreater(ranker.score_card(fatigued_ctx, steady), ranker.score_card(fatigued_ctx, sprint))

    def test_19_preflight_auditor_passes_standard_and_bare_pipeline_modes(self) -> None:
        from workshop.preflight import CascadePreflightAuditor

        cards = _build_workout_catalog()
        contexts = _build_workout_contexts()
        engine = PairwiseColdStartEngine(cards, contexts=contexts, total_rounds=30, seed=17)
        engine.run_interview(_synthetic_athlete_oracle)

        # Inject a contradicted soft-veto tag on high_grip alongside a valid win on high_grip to test full stack
        engine.events[0].tags.append(
            MicroTag.hard_veto_candidate(feature="high_grip", value=True, target_card="b")
        )

        bundle = engine.compile()
        auditor = CascadePreflightAuditor()

        res_std = auditor.audit(bundle.episodes, config=bundle.preflight_config, bare_pipeline=False)
        self.assertTrue(res_std["passed"])
        self.assertEqual(res_std["violations"], [])
        self.assertLessEqual(res_std["max_guard_false_veto_rate"], 0.02)

        res_bare = auditor.audit(bundle.episodes, config=bundle.preflight_config, bare_pipeline=True)
        self.assertTrue(res_bare["passed"])
        self.assertEqual(res_bare["violations"], [])

    def test_20_categorical_only_controlled_twins_pass_preflight_variance_gate(self) -> None:
        from workshop.preflight import CascadePreflightAuditor

        # Twins int_emom_24_mod (kettlebell) vs int_emom_24_rower (rower) have identical numeric descriptors
        cards = _build_workout_catalog()
        c_kb = next(c for c in cards if c.candidate_id == "int_emom_24_mod")
        c_row = next(c for c in cards if c.candidate_id == "int_emom_24_rower")

        ev = InterviewEvent(
            event_id="ev_cat_twin",
            pair_id="p_cat_twin",
            round_index=1,
            phase=PHASE_2_CONTROLLED_TWIN,
            context_id="ctx_tue_fresh_35",
            group_id="grp_fresh_mid",
            context={"available_min": 35, "fatigue_high": False},
            card_a=c_kb,
            card_b=c_row,
            choice="pick_a",
        )
        bundle = compile_interview_to_counterfactuals([ev], candidates=[c_kb, c_row])
        res = CascadePreflightAuditor().audit(bundle.episodes, config=bundle.preflight_config, bare_pipeline=True)
        self.assertTrue(res["passed"])
        self.assertGreaterEqual(res["per_candidate_varying_features"], 2)

    def test_21_evaluate_coldstart_bakeoff_synthetic_workout_taste_recovery_above_88pct(self) -> None:
        cards = _build_workout_catalog()
        contexts = _build_workout_contexts()

        engine = PairwiseColdStartEngine(cards, contexts=contexts, total_rounds=30, seed=7)
        events = engine.run_interview(_synthetic_athlete_oracle)

        report = evaluate_coldstart_bakeoff(
            events,
            candidates=engine.candidates,
            leave_k_out=5,
        )
        self.assertEqual(report.n_folds, 6)
        self.assertEqual(report.total_events, 30)
        self.assertGreater(report.t2_concordance, 0.88)
        self.assertGreater(report.tier_details["T2"]["strict_concordance"], 0.88)
        self.assertGreater(report.t2_concordance, report.t1_concordance)
        self.assertGreater(report.t1_concordance, report.t0_concordance)
        self.assertEqual(report.winner_tier, "T2")

    def test_22_bakeoff_strict_fold_isolation_no_test_tag_leakage(self) -> None:
        cards = _build_workout_catalog()
        c_safe = next(c for c in cards if c.candidate_id == "int_emom_24_mod")
        c_oh = next(c for c in cards if c.candidate_id == "int_emom_24_oh")
        c_row = next(c for c in cards if c.candidate_id == "int_emom_24_rower")

        # Fold 0 (first 2 events) holds the ONLY observation of overhead_barbell=True and its veto tag.
        # Folds 1..4 (remaining 8 events) never mention overhead_barbell=True at all!
        fold0_events = [
            InterviewEvent(
                event_id=f"ev_f0_{i}",
                pair_id=f"pf0_{i}",
                round_index=i + 1,
                phase=PHASE_2_CONTROLLED_TWIN,
                context_id="ctx_1",
                group_id="grp_0",
                context={"available_min": 30},
                card_a=c_safe,
                card_b=c_oh,
                choice="pick_a",
                tags=[MicroTag.hard_veto_candidate(feature="overhead_barbell", value=True, target_card="b")],
            )
            for i in range(2)
        ]
        other_events = [
            InterviewEvent(
                event_id=f"ev_other_{i}",
                pair_id=f"po_{i}",
                round_index=i + 3,
                phase=PHASE_2_CONTROLLED_TWIN,
                context_id="ctx_1",
                group_id=f"grp_{(i % 2) + 1}",
                context={"available_min": 30},
                card_a=c_row,
                card_b=c_safe,
                choice="pick_a",
            )
            for i in range(8)
        ]

        # Train T2 solely on other_events (simulating Fold 0 held out) and verify zero leaked veto rule!
        t2_blind = RegularizedColdStartRanker().fit(other_events, candidates=cards)
        self.assertEqual(t2_blind.encoder.promoted_vetoes, [])
        self.assertGreater(t2_blind.score_card({"available_min": 30}, c_oh), -1e5)

        report = evaluate_coldstart_bakeoff(fold0_events + other_events, candidates=cards, leave_k_out=2)
        self.assertEqual(report.n_folds, 5)
        self.assertEqual(len(report.fold_metrics), 5)

    def test_23_bakeoff_prefers_simpler_tier_when_t0_already_optimal(self) -> None:
        cards = _build_workout_catalog()[:4]
        events = [
            InterviewEvent(
                event_id=f"ev_opt_{i}",
                pair_id=f"po_{i}",
                round_index=i + 1,
                phase=PHASE_1_SPACE_FILLING,
                context_id="ctx_1",
                group_id=f"grp_{i % 3}",
                context={"available_min": 30},
                card_a=cards[0],
                card_b=cards[1 + (i % 3)],
                choice="pick_a",
            )
            for i in range(10)
        ]
        oracle_t0 = lambda ctx, card: 10.0 if card.candidate_id == cards[0].candidate_id else 0.0
        report = evaluate_coldstart_bakeoff(events, candidates=cards, leave_k_out=2, t0_heuristic_fn=oracle_t0)
        self.assertEqual(report.t0_concordance, 1.0)
        self.assertEqual(report.winner_tier, "T0")

    def test_24_bakeoff_modes_and_input_validation(self) -> None:
        cards = _build_workout_catalog()
        contexts = _build_workout_contexts()
        engine = PairwiseColdStartEngine(cards, contexts=contexts, total_rounds=24, seed=31)
        events = engine.run_interview(_synthetic_athlete_oracle)

        for mode in ("hybrid_bt_gbdt", "bradley_terry", "listwise_gbdt"):
            rep = evaluate_coldstart_bakeoff(events, candidates=cards, leave_k_out=4, t2_mode=mode)
            self.assertGreater(rep.t2_concordance, 0.75)

        with self.assertRaises(ValueError):
            evaluate_coldstart_bakeoff(events[:1], leave_k_out=1)
        with self.assertRaises(ValueError):
            evaluate_coldstart_bakeoff(events, leave_k_out=0)
        with self.assertRaises(ValueError):
            evaluate_coldstart_bakeoff(events, leave_k_out=len(events))

        only_pass_both = [
            InterviewEvent(
                event_id=f"pb_{i}",
                pair_id=f"ppb_{i}",
                round_index=i + 1,
                phase=PHASE_1_SPACE_FILLING,
                context_id="ctx_1",
                group_id="grp_1",
                context={"available_min": 20},
                card_a=cards[0],
                card_b=cards[1],
                choice="pass_both",
            )
            for i in range(4)
        ]
        with self.assertRaises(ValueError):
            evaluate_coldstart_bakeoff(only_pass_both, leave_k_out=2)

    def test_25_slot_swap_invariance_zero_position_bias(self) -> None:
        cards = _build_workout_catalog()
        contexts = _build_workout_contexts()
        eng_a = PairwiseColdStartEngine(cards, contexts=contexts, total_rounds=30, seed=7)
        evs_a = eng_a.run_interview(_synthetic_athlete_oracle)

        # Explicitly mirror every pair (swap card_a <-> card_b and invert pick_a <-> pick_b)
        choice_flip = {"pick_a": "pick_b", "pick_b": "pick_a", "tie": "tie", "pass_both": "pass_both"}
        slot_flip = {"a": "b", "b": "a", "both": "both"}
        evs_mirrored: list[InterviewEvent] = []
        for ev in evs_a:
            flipped_tags = [
                MicroTag.from_dict(
                    {
                        **t.to_dict(),
                        "target_card": slot_flip.get(t.target_card or "", t.target_card),
                    }
                )
                for t in ev.tags
            ]
            evs_mirrored.append(
                InterviewEvent(
                    event_id=ev.event_id,
                    pair_id=ev.pair_id,
                    round_index=ev.round_index,
                    phase=ev.phase,
                    context_id=ev.context_id,
                    group_id=ev.group_id,
                    context=dict(ev.context),
                    card_a=ev.card_b,
                    card_b=ev.card_a,
                    choice=choice_flip[ev.choice],
                    tags=flipped_tags,
                    target_contrast_feature=ev.target_contrast_feature,
                )
            )

        rep_orig = evaluate_coldstart_bakeoff(evs_a, candidates=cards, leave_k_out=5)
        rep_mirr = evaluate_coldstart_bakeoff(evs_mirrored, candidates=cards, leave_k_out=5)
        self.assertAlmostEqual(rep_orig.t0_concordance, rep_mirr.t0_concordance, places=9)
        self.assertAlmostEqual(rep_orig.t1_concordance, rep_mirr.t1_concordance, places=9)
        self.assertAlmostEqual(rep_orig.t2_concordance, rep_mirr.t2_concordance, places=9)


if __name__ == "__main__":
    unittest.main()
