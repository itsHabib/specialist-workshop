---
name: pairwise-coldstart-interview
description: Bootstrap cold-start Rule Lab and Specialist Workshop decision systems in 5 minutes using active pairwise card comparisons (A vs B vs Pass Both + 1-tap reason tags) to extract hard Tier-0 pre-mask guards and 50+ listwise ranking pairs before live traffic exists.
---

# Pairwise Cold-Start Speed Interview

Break the **Cold-Start Trap** on new ranking, recommendation, scheduling, or rule-tuning problems where zero historical counterfactual logs exist yet—and where asking a domain expert to write raw `if/else` weights in a blank file produces brittle, contradictory guesses.

Reference implementation: `workshop/pairwise_coldstart.py` (`PairwiseColdStartEngine`, `InterviewEvent`, `compile_interview_to_counterfactuals`, `evaluate_coldstart_bakeoff`).

## 1. Why Pairwise Speed Interviews Beat Blank-Page Rule Writing & 1–5 Star Ratings

1. **Humans are bad at absolute numbers, elite at side-by-side comparison:** Asking *"What weight from `0.0` to `1.0` should grip fatigue have?"* produces noise. Showing **Card A vs Card B** for the same concrete context (*"Tuesday, 35 min, solo garage"*) and asking *"Which one would you actually pick right now?"* extracts crisp, consistent preferences in `6–8 seconds` per pair.
2. **5x denser supervision per minute:** `25–30` side-by-side comparisons take `~5 minutes` and yield `50–90` directed preference edges plus explicit hard-veto boundaries—enough to populate a `Tier 0` guard check, a `Tier 1` empirical preference table, and a warm-started `Tier 2` listwise GBDT (`MultiValidListwiseBoostedRanker` / `RegularizedColdStartRanker`) on Day 1.
3. **Separates Hard Vetoes (Bread) from Taste / Trade-Offs (Filling):** Adding **`Pass Both`** + optional **1-tap diagnostic tags** cleanly splits *"Never show me this (inadmissible)"* from *"I prefer A over B in this context."*

## 2. Generating High-Signal Contrast Pairs (`25–30` Rounds)

Never show completely random garbage soup—every candidate in the interview must already come from **plausible structural archetypes** (`CandidateStrategyProposer` / `CandidateCard`):

1. **Rounds 1–8 — Boundary & Archetype Sweep (Space-Filling):**
   - Span the major structural families across 2–3 representative contexts (e.g., short sprint vs interval station vs heavy wave; conservative repair vs aggressive re-grade).
2. **Rounds 9–20 — Controlled 1-Factor Contrast ("Controlled Twins"):**
   - Hold `>= 75%–80%` of the card fixed and flip **one** meaningful lever between Card A and Card B (e.g., same movements & duration, *unbroken chipper* vs *EMOM with built-in rest*; or *135 lb cycling* vs *185 lb singles*).
   - Controlled twins prevent feature confounding and immediately reveal which features drive real preference shifts.
3. **Rounds 21–30 — Uncertainty / Tie-Break Probing (Active Disagreement):**
   - Fit a fast live Bradley-Terry / shallow GBDT scorer after Round 20 and select pairs where top candidates have high uncertainty or where two features pull in opposite directions (e.g., *favorite movement* paired with *disliked time domain*).

## 3. UI & Interaction Contract (Zero Friction)

- **4 Rapid Actions per Pair (`<= 8s` per screen, keyboard `←` / `→` / `↓` / `=` + mobile tap):**
  - **`Pick A` (`←`)** — `A > B` (both admissible; `A` wins in this context)
  - **`Pick B` (`→`)** — `B > A` (both admissible; `B` wins in this context)
  - **`Both Great / Tie` (`=`)** — `objective_tie_actions = [A, B]` (`zero_tie_penalty=True` in listwise GBDT!)
  - **`Pass Both` (`↓`)** — neither candidate is acceptable in this context
- **Optional 1-Tap Micro-Tags (Never Require Typing):**
  - **Dose / Parameter Nudge** (*"Good structure, wrong weight/threshold"* -> updates `T0.5` personal calibration table without penalizing the structural archetype!)
  - **State / Context Mismatch** (*"Not when fatigued / tight deadline"* -> attaches conditional state interaction feature)
  - **Hard Veto Candidate** (*"Never allow this movement / action"* -> proposes a `Tier 0` guard rule, subject to false-veto check against any earlier `Pick A/B` selections!)

## 4. Compiling Interview Logs into the Guard Sandwich

Convert `interview_events.jsonl` directly into `counterfactual-data-engine` episodes via `compile_interview_to_counterfactuals`:

1. **Conflict & False-Veto Check (`<= 2%`):** Before promoting any `Hard Veto` tag into `Tier 0` `ConstraintGuard`, check whether the user previously picked a card containing that same property. If it conflicts (`> 2%` contradiction rate), keep it as a strong negative ranking feature instead of a hard pre-mask!
2. **Dose vs. Structure Decoupling:** When a user taps *"Good structure, bump load `115 -> 135`"*, store the parameter offset in `T0.5` (`TwinRevisionMemory` / `DoseAnchorOffset` personal anchor table) and record the **adjusted** card as a positive structural example.
3. **Warm-Start Bakeoff (`Leave-5-Pairs-Out` CV):** Even on `30` interview pairs, run `evaluate_coldstart_bakeoff` to report pairwise concordance (`% of held-out pairs ranked in the human's order`) across `T0` (default heuristic), `T1` (2D category count table), and `T2` (shallow depth-2 regularized listwise GBDT / Bradley-Terry interaction scorer) so you verify real generalization before live use.
