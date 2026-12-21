---
name: pairwise-coldstart-interview
argument-hint: "[interview_events.jsonl or decision domain]"
user_invocable: true
description: Bootstrap cold-start Rule Lab and Specialist Workshop decision systems in 5 minutes using active pairwise card comparisons (A vs B vs Pass Both + 1-tap reason tags) to extract hard Tier-0 pre-mask guards and 50+ listwise ranking pairs before live traffic exists.
---

# Pairwise Cold-Start Speed Interview

Break the **Cold-Start Trap** on new scheduling, routing, triage, or planning systems where zero historical counterfactual logs exist yet—and where asking a domain expert to type raw `if/else` weights into a blank file produces brittle, contradictory guesses.

Reference modules: `workshop/pairwise_coldstart.py` (`PairwiseColdStartEngine`, `InterviewEvent`, `compile_interview_to_counterfactuals`, `evaluate_coldstart_bakeoff`) and standalone auditor `python3 skills/pairwise-coldstart-interview/scripts/coldstart_audit.py`.

## 1. Why Pairwise Speed Interviews Beat Blank-Page Rule Weights

1. **Concrete side-by-side judgment beats abstract weights:** Asking *"What weight from `0.0` to `1.0` should queue age vs. region latency carry?"* produces noise. Showing **Card A vs Card B** for one concrete context (*"Peak backlog, 20-min SLA window, 1 degraded region"*) extracts crisp choices in `6–8 seconds` per pair.
2. **5x denser Day-1 supervision:** `25–30` rounds take `~5 minutes` and yield `50–90` preference edges plus explicit hard-veto rules—enough to seed a `Tier 0` pre-mask, a `Tier 1` empirical win-rate table, and a warm-started `Tier 2` ranker (`MultiValidListwiseBoostedRanker` / `RegularizedColdStartRanker`).
3. **Separates hard vetoes from contextual trade-offs:** Pairing **`Pass Both`** with 1-tap reason tags cleanly separates *"Never allow this option (inadmissible)"* from *"I prefer A over B in this operating regime."*

## 2. Three-Phase Contrast Schedule (`25–30` Rounds)

Sample every candidate card from plausible structural archetypes (`CandidateStrategyProposer` / `CandidateCard`), never random noise:
1. **Rounds 1–8 — Space-Filling Archetypes:** Span major structural families across 2–3 representative contexts (e.g., batched schedule vs. staggered dispatch; local retry vs. cross-region failover; immediate escalation vs. staged triage).
2. **Rounds 9–20 — Controlled Twins (one factor at a time):** Hold `>= 75%–80%` of the card fixed and flip **one** lever between Card A and Card B (e.g., identical route and capacity, *strict FIFO queue* vs. *deadline-weighted priority*; or *concurrency cap 4* vs. *concurrency cap 8*) to eliminate feature confounding.
3. **Rounds 21–30 — Active Uncertainty & Tie-Break Probing:** Fit a fast live Bradley-Terry or shallow GBDT scorer after Round 20 and probe high-uncertainty pairs where two preferred attributes pull in opposite directions.

## 3. Zero-Friction 4-Action UI Contract (`<= 8s` per Pair)

- **4 Rapid Actions (keyboard `←` / `→` / `=` / `↓` or tap):**
  - **`Pick A` (`←`)** — `A > B` (both admissible; `A` preferred in this context).
  - **`Pick B` (`→`)** — `B > A` (both admissible; `B` preferred in this context).
  - **`Tie` (`=`)** — `objective_tie_actions = [A, B]` (`zero_tie_penalty=True` in listwise ranking).
  - **`Pass Both` (`↓`)** — neither option is acceptable in this context.
- **Optional 1-Tap Micro-Tags (Zero Typing):**
  - **`Dose Nudge` (`dose_nudge`):** *"Right archetype, adjust threshold/quota"* — updates `T0.5` personal calibration without penalizing the archetype.
  - **`Context Mismatch` (`context_mismatch`):** *"Wrong for high-load / tight-SLA state"* — records a conditional state-archetype interaction feature.
  - **`Hard Veto` (`hard_veto`):** *"Never allow this predicate"* — proposes a `Tier 0` guard rule gated by the contradiction audit below.

## 4. Compiling into the Guard Sandwich, Policy X-Ray Proof & `@evaporate` Handoff

```sh
python3 skills/pairwise-coldstart-interview/scripts/coldstart_audit.py <interview_events.jsonl> --strict-vetoes
python3 -m workshop xray <day1_policy.py>:<decide_fn> --actions <a0,a1,...> --out-policy day1_verified.json
python3 -m workshop compile day1_verified.json --out-dir dist/day1_edge --targets py,mjs,go,c --verify-parity
```

1. **`<= 2%` Conflict & False-Veto Gate:** Audit `interview_events.jsonl` via `compile_interview_to_counterfactuals` or `coldstart_audit.py`. If a proposed `Hard Veto` predicate matches `> 2%` of chosen winners across `Pick A`/`Pick B`/`Tie` rounds, demote it from `Tier 0` `ConstraintGuard` to a soft negative ranking feature.
2. **`DoseAnchorOffset` vs. Structural Decoupling:** Store scalar quota/threshold nudges in `T0.5` (`DoseAnchorOffset` / `TwinRevisionMemory` calibration table) while retaining the adjusted card as a positive archetype example.
3. **Leave-5-Pairs-Out Warm-Start Bakeoff:** Run `evaluate_coldstart_bakeoff` (or `coldstart_audit.py`) comparing `T0` (default heuristic) vs `T1` (2D empirical win-rate table) vs `T2` (depth-2 regularized listwise/Bradley-Terry ranker) on held-out pairwise concordance before live rollout.
4. **Finite-Cell X-Ray & Proof-Carrying Day-1 Bundle (`workshop/ast_xray.py`, `workshop/proof_carrying_edge.py`, `workshop/evaporate.py`):** Prove totality, `Tier 0` safety, and monotone action order across every threshold cell (`python3 -m workshop xray`) so Day-1 rules have zero accidental cliffs between controlled twins; compile `< 25 KB` `.py`/`.mjs`/`.go`/C99 `.h` bundles with OOD envelope alerts and exact Fisher `lgamma` drift canaries; and wrap any `Tier 3` fallback oracle in `@evaporate` once live traffic begins.

## No-shell / prose-only fallback

When running without shell execution: (1) run an interactive 15–25 round chat interview presenting two concrete cards per round (`A`, `B`, `Tie`, `Pass Both` + `Dose Nudge` / `Context Mismatch` / `Hard Veto`), making at least half the rounds controlled 1-factor twins; (2) demote any proposed hard veto that contradicts an earlier chosen card; and (3) emit the resulting `Tier 0` pre-mask predicates, `T0.5` parameter offsets, and monotone ranking table with explicit threshold boundary checks.
