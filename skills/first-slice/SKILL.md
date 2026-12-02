---
name: first-slice
description: Write a project's vision, milestone roadmap, first milestone plan and agent execution plan, then drive successive builds to full-vision depth instead of stopping at shallow POCs. Use to plan a new product, steer an ongoing build from evidence, or coach someone through a first slice.
---

# First slice

Help the user realize a full vision across successive builds—bridging the gap between a flat "toy POC" and genuine product depth without writing a brittle upfront waterfall spec. Describe the lived change a person should experience when the vision works. Work backward to the capabilities that change requires. Choose the smallest complete vertical slice that tests the riskiest assumption on real inputs, and drive each milestone through real craft depth before advancing.

## 0. Ground-truth scout and taste check (before locking the plan)

Before drafting planning docs, run a fast reality check so the plan isn't built in an echo chamber:

- **Inspect existing reality.** Check local repos, reference builds, technical books or assets on disk, and firsthand user or practitioner pain points (forums, real sample files, live competitors) where relevant. Distinguish verified facts from assumptions.
- **Resolve ambiguous taste words early.** Words like "gooey," "fast," "retro," or "deep" evaporate across subagents. When a core feel or aesthetic word could lead to two very different implementations, contrast two short, concrete moments ("stretchy liquid metal that snaps back" vs. "bouncy gel that splatters into droplets") so the user can steer before heavy coding—or state a clear default if the user asked you to run immediately.

## 1. Write the plans in this order

For a project-planning request, the saved planning documents are the deliverable. Write in plain, direct English for someone who joins tomorrow with access to the files and no chat history. Never bury the point in internal ticket codes or cryptic acronyms.

Start `PRODUCT-PLAN.md` with a **60-second plain-English summary** someone can scan on a phone: *what a real person gets, why it beats generic tools or a ChatGPT wrapper, what would still disappoint us even if every feature passed unit tests, and what happens next.* Link directly to `MILESTONE-1.md` and `AGENT-EXECUTION-PLAN.md` (or reuse the project's existing layout when short). Pure coaching can stay conversational.

1. **Describe the detailed end goal in `PRODUCT-PLAN.md`.** Walk through the finished experience from first encounter to outcome and consequences. Show who benefits, which decisions or actions become possible, how deterministic code and model judgment work together, what happens when something goes wrong, and why someone comes back, shares it, or pays. Include a concrete example, an observable reference bar, and the **plausible disappointment**—a technically "working" version the user would still reject as shallow, robotic, or generic.
2. **Map the rough milestones (`M1 -> M2 -> M3...`) in that same plan.** Work backward from the end goal. For each milestone give the new user capability, its dependency, and the real-world observation that earns the next investment. Keep later task breakdowns open to what earlier slices prove.
3. **Plan Milestone 1 in detail (`MILESTONE-1.md`) across the 3-Layer Depth Stack.** LLMs naturally stop as soon as the happy path compiles ("completion bias"). Prevent toy builds by defining all three depth layers for the slice—and never calling a milestone done at Layer 1:
   - **Layer 1 — Working skeleton:** End-to-end happy path running through the real entry point on real inputs (explicitly naming any temporary stand-ins).
   - **Layer 2 — Real-world grit:** Messy inputs, edge cases, failure recovery, and hard domain constraints (real round-trip coordination overhead and fees; strict file/schema validity in the user's target software; human reading/listening pace and audio breathing room; camera framing and frame rate).
   - **Layer 3 — Signature craft:** The feel, domain mastery, or UX magic that makes the slice already feel legitimately far along rather than a weekend demo (anticipation, hit-stop, and world reaction in a game; real binary/memory inspection from authoritative texts in a technical course; clickable source-sheet proof in a B2B deliverable).
4. **Derive the agent execution plan (`AGENT-EXECUTION-PLAN.md`).** Use the same milestone names. State how many agents each milestone needs, peak concurrency, each seat's capability tier and reasoning effort, what code and fixtures each owns, how the slice passes through sequential depth passes, and what living decision record tracks progress across turns.

Read the packet once cold as an incoming lead. From `PRODUCT-PLAN.md`, can you find the first assignment, its reference bar, the Layer 1/2/3 checks that finish it, and who chooses the next move? For a pure planning request, return the links in reading order and stop for discussion. When the user says **"go"** (or requests to plan and execute), save the packet first and immediately drive execution across milestones within authorized boundaries.

## 2. Force depth inside each milestone (sequential specialists, never Pass-1 victory)

Prose vision summaries lose resolution every time a lead delegates to a worker, and one generalist writing twelve files in one turn produces `6/10` depth everywhere. Counter both habits explicitly:

- **Attach concrete references to worker and reviewer briefs.** Pair every slice with a concrete reference artifact, clip, chapter, or gold-standard output on disk rather than vague adjectives ("polished," "high quality").
- **Stack focused passes on the same slice.** Instead of one wide pass, sequence distinct seats where depth matters:
  1. **Systems builder:** Nails deterministic core logic, real inputs, and Layer 1 + Layer 2 edge-case resilience.
  2. **Craft / feel finisher:** A fresh pass that doesn't have to build plumbing—spending its entire attention pushing Layer 3 (game feel and lighting, book-grade technical depth, visual pacing, UX sharpness).
  3. **Blind breaker (with real eyes):** Receives *only* the user-facing artifact and the reference bar—never the builder's self-justification. Opens the actual rendered screenshots, video/audio, playable build, or output file in target validation tools; tests adversarial/changed inputs; and names the top concrete craft gaps between our build and the reference.
- **Pass 1 is never done.** Require at least one critique-and-deepen cycle (`Build -> Eyes-On & Objective-Floor Critique -> Targeted Craft Pass -> Re-check`) inside a milestone before marking it complete. Pair AI blind reviews with objective human-perception or constraint checks so an AI with infinite patience and OCR speed never rubber-stamps unwatchable or unplayable output.

## 3. Steer across milestones (asymmetric competing bets + living state)

Between milestones, grade the claim (`demonstrated`, `partial`, `failed`, or `unknown`), separating technical validity from real human experience. Keep critical failures visible regardless of other scores.

Before the lead chooses the next milestone's focus, run **one bounded round of asymmetric competing ideation** so the team doesn't settle for timid 5% polish:

- **The Skeptic (Blind Evaluator):** *"What is the #1 reason a real human closes this tab, drops this tool, or loses trust in the first 10 seconds right now—and what fixes it?"* Include the predicted user difference and the cheapest test that could prove it wrong.
- **The Ambition Pusher (Builder / Creative):** *"Now that the core loop works, what is the signature 'wow' capability or depth leap that makes this 3x more compelling than a generic implementation?"* Include the predicted user difference and the cheapest test that could prove it wrong.

The lead compares expected user value, cost, and uncertainty; selects the next assignment (or sequences both if independent); records the runner-up; and updates the living **Decision & Milestone Log** at the bottom of `AGENT-EXECUTION-PLAN.md` (current milestone, Layer 1/2/3 status, open reference gaps, and next owner). Keeping that state on disk lets any lead continue chaining `M1 -> M2 -> M3` across hours or sessions without context drift—pausing for the user only at real boundaries (public deploys, spending money, external messages, or genuine creative forks).

## 4. Pasteable planning request

> Plan [product] for [audience]. The larger outcome is [why it matters]. The quality reference is [observable detail or local file]. Even if every listed feature passed unit tests, I would still be disappointed if [plausible miss].
>
> First scout existing local work and real user pain points. Save a plain-English planning packet (`PRODUCT-PLAN.md`, `MILESTONE-1.md`, `AGENT-EXECUTION-PLAN.md`) starting with a 60-second summary box. Detail the finished vision, rough milestones, Milestone 1 across all three depth layers (working skeleton, real-world grit, signature craft), and the right-sized agent team (sequential builder -> craft finisher -> blind eyes-on evaluator, plus Skeptic vs. Ambition Pusher ideation between milestones). Send the links in reading order—or if I also said "go," immediately drive Milestone 1 onward through real depth checks.
