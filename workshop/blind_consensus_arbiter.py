"""Anti-groupthink 2-round blind consensus arbiter and exact temporal step-change detector.

Multi-reviewer committees frequently fail in two opposite ways:
1. Sycophancy and authority bias when reviewers see each other's model family, seat ID,
   or role framing in cross-examination.
2. Majority steamrolling when a 2-of-3 majority ignores a valid minority blocker without
   supplying concrete refutation evidence.

``AnonymizedCrossExamArbiter`` enforces:
- Deterministic SHA-256 reviewer anonymization (``Reviewer A``, ``Reviewer B``, ...)
  salted by ``session_id`` to break primacy bias across sessions.
- Strict identity-token scrubbing of ``seat_id``, ``model_family``, and ``role_lens``
  before producing the Round-2 rebuttal brief.
- Round-1 early-stop gate when valid voters are unanimous with zero Round-1 blockers.
- Evidence-gated blocker adjudication (Anti-Steamroll Invariant): unaddressed or
  under-evidenced Round-1 blockers—and any new Round-2 blockers—force
  ``DEADLOCKED_NEEDS_HUMAN`` even when a majority agrees on a stance.

``TemporalStepChangeDetector`` scans ordered time-window counts for abrupt post-release
rate jumps using overflow-safe ``math.lgamma`` exact hypergeometric / Fisher testing with
Bonferroni correction across all ``K - 1`` candidate splits.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
import hashlib
import math
import re
from typing import Any, Sequence


def _non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _int_value(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return int(value)


def _is_abstain(stance: str) -> bool:
    cleaned = stance.strip()
    return (not cleaned) or (cleaned.upper() == "ABSTAIN")


def _index_to_alpha_code(index: int) -> str:
    """Convert 0-based index to Excel-style alphabetic code: 0->A, 25->Z, 26->AA."""
    if index < 0:
        raise ValueError("index must be >= 0")
    chars: list[str] = []
    n = index
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = (n // 26) - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _label_sort_key(label: str) -> tuple[int, str]:
    return (len(label), label)


def _build_identity_scrubber(votes: Sequence["Round1ReviewerVote"]) -> re.Pattern[str] | None:
    """Compile a case-insensitive regex scrubbing all seat IDs, model families, and role lenses."""
    raw_tokens: set[str] = set()
    for vote in votes:
        for candidate in (vote.seat_id, vote.model_family, vote.role_lens):
            if candidate is None:
                continue
            tok = candidate.strip()
            if not tok:
                continue
            raw_tokens.add(tok)
            # Also scrub common separator variants (underscore, hyphen, whitespace) of compound tokens.
            parts = [p for p in re.split(r"[\s_\-]+", tok) if p]
            if len(parts) >= 2:
                raw_tokens.add(" ".join(parts))
                raw_tokens.add("-".join(parts))
                raw_tokens.add("_".join(parts))

    if not raw_tokens:
        return None

    ordered = sorted(raw_tokens, key=lambda t: (-len(t), t.lower()))
    branches: list[str] = []
    for tok in ordered:
        escaped = re.escape(tok)
        branches.append(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])")
    return re.compile("|".join(branches), re.IGNORECASE)


def _scrub_text(text: str, pattern: re.Pattern[str] | None) -> str:
    if pattern is None or not text:
        return text
    return pattern.sub("[REDACTED]", text)


class RebuttalDecision(str, Enum):
    """Structured Round-2 stance toward a canonical Round-1 blocker."""

    CONCEDE = "CONCEDE"
    REFUTE_WITH_EVIDENCE = "REFUTE_WITH_EVIDENCE"
    SYNTHESIZE = "SYNTHESIZE"
    MAINTAIN_DISSENT = "MAINTAIN_DISSENT"


class ConsensusOutcome(str, Enum):
    """Terminal disposition of an anonymized 2-round committee adjudication."""

    AGREED = "AGREED"
    CONVERGED_WITH_DISSENT = "CONVERGED_WITH_DISSENT"
    DEADLOCKED_NEEDS_HUMAN = "DEADLOCKED_NEEDS_HUMAN"
    QUORUM_ABORTED = "QUORUM_ABORTED"


@dataclass(frozen=True)
class BlockerClaim:
    """Structured blocking objection raised by a reviewer with supporting evidence."""

    blocker_id: str
    claim: str
    evidence: str
    proposed_fix: str = ""

    def __post_init__(self) -> None:
        bid = _non_empty_str(self.blocker_id, "blocker_id")
        claim = _non_empty_str(self.claim, "claim")
        if not isinstance(self.evidence, str):
            raise TypeError(f"evidence must be str, got {type(self.evidence).__name__}")
        if not isinstance(self.proposed_fix, str):
            raise TypeError(f"proposed_fix must be str, got {type(self.proposed_fix).__name__}")
        object.__setattr__(self, "blocker_id", bid)
        object.__setattr__(self, "claim", claim)
        object.__setattr__(self, "evidence", self.evidence.strip())
        object.__setattr__(self, "proposed_fix", self.proposed_fix.strip())


@dataclass(frozen=True)
class Round1ReviewerVote:
    """Independent blind Round-1 submission from a single committee seat."""

    seat_id: str
    model_family: str
    stance: str
    confidence: float
    summary: str
    blocking_issues: tuple[BlockerClaim, ...] = ()
    role_lens: str | None = None

    def __post_init__(self) -> None:
        sid = _non_empty_str(self.seat_id, "seat_id")
        family = _non_empty_str(self.model_family, "model_family")
        if not isinstance(self.stance, str):
            raise TypeError(f"stance must be str, got {type(self.stance).__name__}")
        conf = _finite(self.confidence, "confidence")
        if not (0.0 <= conf <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence!r}")
        if not isinstance(self.summary, str):
            raise TypeError(f"summary must be str, got {type(self.summary).__name__}")
        if isinstance(self.blocking_issues, (str, bytes)) or not isinstance(
            self.blocking_issues, Sequence
        ):
            raise TypeError("blocking_issues must be a sequence of BlockerClaim")
        blockers: list[BlockerClaim] = []
        for idx, item in enumerate(self.blocking_issues):
            if not isinstance(item, BlockerClaim):
                raise TypeError(
                    f"blocking_issues[{idx}] must be a BlockerClaim, got {type(item).__name__}"
                )
            blockers.append(item)
        if self.role_lens is not None and not isinstance(self.role_lens, str):
            raise TypeError(f"role_lens must be str or None, got {type(self.role_lens).__name__}")
        cleaned_role = (
            self.role_lens.strip() if isinstance(self.role_lens, str) and self.role_lens.strip() else None
        )

        object.__setattr__(self, "seat_id", sid)
        object.__setattr__(self, "model_family", family)
        object.__setattr__(self, "stance", self.stance.strip())
        object.__setattr__(self, "confidence", conf)
        object.__setattr__(self, "summary", self.summary.strip())
        object.__setattr__(self, "blocking_issues", tuple(blockers))
        object.__setattr__(self, "role_lens", cleaned_role)


@dataclass(frozen=True)
class BlockerRebuttal:
    """Round-2 response to a canonical Round-1 blocker ID (e.g., ``R1-B1``)."""

    canonical_blocker_id: str
    decision: RebuttalDecision
    evidence: str = ""

    def __post_init__(self) -> None:
        cid = _non_empty_str(self.canonical_blocker_id, "canonical_blocker_id")
        if isinstance(self.decision, RebuttalDecision):
            dec = self.decision
        elif isinstance(self.decision, str):
            try:
                dec = RebuttalDecision(self.decision)
            except ValueError as exc:
                raise ValueError(f"Unsupported RebuttalDecision: {self.decision!r}") from exc
        else:
            raise TypeError(
                f"decision must be RebuttalDecision, got {type(self.decision).__name__}"
            )
        if not isinstance(self.evidence, str):
            raise TypeError(f"evidence must be str, got {type(self.evidence).__name__}")

        object.__setattr__(self, "canonical_blocker_id", cid)
        object.__setattr__(self, "decision", dec)
        object.__setattr__(self, "evidence", self.evidence.strip())


@dataclass(frozen=True)
class Round2ReviewerVote:
    """Round-2 cross-examination vote referencing canonical anonymized blockers."""

    seat_id: str
    updated_stance: str
    confidence: float
    summary: str
    rebuttals: tuple[BlockerRebuttal, ...] = ()
    new_blocking_issues: tuple[BlockerClaim, ...] = ()

    def __post_init__(self) -> None:
        sid = _non_empty_str(self.seat_id, "seat_id")
        if not isinstance(self.updated_stance, str):
            raise TypeError(
                f"updated_stance must be str, got {type(self.updated_stance).__name__}"
            )
        conf = _finite(self.confidence, "confidence")
        if not (0.0 <= conf <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence!r}")
        if not isinstance(self.summary, str):
            raise TypeError(f"summary must be str, got {type(self.summary).__name__}")
        if isinstance(self.rebuttals, (str, bytes)) or not isinstance(self.rebuttals, Sequence):
            raise TypeError("rebuttals must be a sequence of BlockerRebuttal")
        reb_list: list[BlockerRebuttal] = []
        for idx, item in enumerate(self.rebuttals):
            if not isinstance(item, BlockerRebuttal):
                raise TypeError(
                    f"rebuttals[{idx}] must be a BlockerRebuttal, got {type(item).__name__}"
                )
            reb_list.append(item)
        if isinstance(self.new_blocking_issues, (str, bytes)) or not isinstance(
            self.new_blocking_issues, Sequence
        ):
            raise TypeError("new_blocking_issues must be a sequence of BlockerClaim")
        new_blks: list[BlockerClaim] = []
        for idx, item in enumerate(self.new_blocking_issues):
            if not isinstance(item, BlockerClaim):
                raise TypeError(
                    f"new_blocking_issues[{idx}] must be a BlockerClaim, got {type(item).__name__}"
                )
            new_blks.append(item)

        object.__setattr__(self, "seat_id", sid)
        object.__setattr__(self, "updated_stance", self.updated_stance.strip())
        object.__setattr__(self, "confidence", conf)
        object.__setattr__(self, "summary", self.summary.strip())
        object.__setattr__(self, "rebuttals", tuple(reb_list))
        object.__setattr__(self, "new_blocking_issues", tuple(new_blks))


@dataclass(frozen=True)
class ConsensusVerdictReport:
    """Full auditable verdict from an anonymized 2-round cross-examination session."""

    session_id: str
    outcome: ConsensusOutcome
    rounds_executed: int
    early_stopped: bool
    valid_voter_count: int
    distinct_family_count: int
    recommended_roles_upgrade: bool
    winning_stance: str | None
    winning_share: float
    anon_assignment: dict[str, str]
    unresolved_blockers: tuple[dict[str, Any], ...]
    preserved_dissent: tuple[dict[str, Any], ...]
    anonymized_rebuttal_brief: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "outcome": self.outcome.value,
            "rounds_executed": self.rounds_executed,
            "early_stopped": self.early_stopped,
            "valid_voter_count": self.valid_voter_count,
            "distinct_family_count": self.distinct_family_count,
            "recommended_roles_upgrade": self.recommended_roles_upgrade,
            "winning_stance": self.winning_stance,
            "winning_share": self.winning_share,
            "anon_assignment": dict(self.anon_assignment),
            "unresolved_blockers": [dict(item) for item in self.unresolved_blockers],
            "preserved_dissent": [dict(item) for item in self.preserved_dissent],
            "anonymized_rebuttal_brief": self.anonymized_rebuttal_brief,
        }


class AnonymizedCrossExamArbiter:
    """Anti-groupthink 2-round arbiter with SHA-256 anonymization and anti-steamroll gates."""

    def __init__(
        self,
        *,
        convergence_threshold: float = 0.66,
        min_quorum: int = 2,
        min_refutation_evidence_chars: int = 16,
    ) -> None:
        thresh = _finite(convergence_threshold, "convergence_threshold")
        if not (0.0 < thresh <= 1.0):
            raise ValueError(
                f"convergence_threshold must be in (0.0, 1.0], got {convergence_threshold!r}"
            )
        self.convergence_threshold = thresh
        self.min_quorum = _int_value(min_quorum, "min_quorum", minimum=1)
        self.min_refutation_evidence_chars = _int_value(
            min_refutation_evidence_chars,
            "min_refutation_evidence_chars",
            minimum=0,
        )

    def assign_anonymous_labels(
        self,
        session_id: str,
        seat_ids: Sequence[str],
    ) -> dict[str, str]:
        """Deterministically permute ``seat_ids`` via SHA-256 into ``Reviewer A``, ``Reviewer B``, ..."""
        sid_session = _non_empty_str(session_id, "session_id")
        if isinstance(seat_ids, (str, bytes)) or not isinstance(seat_ids, Sequence):
            raise TypeError("seat_ids must be a sequence of non-empty strings")

        cleaned_ids: list[str] = []
        seen: set[str] = set()
        for idx, raw in enumerate(seat_ids):
            seat = _non_empty_str(raw, f"seat_ids[{idx}]")
            if seat in seen:
                raise ValueError(f"Duplicate seat_id in seat_ids: {seat!r}")
            seen.add(seat)
            cleaned_ids.append(seat)

        permuted = sorted(
            cleaned_ids,
            key=lambda seat: (
                hashlib.sha256(f"{sid_session}:{seat}".encode("utf-8")).hexdigest(),
                seat,
            ),
        )
        return {
            seat: f"Reviewer {_index_to_alpha_code(pos)}"
            for pos, seat in enumerate(permuted)
        }

    def build_rebuttal_brief(
        self,
        session_id: str,
        question: str,
        r1_votes: Sequence[Round1ReviewerVote],
    ) -> tuple[str, tuple[dict[str, Any], ...]]:
        """Build an identity-scrubbed Round-2 rebuttal brief ordered strictly by anonymous label.

        Returns ``(brief_markdown, canonical_blockers)`` with zero leakage of ``seat_id``,
        ``model_family``, or ``role_lens``.
        """
        sid_session = _non_empty_str(session_id, "session_id")
        clean_question = _non_empty_str(question, "question")
        if not r1_votes:
            return (f"# Blind Cross-Examination Brief\n\nQuestion: {clean_question}\n", ())

        seat_ids = [v.seat_id for v in r1_votes]
        anon_map = self.assign_anonymous_labels(sid_session, seat_ids)
        scrubber = _build_identity_scrubber(r1_votes)

        ordered_votes = sorted(
            r1_votes,
            key=lambda v: _label_sort_key(anon_map[v.seat_id]),
        )

        scrubbed_question = _scrub_text(clean_question, scrubber)
        lines: list[str] = [
            "# Blind Cross-Examination Brief",
            f"Question: {scrubbed_question}",
            "",
            "Review each anonymized Round-1 position and respond to every canonical blocker",
            "(R1-B1..R1-Bn) with CONCEDE, REFUTE_WITH_EVIDENCE, SYNTHESIZE, or MAINTAIN_DISSENT.",
            "",
        ]

        canonical_blockers: list[dict[str, Any]] = []
        blocker_counter = 0

        for vote in ordered_votes:
            label = anon_map[vote.seat_id]
            stance_display = "ABSTAIN" if _is_abstain(vote.stance) else _scrub_text(vote.stance, scrubber)
            summary_clean = _scrub_text(vote.summary, scrubber)
            lines.append(f"## {label}")
            lines.append(f"- Stance: {stance_display} (confidence={vote.confidence:.2f})")
            lines.append(f"- Summary: {summary_clean}")

            if vote.blocking_issues:
                lines.append("- Blocking Issues:")
                for blk in vote.blocking_issues:
                    blocker_counter += 1
                    cid = f"R1-B{blocker_counter}"
                    claim_clean = _scrub_text(blk.claim, scrubber)
                    evidence_clean = _scrub_text(blk.evidence, scrubber)
                    fix_clean = _scrub_text(blk.proposed_fix, scrubber)
                    entry = {
                        "canonical_blocker_id": cid,
                        "author_label": label,
                        "claim": claim_clean,
                        "evidence": evidence_clean,
                        "proposed_fix": fix_clean,
                    }
                    canonical_blockers.append(entry)
                    lines.append(f"  - [{cid}] Claim: {claim_clean}")
                    lines.append(f"    Evidence: {evidence_clean}")
                    if fix_clean:
                        lines.append(f"    Proposed Fix: {fix_clean}")
            else:
                lines.append("- Blocking Issues: none")
            lines.append("")

        if canonical_blockers:
            lines.append("## Canonical Blockers Requiring Explicit Response")
            for entry in canonical_blockers:
                lines.append(
                    f"- {entry['canonical_blocker_id']} ({entry['author_label']}): {entry['claim']}"
                )

        return ("\n".join(lines).rstrip() + "\n", tuple(canonical_blockers))

    def adjudicate(
        self,
        session_id: str,
        question: str,
        r1_votes: Sequence[Round1ReviewerVote],
        r2_votes: Sequence[Round2ReviewerVote] | None = None,
    ) -> ConsensusVerdictReport:
        """Adjudicate a 1- or 2-round blind consensus session with anti-steamroll enforcement."""
        sid_session = _non_empty_str(session_id, "session_id")
        clean_question = _non_empty_str(question, "question")

        for idx, vote in enumerate(r1_votes):
            if not isinstance(vote, Round1ReviewerVote):
                raise TypeError(
                    f"r1_votes[{idx}] must be a Round1ReviewerVote, got {type(vote).__name__}"
                )

        anon_map = (
            self.assign_anonymous_labels(sid_session, [v.seat_id for v in r1_votes])
            if r1_votes
            else {}
        )
        label_to_seat = {label: seat for seat, label in anon_map.items()}
        r1_by_seat = {v.seat_id: v for v in r1_votes}
        scrubber = _build_identity_scrubber(r1_votes)

        all_family_counts = Counter(v.model_family.strip().lower() for v in r1_votes)
        recommended_roles_upgrade = any(cnt >= 2 for cnt in all_family_counts.values())

        brief_text, canonical_r1_blockers = self.build_rebuttal_brief(
            sid_session, clean_question, r1_votes
        )

        # Round-1 valid voters and quorum check.
        valid_r1 = [v for v in r1_votes if not _is_abstain(v.stance)]
        r1_distinct_families = len({v.model_family.strip().lower() for v in valid_r1})

        if len(valid_r1) < self.min_quorum:
            unresolved = tuple(
                {**blk, "reason": "quorum_aborted_round_1"}
                for blk in canonical_r1_blockers
            )
            return ConsensusVerdictReport(
                session_id=sid_session,
                outcome=ConsensusOutcome.QUORUM_ABORTED,
                rounds_executed=1,
                early_stopped=False,
                valid_voter_count=len(valid_r1),
                distinct_family_count=r1_distinct_families,
                recommended_roles_upgrade=recommended_roles_upgrade,
                winning_stance=None,
                winning_share=0.0,
                anon_assignment=anon_map,
                unresolved_blockers=unresolved,
                preserved_dissent=(),
                anonymized_rebuttal_brief=brief_text,
            )

        r1_stance_counts = Counter(v.stance for v in valid_r1)
        # Round-1 early-stop gate: unanimous valid votes AND zero Round-1 blockers.
        if len(r1_stance_counts) == 1 and not canonical_r1_blockers:
            unanimous_stance = next(iter(r1_stance_counts.keys()))
            return ConsensusVerdictReport(
                session_id=sid_session,
                outcome=ConsensusOutcome.AGREED,
                rounds_executed=1,
                early_stopped=True,
                valid_voter_count=len(valid_r1),
                distinct_family_count=r1_distinct_families,
                recommended_roles_upgrade=recommended_roles_upgrade,
                winning_stance=unanimous_stance,
                winning_share=1.0,
                anon_assignment=anon_map,
                unresolved_blockers=(),
                preserved_dissent=(),
                anonymized_rebuttal_brief=brief_text,
            )

        # If Round 2 was not provided, evaluate Round 1 without early-stop.
        if r2_votes is None:
            top_count = max(r1_stance_counts.values())
            top_stances = [s for s, c in r1_stance_counts.items() if c == top_count]
            winning_share = top_count / len(valid_r1)
            winning_stance = top_stances[0] if len(top_stances) == 1 else None

            dissent_entries: list[dict[str, Any]] = []
            if winning_stance is not None:
                for vote in sorted(valid_r1, key=lambda v: _label_sort_key(anon_map[v.seat_id])):
                    if vote.stance != winning_stance:
                        dissent_entries.append(
                            {
                                "kind": "minority_stance",
                                "reviewer_label": anon_map[vote.seat_id],
                                "stance": _scrub_text(vote.stance, scrubber),
                                "confidence": vote.confidence,
                                "summary": _scrub_text(vote.summary, scrubber),
                            }
                        )

            if canonical_r1_blockers:
                unresolved = tuple(
                    {**blk, "reason": "unaddressed_no_round_2_rebuttal"}
                    for blk in canonical_r1_blockers
                )
                outcome = ConsensusOutcome.DEADLOCKED_NEEDS_HUMAN
            elif winning_stance is None or winning_share < self.convergence_threshold:
                unresolved = ()
                outcome = ConsensusOutcome.DEADLOCKED_NEEDS_HUMAN
            else:
                unresolved = ()
                outcome = ConsensusOutcome.CONVERGED_WITH_DISSENT

            return ConsensusVerdictReport(
                session_id=sid_session,
                outcome=outcome,
                rounds_executed=1,
                early_stopped=False,
                valid_voter_count=len(valid_r1),
                distinct_family_count=r1_distinct_families,
                recommended_roles_upgrade=recommended_roles_upgrade,
                winning_stance=winning_stance,
                winning_share=winning_share,
                anon_assignment=anon_map,
                unresolved_blockers=unresolved,
                preserved_dissent=tuple(dissent_entries),
                anonymized_rebuttal_brief=brief_text,
            )

        # Validate Round-2 votes.
        r2_by_seat: dict[str, Round2ReviewerVote] = {}
        for idx, vote in enumerate(r2_votes):
            if not isinstance(vote, Round2ReviewerVote):
                raise TypeError(
                    f"r2_votes[{idx}] must be a Round2ReviewerVote, got {type(vote).__name__}"
                )
            if vote.seat_id not in r1_by_seat:
                raise ValueError(
                    f"Round-2 seat_id {vote.seat_id!r} was not present in Round-1 panel"
                )
            if vote.seat_id in r2_by_seat:
                raise ValueError(f"Duplicate seat_id in r2_votes: {vote.seat_id!r}")
            r2_by_seat[vote.seat_id] = vote

        valid_r2 = [v for v in r2_votes if not _is_abstain(v.updated_stance)]
        valid_r2_by_seat = {v.seat_id: v for v in valid_r2}
        r2_distinct_families = len(
            {r1_by_seat[v.seat_id].model_family.strip().lower() for v in valid_r2}
        )

        # Collect any new Round-2 blockers in deterministic anonymous-label order.
        new_r2_blockers: list[dict[str, Any]] = []
        r2_blk_counter = 0
        for vote in sorted(valid_r2, key=lambda v: _label_sort_key(anon_map[v.seat_id])):
            label = anon_map[vote.seat_id]
            for blk in vote.new_blocking_issues:
                r2_blk_counter += 1
                new_r2_blockers.append(
                    {
                        "canonical_blocker_id": f"R2-B{r2_blk_counter}",
                        "author_label": label,
                        "claim": _scrub_text(blk.claim, scrubber),
                        "evidence": _scrub_text(blk.evidence, scrubber),
                        "proposed_fix": _scrub_text(blk.proposed_fix, scrubber),
                        "reason": "new_round_2_blocker_unexamined",
                    }
                )

        if len(valid_r2) < self.min_quorum:
            unresolved = tuple(
                [
                    {**blk, "reason": "quorum_aborted_round_2"}
                    for blk in canonical_r1_blockers
                ]
                + new_r2_blockers
            )
            return ConsensusVerdictReport(
                session_id=sid_session,
                outcome=ConsensusOutcome.QUORUM_ABORTED,
                rounds_executed=2,
                early_stopped=False,
                valid_voter_count=len(valid_r2),
                distinct_family_count=r2_distinct_families,
                recommended_roles_upgrade=recommended_roles_upgrade,
                winning_stance=None,
                winning_share=0.0,
                anon_assignment=anon_map,
                unresolved_blockers=unresolved,
                preserved_dissent=(),
                anonymized_rebuttal_brief=brief_text,
            )

        r2_stance_counts = Counter(v.updated_stance for v in valid_r2)
        top_count = max(r2_stance_counts.values())
        top_stances = [s for s, c in r2_stance_counts.items() if c == top_count]
        winning_share = top_count / len(valid_r2)
        has_unique_winner = len(top_stances) == 1
        winning_stance = top_stances[0] if has_unique_winner else None

        # Evidence-gated Round-1 blocker resolution (Anti-Steamroll Invariant).
        unresolved_list: list[dict[str, Any]] = []
        preserved_dissent_list: list[dict[str, Any]] = []

        for blk in canonical_r1_blockers:
            cid = blk["canonical_blocker_id"]
            author_label = blk["author_label"]
            author_seat = label_to_seat[author_label]
            author_r1 = r1_by_seat[author_seat]
            author_r2 = valid_r2_by_seat.get(author_seat)

            author_rebs = (
                [r for r in author_r2.rebuttals if r.canonical_blocker_id == cid]
                if author_r2 is not None
                else []
            )
            author_conceded_or_synthesized = any(
                r.decision in (RebuttalDecision.CONCEDE, RebuttalDecision.SYNTHESIZE)
                for r in author_rebs
            )
            author_maintained_dissent = any(
                r.decision == RebuttalDecision.MAINTAIN_DISSENT
                for r in author_rebs
            )
            author_moved_into_winner = (
                author_r2 is not None
                and has_unique_winner
                and author_r2.updated_stance == winning_stance
                and author_r1.stance != winning_stance
                and not author_maintained_dissent
            )

            resolved_by_author = author_conceded_or_synthesized or author_moved_into_winner
            if resolved_by_author:
                continue

            # Evaluate non-author valid Round-2 peer refutations/syntheses.
            non_author_voters = [v for v in valid_r2 if v.seat_id != author_seat]
            substantive_peer_refutations: list[tuple[Round2ReviewerVote, BlockerRebuttal]] = []
            weak_peer_attempts = 0
            for peer in sorted(non_author_voters, key=lambda v: _label_sort_key(anon_map[v.seat_id])):
                peer_rebs = [
                    r
                    for r in peer.rebuttals
                    if r.canonical_blocker_id == cid
                    and r.decision
                    in (RebuttalDecision.REFUTE_WITH_EVIDENCE, RebuttalDecision.SYNTHESIZE)
                ]
                if not peer_rebs:
                    continue
                strongest = max(peer_rebs, key=lambda r: len(r.evidence.strip()))
                if len(strongest.evidence.strip()) >= self.min_refutation_evidence_chars:
                    substantive_peer_refutations.append((peer, strongest))
                else:
                    weak_peer_attempts += 1

            peer_refute_count = len(substantive_peer_refutations)
            n_peers = len(non_author_voters)

            # Condition (ii): at least one substantive peer refutation/synthesis AND a strict
            # majority of non-author valid voters refute/synthesize with concrete evidence.
            resolved_by_peer_evidence = (
                peer_refute_count >= 1 and (peer_refute_count * 2 > n_peers)
            )

            if resolved_by_peer_evidence:
                preserved_dissent_list.append(
                    {
                        "kind": "refuted_blocker",
                        "canonical_blocker_id": cid,
                        "author_label": author_label,
                        "claim": blk["claim"],
                        "evidence": blk["evidence"],
                        "proposed_fix": blk["proposed_fix"],
                        "refutation_count": peer_refute_count,
                        "refutation_evidence": [
                            _scrub_text(reb.evidence, scrubber)
                            for _, reb in substantive_peer_refutations
                        ],
                    }
                )
            else:
                if peer_refute_count == 0 and weak_peer_attempts > 0:
                    reason = "insufficient_refutation_evidence"
                elif peer_refute_count == 0:
                    reason = "unaddressed_minority_blocker"
                else:
                    reason = "lacks_majority_peer_refutation"
                unresolved_list.append(
                    {
                        **blk,
                        "reason": reason,
                        "substantive_refutation_count": peer_refute_count,
                        "non_author_voter_count": n_peers,
                    }
                )

        # Any new Round-2 blockers remain unresolved because no further rebuttal round exists.
        unresolved_list.extend(new_r2_blockers)

        # Preserve every dissenting minority stance in deterministic anonymous-label order.
        if has_unique_winner and winning_stance is not None:
            for vote in sorted(valid_r2, key=lambda v: _label_sort_key(anon_map[v.seat_id])):
                if vote.updated_stance != winning_stance:
                    preserved_dissent_list.append(
                        {
                            "kind": "minority_stance",
                            "reviewer_label": anon_map[vote.seat_id],
                            "stance": _scrub_text(vote.updated_stance, scrubber),
                            "confidence": vote.confidence,
                            "summary": _scrub_text(vote.summary, scrubber),
                        }
                    )

        if unresolved_list or not has_unique_winner or winning_share < self.convergence_threshold:
            outcome = ConsensusOutcome.DEADLOCKED_NEEDS_HUMAN
        elif winning_share >= 1.0 - 1e-12 and not preserved_dissent_list:
            outcome = ConsensusOutcome.AGREED
        else:
            outcome = ConsensusOutcome.CONVERGED_WITH_DISSENT

        return ConsensusVerdictReport(
            session_id=sid_session,
            outcome=outcome,
            rounds_executed=2,
            early_stopped=False,
            valid_voter_count=len(valid_r2),
            distinct_family_count=r2_distinct_families,
            recommended_roles_upgrade=recommended_roles_upgrade,
            winning_stance=winning_stance,
            winning_share=winning_share,
            anon_assignment=anon_map,
            unresolved_blockers=tuple(unresolved_list),
            preserved_dissent=tuple(preserved_dissent_list),
            anonymized_rebuttal_brief=brief_text,
        )


# ---------------------------------------------------------------------------
# Exact Hypergeometric / Fisher Temporal Step-Change Detector
# ---------------------------------------------------------------------------


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _log_hypergeom_pmf(k: int, n_total: int, m_success: int, n_draw: int) -> float:
    return (
        _log_comb(m_success, k)
        + _log_comb(n_total - m_success, n_draw - k)
        - _log_comb(n_total, n_draw)
    )


def _log_sum_exp(log_values: Sequence[float]) -> float:
    if not log_values:
        return float("-inf")
    peak = max(log_values)
    if math.isinf(peak):
        return peak
    return peak + math.log(sum(math.exp(v - peak) for v in log_values))


def _hypergeom_mode(n_total: int, m_success: int, n_draw: int, k_min: int, k_max: int) -> int:
    raw = ((m_success + 1) * (n_draw + 1)) // (n_total + 2)
    return min(k_max, max(k_min, raw))


def _fisher_exact_p_value(
    before_total: int,
    before_anomalies: int,
    after_total: int,
    after_anomalies: int,
    *,
    two_sided: bool = False,
) -> float:
    """Overflow-safe exact hypergeometric / Fisher p-value using ``math.lgamma``."""
    if before_total <= 0 or after_total <= 0:
        return 1.0
    n_total = before_total + after_total
    m_success = before_anomalies + after_anomalies
    if m_success <= 0 or m_success >= n_total:
        return 1.0

    n_draw = after_total
    k_obs = after_anomalies
    k_min = max(0, n_draw - (n_total - m_success))
    k_max = min(m_success, n_draw)
    if k_min >= k_max:
        return 1.0

    k_mode = _hypergeom_mode(n_total, m_success, n_draw, k_min, k_max)
    tail_log_margin = 60.0  # exp(-60) < 1e-26, well below float64 ULP of leading term.

    if not two_sided:
        # Upper-tail exact probability P(X >= k_obs) for upward anomaly-rate jumps.
        if k_obs <= k_min:
            return 1.0
        if k_obs >= k_mode:
            log_start = _log_hypergeom_pmf(k_obs, n_total, m_success, n_draw)
            logs: list[float] = []
            for k in range(k_obs, k_max + 1):
                lp = _log_hypergeom_pmf(k, n_total, m_success, n_draw)
                logs.append(lp)
                if lp < log_start - tail_log_margin:
                    break
            return min(1.0, math.exp(_log_sum_exp(logs)))
        # Complement on strictly decaying lower tail [k_min .. k_obs - 1].
        log_start = _log_hypergeom_pmf(k_obs - 1, n_total, m_success, n_draw)
        lower_logs: list[float] = []
        for k in range(k_obs - 1, k_min - 1, -1):
            lp = _log_hypergeom_pmf(k, n_total, m_success, n_draw)
            lower_logs.append(lp)
            if lp < log_start - tail_log_margin:
                break
        lower_prob = min(1.0, math.exp(_log_sum_exp(lower_logs)))
        return max(0.0, 1.0 - lower_prob)

    # Two-sided exact Fisher test: sum of all P(X = k) <= P(X = k_obs) * (1 + 1e-12).
    log_obs = _log_hypergeom_pmf(k_obs, n_total, m_success, n_draw)
    threshold = log_obs + 1e-12
    log_mode = _log_hypergeom_pmf(k_mode, n_total, m_success, n_draw)
    if log_mode <= threshold:
        return 1.0

    tail_logs: list[float] = []

    # Binary search on right monotone region [k_mode .. k_max] for smallest k with lp <= threshold.
    lo, hi = k_mode, k_max
    if _log_hypergeom_pmf(k_max, n_total, m_success, n_draw) <= threshold:
        while lo < hi:
            mid = (lo + hi) // 2
            if _log_hypergeom_pmf(mid, n_total, m_success, n_draw) <= threshold:
                hi = mid
            else:
                lo = mid + 1
        right_start = lo
        for k in range(right_start, k_max + 1):
            lp = _log_hypergeom_pmf(k, n_total, m_success, n_draw)
            tail_logs.append(lp)
            if lp < threshold - tail_log_margin:
                break

    # Binary search on left monotone region [k_min .. k_mode - 1] for largest k with lp <= threshold.
    if k_min < k_mode and _log_hypergeom_pmf(k_min, n_total, m_success, n_draw) <= threshold:
        lo, hi = k_min, k_mode - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _log_hypergeom_pmf(mid, n_total, m_success, n_draw) <= threshold:
                lo = mid
            else:
                hi = mid - 1
        left_start = lo
        for k in range(left_start, k_min - 1, -1):
            lp = _log_hypergeom_pmf(k, n_total, m_success, n_draw)
            tail_logs.append(lp)
            if lp < threshold - tail_log_margin:
                break

    if not tail_logs:
        return 0.0
    return min(1.0, math.exp(_log_sum_exp(tail_logs)))


@dataclass(frozen=True)
class TimeWindowObservation:
    """Aggregated trial and anomaly counts inside one ordered time bucket."""

    bucket_id: str
    timestamp_order: int
    total_count: int
    anomaly_count: int

    def __post_init__(self) -> None:
        bid = _non_empty_str(self.bucket_id, "bucket_id")
        order = _int_value(self.timestamp_order, "timestamp_order")
        total = _int_value(self.total_count, "total_count", minimum=0)
        anomalies = _int_value(self.anomaly_count, "anomaly_count", minimum=0)
        if anomalies > total:
            raise ValueError(
                f"anomaly_count ({anomalies}) cannot exceed total_count ({total}) "
                f"in bucket {bid!r}"
            )
        object.__setattr__(self, "bucket_id", bid)
        object.__setattr__(self, "timestamp_order", order)
        object.__setattr__(self, "total_count", total)
        object.__setattr__(self, "anomaly_count", anomalies)


@dataclass(frozen=True)
class StepChangeAuditReport:
    """Changepoint audit report from exact Fisher / hypergeometric split scanning."""

    best_split_bucket_id: str | None
    before_total: int
    before_anomalies: int
    before_rate: float
    after_total: int
    after_anomalies: int
    after_rate: float
    rate_jump: float
    fisher_exact_p_value: float
    bonferroni_adjusted_p_value: float
    step_change_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_split_bucket_id": self.best_split_bucket_id,
            "before_total": self.before_total,
            "before_anomalies": self.before_anomalies,
            "before_rate": self.before_rate,
            "after_total": self.after_total,
            "after_anomalies": self.after_anomalies,
            "after_rate": self.after_rate,
            "rate_jump": self.rate_jump,
            "fisher_exact_p_value": self.fisher_exact_p_value,
            "bonferroni_adjusted_p_value": self.bonferroni_adjusted_p_value,
            "step_change_detected": self.step_change_detected,
        }


class TemporalStepChangeDetector:
    """Exact hypergeometric / Fisher changepoint detector with Bonferroni split correction."""

    def __init__(
        self,
        *,
        alpha: float = 0.01,
        two_sided: bool = False,
    ) -> None:
        a = _finite(alpha, "alpha")
        if not (0.0 < a < 1.0):
            raise ValueError(f"alpha must be in (0.0, 1.0), got {alpha!r}")
        if not isinstance(two_sided, bool):
            raise TypeError(f"two_sided must be bool, got {type(two_sided).__name__}")
        self.alpha = a
        self.two_sided = two_sided

    def detect(
        self,
        observations: Sequence[TimeWindowObservation],
    ) -> StepChangeAuditReport:
        """Scan all ``K - 1`` candidate splits across ordered time buckets for step changes."""
        seen_buckets: set[str] = set()
        for idx, obs in enumerate(observations):
            if not isinstance(obs, TimeWindowObservation):
                raise TypeError(
                    f"observations[{idx}] must be a TimeWindowObservation, "
                    f"got {type(obs).__name__}"
                )
            if obs.bucket_id in seen_buckets:
                raise ValueError(f"Duplicate bucket_id in observations: {obs.bucket_id!r}")
            seen_buckets.add(obs.bucket_id)

        ordered = sorted(observations, key=lambda o: (o.timestamp_order, o.bucket_id))
        k_buckets = len(ordered)

        if k_buckets < 2:
            total = ordered[0].total_count if ordered else 0
            anomalies = ordered[0].anomaly_count if ordered else 0
            rate = (anomalies / total) if total > 0 else 0.0
            return StepChangeAuditReport(
                best_split_bucket_id=None,
                before_total=total,
                before_anomalies=anomalies,
                before_rate=rate,
                after_total=0,
                after_anomalies=0,
                after_rate=0.0,
                rate_jump=0.0,
                fisher_exact_p_value=1.0,
                bonferroni_adjusted_p_value=1.0,
                step_change_detected=False,
            )

        grand_total = sum(o.total_count for o in ordered)
        grand_anomalies = sum(o.anomaly_count for o in ordered)
        num_splits = k_buckets - 1

        prefix_total = 0
        prefix_anomalies = 0

        best_key: tuple[float, float, int] | None = None
        best_tuple: tuple[str, int, int, float, int, int, float, float, float] | None = None

        for split_idx in range(1, k_buckets):
            prev_obs = ordered[split_idx - 1]
            prefix_total += prev_obs.total_count
            prefix_anomalies += prev_obs.anomaly_count

            after_total = grand_total - prefix_total
            after_anomalies = grand_anomalies - prefix_anomalies
            if prefix_total <= 0 or after_total <= 0:
                continue

            before_rate = prefix_anomalies / prefix_total
            after_rate = after_anomalies / after_total
            rate_jump = after_rate - before_rate
            p_val = _fisher_exact_p_value(
                prefix_total,
                prefix_anomalies,
                after_total,
                after_anomalies,
                two_sided=self.two_sided,
            )
            tie_jump = -abs(rate_jump) if self.two_sided else -rate_jump
            rank_key = (p_val, tie_jump, split_idx)
            if best_key is None or rank_key < best_key:
                best_key = rank_key
                best_tuple = (
                    ordered[split_idx].bucket_id,
                    prefix_total,
                    prefix_anomalies,
                    before_rate,
                    after_total,
                    after_anomalies,
                    after_rate,
                    rate_jump,
                    p_val,
                )

        if best_tuple is None:
            rate = (grand_anomalies / grand_total) if grand_total > 0 else 0.0
            return StepChangeAuditReport(
                best_split_bucket_id=None,
                before_total=grand_total,
                before_anomalies=grand_anomalies,
                before_rate=rate,
                after_total=0,
                after_anomalies=0,
                after_rate=0.0,
                rate_jump=0.0,
                fisher_exact_p_value=1.0,
                bonferroni_adjusted_p_value=1.0,
                step_change_detected=False,
            )

        (
            best_bucket_id,
            b_tot,
            b_anom,
            b_rate,
            a_tot,
            a_anom,
            a_rate,
            jump,
            p_val,
        ) = best_tuple

        bonferroni_p = min(1.0, p_val * num_splits)
        direction_ok = (abs(jump) > 0.0) if self.two_sided else (jump > 0.0)
        detected = (bonferroni_p < self.alpha) and direction_ok

        return StepChangeAuditReport(
            best_split_bucket_id=best_bucket_id,
            before_total=b_tot,
            before_anomalies=b_anom,
            before_rate=b_rate,
            after_total=a_tot,
            after_anomalies=a_anom,
            after_rate=a_rate,
            rate_jump=jump,
            fisher_exact_p_value=p_val,
            bonferroni_adjusted_p_value=bonferroni_p,
            step_change_detected=detected,
        )


def adjudicate_blind_consensus(
    session_id: str,
    question: str,
    r1_votes: Sequence[Round1ReviewerVote],
    r2_votes: Sequence[Round2ReviewerVote] | None = None,
    *,
    convergence_threshold: float = 0.66,
    min_quorum: int = 2,
    min_refutation_evidence_chars: int = 16,
) -> ConsensusVerdictReport:
    """Convenience wrapper around ``AnonymizedCrossExamArbiter.adjudicate``."""
    arbiter = AnonymizedCrossExamArbiter(
        convergence_threshold=convergence_threshold,
        min_quorum=min_quorum,
        min_refutation_evidence_chars=min_refutation_evidence_chars,
    )
    return arbiter.adjudicate(session_id, question, r1_votes, r2_votes)


def detect_temporal_step_change(
    observations: Sequence[TimeWindowObservation],
    *,
    alpha: float = 0.01,
    two_sided: bool = False,
) -> StepChangeAuditReport:
    """Convenience wrapper around ``TemporalStepChangeDetector.detect``."""
    detector = TemporalStepChangeDetector(alpha=alpha, two_sided=two_sided)
    return detector.detect(observations)
