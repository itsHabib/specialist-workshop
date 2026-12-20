"""Counterexample-guided repair for policies over a declared finite cell space.

The edge evaluator freezes the fitted table and the guards that still change
its output. It never calls training code. As with rule_prover, declare every
split used by the policy and tier-0 checks, and use deterministic callbacks.
"""

from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import dataclass, field
import inspect
from itertools import product
import json
from typing import Any, Callable, Iterator, Mapping, Sequence
import zlib

from .rule_prover import (
    Cell, CellSpace, MonotoneSpec, PolicyProofCertificate,
    normalize_invariant_result, prove_policy,
)


MAX_EDGE_BYTES = 15_000
Policy = Callable[[Cell], str]
Invariant = Callable[[Cell, str], bool | tuple[bool, str]]


def _json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class VerifiedEdgePolicy:
    """A portable lookup table. Indices enumerate the product in axis order.

    The certificate binds the effective actions to their domain. As with the
    lock file, distribute its expected digest through a trusted channel.
    """

    cell_space: CellSpace
    base: tuple[int, ...]
    guards: tuple[tuple[int, int], ...]
    certificate: PolicyProofCertificate
    _actions: tuple[str, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        cert = self.certificate
        if (cert.verified is not True or cert.counterexamples or not cert.action_order
                or not all(v is True for v in (cert.totality_ok, cert.monotonicity_ok, cert.tier0_ok))):
            raise ValueError("a successful proof is required")
        base = tuple(self.base)
        guards = tuple(tuple(pair) for pair in self.guards)
        if len(base) != self.cell_space.cell_count:
            raise ValueError("base table length does not match cell space")

        def action(rank: int) -> str:
            if type(rank) is not int or not 0 <= rank < len(cert.action_order):
                raise ValueError("invalid action rank")
            return cert.action_order[rank]

        actions = [action(rank) for rank in base]
        previous = -1
        for index, rank in guards:
            if type(index) is not int or not previous < index < len(base):
                raise ValueError("guard indices must be ordered, unique and in bounds")
            if rank == base[index]:
                raise ValueError("redundant guard")
            actions[index] = action(rank)
            previous = index
        if not cert.matches(self.cell_space, actions):
            raise ValueError("policy does not match proof")
        # A matching table digest alone says nothing about the declared order.
        # Tier-0 callbacks are external and cannot be replayed from the table.
        recheck = prove_policy(
            lambda cell: actions[self.cell_space.index_of(cell)], self.cell_space,
            action_order=cert.action_order, monotone_specs=cert.monotone_specs,
        )
        if not (recheck.totality_ok and recheck.monotonicity_ok):
            raise ValueError("policy fails totality or monotonicity recheck")
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "guards", guards)
        object.__setattr__(self, "_actions", tuple(actions))
        self.to_dict()  # Enforce the size budget before handing out a policy.

    def evaluate(self, x: Mapping[str, Any]) -> str:
        return self._actions[self.cell_space.index_of(x)]

    __call__ = evaluate

    def to_dict(self) -> dict:
        data = {"space": self.cell_space.to_dict(), "certificate": self.certificate.to_dict(),
                "base": list(self.base), "guards": [list(pair) for pair in self.guards]}
        if len(_json(data)) < MAX_EDGE_BYTES:
            return data
        # For repetitive large products, compress parallel rank vectors. A
        # zero in the second vector means no override; ranks start at one.
        overrides = [0] * len(self.base)
        for index, rank in self.guards:
            overrides[index] = rank + 1
        raw = _json([data.pop("base"), overrides]).encode("ascii")
        del data["guards"]
        data["ranks_zlib"] = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
        if len(_json(data)) >= MAX_EDGE_BYTES:
            raise ValueError("edge policy exceeds the 15 KB budget")
        return data

    def to_json(self) -> str:
        return _json(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping, *, max_cells: int = 200_000) -> VerifiedEdgePolicy:
        if len(_json(payload)) >= MAX_EDGE_BYTES:
            raise ValueError("edge policy exceeds the 15 KB budget")
        space = CellSpace.from_dict(payload["space"], max_cells=max_cells)
        cert = PolicyProofCertificate.from_dict(payload["certificate"])
        if "ranks_zlib" in payload:
            if "base" in payload or "guards" in payload:
                raise ValueError("ambiguous rank encoding")
            limit = 8 + 2 * space.cell_count * (len(str(len(cert.action_order))) + 1)
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(base64.b64decode(payload["ranks_zlib"], validate=True), limit)
            except zlib.error as exc:
                raise ValueError("invalid rank encoding") from exc
            if not decoder.eof or decoder.unused_data:
                raise ValueError("invalid compressed length")
            base, overrides = json.loads(raw)
            if (len(overrides) != space.cell_count
                    or any(type(r) is not int or r < 0 for r in overrides)):
                raise ValueError("invalid guard vector")
            guards = tuple((i, r - 1) for i, r in enumerate(overrides) if r)
        else:
            base, guards = payload["base"], payload["guards"]
        return cls(space, tuple(base), tuple(guards), cert)

    @classmethod
    def from_json(cls, text: str, *, max_cells: int = 200_000) -> VerifiedEdgePolicy:
        return cls.from_dict(json.loads(text), max_cells=max_cells)


@dataclass(frozen=True)
class CEGISResult:
    """Failed attempts retain the proof and never expose an unverified policy."""

    policy: VerifiedEdgePolicy | None
    history: tuple[PolicyProofCertificate, ...]
    synthetic_records: tuple[dict, ...]

    @property
    def certificate(self) -> PolicyProofCertificate:
        return self.history[-1]

    @property
    def verified(self) -> bool:
        return self.certificate.verified

    @property
    def rounds(self) -> int:
        return len(self.history) - 1

    @property
    def edge_policy(self) -> VerifiedEdgePolicy | None:
        return self.policy


def _traversal(space: CellSpace, specs: Sequence[MonotoneSpec], *, reverse: bool = False
               ) -> Iterator[tuple[int, list[int]]]:
    """Visit each cell after all its less severe neighbors (or the reverse)."""
    directions = {s.feature: s.direction for s in specs}
    ranges = []
    steps = []
    stride = space.cell_count
    for i, axis in enumerate(space.axes):
        size = len(axis.values)
        stride //= size
        direction = directions.get(axis.name)
        descending = (direction == "non_increasing") != reverse
        offsets = range(0, size * stride, stride)
        if descending:
            offsets = offsets[::-1]
        ranges.append(offsets)
        if direction:
            steps.append((i, offsets.start, offsets.step))
    for offsets in product(*ranges):
        index = sum(offsets)
        yield index, [index - step for i, start, step in steps if offsets[i] != start]


def _repair_ranks(space: CellSpace, cert: PolicyProofCertificate, current: list[int],
                  invariant: Invariant | None, fallback: Policy | None) -> list[int] | None:
    """Propagate safety ceilings backward, then promote along every ordered axis.

    A guard may prohibit a promotion (e.g. a fixed action on the last cell).
    In that case its predecessors must respect the same upper bound. A missing
    feasible rank witnesses an incompatible set of constraints.
    """
    order = cert.action_order
    ceiling = [len(order) - 1] * len(current)
    repaired = current.copy()

    def allowed(x: Cell, rank: int) -> bool:
        return invariant is None or normalize_invariant_result(invariant(x.copy(), order[rank]))[0]

    if invariant is not None:
        for i, successors in _traversal(space, cert.monotone_specs, reverse=True):
            x = space.cell_at(i)
            cap = min((ceiling[j] for j in successors), default=ceiling[i])
            if fallback is not None and not allowed(x, current[i]):
                safe = fallback(x.copy())
                if safe not in order:
                    raise ValueError("tier0_safe_fallback returned an undeclared action")
                cap = repaired[i] = order.index(safe)
                if not allowed(x, cap) or any(cap > ceiling[j] for j in successors):
                    return None
            else:
                while cap >= 0 and not allowed(x, cap):
                    cap -= 1
                if cap < 0:
                    return None
            ceiling[i] = cap

    for i, predecessors in _traversal(space, cert.monotone_specs):
        lower = max((repaired[j] for j in predecessors), default=0)
        rank = min(max(lower, repaired[i]), ceiling[i])
        if invariant is not None:
            x = space.cell_at(i)
            while rank <= ceiling[i] and not allowed(x, rank):
                rank += 1
            if rank > ceiling[i]:
                raise ValueError("inconsistent tier-0 verdicts")
        repaired[i] = rank
    return repaired


def _trainer(candidate: Any) -> Callable | None:
    """Disambiguate one-argument callbacks without a speculative training run."""
    fit = getattr(candidate, "fit", None)
    if callable(fit):
        return fit
    if not callable(candidate):
        raise TypeError("expected a policy or a trainer")
    try:
        first = next(iter(inspect.signature(candidate).parameters), None)
    except (TypeError, ValueError):
        first = None
    if getattr(candidate, "__name__", "") == "fit" or first in {"records", "train_records"}:
        return candidate
    return None


def cegis_repair_policy(
    base_learner_or_policy: Any,
    train_records: Sequence,
    cell_space: CellSpace,
    *,
    action_order: Sequence[str],
    monotone_specs: Sequence[MonotoneSpec] = (),
    tier0_invariant: Invariant | None = None,
    tier0_safe_fallback: Policy | None = None,
    max_rounds: int = 25,
) -> CEGISResult:
    """Prove the initial candidate and re-prove after at most max_rounds repairs.

    Pass a policy taking one cell, a learner exposing fit(records), or a
    function named fit or taking records or train_records as the first
    parameter. Trainers receive copies of the original
    records and synthetic {"features": cell, "action": label, "synthetic": True}
    records. An explicit fit method removes ambiguity between unary callbacks.
    If no fallback is supplied, choose a permitted rank during propagation.
    """
    if type(max_rounds) is not int or max_rounds < 0:
        raise ValueError("max_rounds must be a nonnegative integer")
    if isinstance(action_order, (str, bytes)) or not action_order:
        raise ValueError("expected a nonempty action order")
    order, specs = tuple(action_order), tuple(monotone_specs)
    fit = _trainer(base_learner_or_policy)
    synthetic = []
    guards: dict[int, int] = {}

    def prove(fn: Policy) -> PolicyProofCertificate:
        return prove_policy(fn, cell_space, action_order=order, monotone_specs=specs,
                            tier0_invariant=tier0_invariant)

    def fit_and_prove() -> tuple[PolicyProofCertificate, list[int]]:
        policy = base_learner_or_policy
        if fit is not None:
            policy = fit(deepcopy([*train_records, *synthetic]))
            if not callable(policy):
                raise TypeError("fit(records) must return a callable policy")
        actions = []

        def observe(x: Cell) -> str:
            action = policy(x)
            actions.append(action)
            return action

        # Freeze the exact outputs seen by the prover, without calling the
        # model again during export or shipping the model's Python callbacks.
        cert = prove(observe)
        ranks = {name: rank for rank, name in enumerate(order)}
        return cert, [ranks[a] for a in actions] if cert.totality_ok else []

    cert, base = fit_and_prove()
    history = [cert]
    current = base
    for _ in range(max_rounds):
        if cert.verified or not cert.totality_ok:
            break
        repaired = _repair_ranks(cell_space, cert, current, tier0_invariant, tier0_safe_fallback)
        if repaired is None or repaired == current:
            break
        for i, rank in enumerate(repaired):
            if rank != current[i]:
                guards[i] = rank
                synthetic.append({"features": cell_space.cell_at(i), "action": order[rank],
                                  "synthetic": True})
        if fit is not None:
            cert, base = fit_and_prove()
            # A refit can resolve an inversion by changing the other endpoint.
            # Discard obsolete overrides when the new model proves on its own.
            if cert.verified or not cert.totality_ok:
                current = base
                history.append(cert)
                break
        current = base.copy()
        for i, rank in guards.items():
            current[i] = rank
        cert = prove(lambda x: order[current[cell_space.index_of(x)]])
        history.append(cert)

    edge = None
    if cert.verified:
        changes = tuple((i, rank) for i, rank in enumerate(current) if rank != base[i])
        edge = VerifiedEdgePolicy(cell_space, tuple(base), changes, cert)
    return CEGISResult(edge, tuple(history), tuple(synthetic))
