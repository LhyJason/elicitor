"""The answer model behind the oracle, the rule updater and the analytic EIG (SPEC §7, Q7 A).

A user with true value v gives the noise-free outcome f_q(v) with probability rho, otherwise an
outcome drawn uniformly from all of the question's outcomes (possibly f_q(v) again):

    P(w | v) = rho * [w == f_q(v)] + (1 - rho) / m,    m = number of outcomes.

rho may differ by question type. EIG(q) = H(A) - H(A | V), in bits, with P(A) the belief's
predictive distribution of the outcome.

For an importance question (SPEC Q29) the same holds with the user's importance level in place
of the true value and the slot's level distribution in place of its value distribution.
"""

from __future__ import annotations

import random
from collections.abc import Mapping

from elicitor.belief import Belief, entropy
from elicitor.questions import (
    IMPORTANCE,
    KINDS,
    OPEN,
    Question,
    noise_free_outcome,
    outcomes,
    states,
)
from elicitor.schema import Slot


def parse_rho(rho: float | Mapping[str, float]) -> dict[str, float]:
    """One rho for every question type, or a table with exactly one entry per value type.

    A table may also have an `importance` entry; without one, importance questions use the
    `open` entry (SPEC Q29; `AnswerModel.rho_of`)."""
    if isinstance(rho, Mapping):
        if set(rho) - {IMPORTANCE} != set(KINDS):
            raise ValueError(f"a rho table needs exactly the keys {list(KINDS)}")
        table = {k: float(v) for k, v in rho.items()}
    else:
        table = dict.fromkeys(KINDS, float(rho))
    if any(not 0 <= r <= 1 for r in table.values()):
        raise ValueError("rho must be in [0, 1]")
    return table


def variable(belief: Belief, slot: Slot, question: Question) -> tuple[tuple[str, ...], tuple]:
    """The names and probabilities of what the question asks about: the slot's values, or its
    importance levels for an importance question."""
    if question.kind == IMPORTANCE:
        return states(slot, question), belief.importance_probs(slot.name)
    return slot.value_names, belief.probs(slot.name)


class AnswerModel:
    def __init__(self, rho: float | Mapping[str, float] = 0.8):
        self.rho = parse_rho(rho)

    def rho_of(self, kind: str) -> float:
        """rho of one question type; importance questions default to the open entry."""
        return self.rho.get(kind, self.rho[OPEN])

    def outcome_probs(self, slot: Slot, question: Question, value: str) -> list[float]:
        """P(outcome | true value), in the order of `outcomes(slot, question)`."""
        names = outcomes(slot, question)
        rho = self.rho_of(question.kind)
        base = (1 - rho) / len(names)
        truthful = noise_free_outcome(question, value)
        return [base + rho * (w == truthful) for w in names]

    def sample(self, slot: Slot, question: Question, value: str, rng: random.Random) -> str:
        # For open questions this draws exactly as the M1 oracle did, so M1 runs are unchanged.
        if rng.random() >= self.rho_of(question.kind):
            return rng.choice(outcomes(slot, question))
        return noise_free_outcome(question, value)

    def eps(self, slot: Slot, question: Question) -> float:
        """P(outcome w | v with f(v) != w) / P(outcome w | v with f(v) == w); 1 when rho = 0."""
        rho = self.rho_of(question.kind)
        m = len(outcomes(slot, question))
        return (1 - rho) / (m * rho + 1 - rho)

    def predictive(self, belief: Belief, question: Question) -> list[float]:
        """P(outcome) under the belief, in the order of `outcomes(slot, question)`."""
        slot = belief.schema.slot(question.slot)
        names = outcomes(slot, question)
        rho = self.rho_of(question.kind)
        probs = [(1 - rho) / len(names)] * len(names)
        index = {w: i for i, w in enumerate(names)}
        for value, p in zip(*variable(belief, slot, question), strict=True):
            probs[index[noise_free_outcome(question, value)]] += rho * p
        return probs

    def posterior(self, belief: Belief, question: Question, outcome: str) -> tuple[float, ...]:
        """The asked distribution (values, or levels) after Bayes' rule on one outcome."""
        slot = belief.schema.slot(question.slot)
        names = outcomes(slot, question)
        rho = self.rho_of(question.kind)
        base = (1 - rho) / len(names)
        values, probs = variable(belief, slot, question)
        joint = [
            p * (base + rho * (noise_free_outcome(question, v) == outcome))
            for v, p in zip(values, probs, strict=True)
        ]
        total = sum(joint)
        return tuple(x / total for x in joint) if total > 0 else tuple(probs)

    def eig(self, belief: Belief, question: Question) -> float:
        """Expected information gain in bits: H(A) - H(A | V)."""
        slot = belief.schema.slot(question.slot)
        conditional = sum(
            p * entropy(self.outcome_probs(slot, question, value))
            for value, p in zip(*variable(belief, slot, question), strict=True)
            if p > 0
        )
        # Clipped at 0: H(A) - H(A | V) can come out at -1e-16 from rounding.
        return max(0.0, entropy(self.predictive(belief, question)) - conditional)
