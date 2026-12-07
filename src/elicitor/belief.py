"""Factorized belief: one categorical distribution per slot (SPEC §5, Decision Q5 A).

Entropies are in bits. A `Belief` is immutable; `update` returns a new one.

In a schema with an `[importance]` table every slot has a second, independent distribution over
the importance levels (SPEC Q28). Without the table there is none and every weight is 1.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from elicitor.schema import Schema


def entropy(probs: Sequence[float]) -> float:
    """Shannon entropy in bits; 0 log 0 is taken as 0."""
    return -sum(p * math.log2(p) for p in probs if p > 0)


def normalize(weights: Sequence[float]) -> tuple[float, ...]:
    total = sum(weights)
    if not total > 0:
        raise ValueError("weights must have a positive sum")
    return tuple(w / total for w in weights)


class Belief:
    def __init__(
        self,
        schema: Schema,
        probs: Mapping[str, Sequence[float]],
        importance: Mapping[str, Sequence[float]] | None = None,
    ):
        if set(probs) != set(schema.slot_names):
            raise ValueError("belief must cover exactly the schema's slots")
        self.schema = schema
        self._probs: dict[str, tuple[float, ...]] = {}
        for slot in schema.slots:
            p = probs[slot.name]
            if len(p) != len(slot.values) or any(x < 0 for x in p):
                raise ValueError(f"slot {slot.name}: bad probability vector")
            self._probs[slot.name] = normalize(p)
        self._importance: dict[str, tuple[float, ...]] = {}
        if schema.importance is None:
            if importance is not None:
                raise ValueError("the schema has no importance levels")
            return
        for slot in schema.slots:
            assert slot.importance is not None
            # Left out, a slot's level distribution is its prior.
            p = slot.importance.prior if importance is None else importance[slot.name]
            if len(p) != len(slot.importance.levels) or any(x < 0 for x in p):
                raise ValueError(f"slot {slot.name}: bad importance vector")
            self._importance[slot.name] = normalize(p)

    @classmethod
    def prior(cls, schema: Schema) -> Belief:
        return cls(schema, {s.name: s.prior for s in schema.slots})

    @property
    def has_importance(self) -> bool:
        return self.schema.importance is not None

    def importance_probs(self, slot: str) -> tuple[float, ...]:
        """P(level) of one slot, in the order of the schema's levels."""
        return self._importance[slot]

    def importance_prob(self, slot: str, level: str) -> float:
        assert self.schema.importance is not None
        return self._importance[slot][self.schema.importance.index(level)]

    def importance_entropy(self, slot: str) -> float:
        return entropy(self._importance[slot])

    def expected_weight(self, slot: str) -> float:
        """E[w] of one slot; 1 when the schema has no levels."""
        if self.schema.importance is None:
            return 1.0
        weights = self.schema.importance.weights
        return sum(p * w for p, w in zip(self._importance[slot], weights, strict=True))

    def update_importance(self, slot: str, likelihood: Sequence[float]) -> Belief:
        """Bayes rule on one slot's level distribution."""
        prior = self._importance[slot]
        if len(likelihood) != len(prior) or any(x < 0 for x in likelihood):
            raise ValueError(f"slot {slot}: bad importance likelihood vector")
        posterior = [p * lik for p, lik in zip(prior, likelihood, strict=True)]
        if not sum(posterior) > 0:
            raise ValueError(f"slot {slot}: likelihood rules out every level with prior mass")
        importance = dict(self._importance)
        importance[slot] = tuple(posterior)
        return Belief(self.schema, self._probs, importance)

    def probs(self, slot: str) -> tuple[float, ...]:
        return self._probs[slot]

    def prob(self, slot: str, value: str) -> float:
        return self._probs[slot][self.schema.slot(slot).index(value)]

    def entropy(self, slot: str) -> float:
        return entropy(self._probs[slot])

    def max_prob(self, slot: str) -> float:
        return max(self._probs[slot])

    def map_value(self, slot: str) -> str:
        """Most probable value; ties go to the value listed first in the schema."""
        p = self._probs[slot]
        return self.schema.slot(slot).value_names[p.index(max(p))]

    def is_confident(self, tau: float) -> bool:
        """True when every slot puts at least `tau` on its most probable value (SPEC Q8), and,
        in a schema with importance levels, on its most probable level too (SPEC Q28)."""
        return all(max(p) >= tau for p in self._probs.values()) and all(
            max(p) >= tau for p in self._importance.values()
        )

    def update(self, slot: str, likelihood: Sequence[float]) -> Belief:
        """Bayes rule on one slot: posterior is proportional to prior times likelihood."""
        prior = self._probs[slot]
        if len(likelihood) != len(prior) or any(x < 0 for x in likelihood):
            raise ValueError(f"slot {slot}: bad likelihood vector")
        posterior = [p * lik for p, lik in zip(prior, likelihood, strict=True)]
        if not sum(posterior) > 0:
            raise ValueError(f"slot {slot}: likelihood rules out every value with prior mass")
        probs = dict(self._probs)
        probs[slot] = posterior
        return Belief(self.schema, probs, self._importance or None)

    def importance_dict(self, digits: int = 6) -> dict[str, dict[str, float]]:
        """The level distributions, like `to_dict`; empty when the schema has no levels."""
        if self.schema.importance is None:
            return {}
        names = self.schema.importance.level_names
        return {
            s.name: {
                n: round(p, digits) for n, p in zip(names, self._importance[s.name], strict=True)
            }
            for s in self.schema.slots
        }

    def to_dict(self, digits: int = 6) -> dict[str, dict[str, float]]:
        return {
            s.name: {
                v: round(p, digits) for v, p in zip(s.value_names, self._probs[s.name], strict=True)
            }
            for s in self.schema.slots
        }
