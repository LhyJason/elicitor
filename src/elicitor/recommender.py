"""Rank catalog items by expected utility under the belief (SPEC §10, Decision Q10 B).

True utility of an item for a user is the mean over slots of a match score in [0, 1]:
categorical slots score 1 when the item has the user's value or the user has no preference,
else 0; ordinal slots score 1 - |item bin - user bin| / (bins - 1). Because the belief is
factorized, the expected utility of an item is the same mean with each slot's match score
averaged over that slot's belief.

In a schema with an `[importance]` table (SPEC Q28, Q30) the true utility is the weighted mean
sum_s w_s m_s / sum_s w_s over the slots on which the user has a preference, and items are ranked
by the score sum_s E[w_s] E[m_s]. Without the table every weight is 1 and nothing changes.
"""

from __future__ import annotations

from collections.abc import Sequence

from elicitor.belief import Belief
from elicitor.catalog import Item
from elicitor.personas import true_weights
from elicitor.schema import AT_MOST, NO_PREFERENCE, ORDINAL, Schema, Slot

_DIGITS = 12  # expected utilities are compared at this many decimals when ranking


def match(slot: Slot, item_value: str, true_value: str) -> float:
    if slot.kind == ORDINAL:
        distance = abs(slot.index(item_value) - slot.index(true_value))
        return 1 - distance / (len(slot.values) - 1)
    return float(item_value == true_value or true_value == NO_PREFERENCE)


def utility(
    schema: Schema,
    attrs: dict[str, str],
    truth: dict[str, str],
    importance: dict[str, str] | None = None,
) -> float:
    if schema.importance is None:
        return sum(match(s, attrs[s.name], truth[s.name]) for s in schema.slots) / len(schema.slots)
    weights = true_weights(schema, truth, importance)
    total = sum(weights.values())
    if not total > 0:
        return 1.0  # the user has no preference on any slot: every item is as good
    matched = sum(weights[s.name] * match(s, attrs[s.name], truth[s.name]) for s in schema.slots)
    return matched / total


def violations(schema: Schema, attrs: dict[str, str], truth: dict[str, str]) -> int:
    """Constraint slots (the ordinal ones) the item breaks (SPEC §3, §12)."""
    count = 0
    for slot in schema.slots:
        if slot.kind != ORDINAL:
            continue
        item, user = slot.index(attrs[slot.name]), slot.index(truth[slot.name])
        count += item > user if slot.constraint == AT_MOST else item != user
    return count


class Recommender:
    def __init__(self, schema: Schema, catalog: Sequence[Item]):
        if not catalog:
            raise ValueError("the catalog is empty")
        self.schema = schema
        self.catalog = list(catalog)
        # Per slot: one row per concrete item value, holding its match score against each
        # possible true value; and the row index of every item, in catalog order.
        self._match = {
            s.name: [[match(s, iv, tv) for tv in s.value_names] for iv in s.concrete_values]
            for s in schema.slots
        }
        self._rows = {
            s.name: [s.concrete_values.index(item.attrs[s.name]) for item in self.catalog]
            for s in schema.slots
        }
        self._true_utilities: dict[tuple[str | None, ...], list[float]] = {}

    def expected_matches(self, slot: str, probs: Sequence[float]) -> list[float]:
        """Expected match score of each concrete item value of a slot under `probs`."""
        return [sum(p * m for p, m in zip(probs, row, strict=True)) for row in self._match[slot]]

    def item_rows(self, slot: str) -> list[int]:
        """For every item, in catalog order, the index of its value among the slot's concrete
        values (the rows of `expected_matches`)."""
        return self._rows[slot]

    def scores(self, belief: Belief) -> list[float]:
        """The ranking score of every item, sum_s E[w_s] E[m_s], in catalog order (SPEC Q30).
        Not normalized; with no importance levels every E[w_s] is 1."""
        total = [0.0] * len(self.catalog)
        for slot in self.schema.slots:
            weight = belief.expected_weight(slot.name)
            expected = self.expected_matches(slot.name, belief.probs(slot.name))
            total = [
                t + weight * expected[r] for t, r in zip(total, self._rows[slot.name], strict=True)
            ]
        return total

    def expected_utilities(self, belief: Belief) -> list[float]:
        """Expected utility of every item, in catalog order.

        With importance levels: the score of `scores` divided by sum_s E[w_s], which is the same
        for every item. That lies in [0, 1] and ranks like the score, but it is a plug-in value,
        not the expectation of the normalized utility (SPEC Q30)."""
        if self.schema.importance is not None:
            norm = sum(belief.expected_weight(s.name) for s in self.schema.slots)
            return [t / norm for t in self.scores(belief)]
        total = [0.0] * len(self.catalog)
        for slot in self.schema.slots:
            probs = belief.probs(slot.name)
            # Expected match of each item value under this slot's belief, then one lookup per item.
            expected = [
                sum(p * m for p, m in zip(probs, row, strict=True))
                for row in self._match[slot.name]
            ]
            total = [t + expected[r] for t, r in zip(total, self._rows[slot.name], strict=True)]
        n = len(self.schema.slots)
        return [t / n for t in total]

    def rank(self, belief: Belief) -> list[int]:
        """Item indices, best expected utility first; ties keep catalog order.

        Many items tie exactly in theory but differ by ~1e-16 in floating point, depending on
        summation order; rounding first lets catalog order, not rounding noise, break those ties.
        """
        eu = [round(x, _DIGITS) for x in self.expected_utilities(belief)]
        return sorted(range(len(self.catalog)), key=lambda i: -eu[i])

    def true_utilities(
        self, truth: dict[str, str], importance: dict[str, str] | None = None
    ) -> list[float]:
        """True utility of every item for one user, in catalog order (cached per user)."""
        key: tuple[str | None, ...] = tuple(truth[name] for name in self.schema.slot_names)
        if self.schema.importance is not None:
            key += tuple((importance or {}).get(name) for name in self.schema.slot_names)
        if key not in self._true_utilities:
            self._true_utilities[key] = [
                utility(self.schema, item.attrs, truth, importance) for item in self.catalog
            ]
        return self._true_utilities[key]
