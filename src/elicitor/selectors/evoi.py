"""Ask the question whose answer is expected to raise the top item's score most (SPEC Q31).

`eig` measures what a question removes from the uncertainty about the user; `evoi` measures what
the answer is worth to the recommendation. For a question q with outcomes a,

    EVOI(q) = sum_a P(a) * max_i S_i(belief | a)  -  max_i S_i(belief),

where S_i = sum_s E[w_s] E[m_s(i)] is the recommender's ranking score (SPEC Q30), P(a) is the
answer model's predictive distribution and `belief | a` is the belief after Bayes' rule with the
same model. A question changes one distribution of one slot (its values, or its importance
levels), and S_i is linear in that distribution, so the sum is exact, costs one pass over the
catalog per outcome, and is never negative.

Ties, and that includes the case where no single answer can change the top item, go to the
question with the larger analytic EIG, then to candidate order. With no importance levels in the
schema every weight is 1 and the same formula holds.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from elicitor.answer_model import AnswerModel
from elicitor.belief import Belief
from elicitor.questions import ALL_KINDS, IMPORTANCE, Question, candidates, outcomes
from elicitor.recommender import Recommender
from elicitor.selectors.eig import TIE

if TYPE_CHECKING:
    from elicitor.episode import Turn


class EVOISelector:
    name = "evoi"

    def __init__(self, recommender: Recommender, rho: float | Mapping[str, float] = 0.8) -> None:
        self.recommender = recommender
        self.model = AnswerModel(rho)

    def evoi(self, belief: Belief, question: Question, scores: Sequence[float]) -> float:
        """EVOI of one question, given `scores = recommender.scores(belief)`."""
        rec = self.recommender
        slot = belief.schema.slot(question.slot)
        rows = rec.item_rows(slot.name)
        weight = belief.expected_weight(slot.name)
        matches = rec.expected_matches(slot.name, belief.probs(slot.name))
        expected = 0.0
        for outcome, p in zip(
            outcomes(slot, question), self.model.predictive(belief, question), strict=True
        ):
            if p <= 0:
                continue
            posterior = self.model.posterior(belief, question, outcome)
            if question.kind == IMPORTANCE:
                # The slot's expected weight changes; its expected matches do not.
                assert slot.importance is not None
                new_weight = sum(
                    q * w for q, w in zip(posterior, slot.importance.weights, strict=True)
                )
                shift = [(new_weight - weight) * m for m in matches]
            else:
                new_matches = rec.expected_matches(slot.name, posterior)
                shift = [
                    weight * (new - old) for new, old in zip(new_matches, matches, strict=True)
                ]
            expected += p * max(s + shift[r] for s, r in zip(scores, rows, strict=True))
        # Clipped at 0: the difference can come out at -1e-16 from rounding.
        return max(0.0, expected - max(scores))

    def scores(
        self, belief: Belief, history: Sequence[Turn]
    ) -> list[tuple[Question, float, float]]:
        """(question, EVOI, analytic EIG) of every candidate not asked yet, in candidate order."""
        asked = {turn.question for turn in history}
        item_scores = self.recommender.scores(belief)
        return [
            (q, self.evoi(belief, q, item_scores), self.model.eig(belief, q))
            for slot in belief.schema.slots
            for q in candidates(slot, ALL_KINDS)
            if q not in asked
        ]

    def choose(
        self, belief: Belief, history: Sequence[Turn], rng: random.Random
    ) -> Question | None:
        best: tuple[Question, float, float] | None = None
        for q, value, gain in self.scores(belief, history):
            if (
                best is None
                or value > best[1] + TIE
                or (abs(value - best[1]) <= TIE and gain > best[2] + TIE)
            ):
                best = (q, value, gain)
        return best[0] if best else None
