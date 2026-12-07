"""Ask the unasked slot whose belief has the largest entropy (in a schema with importance levels
the level distributions of the slots compete too)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TYPE_CHECKING

from elicitor.belief import Belief
from elicitor.questions import Question
from elicitor.selectors import asked_entropy, unasked_questions

if TYPE_CHECKING:
    from elicitor.episode import Turn


class MaxEntropySelector:
    name = "max_entropy"

    def choose(
        self, belief: Belief, history: Sequence[Turn], rng: random.Random
    ) -> Question | None:
        remaining = unasked_questions(belief, history)
        if not remaining:
            return None
        # max() keeps the first of equal entropies, so ties go to schema order.
        return max(remaining, key=lambda q: asked_entropy(belief, q))
