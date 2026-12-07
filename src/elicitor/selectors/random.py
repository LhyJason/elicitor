"""Ask a uniformly random slot that has not been asked yet (in a schema with importance levels:
the value or the importance of a slot, whichever has not been asked)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import TYPE_CHECKING

from elicitor.belief import Belief
from elicitor.questions import Question
from elicitor.selectors import unasked_questions

if TYPE_CHECKING:
    from elicitor.episode import Turn


class RandomSelector:
    name = "random"

    def choose(
        self, belief: Belief, history: Sequence[Turn], rng: random.Random
    ) -> Question | None:
        remaining = unasked_questions(belief, history)
        return rng.choice(remaining) if remaining else None
