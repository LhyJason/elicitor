"""Rule oracle (SPEC Decision Q11 B): answers from ground truth with known noise.

The answer is an outcome drawn from the answer model of SPEC §7: with probability rho the
noise-free outcome for the persona's true value, otherwise one drawn uniformly from all of the
question's outcomes (for an open question: all of the slot's values). This is exactly the model
the rule updater and the analytic EIG assume, so rho can be swept with a known ground truth.
rho may differ by question type. The answer style is ignored here; styles matter only for the
LLM simulator (M2).

An importance question (SPEC Q29) is answered the same way from the persona's importance level;
on a slot where the persona has no preference, and so no level, the noise-free answer is the
lowest level. With `volunteer` above 0, an answer to a value question also states the true
level with that probability.
"""

from __future__ import annotations

import random
from collections.abc import Mapping

from elicitor.answer_model import AnswerModel
from elicitor.personas import Persona
from elicitor.questions import CHOICE, IMPORTANCE, OPEN, OTHER, YES, Question
from elicitor.schema import NO_PREFERENCE, ORDINAL, Level, Schema, Slot


def render_answer(slot: Slot, value: str) -> str:
    """The oracle's answer to an open question when it names `value`."""
    label = slot.value(value).label
    if value == NO_PREFERENCE:
        return f"I have {label} there."
    if slot.kind == ORDINAL:
        return f"Ideally {label}."
    return f"I'd like {label}."


def render_outcome(slot: Slot, question: Question, outcome: str) -> str:
    if question.kind == OPEN:
        return render_answer(slot, outcome)
    if question.kind == CHOICE:
        if outcome == OTHER:
            return "None of those, really."
        return f"I'd pick {slot.value(outcome).label}."
    return "Yes, that would suit me." if outcome == YES else "No, not really."


def render_level(level: Level) -> str:
    """The oracle's sentence about how much a slot matters."""
    return f"That is {level.label} for me."


class OracleSimulator:
    name = "oracle"

    def __init__(
        self, schema: Schema, rho: float | Mapping[str, float] = 1.0, volunteer: float = 0.0
    ):
        if not 0 <= volunteer <= 1:
            raise ValueError("volunteer must be in [0, 1]")
        self.schema = schema
        self.model = AnswerModel(rho)
        self.volunteer = volunteer

    def respond(self, question: Question, text: str, persona: Persona, rng: random.Random) -> str:
        slot = self.schema.slot(question.slot)
        own = (persona.importance or {}).get(slot.name)  # None: no level on this slot
        if question.kind == IMPORTANCE:
            if slot.importance is None:
                raise ValueError("the schema has no [importance] table to ask about")
            level = own if own is not None else slot.importance.level_names[0]
            outcome = self.model.sample(slot, question, level, rng)
            return render_level(slot.importance.level(outcome))
        outcome = self.model.sample(slot, question, persona.truth[slot.name], rng)
        answer = render_outcome(slot, question, outcome)
        # The extra number is drawn only when it can matter, so at volunteer = 0 the answers
        # use the random numbers they always did.
        can_volunteer = self.volunteer > 0 and slot.importance is not None and own is not None
        if can_volunteer and rng.random() < self.volunteer:
            answer += " " + render_level(slot.importance.level(own))
        return answer
