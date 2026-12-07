"""LLM simulator: role-play from the persona (SPEC §9, Decision Q11 A).

The prompt holds the full profile, so an answer can leak unasked slots; that is measured, not
prevented. The LLM seed comes from the answer generator of the episode, so arms that ask the
same question get the same answer (common random numbers). A reply that never validates becomes
an empty answer, which the updaters read as no information.

In a schema with an `[importance]` table (SPEC Q33) each profile line on a slot with a level says
how much it matters, and an importance question is put to the persona as a question about how
much the topic matters. No prompt file is involved: both go through the existing placeholders.
"""

from __future__ import annotations

import random
import tomllib
from pathlib import Path

from elicitor.llm import LLMClient, LLMParseError
from elicitor.personas import Persona
from elicitor.questions import IMPORTANCE, Question
from elicitor.schema import Schema, Slot


def matters(slot: Slot, level: str) -> str:
    """The note on a profile line about how much the slot matters (SPEC Q33)."""
    assert slot.importance is not None
    return f" (how much it matters: {slot.importance.level(level).label})"


def importance_topic(slot: Slot) -> str:
    """What an importance question is about, as the simulator and `imagine` are told."""
    return f"how much {slot.topic} matters to you"


def profile_lines(schema: Schema, persona: Persona) -> str:
    levels = persona.importance or {}
    lines = []
    for slot in schema.slots:
        line = f"- {slot.description.rstrip('.')}: {slot.value(persona.truth[slot.name]).label}"
        if slot.importance is not None and slot.name in levels:
            line += matters(slot, levels[slot.name])
        lines.append(line)
    return "\n".join(lines)


def load_styles(path: str | Path) -> dict[str, str]:
    with open(path, "rb") as f:
        return {k: str(v) for k, v in tomllib.load(f).items()}


class LLMSimulator:
    name = "llm"

    def __init__(self, schema: Schema, client: LLMClient, styles: dict[str, str]):
        self.schema = schema
        self.client = client
        self.styles = styles

    def respond(self, question: Question, text: str, persona: Persona, rng: random.Random) -> str:
        slot = self.schema.slot(question.slot)
        if question.kind == IMPORTANCE and slot.importance is None:
            raise ValueError("the schema has no [importance] table to ask about")
        topic = slot.description.rstrip(".")
        context = {
            "slot": slot,
            "q": question,  # for the mock only; the prompt sees the question as asked
            "topic": importance_topic(slot) if question.kind == IMPORTANCE else topic,
            "persona": persona,
            "profile": profile_lines(self.schema, persona),
            "backstory": f"Background: {persona.backstory}\n" if persona.backstory else "",
            "style_guide": self.styles[persona.style],
            "question": text,
        }
        try:
            reply = self.client.call("simulate", context, seed=rng.getrandbits(31))
        except LLMParseError:
            return ""
        return reply.answer.strip()  # type: ignore[attr-defined]
