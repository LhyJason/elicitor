"""Mock replies, one deterministic function per role (SPEC §14, M2 details).

Each function reads the role's structured context (not the prompt) and returns a valid output
object; the mock provider serializes it to JSON so the client parses it like a server reply.
The mock is meant to behave plausibly, not well: it lets the full pipeline run in CI.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from elicitor.answer_model import AnswerModel
from elicitor.llm.roles import (
    SCORE_MAX,
    BackstoryReply,
    JudgeReply,
    PairReply,
    PhraseReply,
    PlanReply,
    SimulateReply,
    importance_model,
    update_model,
)
from elicitor.questions import IMPORTANCE, Question, noise_free_outcome
from elicitor.schema import Slot
from elicitor.simulator.oracle import render_level, render_outcome
from elicitor.updaters.rule import find_levels, parse_outcomes

MOCK_RHO = 0.8  # how often the mock simulator names the true value
# How often the mock simulator, in a schema with importance levels, ends an answer to a value
# question with a sentence about its level (SPEC Q33).
MOCK_VOLUNTEER = 0.25

_STYLE_WRAP = {
    "direct": "{answer}",
    "vague": "Hmm, hard to say. Maybe {answer_lc} I'm not sure yet.",
    "rambling": (
        "Funny you ask, I was talking about trips with a friend last week and we went back and "
        "forth for ages. In the end, {answer_lc} Though I can always change my mind."
    ),
    "indifferent": "Not something I think about much. {answer}",
}


def mock_update(ctx: Mapping[str, Any], rng: random.Random) -> BaseModel:
    """Keyword scores: a value whose outcome the answer gives 9, one it rules out 1, the rest 2
    (or 5 when nothing matched). Outcomes are read as the rule updater reads them."""
    slot = ctx["slot"]
    question = ctx["q"]
    answer = ctx["answer"]
    positive, negated, _ = parse_outcomes(slot, question, answer)
    scores = {}
    for value in slot.value_names:
        outcome = noise_free_outcome(question, value)
        if outcome in positive:
            scores[value] = 9
        elif outcome in negated:
            scores[value] = 1
        else:
            scores[value] = 2 if positive else 5
    evidence = answer[:80] if positive or negated else ""
    return update_model(slot).model_validate({"evidence": evidence, "scores": scores})


def mock_update_importance(ctx: Mapping[str, Any], rng: random.Random) -> BaseModel:
    """Level keywords, scored like `mock_update` scores values (SPEC Q33)."""
    slot = ctx["slot"]
    positive, negated = find_levels(slot.importance, ctx["answer"])
    scores = {}
    for level in slot.importance.level_names:
        if level in positive:
            scores[level] = 9
        elif level in negated:
            scores[level] = 1
        else:
            scores[level] = 2 if positive else 5
    evidence = ctx["answer"][:80] if positive or negated else ""
    return importance_model(slot).model_validate({"evidence": evidence, "scores": scores})


def _level_answer(slot: Slot, question: Question, level: str | None, rng: random.Random) -> str:
    """An answer to an importance question, like the oracle's: the lowest level stands in for a
    slot without one."""
    assert slot.importance is not None
    own = level if level is not None else slot.importance.level_names[0]
    outcome = AnswerModel(MOCK_RHO).sample(slot, question, own, rng)
    return render_level(slot.importance.level(outcome))


def _volunteer(slot: Slot, level: str | None, answer: str, rng: random.Random) -> str:
    """In a weighted schema, sometimes add the level to an answer to a value question. Nothing
    is drawn otherwise, so answers in a schema without levels are unchanged."""
    if slot.importance is None or level is None:
        return answer
    if rng.random() < MOCK_VOLUNTEER:
        return f"{answer} {render_level(slot.importance.level(level))}"
    return answer


def mock_phrase(ctx: Mapping[str, Any], rng: random.Random) -> BaseModel:
    template = ctx["template"]
    return PhraseReply(question=f"Quick question: {template[0].lower()}{template[1:]}")


def mock_simulate(ctx: Mapping[str, Any], rng: random.Random) -> BaseModel:
    slot = ctx["slot"]
    question = ctx["q"]
    persona = ctx["persona"]
    level = (persona.importance or {}).get(slot.name)
    if question.kind == IMPORTANCE:
        answer = _level_answer(slot, question, level, rng)
    else:
        outcome = AnswerModel(MOCK_RHO).sample(slot, question, persona.truth[slot.name], rng)
        answer = _volunteer(slot, level, render_outcome(slot, question, outcome), rng)
    wrap = _STYLE_WRAP.get(persona.style, "{answer}")
    keep_case = answer.split()[0] in ("I", "I'd")
    answer_lc = answer if keep_case else answer[0].lower() + answer[1:]
    text = wrap.format(answer=answer, answer_lc=answer_lc)
    return SimulateReply(answer=text)


def mock_imagine(ctx: Mapping[str, Any], rng: random.Random) -> BaseModel:
    """The imagined user answers like the oracle, with the value it was given (rho = 0.8), and
    in a weighted schema with the level it was given, like `mock_simulate` (SPEC Q34)."""
    slot = ctx["slot"]
    question = ctx["q"]
    level = ctx.get("level")
    if question.kind == IMPORTANCE:
        return SimulateReply(answer=_level_answer(slot, question, level, rng))
    outcome = AnswerModel(MOCK_RHO).sample(slot, question, ctx["value"], rng)
    answer = _volunteer(slot, level, render_outcome(slot, question, outcome), rng)
    return SimulateReply(answer=answer)


_JOBS = ("a nurse", "an accountant", "a school teacher", "a software developer", "an electrician")
_HOBBIES = ("reading", "chess", "gardening", "knitting", "baking bread")


def mock_backstory(ctx: Mapping[str, Any], rng: random.Random) -> BaseModel:
    return BackstoryReply(
        backstory=f"You are {ctx['age']} and work as {rng.choice(_JOBS)}. "
        f"In the evenings you enjoy {rng.choice(_HOBBIES)}."
    )


# Judge study (SPEC Q10, M7): the mock judges know the true utility, which the judge study puts
# in the context for them (`utility`, `utility_first`, `utility_second`; not strings, so they
# never reach a prompt).


def mock_plan(ctx: Mapping[str, Any], rng: random.Random) -> BaseModel:
    return PlanReply(plan="Here is a trip for you: " + "; ".join(ctx["labels"]) + ".")


def mock_judge(ctx: Mapping[str, Any], rng: random.Random) -> BaseModel:
    return JudgeReply(reason="mock", score=round(SCORE_MAX * ctx["utility"]))


def mock_pair(ctx: Mapping[str, Any], rng: random.Random) -> BaseModel:
    first, second = ctx["utility_first"], ctx["utility_second"]
    choice = "equal" if abs(first - second) < 1e-9 else "first" if first > second else "second"
    return PairReply(reason="mock", choice=choice)
