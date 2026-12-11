"""Question selection policies (SPEC §7).

A selector looks at the current belief and the turns so far and returns the next question, or
None when it has nothing left to ask. `fixed`, `random` and `max_entropy` ask open questions and
never ask a slot twice; re-asking only pays off with noisy answers, which the EIG selectors model
explicitly (they never repeat a question, but may ask another one on the same slot).

In a schema with an `[importance]` table (SPEC Q29) every slot has two things to ask about, its
value and its importance level. `fixed`, `random` and `max_entropy` ask each of them once
(`unasked_questions`), and the EIG selectors score importance questions with the others.
`evoi` (SPEC Q31) asks for what the recommendation gains, not for what the belief gains.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol

from elicitor.belief import Belief

if TYPE_CHECKING:
    from elicitor.episode import Turn
    from elicitor.llm import LLMClient
    from elicitor.questions import Question
    from elicitor.recommender import Recommender


def selector_params(
    name: str, params: Mapping[str, Any], llm_updater_params: Mapping[str, Any]
) -> dict[str, Any]:
    """The parameters of selector `name`: its `[selector.<name>]` table, and for `eig_mc` the
    `volunteered` of the LLM updater (`[updater.llm]`), so its reader of imagined answers reads
    levels from value answers only if the episode's reader does (SPEC Q39)."""
    params = dict(params)
    if name == "eig_mc":
        if "volunteered" in params:
            raise ValueError("eig_mc takes volunteered from [updater.llm], not [selector.eig_mc]")
        params["volunteered"] = bool(llm_updater_params.get("volunteered", True))
    return params


class Selector(Protocol):
    name: str

    def choose(
        self, belief: Belief, history: Sequence[Turn], rng: random.Random
    ) -> Question | None: ...


def unasked_slots(belief: Belief, history: Sequence[Turn]) -> list[str]:
    """Slots not asked yet, in schema order."""
    asked = {turn.question.slot for turn in history}
    return [name for name in belief.schema.slot_names if name not in asked]


def unasked_questions(belief: Belief, history: Sequence[Turn]) -> list[Question]:
    """The open question of every slot whose value has not been asked about, in schema order;
    then, in a schema with importance levels, the importance question of every slot it has not
    been put to. Without levels this is `unasked_slots` as questions."""
    from elicitor.questions import IMPORTANCE, Question

    schema = belief.schema
    about_value = {t.question.slot for t in history if t.question.kind != IMPORTANCE}
    out = [Question(name) for name in schema.slot_names if name not in about_value]
    if schema.importance is not None:
        about_level = {t.question.slot for t in history if t.question.kind == IMPORTANCE}
        out += [Question(name, IMPORTANCE) for name in schema.slot_names if name not in about_level]
    return out


def asked_entropy(belief: Belief, question: Question) -> float:
    """Entropy, in bits, of what the question asks about: the slot's value or its level."""
    from elicitor.questions import IMPORTANCE

    if question.kind == IMPORTANCE:
        return belief.importance_entropy(question.slot)
    return belief.entropy(question.slot)


def make_selector(
    name: str,
    client: LLMClient | None = None,
    seed: int = 0,
    recommender: Recommender | None = None,
    **params: Any,
) -> Selector:
    """`params` come from the experiment file's `[selector.<name>]` table. `eig_mc` also needs
    the LLM client and the replicate seed, and `evoi` the recommender (the catalog)."""
    from elicitor.selectors.eig import EIGSelector, EntropyChoiceSelector, OpenEIGSelector
    from elicitor.selectors.entropy import MaxEntropySelector
    from elicitor.selectors.fixed import FixedSelector
    from elicitor.selectors.random import RandomSelector

    registry: dict[str, type] = {
        "fixed": FixedSelector,
        "random": RandomSelector,
        "max_entropy": MaxEntropySelector,
        "eig": EIGSelector,
        "eig_open": OpenEIGSelector,
        "entropy_choice": EntropyChoiceSelector,
    }
    if name == "eig_mc":
        from elicitor.selectors.eig_mc import MCEIGSelector

        if client is None:
            raise ValueError("the eig_mc selector needs an LLM client")
        return MCEIGSelector(client, seed, **params)
    if name == "evoi":
        from elicitor.selectors.evoi import EVOISelector

        if recommender is None:
            raise ValueError("the evoi selector needs a catalog")
        return EVOISelector(recommender, **params)
    if name not in registry:
        choices = sorted([*registry, "eig_mc", "evoi"])
        raise ValueError(f"unknown selector {name!r}; choose from {choices}")
    return registry[name](**params)
