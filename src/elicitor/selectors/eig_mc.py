"""Monte Carlo EIG with the agent's own LLM (SPEC §7, Decision Q7 B; details in M5).

A shortlist of the best questions by analytic EIG is re-scored. For each shortlisted question
and each value v of its slot with belief mass, the agent imagines `samples` answers of a user
whose preference is v (role `imagine`) and reads each with the LLM updater; the estimate is

    EIG(q) = sum_v b(v) * mean_j [ H(b) - H(b updated with answer v_j) ].

The imagined answers are seeded by (replicate seed, question, value, j) only and neither prompt
sees the belief, so both calls hit the cache across turns and personas.

In a schema with an `[importance]` table (SPEC Q34) importance questions are on the shortlist
too, and the imagined user has a level as well as a value: a value question is imagined for
every (value, level) pair with mass b(v) c(l) (a `no_preference` value has no level), and gains
the drop in the entropy of both of the slot's distributions; an importance question is imagined
for every level with mass c(l) and gains the drop in the level entropy. Without the table every
call, seed and number is what it was.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from elicitor.belief import Belief
from elicitor.llm import LLMClient, LLMParseError
from elicitor.phrasing import template_question
from elicitor.questions import ALL_KINDS, IMPORTANCE, Question
from elicitor.rng import derive_seed
from elicitor.schema import NO_PREFERENCE
from elicitor.selectors.eig import TIE, EIGSelector
from elicitor.simulator.llm import importance_topic, matters
from elicitor.updaters.llm import LLMUpdater

if TYPE_CHECKING:
    from elicitor.episode import Turn


def _slot_entropy(belief: Belief, slot: str) -> float:
    """H(b_s), plus H(c_s) in a schema with importance levels."""
    h = belief.entropy(slot)
    return h + belief.importance_entropy(slot) if belief.has_importance else h


class MCEIGSelector:
    name = "eig_mc"

    def __init__(
        self,
        client: LLMClient,
        seed: int,
        rho: float | Mapping[str, float] = 0.8,
        shortlist: int = 5,
        samples: int = 3,
        volunteered: bool = True,
    ) -> None:
        if shortlist < 1 or samples < 1:
            raise ValueError("shortlist and samples must be positive")
        self.client = client
        self.seed = seed
        # Importance questions are candidates only in a schema with levels (SPEC Q34).
        self.analytic = EIGSelector(kinds=ALL_KINDS, rho=rho)
        self.shortlist = shortlist
        self.samples = samples
        # The reader reads levels from value answers only if the run's LLM updater does
        # (SPEC Q39): `volunteered` comes from `[updater.llm]`, see `selector_params`.
        self.reader = LLMUpdater(client, volunteered=volunteered)

    def imagine(
        self, belief: Belief, question: Question, value: str, j: int, level: str | None = None
    ) -> str:
        """An answer of a user with `value` (and `level`, in a weighted schema). For an
        importance question only the level counts; `value` is then the level too."""
        slot = belief.schema.slot(question.slot)
        key = json.dumps(question.to_dict(), sort_keys=True)
        if question.kind == IMPORTANCE:
            assert slot.importance is not None and level is not None
            topic = importance_topic(slot)
            preference = slot.importance.level(level).label
        else:
            topic = slot.description.rstrip(".")
            preference = slot.value(value).label
            if level is not None:
                preference += matters(slot, level)
        context = {
            "slot": slot,
            "q": question,
            "value": value,
            "topic": topic,
            "preference": preference,
            "question": template_question(slot, question),
        }
        parts: tuple[object, ...] = (self.seed, "imagine", key, value, j)
        if level is not None:  # only in a weighted schema, so travel's seeds are unchanged
            context["level"] = level
            parts = (*parts, level)
        seed = derive_seed(*parts) % 2**31
        try:
            reply = self.client.call("imagine", context, seed=seed)
        except LLMParseError:
            return ""
        return reply.answer.strip()  # type: ignore[attr-defined]

    def _cases(self, belief: Belief, question: Question) -> list[tuple[str, str | None, float]]:
        """(value, level, probability) of every imagined user with mass."""
        slot = belief.schema.slot(question.slot)
        if question.kind == IMPORTANCE:
            assert slot.importance is not None
            levels = zip(
                slot.importance.level_names, belief.importance_probs(slot.name), strict=True
            )
            return [(lv, lv, p) for lv, p in levels if p > 0]
        cases: list[tuple[str, str | None, float]] = []
        for value, p in zip(slot.value_names, belief.probs(slot.name), strict=True):
            if p <= 0:
                continue
            if slot.importance is None or value == NO_PREFERENCE:
                cases.append((value, None, p))
                continue
            levels = zip(
                slot.importance.level_names, belief.importance_probs(slot.name), strict=True
            )
            cases += [(value, lv, p * c) for lv, c in levels if c > 0]
        return cases

    def estimate(self, belief: Belief, question: Question) -> float:
        slot = belief.schema.slot(question.slot)
        text = template_question(slot, question)
        prior_h = _slot_entropy(belief, slot.name)
        total = 0.0
        for value, level, p in self._cases(belief, question):
            gains = []
            for j in range(self.samples):
                answer = self.imagine(belief, question, value, j, level)
                posterior, _ = self.reader.update(belief, question, text, answer)
                gains.append(prior_h - _slot_entropy(posterior, slot.name))
            total += p * sum(gains) / len(gains)
        return total

    def choose(
        self, belief: Belief, history: Sequence[Turn], rng: random.Random
    ) -> Question | None:
        scored = self.analytic.scores(belief, history)
        # Stable sort: equal analytic EIGs keep candidate order.
        ranked = sorted(scored, key=lambda item: -round(item[1], 12))[: self.shortlist]
        best: tuple[Question, float] | None = None
        for q, _ in ranked:
            gain = self.estimate(belief, q)
            if best is None or gain > best[1] + TIE:
                best = (q, gain)
        return best[0] if best else None
