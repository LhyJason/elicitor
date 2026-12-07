"""Role registry (SPEC §14, Decision Q15).

A role is one kind of LLM call: a prompt template, a pydantic output model (which also gives the
JSON schema sent to the server), sampling settings, the model group that serves it and a mock
function for the mock provider. The judge study's `plan` and `judge` run in both groups; the
caller then names the group per call (SPEC §14, M7 details).

The caller passes a `context` dict. String entries fill the prompt's `$name` placeholders; other
entries (a `Slot`, a `Persona`) are there for the mock and for building the output model, and
never reach the server.

A role's prompt is the domain's own file when it has one, else the generic one from the package,
and is read on the role's first call (SPEC Q24). Every prompt can also use the schema's wording
placeholders (`prompt_constants`); the call's context wins on a clash.
"""

from __future__ import annotations

import functools
import random
import string
import threading
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

from elicitor import resources
from elicitor.schema import ORDINAL, Schema, Slot, Wording, load_schema

AGENT = "agent"  # the agent's roles: update, update_importance, phrase, imagine
USER = "user"  # the simulated user's roles: simulate, backstory; the judge study's pair
GROUPS = (AGENT, USER)

SCORE_MAX = 10


# ---------------------------------------------------------------- output models


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PhraseReply(Strict):
    question: str = Field(min_length=5, max_length=300)

    @field_validator("question")
    @classmethod
    def _is_question(cls, v: str) -> str:
        v = v.strip()
        if "?" not in v:
            raise ValueError("must be a question")
        return v


class SimulateReply(Strict):
    answer: str = Field(min_length=1, max_length=800)


class BackstoryReply(Strict):
    backstory: str = Field(min_length=20, max_length=600)


class PlanReply(Strict):
    plan: str = Field(min_length=40, max_length=1200)


# The reason comes first, so a model that follows the schema's order writes it before the
# verdict.
class JudgeReply(Strict):
    reason: str = Field(max_length=400)
    score: int = Field(ge=0, le=SCORE_MAX)


class PairReply(Strict):
    reason: str = Field(max_length=400)
    choice: Literal["first", "second", "equal"]


@functools.cache
def _update_model(slot_name: str, value_names: tuple[str, ...]) -> type[BaseModel]:
    # Python field names are v0, v1, ...; the JSON keys are the value names (aliases), so any
    # value name works, not only valid identifiers.
    fields: dict[str, Any] = {
        f"v{i}": (int, Field(alias=name, ge=0, le=SCORE_MAX)) for i, name in enumerate(value_names)
    }
    scores = create_model(f"Scores_{slot_name}", __base__=Strict, **fields)
    return create_model(
        f"Update_{slot_name}",
        __base__=Strict,
        evidence=(str, Field(max_length=300)),
        scores=(scores, ...),
    )


def update_model(slot: Slot) -> type[BaseModel]:
    """Output model of the `update` role for one slot: evidence plus a score for every value."""
    return _update_model(slot.name, slot.value_names)


def update_scores(reply: BaseModel, slot: Slot) -> list[int]:
    """Scores from an `update` reply, in the slot's value order."""
    return [getattr(reply.scores, f"v{i}") for i in range(len(slot.values))]  # type: ignore[attr-defined]


def importance_model(slot: Slot) -> type[BaseModel]:
    """Output model of the `update_importance` role (SPEC Q32): evidence plus a score for every
    importance level of the slot."""
    if slot.importance is None:
        raise ValueError("the schema has no [importance] table to read")
    return _update_model(f"{slot.name}__importance", slot.importance.level_names)


def importance_scores(reply: BaseModel, slot: Slot) -> list[int]:
    """Scores from an `update_importance` reply, in the order of the levels."""
    assert slot.importance is not None
    n = len(slot.importance.levels)
    return [getattr(reply.scores, f"v{i}") for i in range(n)]  # type: ignore[attr-defined]


# ---------------------------------------------------------------- prompts


@dataclass(frozen=True)
class Prompt:
    system: string.Template
    user: string.Template

    def render(self, context: Mapping[str, Any]) -> list[dict[str, str]]:
        text = {k: v for k, v in context.items() if isinstance(v, str)}
        return [
            {"role": "system", "content": self.system.substitute(text).strip()},
            {"role": "user", "content": self.user.substitute(text).strip()},
        ]


def load_prompt(path: str | Path) -> Prompt:
    """A prompt file has a `### system` section and a `### user` section."""
    text = Path(path).read_text(encoding="utf-8")
    parts: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        header = line.strip().lower()
        if header in ("### system", "### user"):
            current = header.removeprefix("### ")
            parts[current] = []
        elif current is not None:
            parts[current].append(line)
    if set(parts) != {"system", "user"}:
        raise ValueError(f"{path}: needs a '### system' and a '### user' section")
    return Prompt(
        system=string.Template("\n".join(parts["system"])),
        user=string.Template("\n".join(parts["user"])),
    )


class LazyPrompt:
    """A prompt file read on first use, rendered with the schema's wording placeholders under
    the call's context (SPEC Q24)."""

    def __init__(self, path: str | Path, constants: Mapping[str, str] | None = None):
        self.path = Path(path)
        self.constants = dict(constants or {})
        self._prompt: Prompt | None = None
        self._lock = threading.Lock()

    @property
    def prompt(self) -> Prompt:
        with self._lock:
            if self._prompt is None:
                self._prompt = load_prompt(self.path)
            return self._prompt

    def render(self, context: Mapping[str, Any]) -> list[dict[str, str]]:
        text = {k: v for k, v in context.items() if isinstance(v, str)}
        return self.prompt.render({**self.constants, **text})


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def prompt_constants(schema: Schema | None) -> dict[str, str]:
    """The placeholders every prompt can use, filled from the schema (SPEC Q24)."""
    wording = schema.wording if schema is not None else Wording()
    slots = schema.slots if schema is not None else ()
    description = schema.description.strip() if schema is not None else ""
    ordinal = [s.name.replace("_", " ") for s in slots if s.kind == ORDINAL]
    return {
        "user_noun": wording.user,
        "agent_noun": wording.agent,
        "item_noun": wording.item,
        "domain_description": description
        or f"Helping the {wording.user} choose the right {wording.item}.",
        "topic_list": ", ".join(s.name.replace("_", " ") for s in slots),
        "near_miss_rule": (
            f"\n- For {_join(ordinal)}, a near miss is better than a far miss." if ordinal else ""
        ),
    }


def value_lines(slot: Slot) -> str:
    """The slot's values as prompt lines: `- name: label`."""
    return "\n".join(f"- {v.name}: {v.label}" for v in slot.values)


def level_lines(slot: Slot) -> str:
    """The slot's importance levels as prompt lines, least important first: `- name: label`."""
    if slot.importance is None:
        raise ValueError("the schema has no [importance] table to read")
    return "\n".join(f"- {level.name}: {level.label}" for level in slot.importance.levels)


# ---------------------------------------------------------------- registry


@dataclass(frozen=True)
class Role:
    name: str
    group: str
    prompt: Prompt | LazyPrompt
    output: Callable[[Mapping[str, Any]], type[BaseModel]]
    mock: Callable[[Mapping[str, Any], random.Random], BaseModel]
    temperature: float
    max_tokens: int


ROLE_NAMES = (
    "update", "update_importance", "phrase", "simulate", "imagine", "backstory", "plan", "judge",
    "pair",
)  # fmt: skip


def build_roles(
    prompts_dir: str | Path, schema: Schema | None = None, generic: Collection[str] = ()
) -> dict[str, Role]:
    """The roles of a domain. `prompts_dir` is `data/<domain>/prompts` (it need not exist: every
    role then reads the generic prompt). `schema` gives the wording placeholders; by default it
    is read from the domain folder, `prompts_dir`'s parent, when that has a `schema.toml`. The
    roles named in `generic` read the generic prompt even when the domain has its own (SPEC Q26:
    `calibrate --generic`)."""
    from elicitor.llm import mock

    unknown = set(generic) - set(ROLE_NAMES)
    if unknown:
        raise ValueError(f"unknown roles {sorted(unknown)}")
    prompts_dir = Path(prompts_dir)
    if schema is None and (prompts_dir.parent / "schema.toml").is_file():
        schema = load_schema(prompts_dir.parent / "schema.toml")
    constants = prompt_constants(schema)

    def lazy(filename: str) -> LazyPrompt:
        role = filename.removesuffix(".txt")
        if role in generic:
            return LazyPrompt(resources.generic_prompts_dir() / filename, constants)
        return LazyPrompt(resources.prompt_file(prompts_dir, filename), constants)

    return {
        "update": Role(
            name="update",
            group=AGENT,
            prompt=lazy("update.txt"),
            output=lambda ctx: update_model(ctx["slot"]),
            mock=mock.mock_update,
            temperature=0.0,
            max_tokens=300,
        ),
        # Importance levels (SPEC Q32): called only in a schema with an [importance] table.
        "update_importance": Role(
            name="update_importance",
            group=AGENT,
            prompt=lazy("update_importance.txt"),
            output=lambda ctx: importance_model(ctx["slot"]),
            mock=mock.mock_update_importance,
            temperature=0.0,
            max_tokens=200,
        ),
        "phrase": Role(
            name="phrase",
            group=AGENT,
            prompt=lazy("phrase.txt"),
            output=lambda ctx: PhraseReply,
            mock=mock.mock_phrase,
            temperature=0.7,
            max_tokens=120,
        ),
        "simulate": Role(
            name="simulate",
            group=USER,
            prompt=lazy("simulate.txt"),
            output=lambda ctx: SimulateReply,
            mock=mock.mock_simulate,
            temperature=0.8,
            max_tokens=250,
        ),
        "imagine": Role(
            name="imagine",
            group=AGENT,
            prompt=lazy("imagine.txt"),
            output=lambda ctx: SimulateReply,
            mock=mock.mock_imagine,
            temperature=0.8,
            max_tokens=150,
        ),
        "backstory": Role(
            name="backstory",
            group=USER,
            prompt=lazy("backstory.txt"),
            output=lambda ctx: BackstoryReply,
            mock=mock.mock_backstory,
            temperature=0.8,
            max_tokens=250,
        ),
        # Judge study (SPEC Q10, M7). `plan` and `judge` default to the user group; the judge
        # study names the group per call.
        "plan": Role(
            name="plan",
            group=USER,
            prompt=lazy("plan.txt"),
            output=lambda ctx: PlanReply,
            mock=mock.mock_plan,
            temperature=0.7,
            max_tokens=300,
        ),
        "judge": Role(
            name="judge",
            group=USER,
            prompt=lazy("judge.txt"),
            output=lambda ctx: JudgeReply,
            mock=mock.mock_judge,
            temperature=0.0,
            max_tokens=150,
        ),
        "pair": Role(
            name="pair",
            group=USER,
            prompt=lazy("pair.txt"),
            output=lambda ctx: PairReply,
            mock=mock.mock_pair,
            temperature=0.0,
            max_tokens=150,
        ),
    }
