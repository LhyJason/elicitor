"""Domain schema: slots, their values and priors, loaded from a TOML file (SPEC §3)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

NO_PREFERENCE = "no_preference"
CATEGORICAL = "categorical"
ORDINAL = "ordinal"
AT_MOST = "at_most"  # constraint: the item's bin must not be above the user's (e.g. budget)
EXACT = "exact"  # constraint: the item's bin must be the user's (e.g. trip length)

# `[data]` keys (SPEC §4, Q25). `catalog` is "generated" (by `make-data`) or "provided" (by hand).
DATA_KEYS = frozenset(
    {"persona_seed", "n_dev", "n_eval", "catalog_seed", "catalog_size", "catalog"}
)
GENERATED = "generated"
PROVIDED = "provided"


@dataclass(frozen=True)
class Wording:
    """How the generic prompts name the two sides and the thing recommended (SPEC Q24)."""

    user: str = "user"
    agent: str = "assistant"
    item: str = "option"


@dataclass(frozen=True)
class Value:
    name: str
    label: str
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class Level:
    """One importance level (SPEC Q28): how much a slot counts for a user who has it."""

    name: str
    weight: float
    label: str
    keywords: tuple[str, ...]


DEFAULT_IMPORTANCE_QUESTION = "How much does {topic} matter to you?"


@dataclass(frozen=True)
class Importance:
    """The `[importance]` table, or one slot's copy of it with that slot's prior (SPEC Q28)."""

    levels: tuple[Level, ...]
    prior: tuple[float, ...]
    question: str = DEFAULT_IMPORTANCE_QUESTION

    @property
    def level_names(self) -> tuple[str, ...]:
        return tuple(level.name for level in self.levels)

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(level.weight for level in self.levels)

    def index(self, name: str) -> int:
        return self.level_names.index(name)

    def level(self, name: str) -> Level:
        return self.levels[self.index(name)]


@dataclass(frozen=True)
class Slot:
    name: str
    kind: str
    description: str
    question: str
    values: tuple[Value, ...]
    prior: tuple[float, ...]
    edges: tuple[float, ...] = ()
    unit: str = ""
    threshold_question: str = ""  # ordinal only: yes/no template with an {edge} placeholder
    constraint: str = ""  # ordinal only: AT_MOST or EXACT (SPEC §10)
    importance: Importance | None = None  # the schema's levels with this slot's prior (Q28)
    topic: str = ""  # how the importance question names the slot

    @property
    def value_names(self) -> tuple[str, ...]:
        return tuple(v.name for v in self.values)

    @property
    def concrete_values(self) -> tuple[str, ...]:
        """Values an item in the catalog can have (everything except `no_preference`)."""
        return tuple(v.name for v in self.values if v.name != NO_PREFERENCE)

    def index(self, value: str) -> int:
        return self.value_names.index(value)

    def value(self, name: str) -> Value:
        return self.values[self.index(name)]


@dataclass(frozen=True)
class Schema:
    domain: str
    description: str
    slots: tuple[Slot, ...]
    data: dict[str, Any] = field(default_factory=dict)
    wording: Wording = field(default_factory=Wording)
    importance: Importance | None = None  # None: the feature is off, every weight is 1 (Q28)

    @property
    def slot_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.slots)

    def slot(self, name: str) -> Slot:
        for s in self.slots:
            if s.name == name:
                return s
        raise KeyError(f"unknown slot {name!r}")

    @property
    def catalog_source(self) -> str:
        """`generated` (by `make-data`) or `provided` (written by hand; SPEC Q25)."""
        return str(self.data.get("catalog", GENERATED))


def load_schema(path: str | Path) -> Schema:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    no_pref_raw = raw.get("no_preference", {})
    no_pref = Value(
        name=NO_PREFERENCE,
        label=no_pref_raw.get("label", "no particular preference"),
        keywords=tuple(no_pref_raw.get("keywords", ["no preference"])),
    )
    if "domain" not in raw:
        raise ValueError("schema needs a top-level 'domain' name")
    importance = _parse_importance(raw["importance"]) if "importance" in raw else None
    slots = tuple(
        _parse_slot(name, body, no_pref, importance) for name, body in raw.get("slot", {}).items()
    )
    if not slots:
        raise ValueError("schema has no slots")
    return Schema(
        domain=raw["domain"],
        description=raw.get("description", ""),
        slots=slots,
        data=_parse_data(raw.get("data", {})),
        wording=_parse_wording(raw.get("wording", {})),
        importance=importance,
    )


def _parse_data(data: dict[str, Any]) -> dict[str, Any]:
    unknown = set(data) - DATA_KEYS
    if unknown:
        raise ValueError(f"[data]: unknown keys {sorted(unknown)}")
    if data.get("catalog", GENERATED) not in (GENERATED, PROVIDED):
        raise ValueError(f"[data] catalog must be {GENERATED!r} or {PROVIDED!r}")
    return dict(data)


def _parse_wording(wording: dict[str, Any]) -> Wording:
    names = {"user", "agent", "item"}
    unknown = set(wording) - names
    if unknown:
        raise ValueError(f"[wording]: unknown keys {sorted(unknown)}; use {sorted(names)}")
    for key, value in wording.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"[wording] {key} must be a non-empty string")
    return Wording(**{k: v.strip() for k, v in wording.items()})


def _parse_importance(table: dict[str, Any]) -> Importance:
    names = {"levels", "prior", "question"}
    unknown = set(table) - names
    if unknown:
        raise ValueError(f"[importance]: unknown keys {sorted(unknown)}; use {sorted(names)}")
    raw_levels = table.get("levels", [])
    for lv in raw_levels:
        if not isinstance(lv, dict) or not {"name", "weight", "label"} <= set(lv):
            raise ValueError("[importance]: every level needs a name, a weight and a label")
    levels = tuple(
        Level(
            name=lv["name"],
            weight=float(lv["weight"]),
            # As for values, the label is always a keyword.
            label=lv["label"],
            keywords=(lv["label"].lower(), *(k.lower() for k in lv.get("keywords", ()))),
        )
        for lv in raw_levels
    )
    if len(levels) < 2:
        raise ValueError("[importance]: needs at least 2 levels")
    if len({lv.name for lv in levels}) != len(levels):
        raise ValueError("[importance]: duplicate level names")
    weights = [lv.weight for lv in levels]
    if weights[0] <= 0 or any(a >= b for a, b in zip(weights, weights[1:], strict=False)):
        raise ValueError("[importance]: weights must be positive and strictly increasing")
    question = table.get("question", DEFAULT_IMPORTANCE_QUESTION)
    if not isinstance(question, str) or "{topic}" not in question:
        raise ValueError("[importance] question must be a string with a {topic} placeholder")
    prior = _parse_level_prior("[importance]", table.get("prior", "uniform"), len(levels))
    return Importance(levels=levels, prior=prior, question=question)


def _parse_level_prior(where: str, prior: str | list[float], n: int) -> tuple[float, ...]:
    if prior == "uniform":
        return tuple([1.0 / n] * n)
    weights = [float(w) for w in prior]
    if len(weights) != n or any(w <= 0 for w in weights):
        raise ValueError(f"{where}: the importance prior needs {n} positive weights")
    total = sum(weights)
    return tuple(w / total for w in weights)


def _parse_slot(
    name: str, body: dict[str, Any], no_pref: Value, importance: Importance | None = None
) -> Slot:
    for key in ("kind", "question", "values"):
        if key not in body:
            raise ValueError(f"slot {name}: missing {key!r}")
    kind = body["kind"]
    if kind not in (CATEGORICAL, ORDINAL):
        raise ValueError(f"slot {name}: unknown kind {kind!r}")
    for v in body["values"]:
        if not isinstance(v, dict) or "name" not in v or "label" not in v:
            raise ValueError(f"slot {name}: every value needs a name and a label")
    values = [
        Value(v["name"], v["label"], tuple(k.lower() for k in v.get("keywords", ())))
        for v in body["values"]
    ]
    # The label is always a keyword, so a verbatim answer is always understood.
    values = [Value(v.name, v.label, (v.label.lower(), *v.keywords)) for v in values]
    if kind == CATEGORICAL:
        values.append(no_pref)
    names = [v.name for v in values]
    if len(set(names)) != len(names):
        raise ValueError(f"slot {name}: duplicate value names")
    if len(values) < 3:
        raise ValueError(f"slot {name}: needs at least 3 values")

    edges: tuple[float, ...] = ()
    constraint = ""
    if kind == ORDINAL:
        if "edges" not in body:
            raise ValueError(f"slot {name}: missing 'edges'")
        edges = tuple(float(e) for e in body["edges"])
        if len(edges) != len(values) - 1 or list(edges) != sorted(set(edges)):
            raise ValueError(f"slot {name}: need {len(values) - 1} strictly increasing edges")
        constraint = body.get("constraint", EXACT)
        if constraint not in (AT_MOST, EXACT):
            raise ValueError(f"slot {name}: unknown constraint {constraint!r}")
    elif "constraint" in body or "threshold_question" in body:
        raise ValueError(f"slot {name}: only ordinal slots take a constraint or threshold question")

    if importance is None:
        if "importance_prior" in body:
            raise ValueError(f"slot {name}: importance_prior needs an [importance] table")
    elif "importance_prior" in body:
        prior = _parse_level_prior(f"slot {name}", body["importance_prior"], len(importance.levels))
        importance = replace(importance, prior=prior)
    topic = body.get("topic", name.replace("_", " "))
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError(f"slot {name}: topic must be a non-empty string")

    return Slot(
        name=name,
        kind=kind,
        description=body.get("description", ""),
        question=body["question"],
        values=tuple(values),
        prior=_parse_prior(name, body.get("prior", "uniform"), len(values)),
        edges=edges,
        unit=body.get("unit", ""),
        threshold_question=body.get("threshold_question", ""),
        constraint=constraint,
        importance=importance,
        topic=topic.strip(),
    )


def _parse_prior(slot: str, prior: str | list[float], n: int) -> tuple[float, ...]:
    if prior == "uniform":
        return tuple([1.0 / n] * n)
    weights = [float(w) for w in prior]
    if len(weights) != n or any(w <= 0 for w in weights):
        raise ValueError(f"slot {slot}: prior needs {n} positive weights (incl. no_preference)")
    total = sum(weights)
    return tuple(w / total for w in weights)
