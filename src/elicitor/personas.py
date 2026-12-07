"""Synthetic users: ground truth for every slot plus an answer style (SPEC §4, Decision Q4).

Ground truth is stratified: within each slot every value is used about equally often, or, when
the schema sets the slot's prior (SPEC Q36), in proportion to that prior; slots are shuffled
independently. Backstories live in a separate `backstories.jsonl` beside the persona
file (written once by an LLM in M5) and are merged at load time, so the persona file itself stays
reproducible from the schema alone.

In a schema with an `[importance]` table (SPEC Q28) a persona also has an importance level for
every slot on which it has a preference; a `no_preference` slot has none and weighs nothing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from pathlib import Path

from elicitor.jsonl import read_jsonl, write_jsonl
from elicitor.schema import NO_PREFERENCE, Schema

STYLES = ("direct", "vague", "rambling", "indifferent")
DEV = "dev"
EVAL = "eval"
BACKSTORIES = "backstories.jsonl"


@dataclass(frozen=True)
class Persona:
    id: str
    split: str
    style: str
    truth: dict[str, str]
    backstory: str = ""
    importance: dict[str, str] | None = None  # slot -> level; None when the schema has no levels

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "id": self.id,
            "split": self.split,
            "style": self.style,
            "truth": self.truth,
        }
        if self.importance is not None:
            out["importance"] = self.importance
        out["backstory"] = self.backstory
        return out

    @classmethod
    def from_dict(cls, row: dict[str, object]) -> Persona:
        return cls(
            id=str(row["id"]),
            split=str(row["split"]),
            style=str(row["style"]),
            truth=dict(row["truth"]),  # type: ignore[arg-type]
            backstory=str(row.get("backstory", "")),
            importance=dict(row["importance"]) if "importance" in row else None,  # type: ignore[arg-type]
        )


def stratified(values: tuple[str, ...], n: int, rng: random.Random) -> list[str]:
    """n draws that use every value equally often (up to rounding), in random order."""
    reps = -(-n // len(values))
    out = list(values) * reps
    rng.shuffle(out)
    # Shuffling before truncating keeps the leftover counts random rather than favouring the
    # first values.
    return out[:n]


def is_uniform(probs: tuple[float, ...]) -> bool:
    """True for a prior with every weight equal (what `prior = "uniform"` gives)."""
    return max(probs) - min(probs) < 1e-12


def stratified_by(
    values: tuple[str, ...], probs: tuple[float, ...], n: int, rng: random.Random
) -> list[str]:
    """n draws in which every value's count is n times its probability, rounded by largest
    remainder (ties to the value listed first), in random order."""
    exact = [p * n for p in probs]
    counts = [int(x) for x in exact]
    by_remainder = sorted(range(len(values)), key=lambda i: -(exact[i] - counts[i]))
    for i in by_remainder[: n - sum(counts)]:
        counts[i] += 1
    out = [v for v, c in zip(values, counts, strict=True) for _ in range(c)]
    rng.shuffle(out)
    return out


def true_weights(
    schema: Schema, truth: dict[str, str], importance: dict[str, str] | None
) -> dict[str, float]:
    """The weight of every slot for one user (SPEC Q28): 1 when the schema has no levels; else
    the weight of the user's level, and 0 for a slot on which the user has no preference."""
    if schema.importance is None:
        return dict.fromkeys(schema.slot_names, 1.0)
    weights = {}
    for slot in schema.slots:
        if truth[slot.name] == NO_PREFERENCE:
            weights[slot.name] = 0.0
            continue
        if importance is None or slot.name not in importance:
            raise ValueError(
                f"slot {slot.name}: the persona has a preference but no importance level; "
                "run `elicitor make-data` again after adding [importance] to the schema"
            )
        weights[slot.name] = schema.importance.level(importance[slot.name]).weight
    return weights


def generate_personas(schema: Schema, n_dev: int, n_eval: int, seed: int) -> list[Persona]:
    """Dev personas are spread evenly over answer styles, and so are eval personas."""
    rng = random.Random(seed)
    n = n_dev + n_eval
    # A slot with a uniform prior keeps the draw it always had; one whose schema sets its own
    # prior gets value counts in proportion to it, so the agent's prior is the truth's
    # distribution (SPEC Q36).
    columns = {
        s.name: (
            stratified(s.value_names, n, rng)
            if is_uniform(s.prior)
            else stratified_by(s.value_names, s.prior, n, rng)
        )
        for s in schema.slots
    }
    styles = stratified(STYLES, n, rng)
    # Drawn last, so adding [importance] to a schema changes no value and no style (SPEC Q28).
    levels = {
        s.name: stratified_by(s.importance.level_names, s.importance.prior, n, rng)
        for s in schema.slots
        if s.importance is not None
    }

    # The first n_dev / len(STYLES) personas of each style go to dev.
    per_style = n_dev // len(STYLES)
    if per_style * len(STYLES) != n_dev:
        raise ValueError(f"n_dev must be a multiple of {len(STYLES)}")
    seen = dict.fromkeys(STYLES, 0)
    personas = []
    for i in range(n):
        style = styles[i]
        split = DEV if seen[style] < per_style else EVAL
        seen[style] += 1
        truth = {name: col[i] for name, col in columns.items()}
        importance = None
        if schema.importance is not None:
            importance = {
                name: col[i] for name, col in levels.items() if truth[name] != NO_PREFERENCE
            }
        personas.append(
            Persona(
                id=f"p{i + 1:03d}", split=split, style=style, truth=truth, importance=importance
            )
        )
    return personas


def load_personas(path: str | Path, split: str | None = None) -> list[Persona]:
    """Personas of one split (or all), with backstories merged in when the file exists."""
    path = Path(path)
    personas = [Persona.from_dict(row) for row in read_jsonl(path)]
    backstories_path = path.with_name(BACKSTORIES)
    if backstories_path.exists():
        stories = {row["id"]: row["backstory"] for row in read_jsonl(backstories_path)}
        personas = [replace(p, backstory=stories.get(p.id, p.backstory)) for p in personas]
    return [p for p in personas if split is None or p.split == split]


def save_personas(path: str | Path, personas: list[Persona]) -> None:
    write_jsonl(path, (p.to_dict() for p in personas))
