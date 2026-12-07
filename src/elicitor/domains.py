"""Starting a domain (SPEC Q25): `elicitor new-domain` writes a commented schema to edit, and
`elicitor check-domain` reports what would go wrong with a domain folder before a run does.

A domain needs only its `schema.toml`: prompts fall back to the generic ones (SPEC Q24), and
`make-data` writes the personas and the catalog.
"""

from __future__ import annotations

import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from elicitor import resources
from elicitor.catalog import Item, item_problems
from elicitor.jsonl import read_jsonl
from elicitor.llm.roles import ROLE_NAMES, load_prompt
from elicitor.personas import STYLES, Persona
from elicitor.schema import NO_PREFERENCE, ORDINAL, PROVIDED, Schema, load_schema

SCHEMA_FILE = "schema.toml"
CHECK_TURNS = 3

SCHEMA_TEMPLATE = """\
# An Elicitor domain (see docs/DOMAINS.md). This file is all a domain needs: the prompts fall
# back to generic ones, and `elicitor make-data` writes the personas and the catalog from it.
# After editing it:
#   elicitor check-domain {dir}
#   elicitor make-data {dir}

domain = "{name}"
# One sentence on what the conversation is about; the generic prompts quote it.
description = "Choosing a restaurant for dinner."

# Optional: how the generic prompts name the two sides and the thing recommended.
# Defaults: user = "user", agent = "assistant", item = "option".
[wording]
user = "diner"
agent = "restaurant guide"
item = "restaurant"

# What `make-data` generates. n_dev must be a multiple of 4 (one share per answer style).
[data]
persona_seed = 1
n_dev = 12
n_eval = 48
catalog_seed = 2
catalog_size = 100
# catalog = "provided"  # you write catalog.jsonl yourself; make-data then leaves it alone

# Every categorical slot gets one more value, `no_preference`, with this label and keywords.
[no_preference]
label = "no particular preference"
keywords = ["no preference", "don't mind", "don't care", "either way", "anything is fine"]

# Optional: importance weights (SPEC Q28). Uncomment to let every user care more about some
# slots than others; the agent then also learns how much each slot matters, and can ask it
# ("How much does the price matter to you?"). Without this table every slot counts the same.
#   levels    at least 2, least important first; `weight` must increase; `label` completes
#             "That is ... for me." and is always a keyword; no level keyword may be a value's
#   prior     how common each level is, one weight per level; default uniform
#   question  the importance question, with the slot's `topic` as {{topic}}
# A slot may then also set `topic = "the price"` (how the question names it; default its name)
# and `importance_prior = [...]` (its own prior over the levels).
# [importance]
# levels = [
#     {{ name = "minor", weight = 0.5, label = "nice to have", keywords = ["not a big deal"] }},
#     {{ name = "normal", weight = 1.0, label = "important", keywords = ["matters to me"] }},
#     {{ name = "major", weight = 2.0, label = "a must", keywords = ["essential"] }},
# ]
# prior = [0.3, 0.5, 0.2]
# question = "How much does {{topic}} matter to you?"

# A slot is one thing the agent can ask about.
#   kind         "categorical" (unordered values) or "ordinal" (bins of a number)
#   description  what the slot means; the prompts read it, so write it for a reader
#   question     the open question; choice and yes/no questions are built from the labels
#   values       at least 3 (categorical: 2 plus no_preference). `label` is what the agent says
#                and is always a keyword too; `keywords` are the words and phrases the rule
#                updater looks for in an answer. No keyword may appear in two values of a slot.
#   prior        optional weights, one per value (no_preference last); default "uniform"
[slot.cuisine]
kind = "categorical"
description = "The kind of food the diner wants."
question = "What kind of food are you in the mood for?"
values = [
    {{ name = "italian", label = "Italian food", keywords = ["italian", "pasta", "pizza"] }},
    {{ name = "japanese", label = "Japanese food", keywords = ["japanese", "sushi", "ramen"] }},
    {{ name = "mexican", label = "Mexican food", keywords = ["mexican", "tacos", "burritos"] }},
]

[slot.atmosphere]
kind = "categorical"
description = "How the place should feel."
question = "What kind of atmosphere would you like?"
values = [
    {{ name = "quiet", label = "somewhere quiet", keywords = ["quiet", "calm", "intimate"] }},
    {{ name = "lively", label = "somewhere lively", keywords = ["lively", "buzzing", "loud"] }},
    {{ name = "casual", label = "somewhere casual", keywords = ["casual", "laid-back"] }},
]

# An ordinal slot bins a number. `edges` are the bin boundaries, one fewer than the values.
#   constraint          how an item breaks it: "at_most" (above the user's bin, e.g. a price) or
#                       "exact" (outside the user's bin); default "exact"
#   threshold_question  the yes/no question "below this edge?", with the edge as {{edge}}
#   unit                used in the yes/no question when there is no threshold_question
[slot.price]
kind = "ordinal"
description = "The price per person, in US dollars."
question = "Roughly how much would you like to spend per person?"
unit = "USD per person"
edges = [20, 50]
constraint = "at_most"
threshold_question = "Would you like to keep it under ${{edge}} per person?"
values = [
    {{ name = "low", label = "under $20 per person", keywords = ["under $20", "cheap"] }},
    {{ name = "mid", label = "$20 to $50 per person", keywords = ["$20 to $50", "mid-range"] }},
    {{ name = "high", label = "over $50 per person", keywords = ["over $50", "fancy", "splurge"] }},
]
"""


def new_domain(domain_dir: str | Path) -> Path:
    """Write a commented minimal `schema.toml` into `domain_dir` (created if needed); refuses to
    overwrite one. The domain is named after the folder."""
    domain_dir = Path(domain_dir)
    path = domain_dir / SCHEMA_FILE
    if path.exists():
        raise FileExistsError(f"{path} exists")
    domain_dir.mkdir(parents=True, exist_ok=True)
    text = SCHEMA_TEMPLATE.format(name=domain_dir.resolve().name, dir=domain_dir.as_posix())
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------- check-domain


@dataclass
class DomainReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def text(self) -> str:
        lines = [f"  {note}" for note in self.notes]
        lines += [f"warning: {w}" for w in self.warnings]
        lines += [f"error: {e}" for e in self.errors]
        verdict = "OK" if self.ok else f"{len(self.errors)} error(s)"
        lines.append(f"{verdict}, {len(self.warnings)} warning(s)")
        return "\n".join(lines)


def check_domain(domain_dir: str | Path) -> DomainReport:
    """Check a domain folder (SPEC Q25): schema, prompt overrides, data files, and a 3-turn
    session without an LLM."""
    domain_dir = Path(domain_dir)
    report = DomainReport()
    path = domain_dir / SCHEMA_FILE
    if not path.is_file():
        report.errors.append(f"no {path}; `elicitor new-domain {domain_dir.as_posix()}` writes one")
        return report
    try:
        schema = load_schema(path)
    except (ValueError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
        report.errors.append(f"{path}: {exc}")
        return report
    report.notes.append(
        f"domain {schema.domain!r}: {len(schema.slots)} slots ({', '.join(schema.slot_names)})"
    )
    _check_slots(schema, report)
    _check_prompts(domain_dir / "prompts", report, weighted=schema.importance is not None)
    _check_data(domain_dir, schema, report)
    _check_session(schema, report)
    return report


def _check_slots(schema: Schema, report: DomainReport) -> None:
    if not schema.description.strip():
        report.warnings.append("the schema has no description; the generic prompts quote it")
    owners: dict[str, set[str]] = {}
    for slot in schema.slots:
        if not slot.question.strip():
            report.errors.append(f"slot {slot.name}: the question template is empty")
        if not slot.description.strip():
            report.warnings.append(f"slot {slot.name}: no description; the prompts read it")
        if slot.kind == ORDINAL and not slot.threshold_question and not slot.unit:
            report.warnings.append(
                f"slot {slot.name}: neither threshold_question nor unit; its yes/no question "
                "will name a bare number"
            )
        by_keyword: dict[str, list[str]] = {}
        for value in slot.values:
            for keyword in dict.fromkeys(value.keywords):
                by_keyword.setdefault(keyword, []).append(value.name)
                if value.name != NO_PREFERENCE:
                    owners.setdefault(keyword, set()).add(slot.name)
        for keyword, values in by_keyword.items():
            if len(values) > 1:
                report.errors.append(
                    f"slot {slot.name}: keyword {keyword!r} belongs to {len(values)} values "
                    f"({', '.join(values)})"
                )
    for keyword, slots in owners.items():
        if len(slots) > 1:
            report.warnings.append(
                f"keyword {keyword!r} is in several slots ({', '.join(sorted(slots))}); an "
                "answer that uses it counts as mentioning each"
            )
    if schema.importance is not None:
        _check_levels(schema, owners, report)


def _check_levels(schema: Schema, owners: dict[str, set[str]], report: DomainReport) -> None:
    """The importance levels' keywords (SPEC Q29): the rule updater looks for them in every
    answer, so one must not belong to two levels, and should not be a value's keyword too."""
    assert schema.importance is not None
    by_keyword: dict[str, list[str]] = {}
    for level in schema.importance.levels:
        for keyword in dict.fromkeys(level.keywords):
            by_keyword.setdefault(keyword, []).append(level.name)
    for keyword, levels in by_keyword.items():
        if len(levels) > 1:
            report.errors.append(
                f"[importance]: keyword {keyword!r} belongs to {len(levels)} levels "
                f"({', '.join(levels)})"
            )
        if keyword in owners:
            report.warnings.append(
                f"[importance]: keyword {keyword!r} of level {levels[0]} is also a value keyword "
                f"in {', '.join(sorted(owners[keyword]))}; an answer that names that value will "
                "be read as stating the importance too"
            )


def _check_prompts(prompts_dir: Path, report: DomainReport, weighted: bool = False) -> None:
    own, generic = [], []
    # `update_importance` is read only in a schema with an [importance] table (SPEC Q32).
    roles = [r for r in ROLE_NAMES if weighted or r != "update_importance"]
    for name in (*(f"{role}.txt" for role in roles), resources.STYLES_FILE):
        path = resources.prompt_file(prompts_dir, name)
        if resources.is_generic(path):
            generic.append(name)
            continue
        own.append(name)
        try:
            if name == resources.STYLES_FILE:
                with open(path, "rb") as f:
                    missing = set(STYLES) - set(tomllib.load(f))
                if missing:
                    report.errors.append(f"{path}: no guide for the styles {sorted(missing)}")
            else:
                load_prompt(path)
        except (ValueError, tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            report.errors.append(f"{path}: {exc}")
    report.notes.append(f"prompts from the domain: {', '.join(own) or 'none'}")
    report.notes.append(f"prompts from the package: {', '.join(generic) or 'none'}")


def _check_data(domain_dir: Path, schema: Schema, report: DomainReport) -> None:
    from elicitor.datagen import expected_files

    try:
        expected = expected_files(domain_dir)
    except ValueError as exc:
        report.warnings.append(f"`make-data` cannot run: {exc}")
        expected = {}
    for path, text in expected.items():
        if not path.exists():
            report.warnings.append(
                f"no {path.name}; run `elicitor make-data {domain_dir.as_posix()}`"
            )
        elif path.read_text(encoding="utf-8") != text:
            report.warnings.append(
                f"{path.name} is out of date; run `elicitor make-data {domain_dir.as_posix()}`"
            )
    catalog = domain_dir / "catalog.jsonl"
    if schema.catalog_source == PROVIDED:
        if not catalog.exists():
            report.warnings.append(
                "catalog = 'provided' but there is no catalog.jsonl; runs and the demo need one"
            )
            return
        _check_catalog(catalog, schema, report)


def _check_catalog(path: Path, schema: Schema, report: DomainReport) -> None:
    try:
        rows = read_jsonl(path)
    except ValueError as exc:
        report.errors.append(f"{path}: {exc}")
        return
    seen: dict[str, int] = {}
    bad = 0
    for line, row in enumerate(rows, start=1):
        try:
            item = Item(id=str(row["id"]), attrs=dict(row["attrs"]))
        except (KeyError, TypeError, ValueError):
            problems = ["needs an id and an attrs table"]
        else:
            problems = item_problems(schema, item)
            if item.id in seen:
                problems.append(f"id {item.id!r} already used by item {seen[item.id]}")
            seen.setdefault(item.id, line)
        if problems:
            bad += 1
            if bad <= 10:
                report.errors.append(f"{path.name}, item {line}: " + "; ".join(problems))
    if bad > 10:
        report.errors.append(f"{path.name}: {bad - 10} more bad items")
    if not rows:
        report.errors.append(f"{path.name}: no items")


def _check_session(schema: Schema, report: DomainReport) -> None:
    """A dialogue of a few turns with the default agent and no LLM, answered by the rule oracle
    at rho = 1 for a persona with every slot's first value: each answer must be understood and
    must raise the probability of the true value. In a schema with importance levels the persona
    has the highest level on every slot, and an importance question must raise that level."""
    from elicitor.questions import IMPORTANCE
    from elicitor.session import Session, understood
    from elicitor.simulator.oracle import OracleSimulator

    truth = {slot.name: slot.concrete_values[0] for slot in schema.slots}
    top = schema.importance.level_names[-1] if schema.importance is not None else None
    importance = dict.fromkeys(schema.slot_names, top) if top is not None else None
    persona = Persona(id="check", split="dev", style="direct", truth=truth, importance=importance)

    def on_truth(belief, question) -> tuple[float, str]:
        if question.kind == IMPORTANCE:
            return belief.importance_prob(question.slot, top), f"level {top!r}"
        return belief.prob(question.slot, truth[question.slot]), repr(truth[question.slot])

    oracle = OracleSimulator(schema, rho=1.0)
    rng = random.Random(0)
    try:
        session = Session(schema, budget=CHECK_TURNS, label="check-domain")
        while (text := session.next_question()) is not None:
            question = session.pending
            assert question is not None
            answer = oracle.respond(question, text, persona, rng)
            slot = schema.slot(question.slot)
            before, wanted = on_truth(session.belief, question)
            turn = session.observe(answer)
            after, _ = on_truth(session.belief, question)
            report.notes.append(f"turn {turn.index}: {text}  ->  {answer}")
            if not understood(turn.parsed):
                report.errors.append(
                    f"turn {turn.index}: the rule updater did not understand {answer!r} "
                    f"(slot {slot.name}); check the labels and keywords"
                )
            elif after <= before:
                report.errors.append(
                    f"turn {turn.index}: {answer!r} did not raise {wanted} on slot "
                    f"{slot.name}; a keyword of another value probably matches it"
                )
    except Exception as exc:  # any failure here is a problem with the domain worth showing
        report.errors.append(f"a {CHECK_TURNS}-turn session failed: {type(exc).__name__}: {exc}")
