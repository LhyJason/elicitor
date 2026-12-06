"""Fixed synthetic catalog of items to recommend (SPEC §10, Decision Q10 B).

Every item has a concrete value on every slot (never `no_preference`), stratified like the
personas so that every value is offered. Ranking items against a belief is the recommender's
job (M3).
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from elicitor.jsonl import read_jsonl, write_jsonl
from elicitor.personas import stratified
from elicitor.schema import Schema

MAX_REPORTED = 20  # bad rows listed in one error


@dataclass(frozen=True)
class Item:
    id: str
    attrs: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        return {"id": self.id, "attrs": self.attrs}


def generate_catalog(schema: Schema, size: int, seed: int) -> list[Item]:
    rng = random.Random(seed)
    columns = {s.name: stratified(s.concrete_values, size, rng) for s in schema.slots}
    return [
        Item(id=f"i{i + 1:03d}", attrs={name: col[i] for name, col in columns.items()})
        for i in range(size)
    ]


def load_catalog(path: str | Path) -> list[Item]:
    return [Item(id=row["id"], attrs=dict(row["attrs"])) for row in read_jsonl(path)]


def save_catalog(path: str | Path, items: list[Item]) -> None:
    write_jsonl(path, (item.to_dict() for item in items))


def item_problems(schema: Schema, item: Item) -> list[str]:
    """What is wrong with an item against the schema: a slot it lacks, a column the schema does
    not have, or a value its slot does not offer (`no_preference` is not an item value)."""
    problems = []
    for slot in schema.slots:
        if slot.name not in item.attrs:
            problems.append(f"no value for slot {slot.name!r}")
        elif item.attrs[slot.name] not in slot.concrete_values:
            problems.append(
                f"{slot.name}: {item.attrs[slot.name]!r} is not one of {list(slot.concrete_values)}"
            )
    extra = sorted(set(item.attrs) - set(schema.slot_names))
    if extra:
        problems.append(f"unknown slots {extra}")
    return problems


def load_catalog_csv(path: str | Path, schema: Schema) -> list[Item]:
    """A catalog from a CSV file (SPEC Q25): a header with `id` and one column per slot, then one
    item per row, each cell the name of one of the slot's values. Every bad row is reported, by
    its line number in the file, in one ValueError."""
    path = Path(path)
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError(f"{path}: empty file")
    header = [cell.strip() for cell in rows[0]]
    expected = ["id", *schema.slot_names]
    missing = [name for name in expected if name not in header]
    extra = [name for name in header if name not in expected]
    if missing or extra or len(set(header)) != len(header):
        raise ValueError(
            f"{path}, line 1: the header must be id plus one column per slot {expected}"
            + (f"; missing {missing}" if missing else "")
            + (f"; unknown {extra}" if extra else "")
            + ("; a column is repeated" if len(set(header)) != len(header) else "")
        )
    items: list[Item] = []
    errors: list[str] = []
    seen: dict[str, int] = {}
    for line, row in enumerate(rows[1:], start=2):
        if not any(cell.strip() for cell in row):
            continue  # blank line
        if len(row) != len(header):
            errors.append(f"line {line}: {len(row)} cells, the header has {len(header)}")
            continue
        cells = dict(zip(header, (cell.strip() for cell in row), strict=True))
        item_id = cells.pop("id")
        problems = [] if item_id else ["empty id"]
        if item_id in seen:
            problems.append(f"id {item_id!r} already on line {seen[item_id]}")
        seen.setdefault(item_id, line)
        item = Item(id=item_id, attrs={name: cells[name] for name in schema.slot_names})
        problems += item_problems(schema, item)
        if problems:
            errors.append(f"line {line}: " + "; ".join(problems))
        else:
            items.append(item)
    if errors:
        more = len(errors) - MAX_REPORTED
        listed = errors[:MAX_REPORTED] + ([f"... and {more} more"] if more > 0 else [])
        raise ValueError(f"{path}: {len(errors)} bad rows\n  " + "\n  ".join(listed))
    if not items:
        raise ValueError(f"{path}: no items")
    return items
