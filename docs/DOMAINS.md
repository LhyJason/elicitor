# Your own domain

Elicitor ships with two domains, travel planning and choosing a laptop, but the agent knows
nothing about either: a domain is a folder with one file, `schema.toml`, that lists what the agent
can ask about. This page shows how to write one and run the agent on it. The laptop domain
([`data/laptop/`](https://github.com/LhyJason/elicitor/tree/main/data/laptop)) is a complete
example with importance levels and no prompts of its own.

The design is in [`SPEC.md`](https://github.com/LhyJason/elicitor/blob/main/docs/SPEC.md),
decisions Q24 (prompts) and Q25 (commands and catalog).

## In five commands

```bash
elicitor new-domain data/dinner        # writes data/dinner/schema.toml, with comments
# edit data/dinner/schema.toml: your slots, values and keywords
elicitor check-domain data/dinner      # finds mistakes and runs a 3-turn dialogue
elicitor make-data data/dinner         # writes personas.jsonl and catalog.jsonl
elicitor demo experiments/dinner.toml  # answer the questions yourself (file: see below)
```

No prompt files are needed. Every LLM role falls back to a generic prompt that comes with the
package and is worded from your schema (see [Prompts](#prompts)).

## The schema

`elicitor new-domain` writes a working example (choosing a restaurant) that explains every field.
In short:

```toml
domain = "dinner"
description = "Choosing a restaurant for dinner."   # quoted by the generic prompts

[wording]                    # optional
user = "diner"               # default "user"
agent = "restaurant guide"   # default "assistant"
item = "restaurant"          # default "option"

[data]                       # what `make-data` generates
persona_seed = 1
n_dev = 12                   # a multiple of 4, one share per answer style
n_eval = 48
catalog_seed = 2
catalog_size = 100

[no_preference]              # appended to every categorical slot
label = "no particular preference"
keywords = ["no preference", "don't mind", "either way"]

[slot.cuisine]
kind = "categorical"
description = "The kind of food the diner wants."
question = "What kind of food are you in the mood for?"
values = [
    { name = "italian", label = "Italian food", keywords = ["italian", "pasta", "pizza"] },
    { name = "japanese", label = "Japanese food", keywords = ["japanese", "sushi", "ramen"] },
    { name = "mexican", label = "Mexican food", keywords = ["mexican", "tacos", "burritos"] },
]

[slot.price]
kind = "ordinal"             # bins of a number
description = "The price per person, in US dollars."
question = "Roughly how much would you like to spend per person?"
unit = "USD per person"
edges = [20, 50]             # bin boundaries, one fewer than the values
constraint = "at_most"       # an item above the user's bin breaks it; "exact": any other bin
threshold_question = "Would you like to keep it under ${edge} per person?"
values = [
    { name = "low", label = "under $20 per person", keywords = ["under $20", "cheap"] },
    { name = "mid", label = "$20 to $50 per person", keywords = ["$20 to $50", "mid-range"] },
    { name = "high", label = "over $50 per person", keywords = ["over $50", "fancy"] },
]
```

Things worth knowing:

- **Slots and values.** A slot needs at least 3 values; a categorical slot gets `no_preference`
  added, so 2 of your own are enough. A slot may set `prior`, one positive weight per value
  (`no_preference` last); the default is uniform. The agent starts from it, and `make-data`
  gives the simulated users each value in proportion to it, so the prior is right on average.
- **Labels** are what the agent says when it offers a value ("Would you prefer Italian food,
  Japanese food, or Mexican food?"), so write them as phrases that read well in a question.
- **Keywords** are what the rule updater (the agent that needs no LLM) looks for in an answer,
  as whole words, case-insensitive; a keyword after "not", "no" and similar words counts as
  ruled out. A label is always a keyword too. The same keyword must not appear in two values of
  one slot.
- **Descriptions** of the domain and the slots are read by every LLM prompt. Write them for a
  reader who knows nothing about your domain.

## How much each slot matters

By default every slot counts the same. Add an `[importance]` table and every simulated user gets
an importance level per slot, which the agent does not know and can ask about ("How much does
the price matter to you?"). An item's utility is then the weighted mean of its match scores, and
the agent ranks items by expected weight times expected match.

```toml
[importance]
levels = [                   # at least two; weights positive and increasing
    { name = "minor", weight = 0.5, label = "nice to have", keywords = ["not a big deal"] },
    { name = "normal", weight = 1.0, label = "important", keywords = ["matters to me"] },
    { name = "major", weight = 2.0, label = "a must", keywords = ["essential", "deal-breaker"] },
]
prior = [0.3, 0.5, 0.2]      # one weight per level; default uniform
question = "How much does {topic} matter to you?"   # this is the default

[slot.price]
topic = "the price"              # what {topic} becomes; default: the slot's name
importance_prior = [0.1, 0.3, 0.6]   # this slot's own prior over the levels
# ... the rest of the slot as before
```

- A level's **label** completes "That is ... for me." (the simulated user's answer) and is a
  keyword, like a value's label. The rule updater looks for the level keywords in every answer
  on a slot, also in answers about the slot's value ("16 GB, that is a must"), so keep them
  apart from the keywords of your values; `check-domain` warns when they collide.
- A user with **no preference** on a slot has no level there, and the slot does not count in
  their utility.
- `make-data` writes a level per slot into `personas.jsonl`, drawn by the priors. Run it again
  after adding the table.
- The selector **`evoi`** asks the question whose answer is expected to raise the best item's
  score most, where `eig` asks the one that removes the most uncertainty. It needs a catalog and
  works with or without the table.
- The LLM roles handle importance too. The LLM updater reads the levels with one more prompt,
  `update_importance.txt` (generic, like the others; a domain may ship its own), both from the
  answer to "how much does it matter?" and from an answer about the value that says it. The LLM
  simulator's profile says how much each slot matters, and `eig_mc` imagines users with a value
  and a level. `elicitor calibrate` on a weighted schema also measures how well the levels are
  read.

Without the table nothing changes. The details are in the SPEC, decisions Q28 to Q35.

## Checking a domain

`elicitor check-domain <dir>` exits with 1 if it finds an error. It reports:

- errors: a schema that does not load (a missing key, too few values, bad edges, an unknown key
  in `[wording]` or `[data]`), an empty question, a keyword shared by two values of one slot, a
  prompt file of yours without its `### system` and `### user` parts, a `styles.toml` of yours
  without all four styles, a catalog item with a value its slot does not offer;
- warnings: a slot without a description, a keyword that appears in two slots, personas or
  catalog missing or out of date;
- which prompt files are yours and which come from the package;
- a dialogue of 3 turns with the default agent (`eig`, rule updater, no LLM), answered by a
  simulated user who wants every slot's first value. An answer the rule updater cannot read, or
  reads as the wrong value, is an error: it usually means a label or keyword clash.

## Running experiments and the demo

An experiment file names the domain and the folder that holds it:

```toml
name = "dinner"
domain = "dinner"
data_dir = "../data"     # relative to this file
seed = 1
budgets = [3]
selectors = ["eig"]
updaters = ["rule"]      # "llm" needs an [llm] table, see experiments/demo.toml
```

With it, `elicitor run`, `analyze`, `health`, `calibrate` and `demo` work as they do on travel.
`provider = "mock"` under `[llm]` runs every LLM path without a server, which is how the tests
check a new domain end to end.

From Python, a `Session` takes the schema and a catalog:

```python
from elicitor import Session
from elicitor.catalog import load_catalog
from elicitor.schema import load_schema

session = Session(
    load_schema("data/dinner/schema.toml"),
    catalog=load_catalog("data/dinner/catalog.jsonl"),
    budget=3,
)
```

## Your own catalog

`make-data` invents a catalog that offers every value equally often. To recommend from real
items, keep them in a CSV file with an `id` column and one column per slot, each cell the name of
a value (not its label):

```text
id,cuisine,price
trattoria-roma,italian,mid
sushi-bar,japanese,high
```

```python
from elicitor.catalog import load_catalog_csv
from elicitor.schema import load_schema

schema = load_schema("data/dinner/schema.toml")
items = load_catalog_csv("restaurants.csv", schema)  # reports every bad row by line number
```

Pass `items` to `Session(schema, catalog=items)`. For runs and the demo, which read
`catalog.jsonl`, write it once with `save_catalog("data/dinner/catalog.jsonl", items)` and mark
it in the schema, so `make-data` neither overwrites nor checks it (`catalog_size` and
`catalog_seed` are then not needed):

```toml
[data]
catalog = "provided"
```

## Prompts

Each LLM role (`update`, `phrase`, `simulate`, `imagine`, `backstory`, and the judge study's
`plan`, `judge`, `pair`) reads `data/<domain>/prompts/<role>.txt` if that file exists, and
otherwise the generic `<role>.txt` in the package (`src/elicitor/prompts/`). The answer styles of
the LLM simulator fall back the same way (`styles.toml`). So you can override one prompt and keep
the rest. A prompt is read when its role is first used, so a run that only uses the LLM updater
reads only `update.txt`.

A prompt file has a `### system` and a `### user` part with `$name` placeholders. Every prompt can
use these, filled from the schema:

| Placeholder | Value |
|---|---|
| `$user_noun`, `$agent_noun`, `$item_noun` | the `[wording]` table, or `user`, `assistant`, `option` |
| `$domain_description` | the schema's `description` |
| `$topic_list` | the slot names, comma-separated |
| `$near_miss_rule` | a rule line naming the ordinal slots ("a near miss is better than a far miss"), empty without any |

The other placeholders are filled per call; copy the generic file of a role to see which. The
generic prompts are travel's prompts with travel taken out. On travel's 12 development personas,
with qwen3:32b as the reader, the generic `update` prompt read answers as their true outcome with
an estimated probability of 0.994 / 0.950 / 0.875 (open / choice / yes-no questions), against
0.994 / 0.970 / 0.838 for travel's own prompt (SPEC Q26).

If you write your own `update.txt`, `elicitor calibrate <experiment file> --generic` tells you
whether it reads better than the generic one: every calibration answer is read by both, and
`calibration.json` gives the reading accuracy of each (`llm` and `llm_generic`) and the paired
difference per question type.

Runs record a fingerprint of everything that changes their result, so that a run folder is never
resumed with different settings. It covers every file in the domain folder and the generic prompt
files the run reads; a run that reads none of them keeps the fingerprint it had before 0.2.
