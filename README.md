# Elicitor

[![PyPI](https://img.shields.io/pypi/v/elicitor)](https://pypi.org/project/elicitor/)
[![CI](https://github.com/LhyJason/elicitor/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LhyJason/elicitor/actions/workflows/ci.yml)

An LLM agent that learns what a user wants by asking a few well-chosen questions. It keeps a
probability distribution over the user's preferences, picks each question by expected information
gain, updates the distribution from the free-text answer, and then recommends. Everything runs on
open models served locally or on a GPU cluster; no paid API is needed.

Inspired by an EECS 545 team project.

```bash
pip install elicitor
elicitor demo        # answer the agent's questions yourself; no LLM needed
```

The demo plans a trip. After each answer it shows its belief, one bar per slot with the most
probable value (a leading `>` marks the slot just asked), and at the end the three best catalog
items. A real run, with the answers typed at the `>` prompt; lines marked `[...]` are cut:

```text
$ elicitor demo --budget 3
Planning a holiday trip for one traveller. Agent: sel=eig,upd=rule,phr=tpl, up to 3 questions.
Answer in your own words; an empty line or 'quit' stops early.
[...]
[1/3] What kind of surroundings would you like at your destination?
> the beach
[...]
[2/3] What type of accommodation would you like to stay in?
> a hotel by the sea
[...]
[3/3] What would you most like to spend your time doing?
> surfing and hiking

  climate      #####............... 0.25  (undecided)
  setting      #################... 0.83  beach
  pace         #####............... 0.25  (undecided)
  lodging      #################... 0.83  hotel
  food         #####............... 0.25  (undecided)
> activity     #################... 0.83  adventure
  transport    #####............... 0.25  (undecided)
  budget       #####............... 0.25  (undecided)
  trip_length  #####............... 0.25  (undecided)

[...]
Top recommendations (expected utility under the final belief):
  1. i033  EU 0.66  climate=cold, setting=beach, pace=balanced, lodging=hotel, food=vegetarian, activity=adventure, transport=car, budget=high, trip_length=week
  2. i131  EU 0.64  climate=cold, setting=beach, pace=relaxed, lodging=hotel, food=street_food, activity=adventure, transport=car, budget=low, trip_length=week
  3. i151  EU 0.64  climate=mild, setting=beach, pace=balanced, lodging=hotel, food=street_food, activity=adventure, transport=car, budget=mid, trip_length=weekend
```

To use it from your own code, see [Use it in your own code](https://github.com/LhyJason/elicitor#use-it-in-your-own-code).
[Elicitor-Distill](https://github.com/LhyJason/elicitor-distill) replaces the agent's 32B updater
and the 70B judge with fine-tuned 0.6B to 4B models, so the LLM updater runs on a laptop GPU.

## How it works

The domain is trip planning: 9 slots (climate, setting, pace, lodging, food, activity, transport,
plus budget and trip length as binned constraints), a 200-item synthetic catalog and 60 synthetic
users (12 for development, 48 for evaluation) with known ground truth and one of four answer
styles: direct, vague, rambling or indifferent.

One episode is a dialogue of at most K questions:

1. **Belief.** One categorical distribution per slot, starting from the prior.
2. **Question selection.** `fixed` (schema order), `random`, `max_entropy` (the slot with the
   most uncertainty), `entropy_choice` (the same slot, asked as a choice between its likeliest
   values), `eig` (the open, choice or yes/no question with the largest expected information gain
   under an answer-noise model, computed exactly) and `eig_mc` (expected gain estimated by
   sampling simulated answers from the LLM and running the updater on them).
3. **Simulated user.** llama3.3 70B role-plays the persona in its answer style and is told to
   answer only what was asked; how often it volunteers other slots is measured.
4. **Belief update.** Either a keyword matcher (`rule`) or the LLM (`llm`, qwen3 32B), which
   scores how well the answer fits each value; Bayes' rule is applied in code in both cases.
5. **Recommendation.** The catalog is ranked by expected utility under the belief and scored
   against the true preferences: regret, hit@k and constraint violations.

A schema may also give each slot an importance level that the agent does not know, as the
laptop domain does. The agent can then ask how much a slot matters, utility and regret weigh each
slot by the user's true level, and the selector `evoi` asks the question expected to improve the
recommendation most rather than the belief.

Question wording is a template by default; LLM rewording is one ablation. The full design and
every decision taken along the way are in [docs/SPEC.md](https://github.com/LhyJason/elicitor/blob/main/docs/SPEC.md).

## Results

12 arms × 48 evaluation personas × 5 replicates at K = 3, 5 and 8 (8,160 episodes) on real
models, with the hypotheses frozen before the run. At K = 5:

| selector | updater | mass on truth | MAP accuracy | regret | violations |
|---|---|---|---|---|---|
| `fixed` | `llm` | 0.488 | 0.647 | 0.089 | 1.08 |
| `random` | `llm` | 0.511 | 0.654 | 0.101 | 0.73 |
| `max_entropy` | `llm` | 0.513 | 0.656 | 0.112 | 1.24 |
| `entropy_choice` | `llm` | 0.490 | 0.654 | 0.110 | 1.21 |
| `eig` | `llm` | 0.513 | 0.656 | 0.112 | 1.24 |
| `eig_mc` | `llm` | **0.541** | **0.668** | 0.110 | **0.34** |
| `eig` | `rule` | 0.507 | 0.569 | 0.119 | 1.20 |

Mass on truth is the mean probability the belief puts on the true value of each slot (the
primary metric); MAP accuracy is the share of slots whose most probable value is the true one;
violations count the constraint slots the top recommendation breaks (0 to 2).

![Probability on the true value per turn, K = 5](https://raw.githubusercontent.com/LhyJason/elicitor/main/docs/figures/m5_full/curve_mass_on_truth_K5.png)

Choosing questions by expected information gain does not beat a fixed or random order here:
with nine slots of 3 to 5 values each, question order has little room to matter, and under the
measured answer noise `eig` asks exactly the questions of `max_entropy`. The exception is
`eig_mc`, which estimates the gain by sampling answers from the LLM: +0.027 mass on truth over
`eig` at K = 5 and 0.90 fewer constraint violations (both Holm p < 0.001). The LLM updater
picks the right value more often than the keyword updater without putting more probability on
it, and an LLM judge checked against the true utility tracks it closely (Spearman 0.87) but
changes its verdict with the order of the two items in 28 % of pairs.

A second full run (version 0.2.0, 7,440 episodes, hypotheses frozen before it) uses a laptop
domain built so that question order can matter: 14 slots, uneven priors and an importance
weight per slot. There `eig` beats random order clearly but not the schema's fixed order, which
happens to ask the five constraint slots first and has the fewest violations. `evoi`, which
picks the question expected to improve the recommendation most, lowers regret fastest in the
first turns, but its edge over `eig` is not significant at any budget. No principled selector
ever asked how much a slot matters, so none learned the weights. Of the five hypotheses frozen
before the run (L1 to L5), only L3, `eig` = `max_entropy`, was confirmed; L2, L4 and L5 hold in
part, and L1, the one about `evoi`, does not.

Every hypothesis as the runs found it, the tests, the limits and the judge study:
[docs/RESULTS.md](https://github.com/LhyJason/elicitor/blob/main/docs/RESULTS.md).

The story behind these results, in English and Chinese:
[docs/blog](https://github.com/LhyJason/elicitor/tree/main/docs/blog).

## Quick start

From a clone of the repo:

```bash
pip install -e .
elicitor demo                               # you answer the questions; no LLM needed
elicitor run experiments/m1_no_llm.toml     # no LLM needed; writes results/m1_no_llm/
elicitor run experiments/m2_mock.toml       # every LLM code path on the mock backend
elicitor run experiments/m3_eig.toml        # EIG vs the baselines, rule-based user, no LLM
```

Run the experiments from the repo root; the demo runs from any folder. It asks up to five
questions chosen by `eig`, shows the belief after each answer and ends with the three best
catalog items.
`elicitor demo --selector max_entropy --budget 8` changes the agent; with
[Ollama](https://ollama.com) running locally and `ollama pull qwen3:4b`,
`elicitor demo --updater llm` uses the LLM updater.

Then, for any run folder:

```bash
elicitor health results/m2_mock      # progress and per-role LLM failure rates (also mid-run)
elicitor analyze results/m3_eig      # tables, paired tests and curves in results/m3_eig/analysis/
```

A run into an existing folder resumes; `--fresh` starts over (the LLM reply cache is kept).
`analyze --publish` writes the committed tables in `results_summary/` and figures in
`docs/figures/`, and refuses runs that are incomplete, cut short or made with the mock backend.

## Use it in your own code

A `Session` is one dialogue that your code drives: it hands you the next question, you bring
back the user's answer.

```python
from elicitor import Session

session = Session.from_config()  # travel domain, `eig` + rule updater, no LLM
while (question := session.next_question()) is not None:
    session.observe(input(question + "\n> "))
for rec in session.recommend(3):
    print(rec.item.id, round(rec.expected_utility, 2), rec.item.attrs)
```

`session.belief` is the current distribution per slot, `session.turns` the dialogue so far and
`session.stop_reason` why it ended (budget, confident or exhausted). `Session.from_config(path)`
takes any experiment file; `selector=`, `updater=`, `phraser=` and `budget=` override it. For
your own domain, pass a schema and a catalog:

```python
from elicitor import Session, load_catalog, load_schema

session = Session(
    load_schema("my_domain/schema.toml"),
    catalog=load_catalog("my_domain/catalog.jsonl"),
    selector="max_entropy",
    budget=8,
)
```

The LLM updater needs a client built from an `[llm]` table and the domain's prompt files:

```python
from elicitor import Session
from elicitor.experiments.config import load_config
from elicitor.llm import build_client

config = load_config("experiments/demo.toml")
client = build_client(config.llm, config.prompts_dir, "llm_cache.sqlite")
session = Session.from_config(config, updater="llm", client=client)
```

Two domains ship with the package: travel (schema, catalog and prompts) and laptops (schema and
catalog, with the generic prompts). The laptop domain has importance levels, so `evoi` has
something to aim at:

```python
from elicitor import Session, load_catalog, load_schema
from elicitor.resources import domain_dir

laptop = domain_dir("laptop")
session = Session(
    load_schema(laptop / "schema.toml"),
    catalog=load_catalog(laptop / "catalog.jsonl"),
    selector="evoi",
    budget=5,
)
```

A domain of your own needs only a `schema.toml`: `elicitor new-domain` writes a commented one,
`elicitor check-domain` checks it, and every LLM role falls back to a generic prompt worded from
the schema. See
[Your own domain](https://github.com/LhyJason/elicitor/blob/main/docs/DOMAINS.md).

## Running the full experiment

`experiments/m5_full.toml` is the run above. `cluster/` holds the Slurm scripts: copy
`cluster/local.env.example` to `cluster/local.env`, fill in your account and partition, then run
`cluster/submit.sh cluster/full.sbatch`. The job starts Ollama servers on the GPUs (qwen3:32b for
the agent, llama3.3 70B for the simulated user), runs the grid with resume, checks run health and
publishes the analysis. `elicitor calibrate` measures the answer noise per question type and
`elicitor make-backstories` writes the persona backstories; both results are frozen in the repo.
`cluster/submit.sh cluster/judge.sbatch experiments/m7_judge.toml` runs the judge study on the
finished run and publishes its tables.

## Development

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest
```

CI runs the tests and the no-LLM and mock suites on Linux and Windows.

## License

MIT, see [LICENSE](https://github.com/LhyJason/elicitor/blob/main/LICENSE).
