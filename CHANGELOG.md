# Changelog

All notable changes to [Elicitor](https://github.com/LhyJason/elicitor) are recorded here. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- **Your own domain from one file.** A domain folder needs only a `schema.toml`. Every LLM role
  falls back, one role at a time, to a generic prompt that ships with the package and is worded
  from the schema and its optional `[wording]` table. See
  [Your own domain](https://github.com/LhyJason/elicitor/blob/main/docs/DOMAINS.md).
- **`elicitor new-domain`** writes a commented `schema.toml` to start from, and
  **`elicitor check-domain`** finds mistakes in a domain folder and runs a short dialogue on it.
- **Catalog from a CSV.** `load_catalog_csv` reads your own items from a CSV file.
- **`elicitor calibrate --generic`** reads every calibration answer with the domain's own
  `update` prompt and with the generic one, and reports the paired difference per question type.
- **`elicitor analyze` also writes `questions.csv`**: which slot and question type each arm asks
  at each turn, for any run. The other tables, figures and `results.md` are unchanged.
- **Importance weights** (SPEC, decisions Q28 to Q35). A schema may have an `[importance]` table
  of levels with weights. Each simulated user then has a level per slot that the agent does not
  know, utility is the weighted mean of the match scores, and the agent can ask how much a slot
  matters. The rule updater and the rule oracle handle those questions, and so do the LLM roles:
  a new generic prompt, `update_importance`, reads the level from an answer, the LLM simulated
  user knows how much each slot matters to it, and `eig_mc` imagines answers over value and
  level. `elicitor calibrate` measures how well levels are read; the demo shows the level
  beliefs, `new-domain`'s template has a commented example, and `analyze` adds
  `importance_mass` to its tables. A schema without the table, such as travel, behaves exactly
  as before.
- **Selector `evoi`**: asks the question whose answer is expected to raise the top item's score
  most (expected value of information), computed exactly under the answer model. It needs a
  catalog and works on any schema.
- **A laptop domain** (`data/laptop/`, SPEC decision Q36): 14 slots with 2 to 8 values each,
  priors that are not uniform and importance levels whose prior differs by slot, built so that
  the order of the questions can matter. It has no prompts of its own and ships in the wheel,
  with frozen backstories written by llama3.3. Its priors and weights are made up, not
  measured on real shoppers.
- **Personas follow a slot's prior.** `make-data` now draws a slot's values in proportion to its
  `prior` when the schema sets one. Slots with a uniform prior are drawn exactly as before, so
  travel's personas and every existing persona file are unchanged.
- **`elicitor explain-mc`** (SPEC, decision Q27): a post-hoc, exploratory look at why `eig_mc`
  did better than `eig`, from a run's own records and reply cache, with no new model call.

### Checked

- On the travel domain's 12 development personas, with qwen3:32b as the reader, the generic
  `update` prompt reads an answer as its true outcome with an estimated probability of
  0.994 / 0.950 / 0.875 (open / choice / yes-no questions), against 0.994 / 0.970 / 0.838 for
  travel's own prompt, with no parse failure. The bar, set before measuring, was
  0.96 / 0.94 / 0.82 (SPEC, decision Q26).
- Why `eig_mc` did better than `eig` in the full run: it asks about budget and trip length,
  which `eig` never does. That removes most constraint violations and adds some mass on the
  truth. See [Why `eig_mc` did better](https://github.com/LhyJason/elicitor/blob/main/docs/RESULTS.md#why-eig_mc-did-better-exploratory);
  the tables are in `results_summary/m5_full/explain_mc/`.

### Changed

- The version in the code is 0.2.0 (SPEC M16: it is set before the laptop
  experiment so that the released code can resume and check that run). The version is part of a
  run's fingerprint, so a run folder written by 0.1.0 is not resumed by this version.

### Unchanged

- The travel domain's data, prompts and outputs. Its run fingerprints are unchanged apart from
  the version.

## [0.1.0] - 2026-11-29

The first release of Elicitor: an LLM agent that learns what a user wants by asking a few
questions, each chosen by expected information gain, and then recommends.

### Added

- **`Session` API.** Drive a dialogue from your own code: `next_question()`, `observe(answer)`,
  `recommend(k)`. Selectors, updaters and phrasers are given by name or as your own objects. See
  [Use it in your own code](https://github.com/LhyJason/elicitor#use-it-in-your-own-code).
- **Works after a plain install.** The travel domain (schema, catalog, prompts) and the demo file
  ship in the wheel, so `elicitor demo` and `Session.from_config()` run from any folder.
- **Release workflow.** Builds, checks and uploads to PyPI by trusted publishing.

### Included from earlier work

- Selectors `fixed`, `random`, `max_entropy`, `entropy_choice`, `eig` (exact expected information
  gain) and `eig_mc` (Monte Carlo, with the agent's own LLM); a keyword updater and an LLM
  updater; template and LLM question wording.
- The experiment suite (`run`, `analyze`, `health`, `calibrate`, `judge`, `judge-report`) on
  Ollama, any OpenAI-compatible server, or a mock backend.
- Results of the full run (8,160 episodes) and of the LLM-judge study, with pre-registered
  hypotheses: [README](https://github.com/LhyJason/elicitor#results),
  [full tables](https://github.com/LhyJason/elicitor/blob/main/results_summary/m5_full/results.md).

### Notes

- Python 3.12 or later.
- The prompts are written for the travel domain. A new domain needs its own `schema.toml`,
  catalog and prompt files.
- The version is part of the run fingerprint, so run folders written with 0.0.1 cannot be resumed
  with 0.1.0. The published results were made with 0.0.1 and are unchanged.
- [Elicitor-Distill](https://github.com/LhyJason/elicitor-distill) replaces the 32B updater and
  the 70B judge with fine-tuned 0.6B to 4B models.

[Unreleased]: https://github.com/LhyJason/elicitor/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/LhyJason/elicitor/releases/tag/v0.1.0
