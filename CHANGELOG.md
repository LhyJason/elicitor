# Changelog

All notable changes to [Elicitor](https://github.com/LhyJason/elicitor) are recorded here. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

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
