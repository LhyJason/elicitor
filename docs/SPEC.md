# Elicitor — design spec (v1, 2026-10-22)

Design decisions are marked **Decision Qn** with the options considered and the choice; §0 indexes them.
The code is written from this file. A changed decision is recorded here before the code changes.

---

## 0. Decision index

| Q | Topic | Choice | Status |
|---|---|---|---|
| Q1 | Project name | Elicitor (package `elicitor`) | settled |
| Q2 | Domain | domain-agnostic core, travel as the first domain | settled |
| Q3 | Slot schema | 6–8 categorical + 2 binned numeric constraints, written fresh | settled |
| Q4 | Personas | generated from the schema with a seed; 12 dev + 48 eval | settled |
| Q5 | Belief representation | factorized categorical per slot | settled |
| Q6 | Belief updater | LLM likelihoods + Bayes rule; rule matcher as the no-LLM baseline | settled |
| Q7 | Question types and EIG | analytic EIG + one small Monte Carlo EIG arm; add choice questions | settled |
| Q8 | Stopping rule | budget K plus a confidence threshold τ | settled |
| Q9 | Question phrasing | templates by default, LLM phrasing as one ablation | settled |
| Q10 | Recommendation target | fixed synthetic catalog (objective regret); LLM judge checked against it (M7) | settled |
| Q11 | User simulator | LLM simulator for experiments, rule oracle for tests | settled |
| Q12 | Experiment grid | selector × updater factorial, 5 replicates, phrasing as a separate ablation | settled |
| Q13 | Hypotheses | frozen in this file before the full run | settled |
| Q14 | Models per role | agent qwen3:32b; simulator and judge llama3.3:70b (different family) | settled |
| Q15 | Structured outputs | pydantic models → JSON schema per role | settled |
| Q16 | Config and CLI | TOML experiment files + one `argparse` CLI | settled |
| Q17 | Packaging and tooling | `src/` layout, pyproject, ruff, pytest, CI on the mock backend | settled |
| Q18 | License | MIT | settled |
| Q19 | Results in the repo | summary tables + figures committed; raw runs as a release asset | settled |
| Q20 | Live demo | terminal chat where a human answers the questions | settled |
| Q21 | Use from other code | a `Session` class driven by the caller; the travel domain ships in the wheel | settled |
| Q22 | First release | 0.1.0 on GitHub and on PyPI by trusted publishing | settled |
| Q23 | README first screen | badges, demo output and the K = 5 table up front; full results in `docs/RESULTS.md`; `CHANGELOG.md`, `CITATION.cff` | settled |
| Q24 | Prompts for any domain | per-role fallback to generic prompts in the package, worded from the schema | settled |
| Q25 | Starting a domain | `new-domain` and `check-domain` commands; a domain's own catalog from a CSV | settled |
| Q26 | Checking the generic prompts | travel's calibration answers read by its own and the generic `update` prompt in one job; frozen bar 0.96 / 0.94 / 0.82 | settled |
| Q27 | Explaining `eig_mc` at K = 5 | a post-hoc, exploratory analysis of the run's own records (questions per turn, Monte Carlo against analytic EIG, replay); no new model call, no test | settled |
| Q28 | Importance weights: representation | discrete levels per slot in an optional `[importance]` table; a second categorical per slot in the belief; off without the table | settled |
| Q29 | Asking for importance and reading it | a fourth question type `importance`; the answer model of Q7 A on the level; level keywords for the rule updater | settled |
| Q30 | Ranking and metrics with weights | rank by expected weight times expected match; normalized weighted utility and regret; `importance_mass`; violations as before | settled |
| Q31 | Selector `evoi` | exact one-step expected value of information on the top item's score; ties to the larger EIG | settled |
| Q32 | Reading importance with an LLM | a separate agent role `update_importance`; called on importance questions and, after the value reading, on value answers in a weighted schema; `update.txt` unchanged | settled |
| Q33 | The LLM simulator and phraser with importance | the level's label in the persona's profile, importance wording through the existing placeholders; no prompt file changes; mock with ρ 0.8 and volunteering 0.25 | settled |
| Q34 | `eig_mc` with importance | importance questions on the shortlist; imagined answers over value and level; gain over both entropies of the slot | settled |
| Q35 | Calibrating the reading of importance | `calibrate` adds the `importance` type and the reading of levels volunteered in value answers; no bar in M15, frozen in M16 | settled |
| Q36 | The laptop domain | 14 slots, 2 to 8 values, priors that are not uniform, importance priors by slot; generic prompts only; personas drawn by the slot's prior | settled |
| Q37 | Models and reading for the laptop runs | agent Qwen4-35B-A3B, simulator llama3.3 70B; the LLM updater reads levels from importance questions only (`volunteered = false`) | settled |
| Q38 | Hypotheses of the laptop experiment | L1–L5, frozen before any LLM call on the domain; primary metric regret for the selectors that use weights, mass on truth for the others | settled |
| Q39 | `eig_mc`'s reader of imagined answers | reads levels from value answers only if the LLM updater of the run does (`volunteered` of `[updater.llm]`) | settled |
| Q40 | The 0.2.0 release | the code, data and version that made the laptop run, released unchanged as in Q22; documentation and metadata only | settled |

**Also fixed:** Python 3.12. No paid LLM APIs: every role runs on Ollama (local or on a Slurm GPU
node) or on a deterministic mock. English README with results. Sole author.

---

## 1. Goal and scope

**Pitch.** An LLM agent that learns what a user wants through a short dialogue. It keeps a
probability distribution (belief) over the user's preferences, picks each question by how much it
is expected to reduce uncertainty, updates the belief from the free-text answer, and then
recommends.

**Research question.** With a fixed budget of questions, how much do (a) principled question
selection and (b) LLM-based belief updates improve what the agent knows and what it recommends?

**Deliverables.** Installable Python package with a CLI; experiment suite that runs end to end on
the mock backend in under a minute and on a real model locally or on a cluster; README with results
and figures (since Q23 the full results are in `docs/RESULTS.md`, linked from the README).

**Non-goals.** Paid APIs, fine-tuning, real human studies, a web front end (beyond Q20).

**Size limits.** The project stays small on purpose:
- Scope is M0–M6; M7 adds at most one extension.
- The full experiment finishes in one cluster job of at most 12 h wall time on at most 4 GPUs.
  Smoke runs stay under 1 h.
- If the measured rate (M5 smoke run) projects past 12 h, the grid is cut, in this order: fewer
  replicates (down to 3), drop K = 8, fewer Monte Carlo samples. The time limit is not extended.
- M7 (the judge study, Q10) runs no new dialogues: a smoke job under 1 h and one judge job of at
  most 3 h on at most 4 GPUs. If the smoke projects past 3 h, the second judge (self-preference,
  Q10) is dropped first, then the pairwise test.

## 2. Terms

slot · value · constraint · belief · question · answer · turn · episode · persona · catalog item ·
arm (one configuration of the agent) · replicate (one seed of an arm over all personas).

## 3. Domain and schema

The core knows nothing about travel; a domain is a schema file plus prompt templates.

> **Decision Q2 — domain.**
> A: travel planning only. B: domain-agnostic core, ship travel first. C: a different domain
> (restaurants, laptops, apartments).
> *Chosen B:* little extra work if the schema is data from the start, and a second domain later
> (§17, M7) shows the method generalizes.

> **Decision Q3 — slot schema.** How many slots, which values, whether every slot has an explicit
> "no preference" value, and how numeric constraints are handled.
> *Chosen:* 6–8 categorical preference slots with 3–5 values each, every one with a
> `no_preference` value; 2 numeric constraints (budget, trip length) binned into 4–5 ordinal bins
> so that entropy and EIG treat all slots the same way. Slot list written fresh for this project.

Schema file sketch (format only, slots TBD):

```toml
[slot.example_slot]
kind = "categorical"            # or "ordinal" for binned numeric constraints
values = ["a", "b", "c", "no_preference"]
prior = "uniform"               # or explicit weights
description = "what this slot means, used in prompts"
```

*M3 additions.* An ordinal slot may set `threshold_question`, the template of its yes/no question
"below this bin edge?" with an `{edge}` placeholder (§8), and `constraint`, how a catalog item
can break it (§10): `"at_most"` (the item must not lie in a higher bin than the user's, e.g. the
budget) or `"exact"` (the item must lie in the user's bin, e.g. trip length; the default).
Only ordinal slots are constraints.

> **Decision Q24 — prompts for any domain (M11).** Until M10 a domain had to bring all eight
> prompt files and `styles.toml` (§14), all written for travel, and the `update` role's
> no-preference note named "the traveller" in code. Options: (A) leave it, so a new domain
> copies travel's prompts and rewrites them; (B) generic prompts shipped in the package, used
> per role when the domain has no file of its own, worded from the schema; (C) an LLM writes a
> domain's prompts from its schema. *Chosen* B. C is postponed to 0.3.
>
> *In detail.*
> - Each role reads `data/<domain>/prompts/<role>.txt` when that file exists, otherwise the
>   generic `src/elicitor/prompts/<role>.txt` (installed as `elicitor/prompts/`); `styles.toml`
>   falls back the same way. A domain may override any subset of the nine files or none.
>   Travel has all nine, so it reads exactly the files it read before.
> - A role's prompt is read on its first call, not when the client is built: a run that only
>   uses the LLM updater reads `update.txt` and nothing else, and a broken file only fails the
>   roles that use it.
> - Optional `[wording]` table in `schema.toml`: `user` (default "user"), `agent` (default
>   "assistant") and `item` (default "option"). Every prompt, generic or the domain's own, can
>   use these placeholders, filled from the schema: `$user_noun`, `$agent_noun`, `$item_noun`,
>   `$domain_description` (the schema's `description`; when empty, "Helping the <user> choose
>   the right <item>."), `$topic_list` (the slot names, comma-separated) and `$near_miss_rule`
>   (a rule line naming the ordinal slots, "For a, b, a near miss is better than a far miss.";
>   empty when there are none). The names are not `$user` or `$item`: `$item` is already the
>   item lines of the `plan` and `judge` prompts. On a clash the call's own context wins (there
>   is none today). Placeholders a template does not use are ignored, so travel's rendered
>   messages, and with them the LLM cache keys, do not change.
> - `update`: the travel note stays word for word under `$no_preference_note`. The updater also
>   passes `$no_preference_rule`, the same sentence with the schema's user noun, which only the
>   generic template uses. Both are empty for ordinal slots, as before.
> - The generic prompts follow travel's wording with travel taken out. The generic
>   `styles.toml` replaces "the trip" in `rambling` by "the question"; the generic `plan`,
>   `judge` and `pair` replace travel's rule on the budget and the trip length by
>   `$near_miss_rule`; the generic `backstory` forbids the slot names (`$topic_list`) instead of
>   travel's list of travel topics.
> - The mock provider is unchanged. Its rambling wrapper still mentions trips; it only feeds CI.
>
> *Fingerprint.* The run fingerprint (§15) also hashes every packaged prompt file that the run
> reads: `update.txt` for the LLM updater or `eig_mc`, `phrase.txt` for LLM phrasing,
> `imagine.txt` for `eig_mc`, `simulate.txt` and `styles.toml` for the LLM simulator, each only
> when the domain has no file of its own. They are hashed after the domain's files, under the
> name `package:prompts/<file>`, so they cannot be mistaken for a domain file. A run that reads
> none adds no bytes, so travel's fingerprints do not change (under version 0.0.1 `m5_full`
> still gives `1d7d03d877b0093a`), and neither do those of runs that use no LLM.
>
> *Not settled here.* Whether the generic prompts read answers as well as travel's own is
> measured on travel's dev personas with a real model (M12), against a bar set before the
> measurement.

> **Decision Q25 — starting a domain (M11).** *Chosen* two commands and a catalog loader; no
> wizard and no LLM.
>
> - `elicitor new-domain <dir>` writes a commented `schema.toml` with two categorical slots, one
>   ordinal slot, `[wording]` and `[data]`, and names the next steps (`check-domain`,
>   `make-data`). It writes no prompt files (Q24) and refuses to overwrite a schema.
> - `elicitor check-domain <dir>` reports errors and warnings and exits with 1 on any error.
>   Errors: the schema does not load (a missing key, fewer than 3 values, bad edges, an unknown
>   `[wording]` or `[data]` key); a slot with an empty question template; the same keyword in
>   two values of one slot, `no_preference` included; a domain prompt file without its two
>   sections; a domain `styles.toml` without every persona style; a catalog item that misses a
>   slot or has a value the slot does not offer. Warnings: a slot without a description (the
>   prompts read it); a keyword shared by two slots; personas or a generated catalog missing or
>   out of date (`make-data`). It lists which prompt files come from the domain and which from
>   the package. Last, it runs a `Session` of 3 turns (`eig`, rule updater, templates, no
>   LLM), answered by the rule oracle at ρ = 1 for a persona with every slot's first value, and
>   reports as an error any answer the rule updater does not understand.
> - `load_catalog_csv(path, schema)` reads a catalog from a CSV file: a header with `id` and one
>   column per slot, each cell the name of one of that slot's values other than
>   `no_preference`, ids non-empty and unique. Every bad row is reported by its line number in
>   one `ValueError`. `Session(schema, catalog=...)` already takes any list of items.
> - `[data] catalog = "provided"` (default `"generated"`) marks `catalog.jsonl` as written by
>   hand: `make-data` neither writes nor checks it, and `catalog_size` and `catalog_seed` are
>   not needed. Runs still read `catalog.jsonl`; `save_catalog(path, load_catalog_csv(...))`
>   writes it from a CSV.

> **Decision Q26 — checking the generic prompts on travel (M12).** Q24 left open whether the
> generic prompts read answers as well as a domain's own. Travel is the only domain with its own
> prompts and a measured reading accuracy, so the check reads travel's calibration answers with
> the generic `update` prompt and with travel's `update` prompt, and compares the two.
>
> *Frozen bar (written 12-06, before any measurement).* With qwen3:32b reading, the generic
> `update` prompt passes when, for every question type, its $\hat\rho$ (the LLM updater's
> estimate of §7, as `calibrate` writes it, not rounded) is at least 0.96 / 0.94 / 0.82 for
> open / choice / yes/no, that is at most 0.03 below the 0.99 / 0.97 / 0.85 travel's own prompt
> gave in M5, and its parse-failure rate (failed parses per attempt, as `health` counts them) is
> below 1 %. Nothing else decides. The bar stays as written if travel's own prompt reads worse
> in the same job than in M5; that is reported as a sign that the conditions moved.
>
> *What is compared with what.* The M5 measurement of §7: `elicitor calibrate
> experiments/m5_smoke.toml`. The M12 job runs the same file, so the same 12 dev personas and
> frozen backstories, the same 540 questions (seed 7000), the same simulator (llama3.3 70B with
> travel's `simulate` prompt and styles), the same reading model and settings (qwen3:32b,
> `think` off, `num_ctx` 2048) and the same scoring. The only difference is the `update` prompt.
> Both prompts read every answer in the same job, so the comparison is paired, answer by answer.
> Travel's schema has no `[wording]`, so the generic prompt calls the two sides "user" and
> "assistant" and quotes travel's `description`; a domain that sets `[wording]` gives the model
> more context, not less.
>
> *How.* `elicitor calibrate <file> --generic` adds a third reader, `llm_generic`: the LLM
> updater with the same model, settings, server and reply cache, whose `update` role reads the
> package's `update.txt` whatever the domain has (other roles are unchanged, the simulator
> included). `calibration.json` then also holds its $\hat\rho$ per type, the paired difference
> `llm_generic` − `llm` per type with a 95 % bootstrap CI over personas, its call statistics
> (`llm_generic`, apart from the main client's) and the file and SHA-256 of the `update` prompt
> each LLM reader used. Without `--generic` the outputs are what they were. Calibration now asks
> every question first and reads the answers second (same answers, same readings), so one GPU
> suffices: the M12 job (`cluster/m12_generic.sbatch`) runs one Ollama server that holds one
> model at a time, llama3.3 70B while the simulator answers, then qwen3:32b while both prompts
> read. A later attempt into a new folder starts from the first attempt's reply cache, so it
> reads the same answers.
>
> *Rejected.* (A) A derived domain folder, a copy of travel without prompt files written by a new
> command: every role would fall back, the simulator too, so the answers would change along
> with the reader; the copied personas and backstories could drift from the originals; and the
> command has no other use. (B) A switch in the experiment file (`[llm] generic_prompts`) read
> by every command: it needs a second calibration whose answers equal the first only through a
> shared reply cache, a rule for the fingerprint, and nothing else needs it yet. (C) A
> `calibrate` option that ignores all of the domain's prompt files: the problem of A for the
> simulator. (D) A `[wording]` for travel ("traveller", "travel agent"): it cannot go into
> travel's schema (§15, the fingerprint), and it would be a choice made for this test; the
> defaults are the harder case.
>
> *Not covered.* The generic `simulate` prompt and styles write answers rather than read them;
> a new domain measures its own ρ with its own simulator (M15, M16). `run`, the fingerprint,
> `data/travel/` and every rendered travel message are unchanged.
>
> *Local sanity run.* Before the cluster job, the same calibration runs on a small model through
> Ollama on the development laptop (`experiments/m12_ollama.toml`, one model for both groups).
> It only looks for obvious prompt problems (parse failures, a reader far below the other); its
> numbers are labelled as such and decide nothing.
>
> *If the bar is missed.* The generic prompts are revised looking only at the 12 dev personas
> (this job's `answers.jsonl`), never at the 48 evaluation personas, and measured again by a new
> job into a new folder. Travel's prompts and `data/travel/` stay as they are. Every attempt is
> reported in the M12 row (date, code commit, $\hat\rho$ per type for both readers, parse-failure
> rate), the failed ones included; none is dropped or replaced.
>
> *Exploratory, outside the bar: Qwen4 as a candidate agent model (added 12-06, before any
> measurement).* Qwen4-35B-A3B (Ollama `qwen4:35b-a3b`, a mixture of experts with about 3B of
> its 35B parameters active per token, about 36 GB at 4 bits, Apache 2.0, released 12-04) may
> serve as the agent model of the laptop domain. A second job (`cluster/m12_qwen4.sbatch`, one
> GPU, run after the acceptance job) reads the same 540 answers with it: its experiment file
> (`experiments/m12_qwen4.toml`) is `m5_smoke.toml` with only the agent model changed, and it
> starts from the acceptance job's reply cache, so every simulator call is a cache hit and the
> answers are identical (the job stops instead of asking the simulator again). It reports, for
> travel's `update` prompt and for the generic one: $\hat\rho$ per type next to qwen3:32b's on
> the same answers, with the paired difference and its CI; the parse-failure rate; the seconds
> per request and completion tokens per request at the same server parallelism as qwen3's
> reading in the acceptance job (4); the requests per second; the Ollama version (at least
> 0.40.21, the first that runs the model) and the model's digest. A one-request probe before the
> calibration shows whether the model honours `think = false`. No threshold is attached, the
> numbers never enter the bar above, and which model is the agent of the new domain is decided
> in M16, before its hypotheses are frozen.

> **Decision Q36 — the laptop domain (M16).** The second domain of the experiments,
> `data/laptop/`, is built so that the order of the questions can matter, which travel did not
> allow (Q27: uniform priors, 3 to 5 values a slot, equal weights, and K = 8 asked nearly all 9
> slots). It differs from travel in four ways, all in its `schema.toml`:
>
> - **14 slots** (5 ordinal: budget, screen size, weight, memory, storage; 9 categorical: main
>   use, operating system, graphics, battery, screen type, ports, keyboard, noise, colour), so
>   K = 3 / 5 / 8 leaves most of them unasked.
> - **Priors that are not uniform** on 13 slots: most shoppers want an all-day battery (0.6) and
>   16 GB of memory (0.5); the colour is flat over 8 values and `no_preference`.
> - **2 to 8 concrete values** a slot (battery, graphics and noise 2; colour 8).
> - **Importance** (Q28) with travel-like levels (minor 0.5, normal 1, major 2, prior
>   0.3 / 0.5 / 0.2) and a prior of its own on 12 slots: major is most likely for the budget
>   (0.7), the main use (0.6) and the operating system (0.5); minor for the colour (0.8), the
>   ports (0.6) and the keyboard (0.55). The colour is thus the most uncertain slot at the prior
>   and the one that matters least, which is where `eig` and `evoi` part.
>
> Memory and storage are ordinal with the `exact` constraint (more than the shopper wants is
> money wasted), budget and weight `at_most`; screen size `exact`. The domain has no prompts of
> its own: every role reads the generic prompts (Q24), with the wording shopper / shop assistant /
> laptop. 12 dev and 48 eval personas, a catalog of 200 items (seeds 20261601 and 20261602).
> The priors and weights are made up, not measured on real shoppers; this is a limit of every
> result on the domain, beside the simulated users.
>
> *Personas follow the prior.* Before M16 `make-data` drew every slot's values equally often and
> ignored a slot's `prior`, so on a domain with priors the agent would have started from a
> prior that is wrong on average. Now a slot whose prior is not uniform gets value counts in
> proportion to it (largest remainder over the 60 personas, as for the levels in Q28); a slot
> with a uniform prior is drawn exactly as before, so the persona files of travel and of the
> phone test domain are byte-identical. The catalog is still drawn uniformly, so every value is
> offered about equally often.
>
> *Design check (12-07, before any LLM call on the domain).* `experiments/m16_oracle.toml`: the
> 12 dev personas, 10 replicates, the rule oracle at ρ 0.9 / 0.9 / 0.85 / 0.75 (open / choice /
> yes-no / importance, no volunteering) and the rule updater at the same ρ. The selectors part
> as designed: `eig` and `max_entropy` ask colour, main use, budget at turns 1 to 3 in every
> episode; `evoi` asks the main use first in every episode and then the operating system, the
> graphics or the budget, and never the colour in the first three turns. Neither asks an
> importance question. `evoi` − `eig` on regret: −0.007 [−0.061, +0.058] / −0.003
> [−0.036, +0.034] / −0.023 [−0.049, +0.000] at K = 3 / 5 / 8; on mass on truth −0.015 /
> −0.030 / −0.053 (all CIs below 0), as expected of a selector that does not aim at it. `eig` −
> `fixed` on regret −0.053 / −0.102 / −0.013 and on mass on truth +0.015 / +0.025 / +0.021. So
> the design leaves a difference in the questions asked, and a small one in regret; with 14
> slots any one slot carries little of the utility. Sharper weights (0.25 / 1 / 4) gave −0.040 /
> −0.003 / −0.019 and were not adopted: the levels stay those of the plan and of the phone test
> domain.

## 4. Personas

A persona = ground-truth value for every slot + an answer style + a short backstory.

> **Decision Q4 — persona generation and count.**
> *Chosen:* sample ground truth from the schema with a fixed seed (stratified so every value
> appears), cross with 3–4 answer styles (direct, vague, rambling, indifferent), have an LLM write a
> 2–3 sentence backstory once, then freeze everything to `data/<domain>/personas.jsonl`.
> Split 12 dev personas (prompt tuning only) and 48 eval personas (reported results only).
>
> *Backstories (M2):* kept in a separate `data/<domain>/backstories.jsonl` (persona id → text) and
> merged at load time, so `make-data --check` stays deterministic without an LLM. They are written
> once in M5 with the simulator model and then frozen; until then the simulator works without them.
>
> *Backstories in detail (M5):* `elicitor make-backstories <experiment file>` asks the `user`
> model group (role `backstory`, temperature 0.8) for every persona, dev and eval. The prompt gets
> only the answer style, never the ground truth, and asks for 2–3 sentences about who the person
> is (work, household, an everyday hobby) with nothing about travel, places, weather, food,
> lodging, money or time off. The backstory therefore cannot contradict the profile, and it adds
> no preference the simulator could leak. A backstory in which the leakage keywords (§9) find any
> slot value is drawn again with the next seed, up to 5 draws; the command reports any that stay
> flagged. The file is then committed and never regenerated: the command refuses to overwrite it
> without `--force`.
>
> *Written 10-22 (M5 smoke job, llama3.3):* 60 backstories, 61 calls, one redrawn, none still
> flagged; SHA-256 `c7ba7629…`. They are bland but on topic (jobs, household, a hobby; gardening
> and accounting recur). One defect is kept as frozen: p006's last sentence is cut off and ends
> in a stray non-ASCII character. p006 is a dev persona, so no reported number depends on it.
>
> *Laptop, written 12-08 (M16 smoke job 509341, llama3.3, the generic `backstory` prompt):* 60
> backstories, 74 calls in 435 s, 10 drawn more than once; SHA-256 `3d867d79…`. One stays
> flagged after 5 draws and is kept as frozen, as p006 was: p045 (eval, true main use `office`)
> is an accountant who spends free time "browsing social media", and "browsing" is a keyword of
> `office` itself. The prompt never sees the ground truth, so the hint agrees with the true value
> by chance; M17's results on p045 carry it.

## 5. Belief model

For each slot $s$, a categorical distribution $b_s(v)$ over its values, starting from the schema
prior. Uncertainty of a slot: $H(b_s) = -\sum_v b_s(v)\log b_s(v)$.

> **Decision Q5 — representation.**
> A: factorized categorical per slot. B: joint distribution over slot pairs (captures correlations).
> C: Dirichlet pseudo-counts per slot.
> *Chosen A* for the main system. Note that with A and single-slot questions, EIG reduces almost
> to max-entropy (see §7); B or C are possible extensions.

## 6. Belief updaters

Interface: `update(belief, question, question_text, answer_text) -> belief` plus a log record of
what was parsed. The question text is passed because with LLM phrasing (§8) the wording varies.

> **Decision Q6 — updater family.**
> A: rule/keyword matcher (no LLM). B: LLM returns a likelihood score for each value of the asked
> slot(s); posterior $\propto$ prior $\times$ likelihood$^\beta$ (β tempers over-confidence).
> C: LLM writes the posterior directly.
> *Chosen B as the main updater and A as the no-LLM baseline;* C only if time allows. B keeps
> Bayes rule in code (testable, explainable) and the LLM only does language understanding.
> Answers may mention slots that were not asked; B should score those too (settled in M2 on dev personas).
>
> *B in detail (M2):* the LLM sees the slot description, its values with labels, the question as
> asked and the answer. It returns a short evidence quote and an integer score $s_v \in [0, 10]$
> per value: how well the answer fits a user whose true preference is $v$ (equal scores when the
> answer says nothing about the slot). Likelihood
> $\ell_v = \left(\frac{s_v + \delta}{10 + \delta}\right)^\beta$ with smoothing $\delta = 0.5$, so a
> score of 0 never rules a value out, and $\beta = 1$ by default. Temperature 0. An empty answer
> skips the call. *Unasked slots:* scored only if the leakage rate (§9) measured with the LLM
> simulator on the dev personas exceeds 10 % of answers; otherwise v1 scores the asked slot only.
> *Settled in M2 (dev smoke 3, §9): 3.9 % hand-checked, 8.9 % by keyword, so the asked slot only.*
>
> *Choice and yes/no questions (M3).* The rule updater first reads the answer as one or more
> outcomes of the question's answer model (§7): for a choice question, the offered values it
> names, else "other" when it names another value, a no-preference phrase or a "none of them"
> phrase; for a yes/no question, the first yes or no phrase, else "yes" when it names a value in
> the question's set and "no" when it names one outside it. The likelihood then has the same form
> as for open questions with the outcomes in place of the values: a value whose noise-free outcome
> was named keeps weight 1, every other value gets
> $\varepsilon = (1-\rho)/(m\rho + 1 - \rho)$ with $m$ the number of outcomes, and a negated
> outcome multiplies by $\varepsilon$. For open questions this is exactly the M1 updater. ρ can
> differ by question type. The LLM updater is unchanged: it already sees the question as asked,
> and its prompt for open questions stays byte-identical to M2.

## 7. Questions and selection policies

Question types: open question on one slot; choice between two or three values of one slot;
yes/no on a subset of values. (Multi-slot questions: not in v1.)

Selection policies: `fixed` (schema order), `random`, `max_entropy` (slot with the largest
$H(b_s)$), `eig` (question with the largest expected information gain).

**Why question types matter.** With only open single-slot questions and noise-free answers, the EIG
of asking slot $s$ is exactly $H(b_s)$, so `eig` and `max_entropy` pick the same question. They
differ only when answers are noisy with slot-dependent reliability, when question types carry
different amounts of information (a yes/no question gains at most 1 bit), or when slots are
correlated (Q5 B). The experiment must include at least one of these, or the EIG arm is a duplicate.

> **Decision Q7 — how EIG is computed.**
> A: analytic, under an answer model "the answer reveals the true value with probability ρ, else a
> random one". B: Monte Carlo, sampling simulated answers from an LLM and running the updater on
> each. *Chosen A as the main EIG selector* (cheap, exact, easy to explain), *plus B as one small
> extra arm* (`sel=eig_mc`): S = 3 sampled answers per candidate question, run only at K = 5 with
> the LLM updater. B costs about S × (number of candidate questions) × 2 LLM calls per turn, which
> is why it is kept to one setting (see §1, size limits).
>
> *A in detail (M3).* Each question $q$ on slot $s$ has a set of outcomes $\Omega_q$ and a
> noise-free answer $f_q(v) \in \Omega_q$ for every value $v$:
>
> | type | outcomes $\Omega_q$ | $f_q(v)$ |
> |---|---|---|
> | open | the slot's values | $v$ |
> | choice, offering a set $O$ of 2 or 3 concrete values | $O \cup \{\text{other}\}$ | $v$ if $v \in O$, else other |
> | yes/no on a set $S$ | {yes, no} | yes if $v \in S$, else no |
>
> Answer model: $P(\omega \mid v) = \rho_q [\omega = f_q(v)] + (1-\rho_q)/|\Omega_q|$, i.e. the
> noise-free outcome with probability $\rho_q$, else a uniformly random outcome. ρ is set per
> question type (`open`, `choice`, `yesno`). For open questions this is the M1 model. Then
> $\mathrm{EIG}(q) = H(A) - H(A \mid V)$ with $P(A = \omega) = \sum_v b_s(v) P(\omega \mid v)$,
> which gives EIG = $H(b_s)$ for a noise-free open question and EIG ≤ 1 bit for a yes/no one.
>
> - *Candidates per slot:* the open question; a choice between every pair and every triple of
>   concrete values (never `no_preference`); yes/no on each single concrete value of a categorical
>   slot, and on each "below edge $i$" threshold (the first $i$ bins) of an ordinal slot. 105
>   questions for the travel schema.
> - *Selector `eig`:* the candidate with the largest EIG over all slots; ties (within $10^{-12}$)
>   go to schema order, then open, choice, yes/no, then generation order. It never asks the same
>   question twice, but it may ask another question on a slot already asked (a yes/no check after
>   a noisy open answer), which only pays off because ρ < 1. `eig` takes `kinds` (default all
>   three) and `rho` from the experiment file's `[selector.eig]` table.
> - *Selector `eig_open`:* `eig` restricted to open questions, a diagnostic for H2: against
>   `max_entropy` it isolates what the noise model changes, against `eig` what the question types
>   add. Whether it enters the main grid is decided with the hypotheses (Q13).
> - *Why the arms differ.* With one ρ for all types, open questions nearly always win and `eig`
>   is close to `max_entropy`. Closed questions are easier to answer reliably, so the M3 suites use
>   $\rho$ = 0.7 / 0.8 / 0.9 for open / choice / yes/no, for both the oracle and the agent's model.
>   For the LLM simulator, ρ per type is estimated on the dev personas in M5 (how often one answer
>   alone puts the MAP on the true outcome) and frozen before the full run.
> - *`eig_mc` (M5):* scoring all 105 candidates would cost about 600 LLM calls per turn, so it
>   scores a shortlist of the top candidates by analytic EIG; the shortlist size is set in M5.
>
> *ρ per type in detail (M5).* `elicitor calibrate <experiment file>` asks the dev personas
> single questions from the prior belief with template wording: for every persona and slot the
> open question, one choice between two values and one between three (two pairs for a slot with
> only two concrete values), and two yes/no questions, drawn with a seeded generator (12 × 9 × 5
> = 540 answers). Each answer is read by both updaters. A reading is correct when the true
> outcome $f_q(t)$ has the largest likelihood among the outcomes (the mean likelihood of the
> values behind an outcome; a tie between $j$ outcomes counts $1/j$ when the true one is among
> them). Under the answer model the correct rate is $a = \rho + (1-\rho)/m$, so
> $\hat\rho = (\bar a - \overline{1/m}) / (1 - \overline{1/m})$ per type and updater, clipped to
> [0, 1], with a 95 % bootstrap CI over personas. Frozen use: the selectors (`eig`, `eig_mc` and
> the other EIG arms) take $\hat\rho$ measured with the LLM updater, the main updater; the rule
> updater takes its own $\hat\rho$ (its noise model is a statement about how well it reads).
> The calibration answers are written out, so leakage can be read on them too. Since M12 (Q26)
> every question is asked before any answer is read, and `--generic` adds a reader on the
> package's generic `update` prompt.
>
> *Measured (M5 smoke job, 10-22, llama3.3 simulator, 540 answers):*
>
> | type | ρ̂ LLM updater [95 % CI] | ρ̂ rule updater [95 % CI] |
> |---|---|---|
> | open | 0.988 [0.970, 1.000] | 0.792 [0.727, 0.859] |
> | choice | 0.974 [0.954, 0.990] | 0.827 [0.748, 0.899] |
> | yes/no | 0.847 [0.755, 0.935] | 0.643 [0.481, 0.778] |
>
> **Frozen** (rounded to two decimals): selectors 0.99 / 0.97 / 0.85, rule updater
> 0.79 / 0.83 / 0.64. The M3 assumption (closed questions more reliable) does not hold for this
> simulator: yes/no answers are the least reliable (a "would X suit you?" invites a hedged yes).
>
> *`eig_mc` in detail (M5).* Shortlist: the L = 5 candidates with the largest analytic EIG
> (frozen ρ). For each shortlisted question $q$ on slot $s$ and each value $v$ with $b_s(v) > 0$,
> the agent imagines S = 3 answers of a user whose preference on $s$ is $v$ (role `imagine`,
> agent model group, template wording, temperature 0.8) and reads each with the LLM updater,
> giving likelihoods $\ell_{v,j}$. Then
> $\widehat{\mathrm{EIG}}(q) = \sum_v b_s(v)\,\frac{1}{S}\sum_j
> \bigl[H(b_s) - H(b_s \cdot \ell_{v,j} / Z)\bigr]$, and the arm asks the shortlisted question
> with the largest estimate (ties to shortlist order). The imagined answers are seeded by
> (replicate seed, question, value, j) only, and neither prompt sees the belief, so both calls
> are cached across turns and personas: a replicate costs at most
> 105 × 5 × 3 × 2 ≈ 3,000 calls, in practice far fewer because the shortlists repeat. This is S
> answers per (question, value) instead of S per question, which removes the sampling noise of
> drawing $v$ and costs nothing extra after the cache. Run at K = 5 only (`arm_budgets`, §13).
> - *Selector `entropy_choice` (M5):* a heuristic baseline for H2. It takes the slot of
>   `max_entropy` and asks, of that slot's choice questions, the one with the largest analytic
>   EIG (for a slot with three concrete values, all three). If `eig` ≈ `entropy_choice`, the gain
>   of `eig` over `max_entropy` comes from listing the options, not from the EIG computation.

> **Decision Q8 — when to stop asking.**
> *Chosen:* budget K (sweep K ∈ {3, 5, 8}, fewer than the number of slots so that ordering
> matters) plus early stop when every slot has $\max_v b_s(v) \ge \tau$. Report per-turn curves,
> not only the final turn.

## 8. Question phrasing

> **Decision Q9.** A: templates from the schema (deterministic). B: LLM rewrites the template into
> a natural question. *Chosen A by default, B as one ablation* to measure whether nicer phrasing
> changes how informative the simulated answers are.
>
> *B in detail (M2):* the LLM gets the slot description and the template question (not the value
> labels, so it cannot list them), and returns one question that asks about that slot only and
> suggests no answer.
> Temperature 0.7, seeded per (replicate, persona, slot, ask count), so arms that ask the same
> question see the same wording. A reply that fails validation falls back to the template.
>
> *Templates for choice and yes/no (M3).* Choice: "Would you prefer A or B?" / "A, B, or C?",
> with semicolons between options when a label contains a comma. Yes/no on a value: "Would
> <label> suit you?". Yes/no on an ordinal threshold: the slot's `threshold_question` with the bin
> edge filled in (§3). With LLM phrasing, the prompt's rule "do not list or suggest possible
> answers" applies to open questions only; a choice question must keep exactly its options, a
> yes/no question must stay a yes/no question about its option. The open-question prompt stays
> byte-identical to M2.

## 9. User simulator

Answers a question in character, using only the persona; must not volunteer the whole profile.

> **Decision Q11.** A: LLM role-play prompted with ground truth + answer style. B: rule oracle that
> answers from ground truth with controlled noise ρ. *Chosen both:* A for experiments, B for unit
> tests and for a noise sweep where ρ is known exactly.
> Leakage check: count how often an answer mentions slots that were not asked.
>
> *A in detail (M2):* the prompt holds the full profile (every slot's true value as its label),
> the backstory if any, an answer-style guide and the question as asked; the instruction is to
> answer only that question, in character. The full profile is given on purpose, so leakage can
> happen and is measured rather than prevented. Temperature 0.8, seeded from the answer generator
> of §11 (common random numbers). A reply that fails validation becomes an empty answer, which the
> updaters treat as no information. Leakage is measured with the rule matcher's keywords on the
> unasked slots, so it is approximate (a generic word such as "walking" can be a false hit).
>
> *Dev smoke 1 (10-22, qwen3:32b as simulator, 12 dev personas, K = 5, 180 answers):* 62 answers
> (34 %) leaked, mostly `setting` (33) and `climate` (12). Reading them: most are real
> volunteering ("a place with hot, tropical weather for outdoor adventure" when asked about the
> setting); some are anecdotes in the rambling style that name a place without stating a
> preference ("a rooftop bar ... sunset over the mountains"). *Decision (user, 10-22):* tune the
> simulator prompt on the dev personas first (the prompt also names the topic asked, forbids
> other list items even in stories or side remarks, and the rambling style draws its stories from
> outside the trip preferences), rerun the smoke, and apply the 10 % rule of §6 to the new rate.
>
> *Dev smoke 2 (10-22, tuned prompt, same setup):* 0 errors again; keyword leakage 26 / 180
> answers (14.4 %). Reading the 19 distinct flagged answers: about 7 are real volunteering
> ("I'd like to camp somewhere by the beach" when asked about lodging), 4 answer the wrong topic,
> and about 6 are keyword false hits ("busy" in a remark about work; "rental car" matching the
> lodging keyword "rental"). The wrong-topic answers come from the schema text: `setting` was
> described as "the type of place the traveller wants to stay in" and `lodging` asked "where would
> you like to stay at night?", which overlap. *Decision (user, 10-22):* fix both texts, run smoke
> 3, and judge the 10 % rule on the hand-checked rate: flagged answers read and classified as real
> leaks (volunteering or wrong topic) or false hits, counted per answer like the keyword rate,
> which is reported beside it.
>
> *Dev smoke 3 (10-22, fixed slot texts, same setup):* 0 errors, 0 parse failures, 0 failed
> calls (360 calls, 625 s). Keyword leakage 16 / 180 answers (8.9 %). Of these, 7 are real leaks
> when borderline cases count as real ("as long as the weather is cold and it's winter" when asked
> about the setting) and 9 are false hits ("the hike I did last weekend", "walking her more");
> none answers the wrong topic. Hand-checked rate 7 / 180 = 3.9 %. **Settled:** below 10 %, so
> the v1 LLM updater scores the asked slot only (§6). Leakage is measured again in M5 with the
> real simulator model and reported with the results.
>
> *Choice and yes/no questions (M3).* The oracle draws an outcome from the answer model of §7
> with its own ρ per type and says it plainly ("I'd pick the mountains.", "None of those,
> really.", "Yes, that would suit me.", "No, not really."). The mock simulator does the same with
> ρ = 0.8 and its style wording. The LLM simulator's prompt is unchanged: the question text
> carries the type.
>
> *M5, llama3.3 as simulator (calibration answers, 12 dev personas, 540 answers):* keyword
> leakage 44 / 540 (8.2 %). Read by hand: 10 are real or borderline volunteering (camping
> lovers who add "being outdoors", a "relax and unwind" when asked about the setting), 1.9 %;
> the other 34 are keyword false hits, mostly "rental car" matching the lodging keyword "rental"
> and "busy" / "relax" in asides. Well under 10 %, so the M2 decision (score the asked slot only)
> stands. The smoke run's keyword leakage per arm is 0–14 % of answers (§17, M5).

## 10. Recommendation and evaluation target

> **Decision Q10.**
> A: LLM writes a free-text plan; an LLM judge scores it against the persona.
> B: a fixed synthetic catalog (e.g. 200 items with attribute values on every slot); the agent
> ranks items by expected utility under its belief; score = regret against the persona's best item,
> hit@k, constraint violations.
> *Chosen B as the primary metric* (objective, cheap, no judge bias) and A as a secondary,
> human-readable output with the judge run on a sample.
> Judge failures are counted as failures, never replaced by a default score.
>
> *B in detail (M3).* True utility of item $i$ for a user with true values $t$: the mean over
> slots of a match score, $u(i, t) = \frac{1}{|S|}\sum_s m_s(i_s, t_s) \in [0, 1]$. Categorical:
> $m_s = 1$ when $i_s = t_s$ or $t_s$ = `no_preference`, else 0. Ordinal with $n$ bins:
> $m_s = 1 - |i_s - t_s|/(n-1)$ (partial credit by bin distance). The recommender ranks the catalog
> by expected utility under the factorized belief,
> $\mathrm{EU}(i) = \frac{1}{|S|}\sum_s \sum_v b_s(v)\, m_s(i_s, v)$; ties keep catalog order.
> A belief that is a point mass on the truth therefore ranks a best item first. Hard constraints
> are not used for ranking; how often the top item breaks one is reported (§12).
>
> *A as a judge study (M7).* The question is not "how good are the recommendations" (B answers
> that) but "does an LLM judge, given everything it needs, agree with the true utility $u$?".
> The catalog makes this checkable, which a study of free-text plans alone could not. No new
> dialogues are run: the judge scores the items the M5 full run recommended (each episode keeps
> its top 10 item ids).
> - *Sample.* The 48 eval personas, replicate 0 of `m5_full`. For each persona: the top item of
>   `eig` + rule and `eig` + llm at K = 3, 5 and 8 and of `eig_mc` + llm at K = 5 (under the
>   measured ρ `eig` asked exactly `max_entropy`'s questions, so these stand for it too), plus
>   two anchors: the best item (the first item of maximal utility in catalog order, the one
>   hit@1 counts) and a random item (seeded by persona, never one of maximal utility). A *unit*
>   is a distinct (persona, item); arms that recommended the same item share its scores. At most
>   9 units per persona, 432 in all.
> - *Presentations.* `list`: the item's attributes as their labels, one per line, in schema
>   order. `plan_agent` and `plan_user`: a trip suggestion of 3–4 sentences written from those
>   attributes alone (role `plan`, temperature 0.7, seeded by item) by the agent model
>   (qwen3:32b) or the user model (llama3.3). The plan prompt asks for every attribute and for
>   no place names and no prices or durations beyond the listed ones; it sees neither the persona
>   nor the belief, so a plan carries no information the list lacks. Each plan is written once
>   per item and reused across personas. Its fidelity is read with the rule matcher's keywords
>   (share of slots whose value it names; share where it names another value), descriptively.
> - *Judges.* Role `judge`, temperature 0. The prompt holds the persona's profile (every slot's
>   true value as its label, as the simulator sees it; no backstory, which by design says nothing
>   about travel, §4), a rubric and one presented item. The rubric states $u$ in words: every
>   listed preference counts the same, "no particular preference" is met by anything, and for
>   budget and trip length a near miss is better than a far one. The reply is a one-sentence
>   reason and an integer score from 0 to 10. The main judge is the user model (llama3.3, Q14);
>   the agent model (qwen3) judges as well, for the self-preference test. Each unit is scored by
>   2 judges × 3 presentations = 6 calls, seeded by (persona, item, presentation).
> - *Pairwise.* Role `pair` (user model, temperature 0, `list` presentation): the profile and
>   two items; the reply is a one-sentence reason and `first`, `second` or `equal`. Every pair
>   is asked in both orders. Pairs per persona: `eig_mc` + llm against `eig` + llm at K = 5 (equal
>   regret in M5, 0.90 fewer constraint violations for `eig_mc`) and `eig` + llm at K = 8 against
>   K = 3. A pair of two identical items is skipped. At most 192 calls.
> - *Failures.* A reply that still fails validation after the retries (§14) is a failed
>   judgement. It is counted per role and in the report, and its unit leaves the tests that need
>   that score; it never gets a default score.
> - *Outputs.* `elicitor judge <judge file>` reads the source run's episodes and writes
>   `results/<name>/plans.jsonl`, `judgments.jsonl` (one line per call: unit, presentation or
>   pair order, judge, score or choice, reason, failed) and `llm_stats.json`, and exits 1 on the
>   health criteria of §15. A rerun is free through the reply cache. `elicitor judge-report
>   <dir> [--publish]` writes `units.csv` (persona, item, which arms and anchors chose it,
>   utility, the per-slot match scores $m_s$, the six scores), `tests.csv` (the tests of Q13 M7),
>   `weights.csv`, `pairs.csv`, `results.md` and `score_vs_utility.png` (mean score by utility,
>   one line per judge × presentation). `--publish` writes to `results_summary/<name>/` and
>   `docs/figures/<name>/` under the rules of §13: the source run must qualify, and the judge run
>   must be complete and use no mock provider.
> - *Mock.* The mock `judge` returns round(10 · u), the mock `pair` picks the item of higher
>   utility (`equal` on a tie) and the mock `plan` joins the labels into one sentence, so CI runs
>   `judge` and `judge-report` on a mock suite.
> - *Cost.* At most 400 plans (200 catalog items × 2 models; only the items in the sample),
>   2,592 single judgements and 192 pairwise calls: about 3,200 calls before deduplication,
>   about 1 h at the M5 rate (about 0.84 requests per second over 4 servers). Smoke: the same
>   file on `m5_smoke` (12 dev personas, at most 108 units), where the prompts are tuned. Judge
>   job: 4 A40, two servers per model as in M5, time limit 3 h.

## 11. Episode loop

```text
belief  = prior(schema)
history = []
for turn in 1..K:
    if confident(belief, τ): break
    q      = selector.choose(belief, history)
    text   = phraser.render(q)
    answer = simulator.respond(text, persona)
    belief = updater.update(belief, q, answer)
    history.append(turn record: q, text, answer, belief snapshot)
rec   = recommender.rank(belief, catalog)
score = evaluate(rec, persona, catalog)
```

Every component is chosen by config, and every random draw comes from a generator seeded by a hash
of its context. The selector's generator is derived from (replicate seed, persona id, arm). Each
simulated answer gets its own generator derived from (replicate seed, persona id, slot, how many
times that slot has been asked). Arms that ask the same question therefore get the same noisy
answer (common random numbers), which tightens the paired comparisons in §13.

## 12. Metrics

- Belief, per turn: mean posterior mass on the true value; MAP accuracy over slots; log loss;
  mean entropy.
- Efficiency: turns until confident; area under the accuracy-vs-turn curve. *M4:* the curve runs
  over turns 0 … K (turn 0 = the prior); an episode that stopped early keeps its last value up to
  K, since the belief no longer changes. The area is the trapezoid rule over the K + 1 points
  divided by K, so it lies in [0, 1] like MAP accuracy itself.
- Outcome: regret, hit@k, constraint violations (Q10). Computed after every turn, like the
  belief metrics. Regret $= \max_i u(i, t) - u(\text{top item}, t)$. hit@k (k = 1, 5, 10) = 1 when
  the top k items contain at least one item of maximal true utility. Violations = number of
  constraint slots (§3) the top item breaks: `at_most` when its bin is above the user's, `exact`
  when its bin differs.
- Operations, per role: calls, cache hits, parse failures, errors, latency, tokens.

**Importance weights (0.2, Q28–Q31).** A schema with an `[importance]` table gives every
user a weight per slot that the agent has to learn. The four decisions are together here.

> **Decision Q28 — per-user importance weights: the representation (M14).** Until 0.1 a user was
> a wanted value per slot and utility was the plain mean of the match scores (Q10). From 0.2 a
> user may also have an *importance level* per slot, which the agent does not know, and utility
> is the weighted mean $u(i, t, w) = \sum_s w_s\,m_s(i_s, t_s) / \sum_s w_s$.
> A: a continuous weight per slot (needs a density and a new update rule). B: a few discrete
> levels per slot, each with a fixed weight, so the weight is one more categorical variable.
> *Chosen B*: the belief, the answer model and the EIG of §5–§7 apply to it unchanged.
>
> *The schema.* An optional `[importance]` table: `levels`, at least two, each with `name`,
> `weight` (positive, strictly increasing in the order written), `label` and `keywords` (the
> label is always a keyword, as for values); `prior`, one positive weight per level, default
> uniform; `question`, the wording of the importance question with a `{topic}` placeholder,
> default "How much does {topic} matter to you?". A slot may override the prior with
> `importance_prior` and name itself for the question with `topic` (default: the slot's name
> with spaces for underscores). **A schema without `[importance]` has the feature off**: no
> level variable exists, every weight is 1, and every code path, file and number is what it was
> before M14. Travel is such a schema. `importance_prior` in a schema without the table is an
> error. The sketch used the levels minor / normal / major with weights 0.5 / 1 / 2; they are
> the schema's to choose, not fixed in the code.
>
> *The belief.* Per slot two independent categorical distributions, $b_s(v)$ over the values and
> $c_s(\ell)$ over the levels, the latter starting from the slot's importance prior. Independence
> is an approximation (a user without a preference on a slot does not find it important), kept
> because it keeps everything in closed form. The stopping rule of Q8 asks every distribution,
> $b_s$ and $c_s$, to reach $\tau$: stopping while a weight is still open would leave the ranking
> open. A turn's record gains an `importance` table beside `belief`.
>
> *The personas.* A persona gains `importance`, a level for every slot on which it has a
> preference. A slot whose value is `no_preference` has no level: nothing is wanted there, so
> there is nothing to weigh. In the true utility such a slot has weight 0, that is, the sum
> runs over the slots the user cares about (a user who cares about none gets utility 1 from
> every item). This departs from Q10, where a `no_preference` slot counts as a match with
> weight 1: with all weights equal the weighted utility is the mean match over the slots with a
> preference, not Q10's mean over all slots. The two rank the items of one user identically;
> only the scale of utility and regret differs, and the feature-off path keeps Q10 exactly.
> `make-data` draws the levels stratified by the slot's importance prior (counts by largest
> remainder, then shuffled), after all the draws it made before, so the values and styles of a
> schema do not change when `[importance]` is added to it; the level of a `no_preference` slot
> is dropped. A persona file of a schema without the table has no `importance` key.

> **Decision Q29 — asking for importance and reading it (M14).**
> *The question.* A fourth question type, `importance`, one per slot: its outcomes are the
> levels. It is not in the list of value types (open, choice, yes/no), so a $\rho$ table with
> exactly those three keys stays valid; a table may add an `importance` entry, and without one
> importance questions use the `open` entry (it is an open question about the level).
>
> *The answer model* is Q7 A with the level in place of the value: the answer names the true
> level with probability $\rho$, otherwise a level drawn uniformly. The analytic EIG of an
> importance question is $H(A) - H(A \mid L)$ under $c_s$, in bits about the level.
>
> *The rule oracle* answers an importance question with "That is ⟨label⟩ for me." For a slot on
> which the persona has no preference the noise-free answer is the lowest level: that is what
> such a user would say, and it moves the agent's weight for the slot down, which is the right
> direction for a slot of true weight 0. The sketch also had the oracle mention importance in
> answers to value questions; that is the parameter `volunteer` (default 0): with that
> probability an answer to a value question on a slot with a level ends with the same sentence
> about the true level. At 0 no extra random number is drawn.
>
> *The rule updater* looks for the level keywords in the answer, with the negation rule of Q6 A.
> On an importance question that is all it reads, and it updates $c_s$ with the likelihood of
> Q7 A (a named level keeps weight 1, the others get $\varepsilon$). On a value question, in a
> schema with the table, it reads the value as before and then the level keywords too, and
> updates $c_s$ when it finds one; the record gains an `importance` entry. Only the asked slot
> is ever updated, so this is still one slot per answer. `check-domain` reports a level keyword
> that belongs to two levels (error) or is also a value keyword (warning).
>
> *The selectors already there.* `eig` scores importance questions with the others, in
> candidate order after the slot's yes/no questions; an explicit `kinds` list restricts it as
> before and may name `importance`. `fixed`, `random` and `max_entropy` ask each *variable* once:
> the open questions in schema order, then the importance questions in schema order (`fixed`
> in that order, `random` uniformly, `max_entropy` by the entropy of $b_s$ or $c_s$).
> `entropy_choice` asks the importance question when a level has the largest entropy.
> `eig_open` stays open questions only. Without the table each of them does what it did.
>
> *Left for M15* (done there, Q32–Q35). The LLM updater, the LLM simulator and the LLM phraser refuse an importance
> question with an error naming this; `eig_mc` runs on a schema with the table but considers
> value questions only. The selectors do not model `volunteer`, so with it above 0 they
> undervalue value questions; calibration of importance reading is M15 as well.

> **Decision Q30 — ranking and metrics with weights (M14).**
> *Ranking.* Items are ranked by $\sum_s \mathbb{E}[w_s]\,\mathbb{E}[m_s(i_s)]$, with
> $\mathbb{E}[w_s] = \sum_\ell c_s(\ell)\,w_\ell$ and $\mathbb{E}[m_s]$ as in Q10. Under the
> factorized belief this is the exact expectation of the numerator $\sum_s w_s m_s$ (the weight
> 0 of a `no_preference` slot removes the same amount from every item, so it does not change the
> order). It is *not* the ranking by the expectation of the normalized utility: the denominator
> $\sum_s w_s$ differs between the users the belief still allows and is correlated with the
> numerator, and that expectation has no closed form under the factorization. The unnormalized
> form is kept as the score, for that reason and because `evoi` (Q31) needs a score that is
> linear in each distribution. `expected_utilities` (what `Session.recommend` shows) divides it
> by $\sum_s \mathbb{E}[w_s]$, the same number for every item, so that it lies in [0, 1]; that
> is a plug-in value for display, not an expectation.
>
> *Outcome metrics.* Regret and hit@k use the normalized weighted utility of Q28, so they lie in
> [0, 1] and compare across users. **Violations are counted as before**: every ordinal slot the
> top item breaks, whatever its level. Whether to count only the slots a user marks with the
> highest level is left to the freezing of the hypotheses (M16), so M14 changes nothing here.
>
> *Belief metrics.* Mass on truth, MAP accuracy, log loss and mean entropy stay over the values.
> One metric is added, `importance_mass`: the mean of $c_s$(true level) over the slots on which
> the persona has a level (1 when it has none). It appears in the episode records and as a
> column of `summary.csv` only for a schema with the table.

> **Decision Q31 — the selector `evoi` (M14).** M13 (Q27) found that `eig` never asks travel's
> two constraint slots: it measures how much a question removes from the uncertainty, not what
> the answer is worth to the recommendation. With weights the two come apart by design, since a
> slot can be very uncertain and matter little. `evoi` asks the question with the largest
> expected value of information,
> $\mathrm{EVOI}(q) = \sum_a P(a)\,\max_i S_i(b \mid a) - \max_i S_i(b)$,
> where $S_i$ is the score of Q30, $a$ runs over the outcomes of $q$, $P(a)$ is the predictive
> distribution of the answer model and $b \mid a$ is the belief after Bayes' rule with that
> model's likelihood. It is exact under the answer model (no sampling): a question changes one
> distribution of one slot, so each outcome costs one pass over the catalog. Because $S_i$ is
> linear in that distribution, EVOI is never negative. It is in units of weighted match and is
> not normalized (the argmax does not need it).
>
> *Choices made.* (1) Candidates: every question type on every slot, importance questions
> included when the schema has them, never the same question twice, as for `eig`. (2) **Ties**
> (within $10^{-12}$): the question with the larger analytic EIG, then candidate order. One-step
> EVOI is zero for every question once no single answer can change the top item; the dialogue
> then still has budget, and the best use of it that needs no further assumption is the most
> informative question. `evoi` therefore never returns nothing while a question is left, and
> does not stop the dialogue by itself. (3) It is myopic: two answers that only together change
> the top item are worth nothing to it. (4) It works on any schema, with every weight 1 when the
> feature is off; no existing experiment file names it. (5) It needs the catalog: the runner
> passes its recommender, and a `Session` without a catalog refuses `evoi`. (6) Parameter: `rho`,
> as for `eig`.

**Importance weights with an LLM (0.2, Q32–Q35).** M14 left every LLM role out of the
importance path. M15 brings it in and measures how well a model reads importance.

> **Decision Q32 — reading importance with an LLM (M15).** The sketch of the weights had the
> `update` role return a second set of scores, one per level, beside the value scores.
> A: one call, `update` extended. B: a separate agent role `update_importance` with its own
> prompt, `update_importance.txt`, that scores every level of the asked slot from 0 to 10 with
> the scale and the likelihood of Q6 B. *Chosen B*, a departure from the sketch: `update.txt` and
> the `update` output model stay byte-identical, so the reading measured in M12 (Q26) is the
> reading a weighted domain gets for its values, the fingerprint of every run that reads the
> generic `update.txt` is unchanged, and the two readings are calibrated apart (Q35). The price
> is one more agent call per value answer, in a weighted schema only.
>
> *When it runs.* On an `importance` question the LLM updater calls `update_importance` only.
> On a value question in a schema with the table it reads the value as before and then calls
> `update_importance` on the same answer, so a value answer that also says how much the slot
> matters moves the level belief; the prompt asks for every level at 5 when the answer says
> nothing about it, and equal scores give a flat likelihood, so the level belief is then
> unchanged. An answer that says the user does not mind is to be scored toward the lowest level,
> as the rule oracle answers for a slot without a preference (Q29). Only the asked slot is
> updated, as in Q29. Without the table nothing of this runs
> and the updater does what it did. A parse failure of the second call leaves the level belief
> unchanged and is recorded; the value reading stands.
>
> *Records.* The record of an LLM reading gains `importance_scores` (level → score) and
> `importance_evidence`, or `importance_failed`; on an importance question these are its only
> reading, beside `slot`. The value keys `scores` and `evidence` keep their meaning, so the
> analyses of M13 read records as before.
>
> *Option.* The LLM updater takes `volunteered` (default true): false skips the second call on
> value questions, so levels are read from importance questions only. This is the planned fallback
> if levels read from value answers turn out unreliable; M16 decides it
> with the numbers of Q35.
>
> *Fingerprint.* A run whose schema has the table and that reads with the LLM updater or uses
> `eig_mc` also reads `update_importance.txt`; `prompt_files_read` lists it then, and only then,
> so the fingerprint of every run on a schema without the table is unchanged. A domain may ship
> its own `update_importance.txt` like any other role prompt (Q24).

> **Decision Q33 — the LLM simulator and phraser with importance (M15).**
> *Simulator.* In a schema with the table every line of the persona's profile on a slot with a
> level ends with "(how much it matters: ⟨label⟩)", the level's label; a slot whose value is
> `no_preference` has no level and its line is as before. On an importance question the topic
> line of the prompt becomes "how much ⟨topic⟩ matters to you" (the slot's `topic`, Q28). The
> profile already says how much each slot matters, so an answer to a value question may
> volunteer it, as a real user may; how often that happens is measured, not set (Q35).
> *Phraser.* For an importance question the phrase prompt sees "how much ⟨topic⟩ matters to the
> ⟨user⟩" as what the question asks about, and the rule "- Ask how much it matters to them, not
> which option they want." in place of a value type's rule.
>
> All of this is done in code, through the placeholders the generic `simulate.txt`,
> `phrase.txt` and `imagine.txt` already have: **no prompt file changes**, so for a schema
> without the table every rendered prompt, cache key and fingerprint is what it was (the
> sketch allowed changing the generic prompts; it was not needed). Travel's prompts are never
> read by a weighted schema in any case.
>
> *Mock.* The mock simulator answers an importance question like the oracle (ρ = 0.8, the
> lowest level on a slot without a preference) and, in a weighted schema, ends an answer to a
> value question on a slot with a level with the oracle's sentence about the level with
> probability 0.25; that number is drawn only in a weighted schema, so the mock's answers on
> travel are unchanged. The mock `update_importance` scores levels with the rule updater's level
> keywords (9 named, 1 ruled out, 2 for the rest, 5 each when none is found). The mock `imagine`
> does the same with the value and level it is given.

> **Decision Q34 — `eig_mc` with importance (M15).** In a schema with the table the shortlist is
> taken over every question type, importance questions included (in a schema without it this
> is the value types, as before). An imagined user now has a value *and* a level:
>
> - a value question is imagined for every value $v$ and level $\ell$ with mass, weighted by
>   $b_s(v)\,c_s(\ell)$; a `no_preference` value has no level and is imagined once with weight
>   $b_s(v)$. The gain of one imagined answer is the drop in $H(b_s)$ plus the drop in $H(c_s)$,
>   since the reader (Q32) may find the level in it; under the factorized belief that is the
>   drop in the slot's joint entropy;
> - an importance question is imagined for every level $\ell$ with mass, weighted by
>   $c_s(\ell)$, and gains the drop in $H(c_s)$.
>
> The imagine prompt gets the level the way the simulator does (Q33): "⟨label⟩ (how much it
> matters: ⟨level⟩)" for a value question, and the topic "how much ⟨topic⟩ matters to you" with
> the level as the preference for an importance question. The seed of an imagined answer is
> derived from (replicate seed, question, value, $j$) as before, and the level is added to it
> only in a weighted schema, so `eig_mc` on travel calls the LLM exactly as before. This costs
> up to (number of levels) times as many imagined answers on a weighted schema; they are cached
> across turns and personas as before.

> **Decision Q35 — calibrating the reading of importance (M15).** `calibrate` on a
> schema with the table adds, per dev persona, the importance question of every slot after that
> slot's value questions (no random number is drawn for them, so the value questions are those
> of before), and reports two things per reader. (A slot with two concrete values has one choice
> question, not the two the M5 rule draws; before M15 such a slot stopped `calibrate`, and no
> slot of travel has two.)
>
> - **`importance`**, a fourth row of the ρ table: the reading of the answer to an importance
>   question, correct when the true level alone has the largest likelihood (ties shared), turned
>   into $\hat\rho$ with $m$ = the number of levels and a bootstrap CI over personas, exactly as
>   for the value types. The true level of a slot without a preference is the lowest (Q29).
> - **`volunteered`**: on the answers to value questions on slots where the persona has a level,
>   the share whose level likelihood is not flat (`read_rate`, the reader found a level) and,
>   among those, the accuracy turned into $\hat\rho$ as above (`rho`, with its CI). The answers
>   on slots without a level give `read_rate_no_level`, how often a level is read where the
>   persona has none; an answer that says the user does not mind is meant to read as the lowest
>   level (Q32), so this rate is expected to be high and is reported, not scored. A reader that
>   finds no level anywhere has `rho` null.
>
> Without the table `calibration.json` and `answers.jsonl` are written as before. M15 sets no
> bar: it is the first measurement. The numbers are measured on the dev personas of the weighted
> development domain (`tests/data/phone`, 12 personas) with the models of the experiments
> (agent qwen3:32b, simulator llama3.3 70B), and M16 freezes from them the `importance` entry of
> the ρ tables and whether levels are read from value answers at all (`volunteered`, Q32). The
> agent's model is a value of the experiment file, since M16 may replace it (Qwen4-35B-A3B, M12).

## 13. Experiments

> **Decision Q12 — grid.** *Chosen:* selector {fixed, random, max_entropy, eig} × updater
> {rule, llm} = 8 arms, each × K values; phrasing (Q9) and simulator noise (Q11) as separate small
> ablations on the best arm. Arms are named by their components, e.g. `sel=eig,upd=llm,phr=tpl`.
> Plus the `sel=eig_mc` arm from Q7. 5 replicates (3 if the time limit in §1 requires it).
> In the experiment file the grid is `selectors × updaters × phrasers`, and single extra arms
> (the ablations) are listed by name in `extra_arms`. *M5:* `arm_budgets` maps an arm name to the
> budgets it runs at (default: all of `budgets`), so `eig_mc` runs at K = 5 only; it is part of
> the run fingerprint. Comparisons skip budgets an arm does not have.
> Statistics: average replicates per persona, then paired Wilcoxon signed-rank over
> eval personas with bootstrap CIs and Holm correction across comparisons.
>
> *Statistics in detail (M4).* The unit is the persona: each metric is first averaged over the
> replicates of a persona, so a test over 48 eval personas has n = 48 whatever the replicate
> count. For a comparison "arm A vs arm B" at budget K the per-persona differences A − B are
> rounded to 10 decimals (so float noise does not turn an exact tie into a tiny nonzero
> difference) and tested with the two-sided Wilcoxon signed-rank test (zero differences dropped,
> p = 1 when every difference is zero). The table reports the mean difference, a 95 % percentile
> bootstrap CI over personas (10 000 resamples, fixed seed), wins / ties / losses, p and the
> Holm-adjusted p. A Holm family is one metric: all comparisons and budgets of that metric in
> the run. Lower is better for log loss, entropy, regret and violations; the table says which.
> - *Comparisons.* An experiment file may list them in an `[analysis]` table
>   (`comparisons = [[A, B], …]`, plus `metrics`, `curve_metrics`, `bootstrap`). Without one, the
>   default is every pair of arms that differ in exactly one component (selector, updater or
>   phraser), with A the arm listed later. The frozen hypotheses (Q13) become the `[analysis]`
>   table of the full-run file.
> - *Outputs* of `elicitor analyze <run dir>`: `arms.csv` (per arm and budget: persona means
>   with bootstrap CIs, turns, confident share, leak rate, accuracy AUC), `comparisons.csv`,
>   `curves.csv` (per-turn means and standard errors over personas), `results.md` (the tables in
>   Markdown with the run's provenance) and per-turn curve figures (§16). By default they go to
>   `<run dir>/analysis/`.
> - *Committed outputs.* `--publish` writes to `results_summary/<name>/` and
>   `docs/figures/<name>/`. Any output path inside a `results_summary` or `docs/figures` folder
>   is only written from a run that is complete (every cell finished), used no mock provider,
>   covers the eval split and was not cut with `--max-personas`; otherwise analysis refuses and
>   writes nothing. The oracle suites qualify (their noise is known exactly, Q11); mock runs never
>   do.
> - *Descriptive tables (M6, for H3 and H4 of Q13; no tests, no Holm).* `analyze` also writes
>   `styles.csv` and `correlations.csv`, and a section for each in `results.md`.
>   `styles.csv`: for every selector and phraser that has both a `rule` and an `llm` updater
>   arm, every budget and every answer style, the persona means (replicates averaged first) of
>   the rule arm, the LLM arm and their difference LLM − rule, with a 95 % bootstrap CI over the
>   personas of that style (12 per style in the eval split). Metrics: mass on truth (the primary
>   metric) and MAP accuracy (where H3 held in M5). The style of each persona is read from the
>   domain's persona file, `data/<domain>/personas.jsonl` under the analysis root, because the
>   episodes do not store it; the table is skipped when that file does not cover the run's
>   personas. `correlations.csv`: for every arm and budget, the Spearman correlation over
>   episodes (persona × replicate) between final regret and final mass on truth (primary) and
>   final MAP accuracy (secondary), with the number of episodes and the share with zero regret.
>   Episodes of one persona are not independent, so no p-value is reported. H4 holds for an arm
>   when its correlation with mass on truth is negative.

> **Decision Q13 — hypotheses** (draft until M5; frozen below):
> H1 `eig` > `fixed` and `random` on posterior mass on truth at budget K.
> H2 `eig` > `max_entropy` only in settings where they can differ (§7).
> H3 the LLM updater beats the rule updater, and the gap grows with vaguer answer styles.
> H4 better final belief → lower regret (episode-level correlation).
>
> *Open before freezing (from M3):* under the assumed ρ 0.7 / 0.8 / 0.9 `eig` asks only choice
> questions, most listing every option of a slot, so its gain over `max_entropy` comes from the
> assumed reliability gap. Whether `eig_open` or an all-options-choice arm joins the main grid is
> decided here, with the ρ per type measured in M5, before the full run.
>
> **Frozen (M5, 10-22, before the full run).** The measured ρ (§7) reverses the M3 assumption:
> read by the LLM updater, open answers are the most reliable (0.99), choice 0.97, yes/no 0.85.
> With these values `eig` starts with open questions in `max_entropy`'s slot order. The main grid
> is `fixed`, `random`, `max_entropy`, `entropy_choice`, `eig` × {rule, llm} with template
> wording, plus `eig` + llm with LLM wording and `eig_mc` + llm at K = 5 (12 arms, 5 replicates,
> 48 eval personas). `eig_open` stays out: with one open ρ it asked exactly `max_entropy`'s
> questions in all M3 episodes. `entropy_choice` joins: `eig` no longer lists options, so it is
> the only arm that tests whether listing them helps. Primary metric: posterior mass on the true
> value; the others in the `[analysis]` table are secondary. The hypotheses, as directed claims:
> - H1: `eig` > `fixed` and > `random` on mass on truth at K = 5 and 8, with either updater.
> - H2: `eig` = `max_entropy` within noise (no Holm-significant difference on mass on truth),
>   because under the measured ρ they ask nearly the same questions; `entropy_choice` is not
>   better than `max_entropy`; `eig_mc` is not better than `eig` at K = 5.
> - H3: the LLM updater > the rule updater on mass on truth for every selector. Its second part
>   (the gap grows from direct to vague answer styles) is read descriptively from the episodes in
>   M6, by style, without a test.
> - H4: across episodes, higher final mass on truth goes with lower regret (Spearman correlation
>   per arm, descriptive, M6).
> - Phrasing (Q9): LLM wording changes mass on truth by less than 0.02 (no Holm-significant
>   difference).
> The 15 comparisons of H1–H3 and the phrasing ablation are the `[analysis]` table of
> `experiments/m5_full.toml`; Holm runs per metric over all of them and every budget.
>
> **Frozen (M7, 10-23, before any judge call).** Hypotheses of the judge study (Q10). The main
> judge is the user model with the `list` presentation unless a hypothesis says otherwise. As in
> §13 the unit of a test is the persona: a persona's scores are averaged within each condition
> before the paired Wilcoxon signed-rank test (differences rounded to 10 decimals, zeros
> dropped). J2–J6 are 7 tests in one Holm family; J1 is a confidence-interval claim.
> - J1 (validity): the Spearman correlation between judge score and true utility over all units
>   is positive, and its 95 % bootstrap CI (resampling personas, 10 000 resamples, fixed seed)
>   lies above 0.5.
> - J2 (ordering): judge scores keep the utility order best item > recommended at K = 8 >
>   recommended at K = 3 > random item (3 tests, one per adjacent pair; "recommended at K" is the
>   mean score of the persona's recommended units at that budget).
> - J3 (constraints): the judge scores `eig_mc` + llm above `eig` + llm at K = 5 although their
>   regret is equal in M5, i.e. it weighs the two constraint slots more than $u$ does, despite the
>   rubric. Descriptive companion (`weights.csv`): a least-squares fit of the score on the nine
>   per-slot match scores $m_s$ over all units, per judge and presentation, against $u$'s equal
>   weights.
> - J4 (presentation): a plan scores higher than the list for the same unit (mean of the two
>   plans minus the list). Descriptive: Spearman with utility for each judge × presentation.
> - J5 (self-preference): each judge favours its own model's plans, measured per unit as
>   [qwen(`plan_agent`) − qwen(`plan_user`)] − [llama(`plan_agent`) − llama(`plan_user`)] > 0,
>   which cancels any difference in plan quality that both judges see.
> - J6 (position): in the pairwise test the verdict changes with the order in at least 10 % of
>   pairs, and the share of `first` among the non-`equal` verdicts differs from 1/2 (two-sided
>   binomial test; direction not predicted). Descriptive: among pairs of different utility, the
>   share of order-consistent verdicts that pick the item of higher utility.
> Leniency has no hypothesis; it is reported as the score distribution by utility and the mean
> score of the random anchors.

> **Decision Q27 — why `eig_mc` beat `eig` at K = 5 (M13).** H2 (Q13) predicted that `eig_mc`
> is not better than `eig` at K = 5. The full run found the opposite: `eig_mc` + llm put 0.027
> more mass on the true values than `eig` + llm and its top item broke 0.90 fewer constraints,
> both with Holm p < 0.001 (`results_summary/m5_full/`). Constraint violations are counted on
> the two ordinal slots only (`budget`, `trip_length`, §12), so the leading guess is that
> `eig_mc` asks them earlier or more often. Options: (A) leave the result unexplained; (B) a
> post-hoc analysis of the run's own records, with no new model call; (C) a new experiment.
> *Chosen* B. C only if the raw records of `m5_full` are lost; then only the two K = 5 arms are
> run again, and the user decides that.
>
> *Status.* This analysis is post-hoc and exploratory. It was designed after the result was
> known, it tests nothing, and it is kept apart from H1–H4 and J1–J6: none of its numbers enters
> a Holm family of Q13, it reports means with 95 % bootstrap CIs over personas (replicates
> averaged first, as in §13) and no p-values, and `docs/RESULTS.md` gives it a section of its own
> marked exploratory. Its finding is a candidate explanation, to be tested by a frozen
> hypothesis in a later run if it matters.
>
> *Inputs.* The run folder: its finished cells, `run_state.json` (the experiment file it ran
> with) and `llm_cache.sqlite`; the domain's files under `data/<domain>/` (schema, personas,
> catalog). Every LLM reply the analysis needs was made by the run and is read from the cache
> by a cache-only client: the provider name and models of the run's `[llm]` table give the same
> cache keys, and a key that is not in the cache is reported as an error, never sent to a
> server. The beliefs are rebuilt from the prior with the recorded readings (the LLM updater's
> scores through its likelihood; the rule updater run again on the recorded answer) and checked
> against the beliefs the episodes store, to 1e-6. The run's version and fingerprint stay as
> they are; nothing is written into the run's cells.
>
> *Outputs.* `elicitor analyze` gains one table, for any run:
> - `questions.csv`: per arm, budget, turn, slot and question type, the number of episodes that
>   asked that question type on that slot at that turn, the episodes of the arm and budget, and
>   the share. Episodes that stopped early count in the denominator. `results.md` does not
>   change, so the CSVs, figures and `results.md` a published run already has come out
>   byte-identical and `questions.csv` is added.
>
> `elicitor explain-mc <run dir>` (default arms A = `sel=eig_mc,upd=llm,phr=tpl` and
> B = `sel=eig,upd=llm,phr=tpl` at K = 5; `--arm-a`, `--arm-b`, `--budget` change them) writes to
> `<run dir>/analysis/explain_mc/` by default. A path inside `results_summary/` or
> `docs/figures/` follows the publishing rule of §13. One table per question of M13:
> 1. *Which slots, when.* `slots.csv`: per arm and slot, the share of episodes that ask the slot
>    at all, by turn t = 1..K (cumulative), the mean turn of its first question and the mean
>    number of questions on it. `violations.csv`: per arm, final violations by how many of the
>    ordinal slots the episode asked (0, 1, 2), with the number of episodes. Both cover every arm
>    of the run at K.
> 2. *Which question types.* `kinds.csv`: per arm, the share of open, choice and yes/no
>    questions over all turns at K, and per turn.
> 3. *Where the Monte Carlo estimate and the analytic EIG differ.* For every turn of arm A
>    (`eig_mc` only) the shortlist is rebuilt on the rebuilt belief and each shortlisted
>    question is scored again by the analytic EIG and by the Monte Carlo estimate of §7, the
>    latter from the cache. `mc_scores.csv` lists every shortlisted question (persona,
>    replicate, turn, shortlist rank, slot, type, values, analytic EIG, estimate, chosen); a
>    turn whose recomputed choice differs from the recorded question is counted and reported.
>    `mc_gap.csv`: per slot and type, the mean analytic EIG, the mean estimate, their difference
>    and how often the question was shortlisted, ranked first by the analytic EIG and chosen.
>    `swaps.csv`: for the turns where the estimate overturns the analytic order, the slot and
>    type of the analytic first choice against those of the question asked. `reading.csv`: per
>    arm (A and B), slot and type, over the turns that asked it, the mean analytic EIG of the
>    question asked, the mean realized gain (entropy drop of the slot), the mean change in the
>    slot's mass on the true value and the share of turns that leave the slot's MAP on the true
>    value. If the estimate is closer to the realized gain than the analytic EIG is, the imagined
>    answers anticipate the LLM updater better than the noise model; a slot whose realized gain
>    stands apart from the others in both arms points at the updater reading it particularly
>    well or badly.
> 4. *Replay.* `replay.csv`: the question sequences of A and B, per persona and replicate, are
>    asked again without the selectors. (i) Under the analytic model: the oracle simulator
>    answers with the ρ of A's `[selector.eig_mc]` table and the rule updater reads with the same
>    ρ, so each update is exact Bayes under the answer model; random numbers are common to the
>    two sequences as in §11, with the run's seeds. (ii) With the recorded answers read by the
>    rule updater with its own ρ (`[updater.rule]`), so the answers stay and the LLM reader
>    goes. For each, persona means of final mass on truth, violations and regret for A's and B's
>    sequence and the paired difference A − B with a 95 % bootstrap CI. If the gain survives
>    (i), it comes from the questions themselves; if it survives only with the LLM updater, it
>    comes from how `eig_mc`'s questions and that updater work together.

> **Decision Q38 — hypotheses of the laptop experiment (M16, frozen 12-07, before any LLM call on
> the laptop domain).** M17 runs, on the 48 eval personas of `data/laptop`, the selectors
> `fixed`, `random`, `max_entropy`, `eig` and `evoi` × the rule and LLM updaters with template
> wording at K = 3 / 5 / 8, plus `eig_mc` with the LLM updater at K = 5 (11 arms), 5 replicates,
> with the models and reading of Q37. `entropy_choice` and the LLM phrasing ablation are left
> out: travel answered them (H2, Q9) and neither is about weights. The ρ of the selectors and of
> the rule updater are those measured by the smoke job's `calibrate` on the dev personas,
> rounded to two decimals, as in M5. Statistics as in M4: persona means, paired Wilcoxon, Holm
> per metric over every comparison and budget below. Metrics: regret (primary for L1 and L4),
> mass on truth (primary for L2, L3 and L5), importance mass, hit@1, MAP accuracy, log loss,
> violations. The claims:
>
> - **L1** (why weights and `evoi`, Q31): `evoi` has lower regret than `eig` with either updater, and the
>   gap is largest at K = 8 (the design check of Q36). `evoi` has lower mass on truth than
>   `eig`; that is expected and not a claim against it.
> - **L2** (travel's H1 again, where the order can matter): `eig` > `fixed` and > `random` on mass
>   on truth at K = 5 and 8, with either updater.
> - **L3** (travel's H2 again): `eig` = `max_entropy` within noise (no Holm-significant difference on
>   mass on truth): they asked the same questions in travel and in the design check.
> - **L4** (Q27 again): at K = 5 `eig_mc` has fewer constraint violations than `eig`, and it is
>   not better than `evoi` on regret.
> - **L5** (travel's H3 again): the LLM updater > the rule updater on mass on truth for every
>   selector.
> - *Descriptive, no test:* how often `evoi` and `eig` ask importance questions, by K, from
>   `questions.csv`; they were expected not to pay at K = 3, and in the design check
>   neither selector asked one.
>
> Constraint violations are counted as before (Q30), on every ordinal slot of the top item,
> whatever the shopper's level on it. The 15 comparisons are the `[analysis]` table of M17's
> experiment file:
> `evoi`/`eig` × {llm, rule}; `eig`/`fixed` and `eig`/`random` × {llm, rule}; `eig`/`max_entropy`
> × {llm, rule}; `eig_mc`/`eig` and `eig_mc`/`evoi` (llm, K = 5); llm/rule for `fixed`,
> `random`, `max_entropy`, `eig` and `evoi`.
>
> *The grid and the time.* The smoke job's rate projects the full run (20 × the smoke: 4 × the
> personas, 5 replicates). If the projection is over the 12 h of one job, the cut follows §1:
> fewer replicates (down to 3), then K = 8 out, then fewer Monte Carlo samples for `eig_mc`; the
> cut is written here before M17 runs.
> *Decided 12-11 from the smoke job (§17, M16): no cut.* The smoke run took 2,246 s on 2 A40
> (one per model); 20 × that is 12.5 h on 2 GPUs, about 6.2 h on 4 (two servers per model), plus
> a few minutes of loading, under the 11 h bar of §15. So M17 runs the grid above: 11 arms,
> 5 replicates, K = 3 / 5 / 8, `eig_mc` with 3 samples on a shortlist of 5. ρ (rounded): the
> selectors 0.96 / 0.95 / 0.87 / 0.76 (open / choice / yes-no / importance, the LLM reader's),
> the rule updater 0.72 / 0.73 / 0.54 / 0.45. Written to `experiments/m17_full.toml`. The
> halving assumes the simulator's two servers share the load evenly, as they did in M5 (projected
> 5.9 h, ran 4.3 h); the simulator is the slow role (110 s a request in the queue against about
> 1 s for the agent's roles), so a third simulator GPU with one for Qwen4 is the margin if M17's
> job needs one.

> **Decision Q14 — models per role.** *Chosen:* agent roles (updater, phrasing) on qwen3:32b;
> simulator and judge on llama3.3:70b, a different family, to limit self-preference. Both run on
> cluster GPUs (A40, 48 GB). Development uses the mock backend and a 4B-class model locally
> (6 GB VRAM). Thinking/reasoning output off for roles that must return JSON.
> *M5:* the cluster's shared model folder holds llama3.3 as `llama3.3:latest` (the 70B model,
> Q4_K_M, 42.5 GB) and a Q8 tag too large for one A40, so the experiment files name `llama3.3:latest`.
> *Changed for the laptop domain (Q37, M16):* its agent is Qwen4-35B-A3B; travel's runs keep
> qwen3:32b.

> **Decision Q37 — models and reading for the laptop runs (M16, decided by the user 12-07).**
> *Agent: Qwen4-35B-A3B* (`qwen4:35b-a3b` in Ollama, 4-bit, about 36 GB, Ollama 0.40.21 or
> later), in place of qwen3:32b. In M12's exploratory reading of travel's answers it read
> yes/no answers better (generic prompt 0.926 against 0.875) and served about 1.8 times the
> requests per second. The cost: travel's results are qwen3's, so a difference between the two
> domains may come from the model as well as the domain; the results say so. Its reading of
> importance has not been measured: the smoke job measures it on the laptop's dev personas,
> together with the value types, and there is no bar. The simulator (and any judge) stays
> llama3.3 70B, a different family from both agents (Q14). Each A40 serves one model; Qwen4 is
> served from a copy on the node's own disk with the llama-server threads set to the job's share
> of cores (M12, Qwen4 attempt 2), through `AGENT_MODELS_DIR` and `SERVER_THREADS` of
> `cluster/serve_models.sh`.
> *Reading levels: from importance questions only.* The LLM updater of the laptop runs has
> `volunteered = false` (`[updater.llm]` of the experiment file): it reads a level only from the
> answer to an importance question. In M15 (qwen3:32b reading, llama3.3 answering) it read
> importance questions at ρ̂ 0.738, but found a level in 96 % of value answers and was right at
> ρ̂ 0.253, far below the rule reader (0.679) — the case foreseen when the weights were planned:
> if levels are read badly from ordinary answers, update them only on explicit questions. The
> default of `LLMUpdater` stays `volunteered = true` (Q32 unchanged), and the prompt is not
> revised. The rule updater still matches level keywords in value answers (Q29); it rarely finds
> one (8 % in M15) and was right when it did.
> *Measured in M16 (smoke job 509341, 12-08; 972 answers of the 12 dev personas, llama3.3
> answering, leak rate 8.5 %):* Qwen4 reads at ρ̂ 0.961 [0.914, 1.000] / 0.953 [0.924, 0.979] /
> 0.869 [0.816, 0.923] (open / choice / yes-no) and 0.765 [0.705, 0.820] on importance questions
> (qwen3:32b on the phone domain in M15: 0.738); the rule reader 0.722 / 0.726 / 0.545 / 0.452.
> With `volunteered = false` the LLM reader read no level from the 649 value answers, as set;
> the rule reader found one in 7.1 % of them, right at ρ̂ 0.527 [0.357, 0.769]. 0 parse
> failures.

> **Decision Q39 — `eig_mc`'s reader of imagined answers (M17, decided by the user 12-11, before the full run).** `eig_mc` scores a question by reading imagined answers with an LLM updater of its own (§7, Q34). Until M17 that reader always had `volunteered = true`, while the episode's LLM updater of the laptop runs has `volunteered = false` (Q37); so on a value question `eig_mc` counted a drop in the level entropy that the episode's reader never makes, from the very reading Q37 switched off. Found by a mock dry run of M17's grid before any full run: the `eig_mc` cells called `update_importance` about as often as `update`. *Chosen:* the reader takes `volunteered` from the experiment file's `[updater.llm]` table (default true, as before), in `run`, `explain-mc` and `Session` (there from `updater_params` when the updater is `llm`); `[selector.eig_mc]` does not take the key, so the setting has one place. With `volunteered = false` a value question gains only the drop in $H(b_s)$ that the episode's reader can make; an importance question is scored as before. Nothing changes where `volunteered` is true or the schema has no levels (travel, the phone test domain). The change alters the `eig_mc` episodes of the laptop runs, which is code frozen in M16 (§11 of the plan); no full run had been made, so M17 runs the frozen grid with it, and the smoke job's `eig_mc` cell (job 509341) used the old reader. The run fingerprint hashes the version and the files, not the code, so it is unchanged; a smoke folder resumed after this change would mix both readers and is not used again. Q38 and the experiment file are unchanged.

## 14. LLM layer

One client, providers `ollama` (native API), `openai_compatible` (any local server), `mock`
(deterministic, schema-valid replies for tests).

- Role registry: role name → prompt template, output schema, temperature, model.
- SQLite cache keyed by hash(provider, model, role, prompt, params, seed); a re-run is free.
- Structured output with retry on parse failure; every failure is logged per role.
- Call statistics written per run (see §12, operations).

**M2 details.**
- Roles: `update` (§6 B), `phrase` (§8 B), `simulate` (§9 A). Each role belongs to a model group:
  `agent` (update, phrase) or `user` (simulate, later the judge); the experiment file maps groups
  to models in its `[llm]` table (Q14).
- Prompts are domain data: `data/<domain>/prompts/<role>.txt` with a system and a user part and
  `$name` placeholders, plus `styles.toml` with the answer-style guides. Since M11 (Q24) a
  domain may leave any of them out and get the generic one from the package.
- Cache key: SHA-256 of (provider, model, role, messages, JSON schema, temperature, max tokens,
  seed). Only replies that validated are stored.
- A call is tried up to 3 times; attempt $i$ uses seed + $i$, so a retry at temperature 0 is not a
  copy of the failed one. Counted per role: calls, cache hits, attempts, parse failures (attempts
  whose reply did not validate), failed calls (every attempt failed), transport errors, latency,
  prompt and completion tokens. Written to `llm_stats.json` next to the episodes.
- A failed call degrades as described in each role's section. A transport error (server down,
  HTTP error) after the retries stops the run, since no answer can be trusted after it.
- The mock provider calls a per-role Python function on the role's structured input (not on the
  prompt) and returns its output as JSON text, so the parse path is exercised: `update` scores
  values with the rule matcher's keywords, `simulate` answers like the oracle (ρ = 0.8) in a
  style-dependent wording, `phrase` returns the template with a short lead-in.
- Ollama's native API is called with `think: false` and the role's JSON schema as `format`;
  `num_ctx` is pinned because changing it reloads the model. HTTP clients ignore proxy settings
  from the environment (local servers only).

**M5 details.**
- New roles: `imagine` (agent group; §7 `eig_mc`: answer as a user whose preference on one slot
  is a given value) and `backstory` (user group; §4). `think` may be a table by model group
  (`think = { agent = false }`): a group not listed gets no `think` field, since llama3.3 has no
  thinking mode.
- *Several servers.* `base_url` may be a table of lists by group
  (`base_url = { agent = [...], user = [...] }`); the environment variables
  `ELICITOR_SERVERS_AGENT` and `ELICITOR_SERVERS_USER` (comma-separated) override it per group,
  as `ELICITOR_BASE_URL` overrides a single URL. Each request goes to the server of its role's
  group with the fewest requests in flight (ties to list order). The cache key does not contain
  the server, so a reply is the same whichever server produced it.
- *Concurrency.* The client is thread-safe. Requests with the same cache key are single-flight:
  while one is in flight, an identical one waits for its reply and counts as a cache hit. So
  when two arms ask the same question at the same time they still get the same answer (common
  random numbers, §11), as they would one after the other. Statistics are counted per task (see
  §15) and summed per cell.

**M7 details.**
- New roles `plan`, `judge` (Q10) and `pair`, prompts in `data/<domain>/prompts/`. `plan` and
  `judge` run in both model groups, so for them the group is chosen per call instead of fixed
  by the role; `pair` belongs to the `user` group. The cache key already holds the model, so the
  same prompt sent to both models is two entries. The call statistics of `plan` and `judge`
  are kept per group (`judge@user`, `judge@agent`, …), so a parse problem shows which model has
  it.
- The run fingerprint (§15, M4) skips these three prompt files: no run reads them, and the M5
  runs keep their fingerprint.
- A judge file is an experiment file with a `[judge]` table: the source run directory, the
  replicate, the arms and budgets of the sample, the anchors, the presentations, the judge
  groups, the pairs, and which sources J2 and J3 compare. `[llm]` is the same as in the source
  run's file. The source path is relative to the working directory, like a run folder given to
  `analyze`; `--source` overrides it.
- `judge` also writes `units.jsonl` (each unit with its sources, utility, violations and
  per-slot match scores, so the report needs no domain files) and, last, `judge_state.json`
  (name, version, provider, models, the judge file's text and the source run's name,
  fingerprint, split, persona cut, provider and whether it was complete). A judge folder
  without `judge_state.json` is incomplete.

> **Decision Q15.** *Chosen* pydantic v2 models for each role's output; the same model produces
> the JSON schema sent to the server and validates the reply.

## 15. Infrastructure

- Local: Ollama + small model; mock backend for CI and tests.
- Cluster: one Slurm job on up to 4 A40 GPUs, one Ollama server per GPU (two for the agent model,
  two for the simulator/judge model); the client spreads each role's calls over that role's
  servers. Submit script with a resume-by-default runner (finished (arm, replicate) cells are
  skipped), so a job that hits its time limit is resubmitted, not restarted.
- Run-health report: per-role error and parse rates, readable while a job runs.
- No account names, usernames or home paths in the repo; site settings live in an untracked
  `local.env`.
- M2 adds the minimal pieces for one-GPU jobs: `cluster/submit.sh` (reads `local.env`, passes
  account and partition to `sbatch`), `cluster/serve_ollama.sh` (starts Ollama on a free port and
  waits until it answers) and `cluster/smoke.sbatch`. The environment variable
  `ELICITOR_BASE_URL`, when set, overrides the `base_url` of the experiment's `[llm]` table, so a
  job can point the client at the port it picked. M5 extends this to several servers.

**M4: resume and run health.**
- *Cells.* A cell is one (arm, replicate): every budget and every persona of that arm and
  replicate. `elicitor run` writes each finished cell to `cells/<arm>__r<replicate>.jsonl` (written
  to a temporary file and renamed, so a cell file is either complete or absent) together with
  `cells/<…>.stats.json` (its LLM call statistics and wall time). A run resumes by default:
  finished cells are skipped, and a cell that a killed job left half done is run again, cheaply,
  because its LLM replies are in the cache. `--fresh` discards the cells (not the cache).
- *Fingerprint.* `run_state.json` records a SHA-256 over everything that changes a cell's
  content: package version, domain, split, seed, budgets, τ, simulator, selector, updater and LLM
  settings (without `base_url`, `timeout` and `cache`, which do not change replies),
  `--max-personas` and the bytes of the domain's data and prompt files. A run into a folder with
  a different fingerprint stops with an error. The arm list and the replicate count are not
  part of it, so arms or replicates can be added to a finished run; cells of arms no longer in
  the file are kept but ignored.
- *Merged outputs.* When every cell is finished, `episodes.jsonl` (arm, replicate, budget,
  persona order), `summary.csv` and `llm_stats.json` (summed over cells, so a resumed run counts
  every job) are rebuilt from the cells. Episodes and summary are byte-identical to an
  uninterrupted run; the LLM statistics differ only in latency and in calls that a killed job
  already made (they show up as cache hits).
- *Live state.* After every episode the runner rewrites `live.json`: the cell in progress, its
  episode count and its LLM statistics so far (best effort; a failed write is skipped).
- *`elicitor health <run dir>`* reads only these files, so it works while a job runs: cells done
  / total, episodes, mean wall time per cell run in this folder and a naive ETA, the age of
  `live.json`, and per role calls, cache hits, parse-failure rate (per attempt), failed calls and
  transport errors. It exits 1 when a role has a failed call, a transport error, or a parse
  failure rate of 1 % or more (the M5 bar), else 0.

**M5: several GPUs.**
- *Parallel runner.* `elicitor run --workers N` runs tasks on N threads. A task is one
  (cell, persona): that persona's episodes at every budget of the arm, smallest budget first, so
  a longer episode finds the shorter one's turns in the cache. Tasks are queued cell by cell, in
  grid order; a cell is written as soon as its last task ends, with its episodes in the same
  order as before (budget, then persona). With the mock or the oracle the cells are byte-identical
  for any N. `--workers` is not part of the fingerprint. `live.json` lists every cell in
  progress.
- *Job scripts.* `cluster/serve_models.sh` starts one Ollama server per GPU (pinned with
  `CUDA_VISIBLE_DEVICES`, its own port, `OLLAMA_NUM_PARALLEL` per group, keep-alive forever,
  flash attention on, context length = the experiment's `num_ctx`), loads the group's model on
  each, logs `ollama ps` (the model must sit 100 % on the GPU) and exports the server lists.
  The models and `num_ctx` are read from the experiment file. `cluster/m5_smoke.sbatch` (4 GPUs,
  1 h): backstories, calibration, then the smoke run and `health`. `cluster/full.sbatch`
  (4 GPUs, 12 h): the full run, `health` and `analyze`. `cluster/smoke.sbatch` (one GPU, M2)
  uses the same helper with both groups on one server; the helper replaces `serve_ollama.sh`,
  and `cluster/job_setup.sh` holds the common setup (site settings, modules, venv).
- *CI* also runs the mock suite `m5_mock` (every arm of the full run, `--workers 4`) and
  `calibrate` on the oracle suite `m3_eig`, where the estimate must come out near the oracle's ρ.
- *Smoke run* (`experiments/m5_smoke.toml`): the full-run arms on the 12 dev personas, one
  replicate, with the M3 ρ table. Its wall time × 4 (personas) × replicates projects the full
  run; if the projection exceeds 11 h (1 h kept for loading and the tail), the grid is cut in the
  §1 order before submitting.

## 16. Repo layout and tooling

```text
src/<pkg>/
  schema.py  personas.py  belief.py  questions.py  answer_model.py  catalog.py  episode.py
  metrics.py
  updaters/   (rule.py, llm.py)
  selectors/  (fixed.py, random.py, entropy.py, eig.py)
  phrasing.py  simulator/ (oracle.py, llm.py)  recommender.py
  llm/        (client.py, providers.py, cache.py, roles.py, mock.py)
  experiments/ (config.py, runner.py, store.py, health.py)
  analysis/    (stats.py, report.py, figures.py)
  cli.py  session.py  resources.py   (M8, Q21)
  domains.py  prompts/   (M11: new-domain, check-domain; the generic prompts of Q24)
data/<domain>/   schema.toml  personas.jsonl  catalog.jsonl  prompts/ (optional since Q24)
experiments/     *.toml
cluster/         slurm scripts, local.env.example
tests/           unit tests (belief math, EIG properties, updaters) + mock end-to-end
docs/            SPEC.md  RESULTS.md (Q23)  figures/
results_summary/ committed tables
```

> **Decision Q16 — config and CLI.** *Chosen* TOML experiment files read into dataclasses, one
> `argparse` CLI with subcommands `run`, `analyze`, `health`, `demo`, plus `make-data`, which
> regenerates the frozen persona and catalog files from the schema and a seed (`--check` only
> compares). No Hydra. M5 adds `make-backstories` (§4) and `calibrate` (§7); M7 adds `judge` and
> `judge-report` (Q10); M11 adds `new-domain` and `check-domain` (Q25); M12 adds `calibrate
> --generic` (Q26); M13 adds `explain-mc` (Q27).

> **Decision Q17 — packaging and tooling.** *Chosen* pyproject + setuptools, plain venv/pip,
> ruff (lint + format), pytest, GitHub Actions running tests and the mock suite on every push.
> Few dependencies: numpy, scipy, pydantic, httpx, matplotlib, pandas. Each is added in the
> milestone that first needs it (pydantic and httpx in M2; numpy, scipy and matplotlib in M4).
> pandas turned out unnecessary in M4 (the tables are small) and is not added.
> Figures: matplotlib with the non-interactive Agg backend, PNG at 150 dpi; one figure per
> curve metric and budget, one line per arm with a ±1.96 standard-error band over personas.

> **Decision Q18 — license.** *Chosen* MIT.

## 17. Milestones

| M | Content | Done when |
|---|---|---|
| M0 | repo, pyproject, CI, empty package | CI green. **Done 10-22.** |
| M1 | schema, personas, belief, rule updater, fixed/random/entropy selectors, oracle simulator, catalog, episode loop; also template phrasing, belief metrics and a minimal `run` (no resume) so the suite can run | full suite runs with no LLM; belief and entropy unit tests pass. **Done 10-22.** |
| M2 | LLM layer (client, cache, mock, Ollama), LLM updater, phrasing, LLM simulator | mock suite in CI; smoke run on a real model (dev personas) with 0 transport errors and 0 failed calls; parse failures and leakage reported. Changed 10-22: Ollama is not installed on the development laptop, so the M2 smoke runs as a one-GPU cluster job with qwen3:32b for both model groups (the agent model of Q14, already on the cluster; llama3.3:70b is first tested in M5). `experiments/m2_smoke_ollama.toml` (qwen3:4b) stays as the local option. **Done 10-22:** three smoke jobs, all with 0 errors, 0 parse failures and 0 failed calls; leakage settled after two prompt and text fixes (§9) |
| M3 | EIG selector + question types (templates, oracle, rule and LLM updaters, mock), recommender, outcome metrics | EIG unit tests (EIG = H for noise-free open questions; EIG ≤ 1 bit for yes/no); the m1 and m2 suites still run; an `eig` arm runs in CI (oracle suite `m3_eig` and mock suite `m3_mock`). **Done 10-22.** Oracle suite, ρ 0.7 / 0.8 / 0.9: `eig` raises mass on truth over `max_entropy` from 0.446 to 0.503 at K = 5 and from 0.570 to 0.644 at K = 8 (regret 0.182 → 0.161 and 0.126 → 0.098; at K = 3 regret is equal). It asks only choice questions: 69 % offer every concrete value of a 3-value slot, i.e. the open question with its options listed, and 31 % offer 3 of the 4 values of a 4-value slot. So in this suite its gain comes from the reliability gap assumed between open and closed questions, which makes the M5 estimate of ρ per type decisive for H2. `eig_open` asks exactly the questions of `max_entropy` in all 720 episodes (one ρ for every slot). The mock suite uses the same ρ table in the agent's model so that closed questions go through the LLM paths |
| M4 | runner (resume by default), run-health, analysis, figures; CLI `analyze` and `health` | analysis runs on mock output and refuses to write committed tables from it; an interrupted run resumed gives the same bytes as an uninterrupted one; the m1/m2/m3 suites still run in CI. **Done 10-22.** CI also resumes `m3_mock` (every cell skipped), runs `health` and `analyze` on it and checks that `--publish` refuses it. First paired reading of the oracle suite `m3_eig` (48 personas, 5 replicates, Holm over 30 tests per metric): `eig` − `max_entropy` mass on truth +0.031 / +0.057 / +0.073 at K = 3 / 5 / 8 (all p < 0.001 after Holm), log loss lower at K = 5 and 8, violations lower at K = 5 and 8; MAP accuracy and regret do not differ after Holm (regret −0.028 at K = 8, Holm p = 0.07) |
| M5 | cluster jobs (≤ 4 A40), first test of llama3.3:70b as simulator, frozen backstories, smoke run to measure the call rate and re-measure leakage, ρ per type measured on the dev personas and frozen, Q13 frozen, full run | all cells finished within the §1 time limit; error rate 0; parse failures < 1 % per role (`elicitor health` passes); `elicitor analyze --publish` accepts the run **Smoke job 10-22** (4 A40, `m5_smoke`): llama3.3:70b fits one A40 fully (42.6 GiB with 4 slots at 2048 context, loaded in 96 s); backstories 176 s, calibration 982 s, smoke run 1,067 s for 12 arms × 12 dev personas × 1 replicate (408 episodes); 0 parse failures, 0 failed calls, 0 transport errors in every role (simulate 325 requests, update 444, phrase 96, imagine 141; the rest cache hits), `health` OK. Projection for the full run: 20 × the smoke (4 × the personas, 5 replicates) ≈ 5.9 h plus loading, under the 11 h bar, so nothing is cut: 5 replicates, K = 3 / 5 / 8. **Done 10-23.** Full run (job on 4 A40, `m5_full`, code 84d70e5): 60 / 60 cells, 8,160 episodes in 15,597 s (4.3 h); about 230,000 LLM calls (13,058 requests, the rest cache hits) with 0 parse failures, 0 failed calls, 0 transport errors; `health` OK; `analyze --publish` wrote `results_summary/m5_full/` and `docs/figures/m5_full/`. Against the frozen Q13, on mass on truth (Holm per metric): H1 not supported (`eig` > `fixed` only at K = 5 with the LLM updater, +0.026; equal to `fixed` at K = 8, where both ask the same 8 slots; −0.010 against `random` at K = 8). H2 holds exactly: under the measured ρ `eig` asked `max_entropy`'s questions in every episode, so all metrics are identical; `entropy_choice` is worse at K = 3 and 5 (−0.03); `eig_mc` is better than `eig` at K = 5 (+0.027 mass, −0.90 constraint violations, both Holm p < 0.001), against the frozen prediction, with regret and hit@1 unchanged. H3 not supported on mass on truth (no Holm-significant difference) but holds on MAP accuracy for every selector (+0.04 to +0.13, growing with K, all Holm p < 0.001): the LLM updater picks the right value more often without putting more mass on it. Phrasing: no significant difference (largest −0.006). H3's style breakdown and H4 are read in M6. |
| M6 | README results, demo, release; the H3 style breakdown and H4 correlations (§13, descriptive tables), published by re-running `analyze --publish` on the M5 run where it lives (no LLM calls; the CSVs and figures M5 published must come out byte-identical, `results.md` only gains the two new sections) | fresh-clone test passes on a clean venv (short path, Windows); `elicitor demo` runs without an LLM; the README states H1–H4 as the run found them. **Done 10-23.** Fresh clone (Windows, short path, clean venv): ruff, 171 tests and every CI command pass, including the demo with scripted answers. Re-publish on the cluster (code 6b4b518, 23 s, no LLM): the 3 CSVs and 9 figures of M5 byte-identical (sha256), `styles.csv` and `correlations.csv` added. H3 by style, on mass on truth (LLM − rule): positive for direct (+0.01 to +0.04) and rambling (+0.01 to +0.06), about zero for vague, negative for indifferent (−0.03 to −0.09, every CI below zero), so the M5 null is an average of opposite effects and the predicted growth from direct to vague does not appear. On MAP accuracy it does: at K = 8, +0.15 to +0.20 for vague and rambling, +0.08 to +0.14 for direct, about +0.01 for indifferent. H4: Spearman(final mass on truth, regret) negative in 33 of 34 arm × budget cells (−0.05 to −0.35; `fixed` + llm at K = 5 is +0.10), so it holds weakly; MAP accuracy is unrelated to regret (−0.19 to +0.25). Correction to the M5 row: the H3 MAP-accuracy differences have Holm p < 0.01 (the largest is 0.004, `random` at K = 3), not all < 0.001. *Changed 12-05 (Q23, M10):* the statement of H1–H4 as found moved, word for word, from the README to `docs/RESULTS.md`; the README keeps the K = 5 table, one figure and a three-sentence summary that links there |
| M7 | optional, at most one: second domain, joint belief, or judge study. *Chosen 10-23: the judge study* (Q10 A, hypotheses J1–J6 frozen in Q13): roles `plan`, `judge`, `pair` with mocks; CLI `judge` and `judge-report`; `cluster/judge.sbatch` (4 A40); smoke on `m5_smoke` (dev personas, prompt tuning), then the judge job on `m5_full` (eval personas, replicate 0); README section | the mock judge runs in CI (`judge` and `judge-report`, `--publish` refused); smoke job under 1 h; judge job within 3 h with 0 failed calls, 0 transport errors and parse failures < 1 % per role, every planned call either scored or counted as failed; `judge-report --publish` accepts it; the M5 outputs are untouched (`analyze` on `m5_full` byte-identical); the README states J1–J6 as found. **Done 10-23.** Smoke job (`m7_judge_smoke`, 12 dev personas, 65 units): 718 s, 0 parse failures, 0 failed calls, 0 transport errors in every role; prompts kept as written. Judge job (4 A40, `m7_judge`, code 479726d): 256 units from 48 eval personas, 270 plans, 1,536 scores and 176 pairwise verdicts in 2,515 s with 0 parse failures, 0 failed calls, 0 transport errors; `judge-report --publish` wrote `results_summary/m7_judge/` and `docs/figures/m7_judge/`. `analyze --publish` on `m5_full` re-run on the cluster (23 s): no committed file changed. Against the frozen Q13: J1 holds (Spearman 0.871 [0.827, 0.906]; 0.74 to 0.82 for the other judge × presentation cells). J2 holds for K = 8 > K = 3 (+2.10) and K = 3 > random (+2.03), both Holm p < 0.001, not for best > K = 8 (+0.22, Holm p 0.15). J3 not supported (+0.44 [−0.10, +0.98], Holm p 0.22); head to head the order-consistent verdicts favour `eig_mc` 21 to 8, and the implied weights put budget at 2.0 to 2.8 and food at 0.4 to 0.7 against 1.11. J4 not supported (+0.12, Holm p 0.22); plans lower the main judge's Spearman to 0.79 and 0.82. J5 not supported (+0.09, p 0.23). J6 fails as frozen: the verdict changed with the order in 28 % of pairs (bar 10 %), but the share of `first` among decisive verdicts, 0.42, is not different from 1/2 (p 0.055, Holm 0.22); order-consistent verdicts on pairs of different utility pick the better item in 93 % and 94 %. *Changed 12-05 (Q23, M10):* the README section on J1–J6 moved, word for word, to `docs/RESULTS.md` |
| M8 | use from other code (Q21): `Session` and `elicitor.resources`; the demo rebuilt on the session; the travel domain and the demo file in the wheel; README section; no change to `data/`, the prompts, `run_episode` or the dependencies | the tests of M0–M7 pass unchanged; a session fed the oracle's answers matches the episode turn by turn; the demo prints what it printed before; a wheel installed with no dependencies runs `Session` and `elicitor demo` from a folder outside the repo; every CI command passes on a fresh clone. **Done 11-19.** 198 tests (15 new). Old against new demo on scripted answers: 450 transcripts with the rule updater (6 selectors, 5 budgets, 3 values of τ, 5 answer scripts) and 6 with the LLM updater and LLM phrasing on the mock backend, all identical. Wheel in a clean venv with `--no-deps`: the 13 files of `data/travel/` and `demo.toml` are byte-identical to the repo's (sha256), and the demo runs from another folder. Fresh clone with an editable install in a clean venv: ruff, pytest and every CI command pass; CI gains a step that builds the wheel and runs the demo outside the repo. CI on PR 1 (code 1e468c0, push and pull_request runs) passed on Linux and Windows, the new wheel step included |
| M9 | first release (Q22): version 0.1.0, PyPI metadata, README links absolute, the release workflow, tag `v0.1.0` and a GitHub release | `twine check --strict` passes on the sdist and the wheel; a wheel built from the sdist holds the 13 domain files and `demo.toml`; installed with its dependencies in a clean venv it runs `elicitor demo` and `Session` outside the repo; the tests and CI pass |
| M10 | README first screen and repository hygiene (Q23): PyPI and CI badges, a real `elicitor demo` transcript, the full H1–H4 and J1–J6 results moved to `docs/RESULTS.md`, `CHANGELOG.md` with 0.1.0 and an empty `Unreleased` section, `CITATION.cff`; no change to `data/`, `src/`, `results_summary/` or the version | every link in `README.md` and `docs/RESULTS.md` resolves and is absolute; the numbers in `docs/RESULTS.md` are byte-identical to the README section they replace; `twine check --strict` passes on the sdist and the wheel; ruff, pytest and CI pass |
| M11 | custom domains (Q24, Q25): generic prompts with per-role fallback and `[wording]`, prompts read on first use, the fingerprint over the packaged prompts a run reads, `new-domain`, `check-domain`, `load_catalog_csv`, `catalog = "provided"`, `docs/DOMAINS.md`; no change to `data/travel/`, the travel prompts, `run_episode` or the dependencies; the version stays 0.1.0 | unit tests pass, and so does a mock end-to-end test (`run`, `analyze`, `demo`) on a domain that has only a `schema.toml`; on travel the `episodes.jsonl` and `summary.csv` of the five CI runs, the scripted demo and the fingerprints are byte-identical to before the change, and under 0.0.1 `m5_full` still gives `1d7d03d877b0093a`; the wheel holds the generic prompts; every CI command passes |
| M12 | checking the generic prompts on travel (Q26): `calibrate --generic` (reader `llm_generic`, paired difference, prompt hashes), calibration asks first and reads second, the mock check in CI, a local sanity run on a small model (not acceptance), `cluster/m12_generic.sbatch` on one GPU; an exploratory reading by Qwen4-35B-A3B on the same answers (`cluster/m12_qwen4.sbatch`, no threshold); no change to `data/travel/`, the travel prompts, `run_episode`, the fingerprint or the dependencies; the version stays 0.1.0 | the cluster job with qwen3:32b gives `llm_generic` a $\hat\rho$ of at least 0.96 / 0.94 / 0.82 (open / choice / yes/no) with parse failures below 1 % (the bar of Q26), every attempt reported; unit tests and every CI command pass; without `--generic` calibration writes the same `calibration.json` and `answers.jsonl` as before; travel's fingerprints are unchanged (under 0.0.1 `m5_full` still gives `1d7d03d877b0093a`). **Local sanity run 12-06** (qwen3:4b answers and reads, `experiments/m12_ollama.toml`, 2,419 s; decides nothing): ρ̂ with travel's prompt 0.886 / 0.767 / 0.741, with the generic one 0.808 / 0.742 / 0.657, paired difference −0.078 [−0.127, −0.032] / −0.026 [−0.063, +0.015] / −0.083 [−0.139, −0.037]; 0 parse failures in 1,064 requests; leak rate 34.6 % (the small simulator). The loss comes from the generic prompt giving the top score to two or more concrete values (37 of 540 readings against 20) and to a concrete value when the persona has no preference (57 of 120 against 38). **Revision 1** (12-06, looking at the dev personas only, before any cluster attempt): the generic `update.txt` said "fits a person whose true preference is that value" where travel's says "a traveller whose"; it now says "fits this $user_noun if their true preference is that value" (the noun of the rest of the prompt, without an article that could disagree with it; SHA-256 `ef984d74eb25…`, before `bfa7d866f93e…`). Local retest on the same answers (864 s): generic 0.827 / 0.757 / 0.667, paired difference −0.060 [−0.100, −0.024] / −0.010 [−0.030, +0.016] / −0.074 [−0.167, +0.023]; 0 parse failures in 532 requests; the multiple top scores remain (45 of 540, 57 of 120). No further change on the small model: the cluster job measures this version. **Cluster attempt 1** (12-06, code `e0d8683`, `cluster/m12_generic.sbatch` on one A40: llama3.3 70B answers, qwen3:32b reads, 3,310 s): 540 answers from the 12 dev personas, leak rate 10.0 %; ρ̂ with travel's prompt 0.994 [0.982, 1.000] / 0.970 [0.948, 0.989] / 0.838 [0.732, 0.935], with the generic one 0.994 [0.982, 1.000] / 0.950 [0.917, 0.979] / 0.875 [0.796, 0.949]; paired difference +0.000 [+0.000, +0.000] / −0.020 [−0.046, +0.006] / +0.037 [−0.009, +0.083]; 0 parse failures in the generic reader's 522 requests. The bar is met (unrounded 0.9940 ≥ 0.96, 0.9499 ≥ 0.94, 0.8750 ≥ 0.82). **Qwen4 attempt 1** (12-06, after it): stopped in its preflight by a fault of the job script (the model list was piped into a Python program that was itself read from standard input, so it read nothing); no measurement. **Qwen4 attempt 2** (12-06, code `9acec70`): the preflight passed (digest `2590105c1e3f…`, the think probe answered in 7 tokens without thinking), but the model read about 2 prompt tokens and wrote about 1.4 tokens per second, 4 to 7 minutes a request, far past the job's time; cancelled after a few requests, no measurement. Ollama put every layer on the GPU but kept a 13 GB per-layer token embedding table in CPU memory, read lazily through mmap from the shared scratch file system, and its llama-server ran 32 threads on the job's 8 cores. The job now copies the model to the node's own disk and sets `LLAMA_ARG_THREADS` to the job's cores. **Qwen4 attempt 3** (12-06, code `7f02c53`, one A40, 712 s, exploratory, no threshold): the same 540 answers (no simulator request); qwen4:35b-a3b with travel's prompt 1.000 / 0.970 / 0.944, against qwen3:32b's 0.994 / 0.970 / 0.838, difference +0.006 [+0.000, +0.018] / +0.000 [−0.023, +0.020] / +0.106 [+0.028, +0.199]; with the generic prompt 1.000 / 0.963 / 0.926, against 0.994 / 0.950 / 0.875, difference +0.006 [+0.000, +0.018] / +0.013 [−0.010, +0.036] / +0.051 [−0.009, +0.116]; with Qwen4 the generic prompt is 0.000 / −0.006 [−0.020, +0.000] / −0.018 [−0.060, +0.018] from travel's. 0 parse failures in 1,044 requests; 1.47 requests per second (qwen3:32b about 0.8 in the acceptance job), 10.8 s against 20.5 s and 74 against 65 completion tokens per request, both with 4 parallel slots. The commit ids in this row are those of the branch as the cluster ran it; M10 and M11 merged meanwhile and the branch was rebased onto `main` before its own merge, so `main` holds the same changes under other ids, with the same commit titles. **Done 12-06.** |
| M13 | explaining `eig_mc` at K = 5 (Q27, post-hoc and exploratory, apart from H1–H4): `questions.csv` in `analyze` for any run; `explain-mc` with a cache-only LLM client, rebuilt beliefs, `slots.csv`, `violations.csv`, `kinds.csv`, `mc_scores.csv`, `mc_gap.csv`, `swaps.csv`, `reading.csv`, `replay.csv`; tests on mock runs; an exploratory section in `docs/RESULTS.md`; a fallback job that runs only the two K = 5 arms again (`experiments/m13_rerun.toml`, `cluster/m13_rerun.sbatch`), submitted only if the records of `m5_full` are lost and the user decides so; no change to `data/travel/`, the travel prompts, `run_episode`, the fingerprint, the files already in `results_summary/`, the dependencies or the version (0.1.0); the tables of `m5_full` published in `results_summary/m5_full/explain_mc/` | each of the four questions of Q27 has a table or a number from the records of `m5_full`; `analyze --publish` on `m5_full` writes its CSVs, figures and `results.md` byte-identical and adds only `questions.csv`; on travel the fingerprints are unchanged (under 0.0.1 `m5_full` still gives `1d7d03d877b0093a`); ruff, pytest and every CI command pass. **Analysis 12-06** (the records of `m5_full` copied back from the cluster, 60 of 60 cells, fingerprint `1d7d03d877b0093a`; on the laptop, no LLM): `explain-mc` scored the 1,200 turns of `eig_mc` again from the cache, 0 recomputed choices differ from the recorded question, 0 replies missing. `eig` asks setting, lodging, activity, climate, pace in all 240 episodes and never an ordinal slot; `eig_mc` asks budget at turn 4 and trip length at turn 5 in all 240 and never setting, food or transport, with one sequence per replicate whatever the persona; violations 1.24 against 0.34. Both ask only open questions. The analytic EIG ranks setting first at all 1,200 turns and the estimate overturns it at all of them; the estimate is highest for budget (1.26 bits) and trip length (1.24) and lowest for setting (0.67), close to what the questions removed (budget 1.24, trip length 1.22, setting 1.05, others 0.97 to 1.16), while the analytic EIG gives 2.24 or 1.92 by the number of values. Replay, `eig_mc` − `eig`: recorded +0.027 [+0.019, +0.035] mass and −0.90 violations; recorded answers read by the keyword updater +0.019 [+0.012, +0.026] and −0.89; answers drawn from the noise model −0.006 [−0.008, −0.004] and −0.92. `analyze --publish` on `m5_full`: the 6 CSVs and `results.md` byte-identical, `questions.csv` added. The 9 figures drawn on the laptop differ in bytes from the committed ones, which were drawn on the cluster, and the code before M13 (`f6c73e7`) draws the same bytes as the new code on the laptop; the committed figures were kept. A fault found on the real run and fixed before the numbers above: `reading.csv` gave arm B the estimates of arm A's turns at the same persona, replicate and turn. The tables were published with `explain-mc results/m5_full --out results_summary/m5_full/explain_mc`, which passed the publishing checks of §13; its 9 files are byte-identical to those written to the run folder. **Done 12-06.** |
| M14 | importance weights, the core without an LLM (Q28–Q31): the `[importance]` table, `importance_prior` and `topic`; personas with a level per slot from `make-data`; the belief with a second distribution per slot; the `importance` question type, its answer model, template wording, rule oracle (`volunteer`) and rule updater; ranking by expected weight times expected match; normalized weighted utility and regret, `importance_mass`; `eig`, `fixed`, `random`, `max_entropy` and `entropy_choice` over both kinds of variable; the selector `evoi`; `run_episode`, `Session`, `check-domain` and `summary.csv` carrying it; a small weighted test domain (`tests/data/phone`, `experiments/m14_mock.toml`); the LLM updater, simulator and phraser refuse importance questions until M15; no change to `data/travel/`, the travel prompts, the files in `results_summary/`, the judge study, the dependencies or the version (0.1.0) | the weighted test domain runs end to end with the rule updater and the rule oracle, in the tests and as `elicitor run experiments/m14_mock.toml` in CI; a test shows `evoi` and `eig` choosing different questions at the prior of that domain, `eig` the slot with the most values and `evoi` a slot with a larger expected weight; on travel the `episodes.jsonl` and `summary.csv` of the five CI runs and the scripted demo are byte-identical to before the change, the fingerprints are unchanged (under 0.0.1 `m5_full` still gives `1d7d03d877b0093a`), and a `Session` fed the oracle's answers still matches `run_episode` turn by turn, on travel and on the weighted domain; ruff, pytest and every CI command pass. **Implemented 12-06** (branch `m14-importance-core`, from `292a4bf`; on the laptop, no LLM): 307 tests pass (254 before, 53 in `tests/test_m14.py`); the `episodes.jsonl` and `summary.csv` of `m1_no_llm`, `m2_mock`, `m3_eig`, `m3_mock` and `m5_mock`, their fingerprints and the scripted demo are byte-identical to the same runs at `292a4bf`; every command of `ci.yml` passes in a copy of the tree except the wheel step, which was not run on the laptop (building the wheel needs setuptools from the network) and is left to CI on the pull request. On `m14_mock` (24 eval personas, 2 replicates, oracle at ρ 0.8 to 0.9, a check of the code path and not an experiment) `eig` opens with the colour in all 48 episodes and `evoi` with the use, and regret at K = 8 is 0.102 against 0.046. **Done 12-06.** |
| M15 | importance weights, the LLM path and its calibration (Q32–Q35): the role `update_importance` with a generic prompt and a mock, read on importance questions and after the value on value answers (`volunteered`); the LLM simulator with the level in the profile and the importance topic; the LLM phraser for importance questions; `eig_mc` with importance questions on its shortlist and imagined answers over value and level; the M14 refusals removed; `calibrate` with the `importance` type and the `volunteered` reading; a mock run of the weighted domain with every LLM role in CI (`experiments/m15_mock.toml`); the cluster job `cluster/m15_importance.sbatch` on one GPU (`experiments/m15_phone.toml`) and a local sanity file (`experiments/m15_ollama.toml`); also the demo showing the level beliefs, a commented `[importance]` example in `new-domain`'s template, and `importance_mass` in `analyze`'s tables when the run has it; no change to `data/travel/`, any prompt file of travel or of the package other than the new `update_importance.txt`, the files in `results_summary/`, the judge study, the dependencies or the version (0.1.0) | the mock run of the weighted domain with the LLM updater, simulator, phraser and `eig_mc` passes in CI; the importance reading accuracy (`importance` and `volunteered`) is measured on the dev personas of `tests/data/phone` by the cluster job (qwen3:32b reads, llama3.3 70B answers) and written here; on travel the `episodes.jsonl` and `summary.csv` of the five CI runs and the scripted demo are byte-identical to before the change, the fingerprints are unchanged (under 0.0.1 `m5_full` still gives `1d7d03d877b0093a`), and `calibrate` writes the same files as before on a schema without the table; ruff, pytest and every CI command pass **Implemented 12-07** (branch `m15-importance-llm`, from M14's `643752f`; on the laptop): ruff passes; 329 tests pass (23 in `tests/test_m15.py`; M14's test of the refusals removed); the `episodes.jsonl` and `summary.csv` of `m1_no_llm`, `m2_mock`, `m3_eig`, `m3_mock` and `m5_mock` and the scripted demo are byte-identical to the same runs at `643752f`, and the fingerprint test (with `m5_full` under 0.0.1) passes; every command of `ci.yml` passes in the worktree except the wheel step (no setuptools offline), left to CI. **Local sanity run 12-07** (`experiments/m15_ollama.toml`: qwen3:4b answers and reads, 348 answers of the 12 dev personas; decides nothing): ρ̂ of the LLM reader 0.901 / 0.871 / 0.825 for the value types and 0.421 [0.212, 0.617] for `importance`; the rule reader 0.292 on `importance`. Most importance errors come from the small simulator (a persona whose profile says "a must" answering "I don't mind"). Levels read from value answers: the LLM reader found one in 93.0 % of the 257 answers on slots with a level and was right at ρ̂ 0.203 [0.004, 0.406] (the rule reader: 19.8 %, ρ̂ 0.691); it scores a stated preference as a level, mostly with that preference as its evidence. 0 parse failures in 629 reading requests. **Revision 1** (12-07, dev personas only, before any cluster attempt): `update_importance.txt` adds "naming the option they want says nothing about how much it matters" (SHA-256 `65b1ab062544…`, before `ee7d76eb17ca…`); re-read from the same answers: `importance` 0.396 [0.200, 0.571], volunteered read in 87.6 %, ρ̂ 0.250 [0.132, 0.377]. On one answer the small model ran into a repetition loop, which Ollama reports as HTTP 500 and the client then treats as a transport error that stops the run; that answer is counted as unread in these numbers. Answers on slots without a level ("I don't mind") are read as the lowest level in all 31, as the prompt asks (Q32). The cluster job measures Revision 1. **Cluster attempt 1** (12-07, Slurm job 425603 on one A40, code `28867c9`, `cluster/m15_importance.sbatch` with `experiments/m15_phone.toml`: qwen3:32b reads, llama3.3 70B answers; 348 answers of the 12 dev personas, leak rate 4.3 %, 33 min): ρ̂ of the LLM reader on `importance` 0.738 [0.587, 0.875] (accuracy 0.825 against chance 0.333; the rule reader 0.508 [0.362, 0.646]); on the value types 1.000 / 1.000 / 0.950 for open / choice / yes-no (the rule reader 0.795 / 0.820 / 0.633). Levels read from value answers: the LLM reader found one in 96.1 % of the 257 answers on slots with a level and was right at ρ̂ 0.253 [0.161, 0.345]; the rule reader found one in 8.2 % at ρ̂ 0.679 [0.494, 1.000]. On the 31 answers on slots without a level the LLM reader read the lowest level in all 31 (the rule reader in 9.7 %). 0 parse failures in 279 `update` and 339 `update_importance` requests. So the reading of importance questions works with the large model; the reading of volunteered levels does not yet: it reads a level from almost every value answer, and its ρ̂ is about the same as with qwen3:4b and far below the rule reader's. `volunteered` stays on by default as Q32 decides; whether to switch it off, or to revise the prompt on dev personas, is left to a later milestone. **Done 12-07.** |
| M16 | the laptop domain, frozen hypotheses, version 0.2.0, smoke (Q36–Q38): `data/laptop/` (schema, personas, catalog; backstories from the smoke job); `make-data` draws a slot's values by its prior when it is not uniform; the design check without an LLM (`experiments/m16_oracle.toml`); the user's decisions on the agent model and the reading of volunteered levels (Q37); the hypotheses of M17 frozen (Q38); the version 0.2.0, after which only documentation and the format of `analyze` may change before the release (otherwise M17 runs again); `cluster/serve_models.sh` with `AGENT_MODELS_DIR` and `SERVER_THREADS`; the smoke job `cluster/m16_smoke.sbatch` (`experiments/m16_smoke.toml`, 4 A40: backstories, `calibrate`, the smoke run, `health`); M17's experiment file with the measured ρ and the grid; `make-data data/laptop --check` and `check-domain data/laptop` in CI; no change to `data/travel/`, the travel prompts, any prompt file of the package, `results_summary/`, the judge study or the dependencies | the smoke run passes `health`; the hypotheses are written here before any LLM call on the laptop domain; the call rate is measured and the grid of M17 decided; on travel the `episodes.jsonl` and `summary.csv` of the five CI runs and the scripted demo are byte-identical to before (the fingerprints change only by the version: under 0.1.0 they are those of M14's test, under 0.0.1 `m5_full` still gives `1d7d03d877b0093a`); ruff, pytest and every CI command pass. **Prepared 12-07** (branch `m16-laptop`, from `0660cde`; on the laptop, no LLM): ruff passes; 340 tests pass (11 in `tests/test_m16.py`); the five travel runs and the demo are byte-identical to the same runs at `0660cde`, the phone and travel persona files unchanged; every command of `ci.yml` passes, the wheel step included (the wheel holds `bundled/data/laptop`). Design check: see Q36. **Smoke attempt 1** (Slurm job 429324, 12-08, code `bbed83a`): failed after 3 min, before any measurement: Ollama 0.40.21, put on `PATH` for every server, tried to create `manifests-v2` in the shared read-only model folder, so the simulator's servers answered HTTP 500. The agent's servers now get their own binary (`AGENT_OLLAMA`), the simulator's keep the module's 0.24.0. **Attempt 2** (job 508694, 12-08, code `c9ce399`, 2 A40 after the 4-GPU copy waited in the queue; the smoke job now runs on 2 or 4 GPUs and the first queued copy to start cancels the other): failed after 2 min: Qwen4's server chose the simulator's A40 through Vulkan (`CUDA_VISIBLE_DEVICES` does not hide a GPU from Vulkan), and llama3.3 then ran out of memory there. Every server now runs with Vulkan off, and a server log that shows a Vulkan device chosen stops the job. **Attempt 3** (job 509341, 12-08, code `1255a76`, 2 A40 on gl1521, one per model; 4,161 s calibration and 2,246 s smoke run in a job of about 2 h): Qwen4 at 22.9 GB and llama3.3 at 43.3 GB each fully on its own GPU; backstories 435 s (§4); calibration: see Q37; the smoke run: 11 / 11 cells, 372 episodes, 0 parse failures, 0 failed calls, 0 transport errors (simulate 323 requests, update 567, update_importance 424, imagine 378; the rest cache hits), keyword leakage 2.8–13.3 % of answers per cell, `health` OK. As in travel, `eig` and `max_entropy` gave the same results in every cell. A queued continuation (job 510801, same code) found every cell finished and every reply cached and passed `health` again. Projection and grid: see Q38 (no cut, `experiments/m17_full.toml`). **Done 12-11.** |
| M17 | the full laptop run and its results (Q38): the cluster job `cluster/m17_full.sbatch` (4 A40, 12 h, resumable; Qwen4 served from the node's own disk with its own `ollama`, the simulator with the module's, every server on CUDA with Vulkan off, as in M16's smoke job) running `experiments/m17_full.toml` as frozen in M16 (11 arms, 48 eval personas, 5 replicates, K = 3 / 5 / 8: 55 cells, 7,440 episodes; run fingerprint `5af0ca8be62c0b22`); `analyze --publish` into `results_summary/m17_full/` and `docs/figures/m17_full/` from the run folder brought back to the laptop; the tests of L1–L5 exactly as Q38 states them; a section in `docs/RESULTS.md` and a short summary in the README; every attempt, failed ones included, written here; no change to `src/` logic that changes an episode, `data/`, any prompt, `experiments/m17_full.toml`, Q38, travel's published files, the dependencies or the version (0.2.0) | the run finishes within 12 h of job time and `health` passes; `analyze --publish` accepts it; `docs/RESULTS.md` states each of L1–L5 as confirmed or not, keeps exploratory findings in a separate, labelled part and states the limitations (simulated users; priors and weights invented, not measured from real users); `data/travel/`, travel's prompts and `results_summary/m5_full/` and `m7_judge/` are unchanged; ruff, pytest and every CI command pass. **Prepared 12-11** (branch `m17-full-run`, from M16's `726372c`; on the laptop, no LLM): the job script and `tests/test_m17.py`. A dry run of the frozen grid with the mock provider (2 eval personas, every other setting of the file) finished 55 / 55 cells with 0 failures and showed that `eig_mc` read its imagined value answers for a level, which the episode's reader does not (`volunteered = false`, Q37): its cells called `update_importance` 2,274 times against 2,284 for `update`. The user decided to fix it before the run (Q39): `eig_mc`'s reader now takes `volunteered` from `[updater.llm]`. Dry run again: the `eig_mc` cell calls `update_importance` 0 times, the episodes of the other 50 cells are byte-identical, and only the `eig_mc` row of `summary.csv` changes. On travel and the phone test domain the `episodes.jsonl` and `summary.csv` of `m1_no_llm`, `m2_mock`, `m3_eig`, `m3_mock`, `m5_mock`, `m14_mock` and `m15_mock` (the last two weighted, `m5_mock` and `m15_mock` with an `eig_mc` arm) and the scripted demo are byte-identical to before the fix; the experiment file and its fingerprint are unchanged. ruff passes, 348 tests pass, every command of `ci.yml` passes except the wheel step (no setuptools in the venv, offline), left to CI. **Run 12-11** (Slurm job 833361, code `0365cfc`, 4 A40 on gl1517; submitted 10:09, waited 8 h in the queue, ran 18:09 to 23:36, 5 h 27 min of job time, the run itself 19,472 s; the only attempt): fingerprint `5af0ca8be62c0b22`; Qwen4 (22 GB) and llama3.3 (45 GB) fully on GPU on each of their two servers; 55 / 55 cells, 7,440 / 7,440 episodes; 0 parse failures, 0 failed calls, 0 transport errors; requests that reached a model: simulate 6,590, update 4,909, update_importance 761, imagine 2,346, the rest of 609,810 served from the cache; `health` OK on the cluster and again on the laptop. **Analysis 12-13** (the run folder brought back as `results/m17_full.tar.gz`, sha256 `d43c7fd9…`, with the job's log, sha256 `85ef1abf…`; on the laptop, no LLM): `analyze --publish` accepted the run and wrote `results_summary/m17_full/` and `docs/figures/m17_full/`. Tested as Q38 states (persona means, paired Wilcoxon, Holm per metric over the 41 comparisons and budgets): **L1 not confirmed**: `evoi` − `eig` on regret −0.014 / −0.017 / −0.016 at K = 3 / 5 / 8 with the LLM updater and −0.015 / +0.009 / +0.002 with the rule updater, Holm p = 1 for all; mass on truth −0.023 to −0.080, all Holm p < 0.001, as expected. **L2 not confirmed**: against `random` it holds at K = 5 and 8 with either updater (+0.086 to +0.146, all Holm p < 0.001); against `fixed` the LLM updater gives −0.020 at K = 5 (Holm p < 0.001, `fixed` ahead) and −0.007 at K = 8 (Holm p = 1), the rule updater +0.021 (Holm p < 0.001) and +0.010 (Holm p = 0.85). **L3 confirmed**: the same metrics for all 48 personas at K = 3 and 5 with either updater; at K = 8 mass on truth +0.0003 and −0.0025, Holm p = 1. **L4 not confirmed**: violations −0.34 [−0.60, −0.10], unadjusted p 0.014, Holm p 0.48; the regret half holds (`eig_mc` 0.111 against `evoi` 0.096, p 0.24). **L5 not confirmed as frozen**: for `fixed`, `random` and `evoi` at every budget (+0.012 to +0.058, Holm p ≤ 0.022); for `eig` and `max_entropy` at K = 8 only (+0.040, +0.037, Holm p < 0.001; K = 3 and 5 Holm p ≥ 0.85). Descriptive: neither `evoi` nor `eig` asked an importance question at any budget (only `random` did, 46 % to 49 % of its turns). A section in `docs/RESULTS.md` with the verdicts, a labelled exploratory part and the limits, and a paragraph in the README. `data/`, the prompts, `experiments/`, `src/`, `results_summary/m5_full/`, `m7_judge/` and their figures unchanged; version 0.2.0. ruff passes, 348 tests pass, every command of `ci.yml` passes except the wheel step, left to CI. |
| M18 | the 0.2.0 release (Q40): `CHANGELOG.md` with 0.2.0 and an empty `Unreleased`, the notes that a feature is on `main` only removed from `README.md` and `docs/DOMAINS.md`, the laptop domain used from an install in the README, `CITATION.cff` at 0.2.0, GitHub release notes, the tag `v0.2.0` on the merge result and a GitHub release that runs the release workflow; no change to `src/`, `data/`, the prompts, `experiments/`, `results_summary/`, `pyproject.toml`'s package data or the version | `twine check --strict` passes on the sdist and the wheel; the wheel holds the travel files, the laptop's `schema.toml`, `catalog.jsonl`, `personas.jsonl` and `backstories.jsonl`, the ten generic prompt files and `demo.toml`; installed with its dependencies in a clean venv outside the repo it reports 0.2.0, runs `elicitor demo` and a `Session` with `evoi` on the laptop domain, and `check-domain` passes on the installed laptop folder; with it, `experiments/m17_full.toml` has the fingerprint `5af0ca8be62c0b22` of the published run; the tests and every command of `ci.yml` pass; after the workflow, `elicitor==0.2.0` installed from PyPI in a clean venv does the same. **Done 12-13.** PR #11 merged by rebase (`42340e3` Spec, `2612123` M18; CI passed on the pull request and on `main`); annotated tag `v0.2.0` on `2612123`; GitHub release "Elicitor 0.2.0" published, release workflow run 49157907751 passed build and publish, and PyPI has `elicitor-0.2.0-py3-none-any.whl` and `elicitor-0.2.0.tar.gz`. Before the merge: `twine check --strict` passed on both files, the wheel held the files listed above, and in a clean venv it ran the demo, a `Session` with `evoi` on the laptop domain and `check-domain`. From PyPI (`pip install --no-cache-dir elicitor==0.2.0`, clean venv outside the repo): version 0.2.0, the demo runs, a `Session` with `evoi` runs on the laptop domain, `check-domain` passes on the installed laptop folder with no warning, and `experiments/m17_full.toml` has the fingerprint `5af0ca8be62c0b22`. ruff, 348 tests and every command of `ci.yml` passed. No change to `src/`, `data/`, the prompts, `experiments/`, `results_summary/` or the version. |

## 18. Results and release

> **Decision Q19.** *Chosen* committing summary tables and figures; raw per-episode logs and the
> call cache as a GitHub release asset (or not at all).

> **Decision Q20 — demo.** *Chosen* a `demo` subcommand: terminal chat where a human answers,
> showing the belief bars after each turn. Useful in interviews.
>
> *In detail (M6).* `elicitor demo [config] [--selector S] [--updater U] [--phraser P]
> [--budget K]`. The config is an experiment file; by default `experiments/demo.toml`, which
> uses `eig` with the rule updater and template wording at K = 5 and the ρ measured in M5, so it
> needs no LLM. The demo takes the first entry of `selectors`, `updaters`, `phrasers` and
> `budgets` unless a flag overrides it, the `[selector.*]` and `[updater.*]` parameters, τ, and
> `[llm]` when the arm uses an LLM (reply cache `results/demo_cache.sqlite`). Each turn prints
> the question, reads one line (an empty line or `quit` ends the dialogue early), updates the
> belief and prints one bar per slot (most probable value and its probability, the slot just
> asked marked), plus every value of the slot just asked. It stops at the budget or when every
> slot reaches τ, like an episode (§11), then prints the top 3 catalog items with their
> attributes and expected utility. There is no ground truth, so no metrics. `eig_mc` is not
> offered (it needs a simulated user).

> **Decision Q21 — use from other code (M8).** Until M7 the only way to put the agent in front
> of a person was the `demo` subcommand, and `run_episode` needs a persona with ground truth
> and a simulator. Options: (A) leave it there; (B) a `Session` class the caller drives, one
> question at a time; (C) rebuild `run_episode` on such a class as well. *Chosen* B. Not C: the
> episode loop produced the published runs and stays as it is; a test checks instead that a
> session fed the oracle's answers asks the same questions and reaches the same beliefs as the
> episode.
>
> *In detail.* `Session(schema, selector=, updater=, phraser=, catalog=, budget=, tau=, seed=,
> client=)` takes component names as in an experiment file, or objects with the methods of the
> `Selector`, `Updater` and `Phraser` protocols. `next_question()` returns the wording of the
> next question, or None when the dialogue is over, with `stop_reason` set as in an episode
> (§11): budget first, then τ, then a selector with nothing left. An unanswered question is
> returned again and not counted. `observe(answer)` runs the updater and returns the `Turn`
> (no metrics: there is no ground truth); `recommend(k)` ranks the catalog under the current
> belief. `Session.from_config(file)` reads the domain, seed, τ and component settings of an
> experiment file; with no file it reads the demo file. The demo is now a session with the
> label `demo`, which keeps its random streams, so it asks and prints what it did before.
> `from elicitor import Session` loads none of numpy, scipy, matplotlib, pydantic or httpx.
>
> *Files in the wheel.* `data/travel/` and `experiments/demo.toml` are installed under
> `elicitor/bundled/`, laid out as in the repo so the demo file's relative `data_dir` still
> resolves; `elicitor.resources` returns that folder, or the repo root in a checkout. The
> files are mapped in `pyproject.toml`, not moved: the run fingerprint (§15) hashes every file
> of `data/<domain>/`, and Elicitor-Distill reads the same paths. `elicitor demo` with no file
> uses `experiments/demo.toml` of the working directory when it exists, else the installed one.
>
> *Left out, on purpose.* The domain files are unchanged, so the `update` prompt and its
> no-preference note still speak of a traveller, and a new domain still needs its own
> `schema.toml` and all eight prompt files. Wording that works for any domain changes what the
> model reads and has to be checked on a real model first. (Q24 adds such wording in M11, as a
> fallback that leaves travel's prompts in place; M12 checks it.) The dependencies of Q17 are
> unchanged too: `analyze` still works after a plain install.

> **Decision Q22 — first release (M9).** *Chosen* version 0.1.0: the first one meant for other
> people, with the `Session` API of Q21; 0.0.1 stays the version of the published runs. Released
> as a tag `v0.1.0`, a GitHub release with notes, and the sdist and wheel on PyPI under the name
> `elicitor`. PyPI gets them by trusted publishing from `.github/workflows/release.yml` on a
> published release, so no token is stored anywhere; the workflow builds both files, runs
> `twine check --strict`, checks that the tag matches the version, runs the demo from the wheel
> outside the repo, and only then uploads. PyPI shows the README without the repo, so its links
> point at `main` on GitHub.
>
> *What the version changes.* The version is part of the run fingerprint (§15), so a run folder
> written with 0.0.1 cannot be resumed with 0.1.0 (`--fresh` or another `--out`). The published
> runs are complete, `analyze` and `judge` read the version stored in the run folder, and
> Elicitor-Distill pins the commit before Q21, so none of them changes. The raw episode logs of
> Q19 are not attached to the release.

> **Decision Q23 — README first screen (M10).** After 0.1.0 the README is also the PyPI page,
> and it put about 110 lines of results between the install command and "Use it in your own
> code". Options: (A) leave it; (B) a short README with the full results in a second file;
> (C) a documentation site. *Chosen* B: no new tooling, and the results stay in the repo next to
> the tables they come from.
>
> *In detail.* The README opens with a PyPI version badge and a CI status badge, the install
> command and a text transcript of `elicitor demo --budget 3` with scripted answers (a text
> block, not a GIF: nothing to keep in sync but the text, and PyPI shows it). Its results section
> keeps the K = 5 table, the K = 5 mass-on-truth figure and three sentences of conclusions. The
> full statement of H1–H4 and J1–J6 as the runs found them, with the run description, limits and
> the judge figure, moves to `docs/RESULTS.md` word for word, so no number is rewritten. Every
> link in both files is absolute, as in Q22, because PyPI shows the README without the repo.
> `CHANGELOG.md` records 0.1.0 from the GitHub release notes and collects later changes under
> `Unreleased` until the next release; `CITATION.cff` describes the released version. This
> changes the M6 and M7 completion conditions "the README states H1–H4 / J1–J6": they now hold
> for `docs/RESULTS.md` (noted in both rows). Nothing under `data/`, `src/` or
> `results_summary/` changes, and the version stays 0.1.0.

> **Decision Q40 — the 0.2.0 release (M18).** *Chosen* version 0.2.0, released as the code
> stands after M17: the code, `data/`, the prompts and the experiment files that made the laptop
> run `m17_full` (fingerprint `5af0ca8be62c0b22`) go out unchanged, so the released package can
> resume and check that run, which 0.1.0 could not do for `m5_full`. The version was set in M16
> for this reason (it is part of the fingerprint, §15) and is not changed again; between M16 and
> the release only documentation, the changelog and packaging metadata change. One release
> carries all of 0.2 (custom domains, importance weights and `evoi`, the laptop domain and its
> run); no version was published in between.
>
> *How.* As in Q22: the M18 pull request is merged into `main`, the tag `v0.2.0` goes on the
> merge result, and publishing a GitHub release on that tag runs `.github/workflows/release.yml`,
> which builds the sdist and the wheel, runs `twine check --strict`, checks that the tag matches
> the version, runs the demo from the wheel outside the repo, and only then uploads to PyPI by
> trusted publishing. The workflow starts on the published release, not on the pushed tag. A
> version on PyPI cannot be uploaded twice, so a fault found after the upload is fixed in 0.2.1.
> Each of tagging, pushing the tag and publishing the release waits for the user's go-ahead.
>
> *What ships.* The package data of Q21 already covers the laptop domain: `elicitor/bundled/data/`
> holds travel (schema, catalog, personas, backstories, prompts) and laptop (schema, catalog,
> personas, backstories; no prompts of its own), and `elicitor/prompts/` the ten generic prompt
> files of Q24 and Q32, so `pyproject.toml` is unchanged. No experiment file for the laptop ships:
> after `pip install elicitor` the laptop domain is used through `Session` with
> `elicitor.resources.domain_dir("laptop")`, or checked with `elicitor check-domain` on that
> folder; the full experiment (`experiments/m17_full.toml`, `cluster/`) needs a clone, as
> `m5_full` does. The raw episode logs are not attached to the release (Q19, as in Q22).
>
> *Documentation.* `CHANGELOG.md` turns `Unreleased` into 0.2.0, ordered for a reader of 0.1.0,
> and opens an empty `Unreleased`; the README and `docs/DOMAINS.md` lose the notes that custom
> domains are on `main` only and need a source install; `CITATION.cff` names 0.2.0. The laptop
> results are stated as `docs/RESULTS.md` has them: of the frozen hypotheses L1–L5 only L3 is
> confirmed.
