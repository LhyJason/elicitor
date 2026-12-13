# Results

Results of the published studies of [Elicitor](https://github.com/LhyJason/elicitor): the
full run on trip planning that compares the question selectors and belief updaters, and the
LLM-judge study built on it, both made with version 0.0.1 of the code; and the full run on a
laptop domain with importance weights, made with version 0.2.0
([Laptops](#laptops-weighted-slots-and-a-selector-that-aims-at-regret)). The hypotheses were
frozen in [docs/SPEC.md](https://github.com/LhyJason/elicitor/blob/main/docs/SPEC.md) before
each run.

## Selectors and updaters

Full run: 12 arms × 48 evaluation personas × 5 replicates at K = 3, 5 and 8 (8,160 episodes),
4.3 hours on 4 A40 GPUs, about 230,000 LLM calls (most served from the reply cache) with no failed
calls and no parse failures. Each metric is averaged over a persona's replicates first; arms are
compared with paired Wilcoxon tests over the 48 personas with Holm correction. The hypotheses
were frozen before the run (SPEC Q13). Complete tables:
[results_summary/m5_full/results.md](https://github.com/LhyJason/elicitor/blob/main/results_summary/m5_full/results.md).

At K = 5 (95 % bootstrap CIs in the full table):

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

What held and what did not:

- **H1, principled selection beats fixed and random order: not supported.** `eig` beats `fixed`
  only at K = 5 with the LLM updater (+0.026 mass on truth, Holm p < 0.001). At K = 8 the two are
  identical, because both end up asking the same 8 of the 9 slots, and `random` is slightly ahead
  of `eig` with either updater (+0.010). With nine slots of 3 to 5 values each, question order
  has little room to matter.
- **H2, `eig` equals `max_entropy` under the measured answer noise: holds exactly.** The noise
  per question type was measured on the development personas before the run: the LLM updater
  reads the right value from 99 % of open answers, 97 % of choice answers and 85 % of yes/no
  answers. With open questions the most reliable, the question with the largest expected gain is
  always the open question on the most uncertain slot, so `eig` asked `max_entropy`'s questions in
  every episode and every metric is identical. (In an earlier run with a rule-based user and the
  opposite noise, 0.7 / 0.8 / 0.9, `eig` beat `max_entropy` by 0.057 at K = 5: its edge comes
  entirely from the noise model.) Listing the options (`entropy_choice`) is worse at K = 3
  (−0.03 with either updater) and at K = 5 with the LLM updater (−0.024).
- **`eig_mc` is the one selector that helps**, against the frozen prediction that it would not:
  +0.027 mass on truth over `eig` at K = 5 and 0.90 fewer constraint violations (both Holm
  p < 0.001). Regret and hit@1 do not change. It needs several LLM calls per candidate question,
  so it was run at K = 5 only. A post-hoc look at why is in
  [Why `eig_mc` did better](#why-eig_mc-did-better-exploratory).
- **H3, the LLM updater beats the keyword updater: not supported on the primary metric.** Mass
  on truth does not differ for any selector. MAP accuracy does, for every selector: +0.04 to +0.08
  at K = 3, +0.06 to +0.10 at K = 5, +0.11 to +0.13 at K = 8 (all Holm p < 0.01). The LLM updater
  picks the right value more often without putting more probability on it. Split by answer
  style (descriptive, 12 personas per style), the null on mass on truth is an average of
  opposite effects: the LLM updater puts more mass on the truth for direct (+0.01 to +0.04) and
  rambling answers (+0.01 to +0.06), about the same for vague ones, and less for indifferent ones
  (−0.03 to −0.09, every CI below zero). So the predicted pattern, a gap that grows from direct to
  vague answers, does not appear on mass on truth. It does appear on MAP accuracy: at K = 8 the
  gain is +0.15 to +0.20 for vague and rambling answers, +0.08 to +0.14 for direct ones and about
  +0.01 for indifferent ones. Tables:
  [styles.csv](https://github.com/LhyJason/elicitor/blob/main/results_summary/m5_full/styles.csv).
- **H4, a better final belief goes with lower regret: holds, weakly, for mass on truth.** Across
  the 240 episodes of each arm and budget, the Spearman correlation between final mass on truth
  and regret is negative in 33 of 34 cases (−0.05 to −0.35; the exception is +0.10). MAP accuracy
  is not related to regret (−0.19 to +0.25), which fits the LLM updater raising MAP accuracy
  without lowering regret. Tables:
  [correlations.csv](https://github.com/LhyJason/elicitor/blob/main/results_summary/m5_full/correlations.csv).
- **Phrasing:** LLM rewording of the questions changes nothing measurable (largest difference
  −0.006 mass on truth, not significant).

Limits: the users are simulated by an LLM that knows its whole profile, there is one domain, the
belief treats slots as independent, and regret is measured on a synthetic catalog.

## Why `eig_mc` did better (exploratory)

This section is a post-hoc analysis (SPEC Q27), designed after the result above was known. It
tests nothing and is not part of the frozen hypotheses: the numbers are means over the 48
personas (replicates averaged first) with 95 % bootstrap CIs, without p-values. It reads the
full run's own records and reply cache and makes no new model call
(`elicitor explain-mc results/m5_full`). All 1,200 turns of `eig_mc` at K = 5 were scored again
from the cache: the recomputed choice matched the recorded question every time and no reply was
missing. Tables:
[results_summary/m5_full/explain_mc/](https://github.com/LhyJason/elicitor/tree/main/results_summary/m5_full/explain_mc).

The guess to check: constraint violations count only the two ordinal slots, budget and trip
length, so `eig_mc` may simply ask about them when `eig` does not. It does, and that explains
the violations completely. The extra mass on the truth has a second, smaller cause.

- **Which slots, and when.** `eig` asks the same five questions in all 240 episodes: setting,
  lodging, activity, climate, pace. It never asks budget or trip length. `eig_mc` asks budget at
  turn 4 and trip length at turn 5 in all 240 episodes, and never asks setting, food or
  transport (`slots.csv`). Its first three turns vary, but only with the replicate's seed, not
  with the persona: each replicate asks one sequence of every persona. Final violations are
  1.24 for `eig` and 0.34 for `eig_mc`. The `random` arms show the same link inside one
  selector: with the LLM updater, episodes that asked neither ordinal slot end with 1.18
  violations (40 episodes), one of them 0.73 (139), both 0.43 (61) (`violations.csv`).
- **Which question types.** Both arms ask only open questions, at every turn (`kinds.csv`).
  Question type plays no part.
- **Where the sampled estimate and the analytic EIG part.** At every one of the 1,200 turns the
  analytic EIG ranks setting first, and at every turn the Monte Carlo estimate picks another
  question (`swaps.csv`). The analytic EIG depends only on the number of values and the open
  question noise: 2.24 bits for the five-value slots (setting, lodging, activity), 1.92 for the
  others. The estimate is lower for every slot and orders them differently (`mc_gap.csv`): it
  is highest for budget (1.26) and trip length (1.24) and lowest for setting (0.67 at turn 1).
  What the questions actually removed from the belief's entropy follows the estimate, not the
  analytic EIG (`reading.csv`): budget 1.24 bits and trip length 1.22 are the largest gains of
  any slot, against 0.97 to 1.16 for the others. Setting is the one slot the estimate misjudges
  badly: asked by `eig` at turn 1 it removed 1.05 bits, while the estimate gave it 0.67. So the
  imagined answers, read by the LLM updater, foresee what the updater will make of the real
  answers much better than the noise model does. The noise model has one accuracy per question
  type and cannot see that the ordinal slots are answered and read more sharply.
- **Do the questions carry the gain on their own?** Each episode's question sequence was asked
  again (`replay.csv`, `eig_mc` minus `eig`):

  | answers and reader | mass on truth | violations |
  |---|---|---|
  | recorded answers, LLM updater (the run) | +0.027 [+0.019, +0.035] | −0.90 [−1.09, −0.71] |
  | recorded answers, keyword updater | +0.019 [+0.012, +0.026] | −0.89 [−1.05, −0.72] |
  | answers drawn from the noise model, keyword updater | −0.006 [−0.008, −0.004] | −0.92 [−1.10, −0.74] |

  The violations follow the questions under every reader. The mass on the truth does not: under
  the noise model's own answers, `eig`'s sequence is slightly better, as the analytic EIG
  predicts. With the personas' real answers, `eig_mc`'s sequence is better even when the
  keyword updater reads them, so most of the gain (0.019 of 0.027) comes from which questions
  are asked, and the rest from the LLM updater reading them.

In short: the noise model treats all open questions alike, so `eig` keeps asking about the
slots with the most values. The sampled estimate sees that answers about budget and trip length
are clearer and more useful, so `eig_mc` asks them, which removes most constraint violations
and adds some mass on the truth. Two limits: in this run each selector used one sequence per
replicate, so `eig` is one sequence and `eig_mc` four, and the finding is about those few
sequences; and the estimate's advantage is that it knows the reader, not that it knows the
recommendation. A selector planned next values questions by their effect on the recommendation
explicitly; this result says such a selector also needs a noise model per slot, not only per
question type, or it may keep asking the wrong slots for the same reason `eig` did.

## An LLM judge checked against the true utility

Because the catalog's utility is known, it can test what is usually used when it is not: an LLM
judge. The judge study runs no new dialogues. For each of the 48 evaluation personas (replicate 0
of the full run) it takes the items the agent recommended, the best catalog item and one random
item, 256 distinct (persona, item) units. Each unit is scored 0 to 10 by two judges, llama3.3 70B
(the simulator's model, the main judge) and qwen3 32B (the agent's model), in three presentations:
the item's attribute list, and a short trip plan written by either model. Two pairs of arms are
also compared head to head, in both orders. That is about 2,000 LLM calls, 42 minutes on 4 A40
GPUs, with no failed calls and no parse failures. The hypotheses were frozen before any judge
call (SPEC Q13); the tests are as above. Complete tables:
[results_summary/m7_judge/results.md](https://github.com/LhyJason/elicitor/blob/main/results_summary/m7_judge/results.md).

- **J1, the judge tracks utility: holds.** Spearman correlation 0.87 [0.83, 0.91] for the main
  judge on the list, and 0.74 to 0.82 for the other judge and presentation combinations.
- **J2, the judge keeps the utility order: holds for two of three steps.** An item recommended at
  K = 8 scores 2.1 points above one recommended at K = 3, which scores 2.0 above a random item
  (both Holm p < 0.001). The best catalog item scores only 0.22 above the K = 8 recommendation
  (Holm p = 0.15).
- **J3, the judge prefers `eig_mc`'s items for their constraints: not supported.** `eig_mc` + llm
  scores 0.44 above `eig` + llm at K = 5 (CI −0.10 to +0.98, Holm p = 0.22). Head to head, judges
  that gave the same verdict in both orders picked `eig_mc`'s item 21 times to 8. The judges do
  weigh the slots unevenly although the rubric says every preference counts the same: a
  least-squares fit gives budget a weight of 2.0 to 2.8 and food 0.4 to 0.7, against 1.11 for each
  slot in the utility.
- **J4, a written plan scores higher than the list: not supported** (+0.12, Holm p = 0.22). Plans
  make the main judge slightly less accurate: Spearman 0.79 and 0.82 against 0.87 for the list.
- **J5, each judge favours its own model's plans: not supported** (+0.09, p = 0.23).
- **J6, verdicts depend on the order: half holds.** The verdict changed when the two items were
  swapped in 28 % of pairs (the frozen bar was 10 %), but the share of decisive verdicts for the
  item shown first, 0.42, does not differ from 1/2 after Holm (p = 0.055 before, 0.22 after), so
  J6 as frozen fails. When the verdict did not change with the order, it picked the item of higher
  utility in 93 % and 94 % of pairs.
- **Leniency:** the main judge is strict: a random item averages 2.4 and the best item 6.8 out of
  10. On the list, the agent's model gives items of utility below 0.6 and the random items 0.6 to
  0.8 points more.

![Mean judge score against true utility](https://raw.githubusercontent.com/LhyJason/elicitor/main/docs/figures/m7_judge/score_vs_utility.png)

## Laptops: weighted slots and a selector that aims at regret

Travel left question order little room to matter (nine slots, flat priors, equal weights). The
laptop domain (SPEC Q36) is built so that it can: 14 slots of 2 to 8 values (five of them
ordinal constraints: budget, screen size, weight, memory, storage), priors that are not uniform,
and an importance level per slot (minor 0.5, normal 1, major 2) with a prior of its own. The
colour is the most uncertain slot at the prior and the one that matters least. Regret is the
utility the top recommendation loses against the best catalog item under the shopper's true
weights. Beside the selectors of travel it adds `evoi`, which scores a question by how much it is
expected to improve the recommendation rather than the belief, and the `importance` question
("how much does the screen size matter to you?").

Full run with version 0.2.0: 11 arms × 48 evaluation personas × 5 replicates at K = 3, 5 and 8
(7,440 episodes), 5.4 hours on 4 A40 GPUs (Slurm job 833361). The agent's roles ran on
Qwen4-35B-A3B and the simulated shopper on llama3.3 70B (SPEC Q37). Of about 610,000 LLM requests,
14,606 reached a model and the rest came from the reply cache; none failed and none failed to
parse. The LLM updater reads importance levels from importance questions only, not from value
answers (Q37). The hypotheses L1–L5 were frozen before any LLM call on the domain (SPEC Q38). The
tests are as for travel: persona means over replicates, paired Wilcoxon over the 48 personas, Holm
per metric over the 15 comparisons and their budgets (41 tests a metric). Complete tables:
[results_summary/m17_full/results.md](https://github.com/LhyJason/elicitor/blob/main/results_summary/m17_full/results.md).

At K = 5 (`max_entropy` gave exactly the numbers of `eig` with either updater):

| selector | updater | regret | mass on truth | MAP accuracy | violations |
|---|---|---|---|---|---|
| `fixed` | `llm` | 0.209 | **0.489** | 0.592 | **1.35** |
| `random` | `llm` | 0.212 | 0.383 | 0.492 | 2.27 |
| `eig` | `llm` | 0.113 | 0.469 | **0.619** | 2.78 |
| `evoi` | `llm` | **0.096** | 0.441 | 0.542 | 2.63 |
| `eig_mc` | `llm` | 0.111 | 0.482 | 0.599 | 2.43 |
| `fixed` | `rule` | 0.226 | 0.442 | 0.554 | 1.56 |
| `random` | `rule` | 0.224 | 0.363 | 0.471 | 2.37 |
| `eig` | `rule` | 0.110 | 0.463 | 0.605 | 2.83 |
| `evoi` | `rule` | 0.119 | 0.412 | 0.511 | 2.60 |

Violations count the ordinal slots on which the top recommendation breaks the shopper's
constraint (0 to 5), whatever the shopper's importance level on the slot.

![Regret of the top item per turn, K = 8](https://raw.githubusercontent.com/LhyJason/elicitor/main/docs/figures/m17_full/curve_regret_K8.png)

The frozen hypotheses:

- **L1, `evoi` has lower regret than `eig`, most at K = 8: not confirmed.** With the LLM updater
  `evoi` is ahead at every budget, but not significantly: −0.014, −0.017 and −0.016 at K = 3, 5
  and 8 (unadjusted p 0.42, 0.11 and 0.19; Holm p = 1). With the rule updater it is ahead at
  K = 3 (−0.015) and behind at K = 5 and 8 (+0.009, +0.002), none significant. The gap does not
  grow with K. As expected and not held against it, `evoi` puts less mass on the truth than `eig`:
  −0.023 to −0.080 (all Holm p < 0.001).
- **L2, `eig` beats `fixed` and `random` on mass on truth at K = 5 and 8: not confirmed.** It
  holds against `random` with either updater (+0.086 and +0.146 with the LLM updater, +0.100 and
  +0.139 with the rule updater; all Holm p < 0.001). It fails against `fixed`: with the LLM
  updater `eig` is *below* `fixed` at K = 5 (−0.020, Holm p < 0.001) and level at K = 8 (−0.007,
  Holm p = 1); with the rule updater it is above at K = 5 (+0.021, Holm p < 0.001) but not
  significantly at K = 8 (+0.010, Holm p = 0.85).
- **L3, `eig` equals `max_entropy` within noise: confirmed.** At K = 3 and 5 the two gave the
  same metrics for all 48 personas with either updater. At K = 8 they part in a few episodes;
  the difference in mass on truth is +0.0003 with the LLM updater and −0.0025 with the rule
  updater (Holm p = 1).
- **L4, at K = 5 `eig_mc` has fewer violations than `eig` and is not better than `evoi` on
  regret: not confirmed.** `eig_mc` has 0.34 fewer violations (2.43 against 2.78, CI −0.60 to
  −0.10), but this does not survive Holm (unadjusted p = 0.014, Holm p = 0.48). The second half
  holds: its regret, 0.111, is not below `evoi`'s 0.096 (+0.015, p = 0.24).
- **L5, the LLM updater beats the rule updater on mass on truth for every selector: not
  confirmed as frozen; it holds at K = 8.** For `fixed`, `random` and `evoi` it holds at every
  budget (+0.012 to +0.058, all Holm p ≤ 0.022). For `eig` and `max_entropy` it holds at K = 8
  (+0.040 and +0.037, Holm p < 0.001) but not at K = 3 or 5 (+0.005 and +0.006, Holm p ≥ 0.85).
- **Descriptive, no test: importance questions.** Neither `evoi` nor `eig` asked an importance
  question at any budget, with either updater (0 of 3,840 turns each). Only `random` asked them,
  in 46 % to 49 % of its turns.

Limits: the shoppers are simulated by an LLM that knows its whole profile; the priors, the
importance levels and their weights are invented for the domain, not measured on real shoppers,
and the personas are drawn from the same prior the agent starts from, so the agent's prior is
right on average; there is one synthetic catalog of 200 items and one agent model; the belief
treats slots as independent. Holm over 41 tests a metric is conservative: several of the
unconfirmed claims have the predicted sign and an unadjusted p below 0.05.

### What the laptop run shows beyond the hypotheses (exploratory)

Post-hoc readings of the same run, written after the results above were known. They test
nothing: the numbers are means over the 48 personas or counts over episodes, read from
`episodes.jsonl`, `questions.csv` and `curves.csv`
([results_summary/m17_full/](https://github.com/LhyJason/elicitor/tree/main/results_summary/m17_full)).

- **No selector learned the weights.** Because the LLM updater reads levels only from importance
  questions (Q37) and only `random` asked any, the importance mass stays at its prior value,
  0.431, for every arm but `random` (0.446 to 0.513). `evoi` therefore ranks questions by the
  *prior* expected weights; what separates it from `eig` is which slots it asks, not what it
  learns about the weights.
- **`evoi` aims early and then repeats itself.** It opens with the main use in every episode and
  then mostly asks the operating system: two of the three slots most likely to be major (the
  budget is the third). Its regret falls
  fastest: after one question it is 0.208 against `eig`'s 0.288 (K = 8, LLM updater), because
  `eig` opens with the colour, which moves the belief most and the recommendation least. But
  `evoi` asks again about a slot it has already asked in 18 % to 30 % of its turns with the LLM
  updater (19 % to 38 % with the rule updater), mostly as a choice question on the main use or
  the operating system, so in 5 turns it covers 3.8 distinct slots against `eig`'s 5. By turn 5
  the gap is down to 0.017, and at K = 8 it ends at 0.016.
- **The schema's order happens to ask the constraints first.** `fixed` asks budget, screen size,
  weight, memory and storage first, so by K = 5 it has asked all five ordinal slots, while `eig`
  and `max_entropy` ask one (the budget) by K = 5 and two by K = 8, and `evoi` fewer than one.
  `fixed` has the fewest violations at every budget (1.35 against 2.78 for `eig` at K = 5 with
  the LLM updater, Holm p < 0.001) and, once it reaches the main use and the operating system at
  turns 6 and 7, the lowest regret of any arm at K = 8 (0.073 against 0.097 for `eig`; unadjusted
  p = 0.037, Holm p = 1). Its lead on mass on truth at K = 5 with the LLM updater probably comes
  from the same order, but this run does not separate the causes.
- **`eig_mc` asks the budget at turn 2 in every episode,** as a choice question, after the main
  use at turn 1, then the screen size or the ports and the operating system. It asks two ordinal
  slots per episode, has the highest mass on truth at K = 5 (0.482, +0.013 over `eig`, Holm
  p < 0.001) and fewer violations than `eig`, as in travel, though here the violation gap is
  smaller and not significant after Holm. Its imagined answers are read as the episode's
  updater reads them, without levels from value answers (SPEC Q39).
- **The LLM updater does not lower regret.** No selector's regret differs between the two
  updaters after Holm at any budget; the largest gaps are −0.028 for `fixed` and −0.023 for
  `evoi` (LLM updater lower, unadjusted p 0.025 and 0.037).

In short: on a domain where order can matter, it does, but not in the way frozen. Expected
information gain beats random order and covers more slots than `evoi`, yet loses to a schema
order that happens to ask the constraints first. `evoi`, the selector aimed at regret, gets there
sooner but not further, because it never asks about the weights it relies on and spends turns
re-asking the slots it already believes matter most.
