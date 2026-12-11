"""Why `eig_mc` beat `eig` at K = 5: a post-hoc, exploratory analysis (SPEC Q27, M13).

Nothing here is a test of the frozen hypotheses (Q13). The tables describe what the two arms
asked and how their beliefs moved, from the run's own records:

- `slots.csv`, `violations.csv`, `kinds.csv`: which slots and question types each arm asks, and
  when; violations by how many ordinal slots an episode asked (question 1 and 2 of Q27).
- `mc_scores.csv`, `mc_gap.csv`, `swaps.csv`, `reading.csv`: every shortlist of arm A scored
  again by the analytic EIG and by the Monte Carlo estimate, and what each question actually did
  to the belief (question 3).
- `replay.csv`: both arms' question sequences asked again under the analytic model, and their
  recorded answers read by the rule updater (question 4).

The LLM replies come from the run's reply cache through a client whose provider never answers:
a key missing from the cache is an attempt that failed, as a reply that did not validate was for
the run, and the number of calls left without any reply is reported. The beliefs are rebuilt from
the recorded readings and checked against the stored ones.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from elicitor.analysis.report import (
    RefusedToPublish,
    Run,
    _csv,
    _write,
    is_committed_path,
    load_run,
    publish_problems,
)
from elicitor.analysis.stats import BOOTSTRAP_RESAMPLES, bootstrap_mean_ci
from elicitor.belief import Belief
from elicitor.catalog import load_catalog
from elicitor.episode import run_episode
from elicitor.experiments.config import Arm, ExperimentConfig, parse_config
from elicitor.personas import Persona, load_personas
from elicitor.phrasing import make_phraser
from elicitor.questions import KINDS, Question
from elicitor.recommender import Recommender
from elicitor.schema import ORDINAL, Schema, load_schema
from elicitor.simulator.oracle import OracleSimulator
from elicitor.updaters.llm import likelihood
from elicitor.updaters.rule import RuleUpdater

if TYPE_CHECKING:
    from elicitor.llm import LLMClient

ARM_A = "sel=eig_mc,upd=llm,phr=tpl"
ARM_B = "sel=eig,upd=llm,phr=tpl"
BUDGET = 5
OUT_DIR = Path("analysis") / "explain_mc"
BELIEF_TOLERANCE = 1e-6  # the episodes store beliefs rounded to 6 decimals
REPLAY_METRICS = ("mass_on_truth", "violations", "regret")


# ---------------------------------------------------------------- the run's setting


@dataclass
class Setting:
    """What the analysis needs besides the episodes: the run's experiment file and domain."""

    config: ExperimentConfig
    schema: Schema
    personas: dict[str, Persona]
    recommender: Recommender


def load_setting(run: Run, root: str | Path = ".") -> Setting:
    """The experiment file stored in the run folder, read as if it sat in `<root>/experiments/`,
    so the domain comes from `<root>/data/` as for `analyze` (SPEC §13, M6)."""
    config = parse_config(run.state["config"], Path(root) / "experiments" / "run.toml")
    schema = load_schema(config.schema_path)
    personas = {p.id: p for p in load_personas(config.personas_path)}
    missing = sorted(set(run.state["personas"]) - set(personas))
    if missing:
        raise ValueError(f"{config.personas_path} lacks the run's personas {missing[:5]}")
    recommender = Recommender(schema, load_catalog(config.catalog_path))
    return Setting(config, schema, personas, recommender)


def question_of(record: dict[str, Any]) -> Question:
    return Question(record["slot"], record["kind"], tuple(record.get("values", ())))


def describe(question: Question) -> str:
    return "|".join(question.values)


# ---------------------------------------------------------------- the cache-only client


class CacheOnlyProvider:
    """A provider that never answers. Under the name of the run's provider the client builds the
    run's cache keys, so every reply the run made is a cache hit; a miss gets an empty reply,
    which fails validation like the replies the run did not cache."""

    def __init__(self, name: str):
        self.name = name

    def complete(self, request: Any) -> Any:
        from elicitor.llm.providers import Completion

        return Completion(text="")


def cache_only_client(config: ExperimentConfig, cache_path: Path) -> LLMClient:
    from elicitor.llm.cache import ReplyCache
    from elicitor.llm.client import LLMClient
    from elicitor.llm.roles import build_roles

    if not cache_path.exists():
        raise ValueError(f"{cache_path} is missing: the Monte Carlo scores need the run's cache")
    llm = config.llm
    provider = str(llm.get("provider", "mock"))
    models = dict(llm.get("models", {}))
    for group in ("agent", "user"):
        models.setdefault(group, "mock" if provider == "mock" else None)
    if None in models.values():
        raise ValueError("the run's [llm.models] needs a model for 'agent' and 'user'")
    return LLMClient(
        roles=build_roles(config.prompts_dir),
        provider=CacheOnlyProvider(provider),  # type: ignore[arg-type]
        models=models,
        cache=ReplyCache(cache_path),
        max_attempts=int(llm.get("max_attempts", 3)),
        retry_wait_s=0.0,
        role_overrides=dict(llm.get("roles", {})),
    )


# ---------------------------------------------------------------- rebuilt beliefs


def rebuild_beliefs(
    schema: Schema, episode: dict[str, Any], updater: str, params: dict[str, Any]
) -> list[Belief]:
    """The belief before every turn and after the last (K + 1 beliefs for K turns), from the
    recorded readings: the LLM updater's scores, or the rule updater run on the recorded answer.
    Each is checked against the belief the episode stored."""
    belief = Belief.prior(schema)
    out = [belief]
    rule = RuleUpdater(**params) if updater == "rule" else None
    delta, beta = float(params.get("delta", 0.5)), float(params.get("beta", 1.0))
    for turn in episode["turns"]:
        question = question_of(turn["question"])
        if rule is not None:
            belief, _ = rule.update(belief, question, turn["text"], turn["answer"])
        elif "scores" in turn["parsed"]:
            slot = schema.slot(question.slot)
            scores = [int(turn["parsed"]["scores"][v]) for v in slot.value_names]
            belief = belief.update(slot.name, likelihood(scores, delta, beta))
        stored = turn["belief"]
        gap = max(
            abs(belief.prob(s, v) - p) for s, values in stored.items() for v, p in values.items()
        )
        if gap > BELIEF_TOLERANCE:
            raise ValueError(
                f"{episode['arm']} {episode['persona']} r{episode['replicate']} turn "
                f"{turn['turn']}: the rebuilt belief is {gap:.2g} from the stored one"
            )
        out.append(belief)
    return out


# ---------------------------------------------------------------- questions 1 and 2


def _episodes(run: Run, budget: int, arms: Iterable[str] | None = None) -> list[dict[str, Any]]:
    keep = set(arms) if arms is not None else None
    return [e for e in run.episodes if e["budget"] == budget and (keep is None or e["arm"] in keep)]


def _arms_at(run: Run, budget: int) -> list[str]:
    present = {e["arm"] for e in run.episodes if e["budget"] == budget}
    return [a for a in run.arms if a in present]


def _persona_mean(pairs: Iterable[tuple[str, float]]) -> np.ndarray:
    """Values averaged within persona, in persona order."""
    by_p: dict[str, list[float]] = defaultdict(list)
    for persona, value in pairs:
        by_p[persona].append(value)
    return np.array([np.mean(by_p[p]) for p in sorted(by_p)], dtype=float)


def slot_table(run: Run, schema: Schema, budget: int, resamples: int) -> list[dict[str, Any]]:
    rows = []
    for arm in _arms_at(run, budget):
        episodes = _episodes(run, budget, [arm])
        for slot in schema.slot_names:
            first = []  # turn of the first question on the slot, per episode (None: never)
            count = []
            for e in episodes:
                turns = [t["turn"] for t in e["turns"] if t["question"]["slot"] == slot]
                first.append(min(turns) if turns else None)
                count.append(len(turns))
            row: dict[str, Any] = {"arm": arm, "budget": budget, "slot": slot,
                                   "episodes": len(episodes)}  # fmt: skip
            for t in range(1, budget + 1):
                row[f"asked_by_{t}"] = float(np.mean([f is not None and f <= t for f in first]))
            asked = _persona_mean(
                (e["persona"], float(f is not None)) for e, f in zip(episodes, first, strict=True)
            )
            row["asked_ci_low"], row["asked_ci_high"] = bootstrap_mean_ci(asked, resamples)
            seen = [f for f in first if f is not None]
            row["first_turn"] = float(np.mean(seen)) if seen else float("nan")
            questions = _persona_mean(
                (e["persona"], float(c)) for e, c in zip(episodes, count, strict=True)
            )
            row["questions"] = float(np.mean(count))
            row["questions_ci_low"], row["questions_ci_high"] = bootstrap_mean_ci(
                questions, resamples
            )
            rows.append(row)
    return rows


def violation_table(run: Run, schema: Schema, budget: int) -> list[dict[str, Any]]:
    """Final violations by the number of ordinal (constraint) slots the episode asked.
    Episode level and descriptive: which episodes fall in which group depends on the arm."""
    ordinal = {s.name for s in schema.slots if s.kind == ORDINAL}
    rows = []
    for arm in _arms_at(run, budget):
        groups: dict[int, list[float]] = defaultdict(list)
        for e in _episodes(run, budget, [arm]):
            asked = {t["question"]["slot"] for t in e["turns"]} & ordinal
            groups[len(asked)].append(float(e["final_metrics"]["violations"]))
        total = sum(len(v) for v in groups.values())
        for n in range(len(ordinal) + 1):
            values = groups.get(n, [])
            rows.append(
                {"arm": arm, "budget": budget, "ordinal_slots_asked": n,
                 "episodes": len(values), "share": len(values) / total,
                 "violations": float(np.mean(values)) if values else float("nan")}
            )  # fmt: skip
    return rows


def kind_table(run: Run, budget: int) -> list[dict[str, Any]]:
    rows = []
    for arm in _arms_at(run, budget):
        episodes = _episodes(run, budget, [arm])
        for turn in ["all", *range(1, budget + 1)]:
            kinds = [
                t["question"]["kind"]
                for e in episodes
                for t in e["turns"]
                if turn == "all" or t["turn"] == turn
            ]
            row: dict[str, Any] = {"arm": arm, "budget": budget, "turn": turn,
                                   "questions": len(kinds)}  # fmt: skip
            for kind in KINDS:
                row[kind] = kinds.count(kind) / len(kinds) if kinds else float("nan")
            rows.append(row)
    return rows


# ---------------------------------------------------------------- question 3


@dataclass
class _History:
    question: Question


@dataclass
class MCResult:
    scores: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    choice_mismatches: list[str] = field(default_factory=list)
    calls_without_reply: int = 0
    estimate_of_asked: dict[tuple[str, str, int, int], float] = field(default_factory=dict)


def mc_scores(run: Run, setting: Setting, arm: str, budget: int, client: LLMClient) -> MCResult:
    """Every shortlist of the `eig_mc` arm, scored again by both estimates (SPEC §7)."""
    from elicitor.selectors import selector_params
    from elicitor.selectors.eig import TIE
    from elicitor.selectors.eig_mc import MCEIGSelector

    parsed = Arm.parse(arm)
    if parsed.selector != "eig_mc":
        raise ValueError(f"arm A must use the eig_mc selector, got {arm}")
    config = setting.config
    params = selector_params(
        "eig_mc", config.selector_params.get("eig_mc", {}), config.updater_params.get("llm", {})
    )
    updater_params = config.updater_params.get(parsed.updater, {})
    result = MCResult()
    selectors: dict[int, MCEIGSelector] = {}
    with client.track() as tally:
        for e in _episodes(run, budget, [arm]):
            r = e["replicate"]
            if r not in selectors:
                selectors[r] = MCEIGSelector(client, config.seed + r, **params)
            selector = selectors[r]
            beliefs = rebuild_beliefs(setting.schema, e, parsed.updater, updater_params)
            history: list[_History] = []
            for turn, belief in zip(e["turns"], beliefs, strict=False):
                asked = question_of(turn["question"])
                scored = selector.analytic.scores(belief, history)  # type: ignore[arg-type]
                ranked = sorted(scored, key=lambda item: -round(item[1], 12))
                ranked = ranked[: selector.shortlist]
                estimates = [selector.estimate(belief, q) for q, _ in ranked]
                best = 0
                for i, gain in enumerate(estimates):
                    if gain > estimates[best] + TIE:
                        best = i
                if ranked[best][0] != asked:
                    result.choice_mismatches.append(
                        f"{e['persona']} r{r} turn {turn['turn']}: asked {asked}, "
                        f"recomputed {ranked[best][0]}"
                    )
                for i, ((q, analytic), estimate) in enumerate(zip(ranked, estimates, strict=True)):
                    result.scores.append(
                        {"persona": e["persona"], "replicate": r, "turn": turn["turn"],
                         "rank": i + 1, "slot": q.slot, "kind": q.kind, "values": describe(q),
                         "analytic": analytic, "estimate": estimate,
                         "chosen": int(i == best), "asked": int(q == asked)}
                    )  # fmt: skip
                    if q == asked:
                        result.estimate_of_asked[(arm, e["persona"], r, turn["turn"])] = estimate
                result.turns += 1
                history.append(_History(asked))
    result.calls_without_reply = sum(s.failed_calls for s in tally.values())
    return result


def mc_gap_table(scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        groups[(row["slot"], row["kind"])].append(row)
    rows = []
    for (slot, kind), items in sorted(groups.items()):
        analytic = np.array([r["analytic"] for r in items])
        estimate = np.array([r["estimate"] for r in items])
        rows.append(
            {"slot": slot, "kind": kind, "shortlisted": len(items),
             "ranked_first": sum(r["rank"] == 1 for r in items),
             "chosen": sum(r["chosen"] for r in items), "analytic": analytic.mean(),
             "estimate": estimate.mean(), "estimate_minus_analytic": (estimate - analytic).mean()}
        )  # fmt: skip
    return rows


def swap_table(scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turns where the estimate picks another question than the analytic first choice."""
    turns: dict[tuple[str, int, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in scores:
        key = (row["persona"], row["replicate"], row["turn"])
        if row["rank"] == 1:
            turns[key]["first"] = row
        if row["chosen"]:
            turns[key]["chosen"] = row
    counts: dict[tuple[str, str, str, str], int] = defaultdict(int)
    for t in turns.values():
        a, b = t["first"], t["chosen"]
        if a is not b:
            counts[(a["slot"], a["kind"], b["slot"], b["kind"])] += 1
    total = len(turns)
    return [
        {"analytic_slot": k[0], "analytic_kind": k[1], "chosen_slot": k[2], "chosen_kind": k[3],
         "turns": n, "share_of_turns": n / total}
        for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]  # fmt: skip


def reading_table(
    run: Run,
    setting: Setting,
    arms: Sequence[str],
    budget: int,
    estimates: dict[tuple[str, str, int, int], float],
) -> list[dict[str, Any]]:
    """What each question did to the belief on its slot, by arm, slot and type."""
    from elicitor.answer_model import AnswerModel

    config = setting.config
    rows = []
    for arm in arms:
        parsed = Arm.parse(arm)
        rho = config.selector_params.get(parsed.selector, {}).get(
            "rho", config.selector_params.get("eig_mc", {}).get("rho", 0.8)
        )
        model = AnswerModel(rho)
        updater_params = config.updater_params.get(parsed.updater, {})
        groups: dict[tuple[str, str], list[tuple[float, ...]]] = defaultdict(list)
        for e in _episodes(run, budget, [arm]):
            truth = setting.personas[e["persona"]].truth
            beliefs = rebuild_beliefs(setting.schema, e, parsed.updater, updater_params)
            for turn, before, after in zip(e["turns"], beliefs, beliefs[1:], strict=False):
                q = question_of(turn["question"])
                s = q.slot
                estimate = estimates.get((arm, e["persona"], e["replicate"], turn["turn"]), np.nan)
                groups[(s, q.kind)].append(
                    (model.eig(before, q), estimate, before.entropy(s) - after.entropy(s),
                     after.prob(s, truth[s]) - before.prob(s, truth[s]),
                     float(after.map_value(s) == truth[s]))
                )  # fmt: skip
        for (slot, kind), values in sorted(groups.items()):
            m = np.array(values, dtype=float)
            rows.append(
                {"arm": arm, "budget": budget, "slot": slot, "kind": kind, "turns": len(values),
                 "analytic_eig": m[:, 0].mean(),
                 "estimate": m[:, 1].mean() if not np.isnan(m[:, 1]).all() else float("nan"),
                 "realized_gain": m[:, 2].mean(), "truth_mass_change": m[:, 3].mean(),
                 "map_on_truth": m[:, 4].mean()}
            )  # fmt: skip
    return rows


# ---------------------------------------------------------------- question 4


class ScriptedSelector:
    """Asks a fixed sequence of questions, then nothing."""

    name = "scripted"

    def __init__(self, questions: Sequence[Question]):
        self.questions = list(questions)

    def choose(self, belief: Belief, history: Sequence[Any], rng: random.Random) -> Any:
        return self.questions[len(history)] if len(history) < len(self.questions) else None


class RecordedSimulator:
    """Gives the recorded answers, in turn order."""

    name = "recorded"

    def __init__(self, answers: Sequence[str]):
        self.answers = list(answers)
        self.next = 0

    def respond(self, question: Question, text: str, persona: Persona, rng: random.Random) -> str:
        answer = self.answers[self.next]
        self.next += 1
        return answer


def _replay(
    setting: Setting, episode: dict[str, Any], mode: str, rho: Any, rule_rho: Any
) -> dict[str, float]:
    config = setting.config
    questions = [question_of(t["question"]) for t in episode["turns"]]
    if mode == "analytic":
        simulator: Any = OracleSimulator(setting.schema, rho)
        updater = RuleUpdater(rho)
        tau = config.tau
    else:
        simulator = RecordedSimulator([t["answer"] for t in episode["turns"]])
        updater = RuleUpdater(rule_rho)
        tau = 2.0  # never stop early: every recorded answer is read
    replayed = run_episode(
        schema=setting.schema,
        persona=setting.personas[episode["persona"]],
        arm="replay",  # the same label for both sequences: common random numbers
        selector=ScriptedSelector(questions),
        updater=updater,
        simulator=simulator,
        phraser=make_phraser("tpl", setting.schema),
        budget=episode["budget"],
        tau=tau,
        seed=config.seed + episode["replicate"],
        replicate=episode["replicate"],
        recommender=setting.recommender,
    )
    return replayed.final_metrics


def replay_table(
    run: Run, setting: Setting, arm_a: str, arm_b: str, budget: int, resamples: int
) -> list[dict[str, Any]]:
    config = setting.config
    rho = config.selector_params.get(Arm.parse(arm_a).selector, {}).get("rho", 0.8)
    rule_rho = config.updater_params.get("rule", {}).get("rho", 0.8)
    rows = []
    for mode in ("recorded", "analytic", "rule_reader"):
        values: dict[tuple[str, str], list[tuple[str, float]]] = defaultdict(list)
        for arm in (arm_a, arm_b):
            for e in _episodes(run, budget, [arm]):
                if mode == "recorded":
                    final = e["final_metrics"]
                else:
                    final = _replay(setting, e, mode, rho, rule_rho)
                for metric in REPLAY_METRICS:
                    values[(arm, metric)].append((e["persona"], float(final[metric])))
        for metric in REPLAY_METRICS:
            a = dict(_persona_items(values[(arm_a, metric)]))
            b = dict(_persona_items(values[(arm_b, metric)]))
            personas = sorted(set(a) & set(b))
            va = np.array([a[p] for p in personas])
            vb = np.array([b[p] for p in personas])
            low, high = bootstrap_mean_ci(va - vb, resamples)
            rows.append(
                {"mode": mode, "metric": metric, "budget": budget, "arm_a": arm_a,
                 "arm_b": arm_b, "personas": len(personas), "mean_a": va.mean(),
                 "mean_b": vb.mean(), "diff": (va - vb).mean(), "ci_low": low, "ci_high": high}
            )  # fmt: skip
    return rows


def _persona_items(pairs: list[tuple[str, float]]) -> list[tuple[str, float]]:
    by_p: dict[str, list[float]] = defaultdict(list)
    for persona, value in pairs:
        by_p[persona].append(value)
    return [(p, float(np.mean(v))) for p, v in sorted(by_p.items())]


# ---------------------------------------------------------------- the whole analysis


def _summary(
    run: Run, arm_a: str, arm_b: str, budget: int, mc: MCResult | None, reason: str | None
) -> str:
    s = run.state
    lines = [
        f"# Explaining `{Arm.parse(arm_a).selector}` against `{Arm.parse(arm_b).selector}`: "
        f"{s['name']}",
        "",
        "Post-hoc and exploratory (SPEC Q27): no test, apart from the frozen hypotheses.",
        "",
        f"- Arms: A = `{arm_a}`, B = `{arm_b}`, K = {budget}",
        f"- Run fingerprint: `{s['fingerprint'][:16]}`, package version {s['version']}, "
        f"cells finished: {run.cells_done} of {run.cells_total}",
    ]
    if mc is None:
        lines.append(f"- Monte Carlo scores: not computed ({reason})")
    else:
        lines += [
            f"- Turns of A rescored: {mc.turns}; recomputed choice differs from the recorded "
            f"question in {len(mc.choice_mismatches)}",
            f"- LLM calls left without a cached reply: {mc.calls_without_reply}",
        ]
        lines += [f"  - {m}" for m in mc.choice_mismatches[:20]]
    return "\n".join(lines) + "\n"


def explain(
    run_dir: str | Path,
    out: str | Path | None = None,
    arm_a: str = ARM_A,
    arm_b: str = ARM_B,
    budget: int = BUDGET,
    root: str | Path = ".",
    resamples: int | None = None,
) -> list[Path]:
    """Write the tables of SPEC Q27 for one run; returns the files written."""
    run = load_run(run_dir)
    arm_a, arm_b = Arm.parse(arm_a).name, Arm.parse(arm_b).name
    out = Path(out) if out is not None else run.root / OUT_DIR
    if is_committed_path(out):
        problems = publish_problems(run)
        if problems:
            raise RefusedToPublish(problems)
    for arm in (arm_a, arm_b):
        if not _episodes(run, budget, [arm]):
            raise ValueError(f"the run has no finished episodes of {arm} at K = {budget}")
    if resamples is None:
        resamples = int(run.state.get("analysis", {}).get("bootstrap", BOOTSTRAP_RESAMPLES))
    setting = load_setting(run, root)

    tables = {
        "slots.csv": slot_table(run, setting.schema, budget, resamples),
        "violations.csv": violation_table(run, setting.schema, budget),
        "kinds.csv": kind_table(run, budget),
    }
    mc: MCResult | None = None
    reason = None
    cache = run.root / "llm_cache.sqlite"
    if Arm.parse(arm_a).selector != "eig_mc":
        reason = "arm A does not use eig_mc"
    elif not cache.exists():
        reason = f"no {cache.name} in the run folder"
    else:
        client = cache_only_client(setting.config, cache)
        try:
            mc = mc_scores(run, setting, arm_a, budget, client)
        finally:
            client.close()
        tables["mc_scores.csv"] = mc.scores
        tables["mc_gap.csv"] = mc_gap_table(mc.scores)
        tables["swaps.csv"] = swap_table(mc.scores)
    estimates = mc.estimate_of_asked if mc is not None else {}
    tables["reading.csv"] = reading_table(run, setting, [arm_a, arm_b], budget, estimates)
    tables["replay.csv"] = replay_table(run, setting, arm_a, arm_b, budget, resamples)

    written = [_write(out / name, _csv(rows)) for name, rows in tables.items()]
    written.append(_write(out / "summary.md", _summary(run, arm_a, arm_b, budget, mc, reason)))
    return written
