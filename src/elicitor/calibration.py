"""Measure the answer reliability rho per question type on the dev personas (SPEC §7, M5).

Every dev persona gets single questions from the prior belief, with template wording: per slot
the open question, a choice between two values and one between three, and two yes/no
questions. Each answer is read by every updater. A reading is correct when the true outcome has
the largest likelihood among the question's outcomes (ties shared). Under the answer model the
correct rate is a = rho + (1 - rho) / m, which gives

    rho_hat = (mean(a) - mean(1/m)) / (1 - mean(1/m)),

clipped to [0, 1], with a percentile bootstrap CI over personas.

Every question is asked first and every answer read second, so a single GPU can hold the
simulator's model while it answers and the agent's model while it reads (SPEC Q26). With
`generic`, a third reader, `llm_generic`, is the LLM updater on the package's generic `update`
prompt: both prompts read the same answers, and the paired difference is estimated per type.

In a schema with an `[importance]` table (SPEC Q35) every slot's importance question is asked
too, after its value questions, and read like the others with the levels as outcomes (a fourth
type, `importance`). The answers to value questions are also checked for a level the reader
found in them (`volunteered`): how often the level belief moved, and how often it moved to the
persona's true level. Without the table nothing of this is asked or written.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from elicitor import resources
from elicitor.belief import Belief
from elicitor.experiments.config import ExperimentConfig
from elicitor.jsonl import read_jsonl, write_jsonl
from elicitor.metrics import leaked_slots
from elicitor.personas import Persona, load_personas
from elicitor.phrasing import template_question
from elicitor.questions import (
    ALL_KINDS,
    CHOICE,
    IMPORTANCE,
    KINDS,
    YESNO,
    Question,
    candidates,
    noise_free_outcome,
)
from elicitor.questions import outcomes as question_outcomes
from elicitor.rng import derive_rng
from elicitor.schema import Schema, load_schema
from elicitor.simulator import make_simulator
from elicitor.updaters import Updater, make_updater

UPDATERS = ("rule", "llm")
GENERIC = "llm_generic"  # the LLM updater on the generic `update` prompt (SPEC Q26)
BOOTSTRAP = 2000
_TIE = 1e-9


def calibration_questions(schema: Schema, persona: Persona, seed: int) -> list[Question]:
    rng = derive_rng(seed, persona.id, "calibrate")
    out: list[Question] = []
    for slot in schema.slots:
        out.append(Question(slot.name))
        choices = candidates(slot, (CHOICE,))
        pairs = [q for q in choices if len(q.values) == 2]
        triples = [q for q in choices if len(q.values) == 3]
        # A slot with two concrete values has one pair and no triple: it gets that one (Q35).
        out += (
            [rng.choice(pairs), rng.choice(triples)]
            if triples
            else rng.sample(pairs, min(2, len(pairs)))
        )
        out += rng.sample(candidates(slot, (YESNO,)), 2)
        # No random number is drawn for it, so the value questions are those of before (Q35).
        if slot.importance is not None:
            out.append(Question(slot.name, IMPORTANCE))
    return out


def _top_share(scores: dict[str, float], truthful: str) -> float:
    """1 when `truthful` alone has the largest score, 1/j when j tie for it with it, else 0."""
    top = max(scores.values())
    best = [w for w, s in scores.items() if s >= top * (1 - _TIE)]
    return 1 / len(best) if truthful in best else 0.0


def _level_ratios(prior: Belief, posterior: Belief, slot: str) -> dict[str, float]:
    names = prior.schema.slot(slot).importance.level_names  # type: ignore[union-attr]
    before, after = prior.importance_probs(slot), posterior.importance_probs(slot)
    return {lv: a / b for lv, b, a in zip(names, before, after, strict=True) if b > 0}


def _value_reading(prior: Belief, posterior: Belief, question: Question, truth: str) -> float:
    slot = prior.schema.slot(question.slot)
    if question.kind == IMPORTANCE:
        return _top_share(_level_ratios(prior, posterior, slot.name), truth)
    before, after = prior.probs(slot.name), posterior.probs(slot.name)
    ratio = {v: a / b for v, b, a in zip(slot.value_names, before, after, strict=True) if b > 0}
    by_outcome: dict[str, list[float]] = defaultdict(list)
    for value, r in ratio.items():
        by_outcome[noise_free_outcome(question, value)].append(r)
    scores = {w: sum(rs) / len(rs) for w, rs in by_outcome.items()}
    return _top_share(scores, noise_free_outcome(question, truth))


def volunteered_reading(prior: Belief, posterior: Belief, slot: str, level: str) -> float | None:
    """For an answer to a value question (SPEC Q35): None when the level belief did not move
    (no level read), else 1 when `level` alone gained the most, 1/j for a j-way tie, else 0."""
    ratios = _level_ratios(prior, posterior, slot)
    if max(ratios.values()) <= min(ratios.values()) * (1 + _TIE):
        return None
    return _top_share(ratios, level)


def reading(
    schema: Schema, updater: Updater, question: Question, text: str, answer: str, truth: str
) -> float:
    """1 when the true outcome alone has the largest likelihood, 1/j when j outcomes tie for it
    and the true one is among them, else 0. For an importance question `truth` is the level."""
    prior = Belief.prior(schema)
    posterior, _ = updater.update(prior, question, text, answer)
    return _value_reading(prior, posterior, question, truth)


def rho_hat(correct: np.ndarray, chance: np.ndarray) -> float:
    c = chance.mean()
    return float(np.clip((correct.mean() - c) / (1 - c), 0.0, 1.0))


def _by_persona(rows: list[dict[str, Any]], kind: str) -> dict[str, list[dict[str, Any]]]:
    by_persona: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["question"]["kind"] == kind:
            by_persona[r["persona"]].append(r)
    return by_persona


def _arrays(
    by_persona: dict[str, list[dict[str, Any]]], ids: list[str], updater: str
) -> tuple[np.ndarray, np.ndarray]:
    picked = [r for p in ids for r in by_persona[p]]
    correct = np.array([r["correct"][updater] for r in picked], dtype=float)
    chance = np.array([1 / r["outcomes"] for r in picked], dtype=float)
    return correct, chance


def _resamples(personas: list[str], resamples: int) -> list[list[str]]:
    rng = np.random.default_rng(0)
    n = len(personas)
    return [[personas[i] for i in rng.integers(0, n, n)] for _ in range(resamples)]


def estimate(rows: list[dict[str, Any]], updater: str, kind: str, resamples: int) -> dict:
    """rho_hat with a bootstrap CI over personas for one updater and question type."""
    by_persona = _by_persona(rows, kind)
    personas = sorted(by_persona)
    correct, chance = _arrays(by_persona, personas, updater)
    boots = [rho_hat(*_arrays(by_persona, ids, updater)) for ids in _resamples(personas, resamples)]
    low, high = np.percentile(boots, [2.5, 97.5])
    return {
        "answers": int(correct.size),
        "correct_rate": round(float(correct.mean()), 4),
        "chance": round(float(chance.mean()), 4),
        "rho": round(rho_hat(correct, chance), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
    }


def difference(
    rows: list[dict[str, Any]], base: str, other: str, kind: str, resamples: int
) -> dict[str, float]:
    """rho_hat of `other` minus that of `base` on the same answers, with a paired bootstrap CI
    over personas (both readers on the same resampled personas)."""
    by_persona = _by_persona(rows, kind)
    personas = sorted(by_persona)

    def diff(ids: list[str]) -> float:
        return rho_hat(*_arrays(by_persona, ids, other)) - rho_hat(*_arrays(by_persona, ids, base))

    boots = [diff(ids) for ids in _resamples(personas, resamples)]
    low, high = np.percentile(boots, [2.5, 97.5])
    return {
        "difference": round(diff(personas), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
    }


def volunteered_estimate(rows: list[dict[str, Any]], updater: str, resamples: int) -> dict:
    """How often one reader found a level in the answers to value questions, and how often it
    was the true one (SPEC Q35): `read_rate` and `rho` (with a bootstrap CI over personas) on
    the slots where the persona has a level, `read_rate_no_level` on the others."""
    with_level: dict[str, list[float | None]] = defaultdict(list)
    without = []
    for r in rows:
        if "volunteered" not in r:
            continue
        score = r["volunteered"][updater]
        if r["level"] is None:
            without.append(score is not None)
        else:
            with_level[r["persona"]].append(score)
    # The number of levels, from any importance row.
    levels = next(r["outcomes"] for r in rows if r["question"]["kind"] == IMPORTANCE)
    personas = sorted(with_level)

    def rho_of(ids: list[str]) -> float | None:
        read = [s for p in ids for s in with_level[p] if s is not None]
        if not read:
            return None
        return rho_hat(np.array(read, dtype=float), np.full(len(read), 1 / levels))

    answers = sum(len(v) for v in with_level.values())
    read = sum(s is not None for v in with_level.values() for s in v)
    rho = rho_of(personas)
    out: dict[str, Any] = {
        "answers": answers,
        "read": read,
        "read_rate": round(read / answers, 4) if answers else None,
        "correct_rate": None,
        "chance": round(1 / levels, 4),
        "rho": None if rho is None else round(rho, 4),
        "ci_low": None,
        "ci_high": None,
        "answers_no_level": len(without),
        "read_rate_no_level": round(sum(without) / len(without), 4) if without else None,
    }
    if rho is not None:
        scores = [s for v in with_level.values() for s in v if s is not None]
        out["correct_rate"] = round(sum(scores) / len(scores), 4)
        boots = [b for ids in _resamples(personas, resamples) if (b := rho_of(ids)) is not None]
        low, high = np.percentile(boots, [2.5, 97.5])
        out["ci_low"], out["ci_high"] = round(float(low), 4), round(float(high), 4)
    return out


def prompt_source(path: str | Path, domain: str) -> dict[str, str]:
    """Where a reader's prompt file comes from, and its SHA-256."""
    path = Path(path)
    origin = "package" if resources.is_generic(path) else domain
    return {
        "file": f"{origin}:prompts/{path.name}",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def calibrate(
    config: ExperimentConfig,
    out_dir: str | Path,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
    resamples: int = BOOTSTRAP,
    generic: bool = False,
) -> dict[str, Any]:
    """Ask, read and estimate; writes `answers.jsonl` and `calibration.json` to `out_dir`.
    `generic` adds the reader `llm_generic` (SPEC Q26)."""
    kind = config.simulator.get("kind", "oracle")
    if generic and not (kind == "llm" or config.llm):
        raise ValueError(f"{config.name}: --generic needs an [llm] table (it adds an LLM reader)")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    schema = load_schema(config.schema_path)
    weighted = schema.importance is not None
    kinds = ALL_KINDS if weighted else KINDS
    personas = load_personas(config.personas_path, split="dev")
    client = None
    # Without an [llm] table (an oracle file) only the rule updater reads the answers.
    if kind == "llm" or config.llm:
        from elicitor.llm import build_client

        client = build_client(config.llm, config.prompts_dir, out / "llm_cache.sqlite")
    sim_params = {k: v for k, v in config.simulator.items() if k != "kind"}
    simulator = make_simulator(
        schema, kind, client=client, prompts_dir=config.prompts_dir, **sim_params
    )
    updaters = {
        name: make_updater(name, client=client, **config.updater_params.get(name, {}))
        for name in UPDATERS
        if name == "rule" or client is not None
    }
    generic_client = None
    if generic:
        from elicitor.llm.roles import build_roles

        assert client is not None
        generic_client = client.sibling(build_roles(config.prompts_dir, generic={"update"}))
        updaters[GENERIC] = make_updater(
            "llm", client=generic_client, **config.updater_params.get("llm", {})
        )

    def ask(task: tuple[Persona, Question]) -> dict[str, Any]:
        persona, question = task
        slot = schema.slot(question.slot)
        text = template_question(slot, question)
        rng = derive_rng(config.seed, persona.id, "calibrate", json.dumps(question.to_dict()))
        answer = simulator.respond(question, text, persona, rng)
        truth = persona.truth[slot.name]
        level = (persona.importance or {}).get(slot.name)
        if question.kind == IMPORTANCE:
            # A slot without a preference has no level: the lowest stands in (SPEC Q29).
            assert slot.importance is not None
            truth = level if level is not None else slot.importance.level_names[0]
        row = {
            "persona": persona.id,
            "style": persona.style,
            "question": question.to_dict(),
            "text": text,
            "answer": answer,
            "truth": truth,
            "outcomes": len(question_outcomes(slot, question)),
            "leaks": leaked_slots(schema, slot.name, answer),
        }
        if weighted:
            row["level"] = level
        return row

    def read(task: tuple[Question, dict[str, Any]]) -> dict[str, Any]:
        question, row = task
        prior = Belief.prior(schema)
        correct, volunteered = {}, {}
        for name, u in updaters.items():
            posterior, _ = u.update(prior, question, row["text"], row["answer"])
            correct[name] = _value_reading(prior, posterior, question, row["truth"])
            if weighted and question.kind != IMPORTANCE:
                # With no level, any level read counts as a read; the score is then unused.
                level = row["level"] or schema.importance.level_names[0]  # type: ignore[union-attr]
                volunteered[name] = volunteered_reading(prior, posterior, question.slot, level)
        row["correct"] = correct
        if volunteered:
            row["volunteered"] = volunteered
        return row

    tasks = [(p, q) for p in personas for q in calibration_questions(schema, p, config.seed)]
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            asked = list(pool.map(ask, tasks))
            reads = [(q, row) for (_, q), row in zip(tasks, asked, strict=True)]
            rows = list(pool.map(read, reads))
        llm = client.stats_dict() if client is not None else None
        llm_generic = generic_client.stats_dict() if generic_client is not None else None
    finally:
        if client is not None:
            client.close()  # also closes the cache generic_client shares

    write_jsonl(out / "answers.jsonl", rows)
    result: dict[str, Any] = {
        "name": config.name,
        "simulator": kind,
        "models": (llm or {}).get("models"),
        "personas": len(personas),
        "answers": len(rows),
        "leak_rate": round(sum(bool(r["leaks"]) for r in rows) / len(rows), 4),
        "rho": {name: {k: estimate(rows, name, k, resamples) for k in kinds} for name in updaters},
        "llm": llm,
    }
    if weighted:
        result["volunteered"] = {
            name: volunteered_estimate(rows, name, resamples) for name in updaters
        }
        if client is not None:  # the prompt the LLM readers score levels with (SPEC Q32)
            path = client.roles["update_importance"].prompt.path  # type: ignore[union-attr]
            result["importance_prompt"] = prompt_source(path, config.domain)
    if generic_client is not None:
        assert client is not None
        result["generic_minus_llm"] = {
            k: difference(rows, "llm", GENERIC, k, resamples) for k in kinds
        }
        result["prompts"] = {
            name: prompt_source(c.roles["update"].prompt.path, config.domain)  # type: ignore[union-attr]
            for name, c in (("llm", client), (GENERIC, generic_client))
        }
        result[GENERIC] = llm_generic
    (out / "calibration.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    if progress:
        progress(format_calibration(result))
    return result


def format_calibration(result: dict[str, Any]) -> str:
    w = max(8, *(len(name) for name in result["rho"]))
    k = max(8, *(len(kind) for kinds in result["rho"].values() for kind in kinds))
    lines = [
        f"{result['answers']} answers from {result['personas']} dev personas, "
        f"leak rate {result['leak_rate']:.1%}",
        f"{'updater':<{w}} {'kind':<{k}} answers  correct  chance   rho     95% CI",
    ]
    for name, kinds in result["rho"].items():
        for kind, r in kinds.items():
            lines.append(
                f"{name:<{w}} {kind:<{k}} {r['answers']:>7}  {r['correct_rate']:.3f}    "
                f"{r['chance']:.3f}    {r['rho']:.3f}   [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
            )
    if "volunteered" in result:
        lines.append("levels read from answers to value questions (SPEC Q35):")
        lines.append(f"{'updater':<{w}} answers  read    rho     95% CI            no level: read")
        for name, v in result["volunteered"].items():
            rho = "-" if v["rho"] is None else f"{v['rho']:.3f}"
            ci = "-" if v["ci_low"] is None else f"[{v['ci_low']:.3f}, {v['ci_high']:.3f}]"
            read = "-" if v["read_rate"] is None else f"{v['read_rate']:.3f}"
            none = v["read_rate_no_level"]
            lines.append(
                f"{name:<{w}} {v['answers']:>7}  {read}   {rho:<6}  {ci:<16}  "
                f"{'-' if none is None else f'{none:.3f}'} of {v['answers_no_level']}"
            )
    if "generic_minus_llm" in result:
        lines.append(f"{GENERIC} - llm, the same answers (paired):")
        for kind, d in result["generic_minus_llm"].items():
            lines.append(
                f"{'':<{w}} {kind:<{k}} {d['difference']:+.3f}   "
                f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"
            )
        for name, source in result["prompts"].items():
            lines.append(f"{name:<{w}} reads {source['file']} (sha256 {source['sha256'][:12]})")
    if "importance_prompt" in result:
        source = result["importance_prompt"]
        lines.append(f"levels read with {source['file']} (sha256 {source['sha256'][:12]})")
    return "\n".join(lines)


# ---------------------------------------------------------------- two models, the same answers


def _request_stats(stats: dict[str, Any] | None, role: str) -> dict[str, Any] | None:
    """Parse-failure rate, seconds and completion tokens per request of one role."""
    counts = (stats or {}).get("roles", {}).get(role)
    if not counts:
        return None
    attempts = counts["attempts"]

    def per(key: str, digits: int) -> float | None:
        return round(counts[key] / attempts, digits) if attempts else None

    return {
        "calls": counts["calls"],
        "requests": attempts,
        "parse_failure_rate": per("parse_failures", 4),
        "failed_calls": counts["failed_calls"],
        "seconds_per_request": per("latency_s", 3),
        "completion_tokens_per_request": per("completion_tokens", 1),
    }


def compare_runs(base_dir: str | Path, other_dir: str | Path, resamples: int = BOOTSTRAP) -> dict:
    """Two calibrations of the same file with different reading models (SPEC Q26, Qwen4): rho
    per reader and type side by side, the paired difference (other - base) when both read the
    same answers, and the call statistics of each reader and of the other run's simulator."""
    runs = [Path(base_dir), Path(other_dir)]
    base, other = (json.loads((d / "calibration.json").read_text("utf-8")) for d in runs)
    rows_base, rows_other = (read_jsonl(d / "answers.jsonl") for d in runs)
    keys = ("persona", "question", "text", "answer")
    same = len(rows_base) == len(rows_other) and all(
        all(a[k] == b[k] for k in keys) for a, b in zip(rows_base, rows_other, strict=True)
    )
    result: dict[str, Any] = {
        "base": {"dir": runs[0].as_posix(), "models": base["models"]},
        "other": {"dir": runs[1].as_posix(), "models": other["models"]},
        "same_answers": same,
        "simulator_requests_in_other": (_request_stats(other["llm"], "simulate") or {}).get(
            "requests", 0
        ),
        "readers": {},
    }
    for reader in (r for r in ("llm", GENERIC) if r in base["rho"] and r in other["rho"]):
        entry: dict[str, Any] = {
            "rho_base": {k: base["rho"][reader][k]["rho"] for k in KINDS},
            "rho_other": {k: other["rho"][reader][k]["rho"] for k in KINDS},
            "update_base": _request_stats(base.get(reader), "update"),
            "update_other": _request_stats(other.get(reader), "update"),
        }
        if same:
            merged = [
                {**a, "correct": {"base": a["correct"][reader], "other": b["correct"][reader]}}
                for a, b in zip(rows_base, rows_other, strict=True)
            ]
            entry["other_minus_base"] = {
                k: difference(merged, "base", "other", k, resamples) for k in KINDS
            }
        result["readers"][reader] = entry
    return result


def format_comparison(result: dict[str, Any]) -> str:
    base, other = result["base"]["models"]["agent"], result["other"]["models"]["agent"]
    lines = [
        f"reading models: {base} (base) and {other} (other)",
        f"the same answers: {'yes' if result['same_answers'] else 'NO, no paired difference'};"
        f" simulator requests in the other run: {result['simulator_requests_in_other']}",
    ]
    for reader, e in result["readers"].items():
        lines.append(f"{reader}:  kind     base    other   other-base [95% CI]")
        for kind in KINDS:
            d = e.get("other_minus_base", {}).get(kind)
            diff = f"{d['difference']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]" if d else "-"
            lines.append(
                f"{'':<{len(reader) + 2}}{kind:<8} {e['rho_base'][kind]:.3f}   "
                f"{e['rho_other'][kind]:.3f}   {diff}"
            )
        for side in ("base", "other"):
            s = e[f"update_{side}"]
            if s:
                lines.append(
                    f"{'':<{len(reader) + 2}}{side}: {s['requests']} requests, parse failures "
                    f"{s['parse_failure_rate'] or 0:.2%}, failed calls {s['failed_calls']}, "
                    f"{s['seconds_per_request']} s and {s['completion_tokens_per_request']} "
                    f"completion tokens per request"
                )
    return "\n".join(lines)
