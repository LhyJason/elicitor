"""M15: importance weights through the LLM roles, and the calibration of their reading (SPEC
Q32-Q35). Everything runs on the mock provider; travel must not notice any of it."""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

import pytest

from elicitor.analysis.report import DEFAULT_METRICS, default_metrics, load_run
from elicitor.belief import Belief
from elicitor.calibration import calibrate, calibration_questions, volunteered_reading
from elicitor.cli import main
from elicitor.demo import belief_lines
from elicitor.domains import SCHEMA_TEMPLATE
from elicitor.experiments import store
from elicitor.experiments.config import load_config
from elicitor.experiments.health import check_health
from elicitor.llm import build_client
from elicitor.llm.mock import mock_imagine, mock_simulate, mock_update_importance
from elicitor.llm.roles import build_roles, level_lines
from elicitor.personas import Persona, load_personas
from elicitor.phrasing import LLMPhraser, template_question
from elicitor.questions import IMPORTANCE, Question
from elicitor.rng import derive_seed
from elicitor.schema import NO_PREFERENCE, Schema, load_schema
from elicitor.selectors.eig_mc import MCEIGSelector
from elicitor.simulator.llm import LLMSimulator, profile_lines
from elicitor.updaters.llm import LLMUpdater
from tests.conftest import ROOT, TRAVEL

PHONE = ROOT / "tests" / "data" / "phone"
M15 = ROOT / "experiments" / "m15_mock.toml"
PLACEHOLDER = re.compile(r"\$[a-z_]+\b")


@pytest.fixture(scope="module")
def phone() -> Schema:
    return load_schema(PHONE / "schema.toml")


@pytest.fixture
def client(tmp_path):
    client = build_client({"provider": "mock"}, PHONE / "prompts", tmp_path / "cache.sqlite")
    yield client
    client.close()


def recording(client) -> list:
    """Every request the client sends to its provider (cache misses only)."""
    requests: list = []
    original = client.provider.complete
    client.provider.complete = lambda request: requests.append(request) or original(request)
    return requests


def rendered(messages: list[dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in messages)


def persona_with(phone: Schema, **levels: str) -> Persona:
    truth = {"colour": "red", "size": "compact", "use": "games", "price": "mid", "storage": "s128"}
    return Persona("x", "dev", "direct", truth, importance=dict(levels) or None)


# ---------------------------------------------------------------- the reader (Q32)


def test_the_importance_prompt_renders_without_leftovers(phone):
    roles = build_roles(PHONE / "prompts")
    slot = phone.slot("use")
    context = {
        "slot": slot,
        "slot_description": slot.description,
        "levels": level_lines(slot),
        "question": "How much does it matter?",
        "answer": "It is a must.",
    }
    text = rendered(roles["update_importance"].prompt.render(context))
    assert not PLACEHOLDER.findall(text)
    assert "- minor: nice to have\n- normal: important\n- major: a must" in text
    assert "the shopper's answer to the shop assistant" in text
    assert "give every level 5" in text
    reply = mock_update_importance(context, random.Random(0))
    assert reply.scores.model_dump(by_alias=True) == {"minor": 2, "normal": 2, "major": 9}


def test_an_importance_answer_moves_the_levels_only(phone, client):
    requests = recording(client)
    prior = Belief.prior(phone)
    q = Question("use", IMPORTANCE)
    text = template_question(phone.slot("use"), q)
    posterior, record = LLMUpdater(client).update(prior, q, text, "Honestly, that is a must.")
    assert [r.role.name for r in requests] == ["update_importance"]
    assert record == {
        "slot": "use",
        "importance_scores": {"minor": 2, "normal": 2, "major": 9},
        "importance_evidence": "Honestly, that is a must.",
    }
    assert posterior.probs("use") == prior.probs("use")
    assert posterior.importance_prob("use", "major") > prior.importance_prob("use", "major")
    for slot in phone.slot_names:
        if slot != "use":
            assert posterior.importance_probs(slot) == prior.importance_probs(slot)


def test_a_value_answer_is_read_for_its_level_too(phone, client):
    requests = recording(client)
    prior = Belief.prior(phone)
    q = Question("use")
    text = phone.slot("use").question
    updater = LLMUpdater(client)

    said, record = updater.update(prior, q, text, "Games, mostly. That is a must for me.")
    assert [r.role.name for r in requests] == ["update", "update_importance"]
    assert said.map_value("use") == "games"
    assert record["importance_scores"]["major"] == 9
    assert said.importance_prob("use", "major") > prior.importance_prob("use", "major")

    # Nothing said about the level: every level 5, the level belief does not move.
    silent, record = updater.update(prior, q, text, "Games, mostly.")
    assert record["importance_scores"] == {"minor": 5, "normal": 5, "major": 5}
    assert silent.importance_probs("use") == pytest.approx(prior.importance_probs("use"))
    assert silent.probs("use") == said.probs("use")

    # volunteered = false: levels only from importance questions (SPEC Q32).
    requests.clear()
    off, record = LLMUpdater(client, volunteered=False).update(
        prior, q, text, "Games! That is a must."
    )
    assert "importance_scores" not in record and off.importance_probs(
        "use"
    ) == prior.importance_probs("use")
    assert [r.role.name for r in requests] == ["update"]


def test_a_failed_level_reading_keeps_the_value_reading(phone, client, monkeypatch):
    from elicitor.llm import LLMParseError

    original = client.call

    def call(role, context, seed):
        if role == "update_importance":
            raise LLMParseError("no JSON")
        return original(role, context, seed)

    monkeypatch.setattr(client, "call", call)
    prior = Belief.prior(phone)
    posterior, record = LLMUpdater(client).update(prior, Question("use"), "?", "Games. A must.")
    assert record["importance_failed"] == "no JSON" and "scores" in record
    assert posterior.map_value("use") == "games"
    assert posterior.importance_probs("use") == prior.importance_probs("use")


def test_travel_is_never_read_for_levels(schema, tmp_path):
    client = build_client({"provider": "mock"}, TRAVEL / "prompts", tmp_path / "cache.sqlite")
    try:
        requests = recording(client)
        _, record = LLMUpdater(client).update(
            Belief.prior(schema), Question("setting"), "Where?", "The beach, it is a must."
        )
        assert [r.role.name for r in requests] == ["update"]
        assert list(record) == ["slot", "scores", "evidence"]
    finally:
        client.close()


# ---------------------------------------------------------------- simulator and phraser (Q33)


def test_the_profile_says_how_much_each_slot_matters(phone, schema):
    persona = load_personas(PHONE / "personas.jsonl")[0]  # no preference on colour
    lines = profile_lines(phone, persona).split("\n")
    assert lines[0] == "- The colour of the phone: no particular preference"
    assert lines[2].endswith("(how much it matters: a must)")  # use: major
    assert all("how much it matters" in line for line in lines[1:])
    travel = load_personas(TRAVEL / "personas.jsonl")[0]
    assert "how much it matters" not in profile_lines(schema, travel)


def test_the_simulator_answers_importance_questions(phone, client):
    requests = recording(client)
    persona = persona_with(phone, use="major", colour="minor", size="normal", price="minor",
                           storage="normal")  # fmt: skip
    simulator = LLMSimulator(phone, client, {"direct": "plainly"})
    q = Question("use", IMPORTANCE)
    answers = {
        simulator.respond(q, "How much?", persona, random.Random(seed)) for seed in range(30)
    }
    assert "That is a must for me." in answers
    prompt = rendered(requests[0].messages)
    assert "This question is about: how much what the phone is best at matters to you" in prompt
    assert "(how much it matters: a must)" in prompt


def test_the_mock_simulator_answers_like_the_oracle(phone):
    slot = phone.slot("use")
    persona = persona_with(phone, use="major")
    no_level = persona_with(phone)
    context = {"slot": slot, "q": Question("use", IMPORTANCE), "persona": persona}
    answers = [mock_simulate(context, random.Random(i)).answer for i in range(200)]
    assert 0.75 < answers.count("That is a must for me.") / 200 < 0.95
    # Without a level the lowest stands in.
    context["persona"] = no_level
    answers = [mock_simulate(context, random.Random(i)).answer for i in range(200)]
    assert answers.count("That is nice to have for me.") > 150
    # Value answers volunteer the level about a quarter of the time, only with a level.
    context = {"slot": slot, "q": Question("use"), "persona": persona}
    answers = [mock_simulate(context, random.Random(i)).answer for i in range(400)]
    share = sum(a.endswith("That is a must for me.") for a in answers) / 400
    assert 0.18 < share < 0.32
    context["persona"] = no_level
    assert not any("for me." in mock_simulate(context, random.Random(i)).answer for i in range(50))


def test_the_phraser_words_importance_questions(phone, client):
    requests = recording(client)
    q = Question("price", IMPORTANCE)
    text = LLMPhraser(phone, client).render(q, random.Random(0))
    assert text == "Quick question: how much does the price matter to you?"
    prompt = rendered(requests[0].messages)
    assert "It asks about: how much the price matters to the shopper" in prompt
    assert "- Ask how much it matters to them, not which option they want." in prompt


# ---------------------------------------------------------------- eig_mc (Q34)


def test_eig_mc_shortlists_importance_questions(phone, client):
    mc = MCEIGSelector(client, seed=0)
    kinds = {q.kind for q, _ in mc.analytic.scores(Belief.prior(phone), [])}
    assert IMPORTANCE in kinds


def test_eig_mc_imagines_over_value_and_level(phone, client):
    mc = MCEIGSelector(client, seed=3)
    belief = Belief.prior(phone)
    cases = mc._cases(belief, Question("colour"))
    assert sum(p for _, _, p in cases) == pytest.approx(1)
    nopref = [(v, lv, p) for v, lv, p in cases if v == NO_PREFERENCE]
    assert nopref == [(NO_PREFERENCE, None, pytest.approx(belief.prob("colour", NO_PREFERENCE)))]
    assert len(cases) == 5 * 3 + 1  # concrete values times levels, and no_preference
    levels = mc._cases(belief, Question("colour", IMPORTANCE))
    assert [(v, lv) for v, lv, _ in levels] == [(lv, lv) for lv in ("minor", "normal", "major")]
    assert [p for _, _, p in levels] == pytest.approx(belief.importance_probs("colour"))

    requests = recording(client)
    q = Question("use", IMPORTANCE)
    gain = mc.estimate(belief, q)
    assert gain > 0
    assert {r.role.name for r in requests} == {"imagine", "update_importance"}
    imagined = [r for r in requests if r.role.name == "imagine"]
    assert (
        "Your preference on one topic: how much what the phone is best at matters to you: a must"
        in [line for r in imagined for line in rendered(r.messages).split("\n")]
    )
    requests.clear()
    assert mc.imagine(belief, Question("use"), "games", 7, "major")
    assert "(how much it matters: a must)" in rendered(requests[-1].messages)


def test_eig_mc_on_travel_imagines_as_before(schema, tmp_path):
    """No level in a schema without the table: the context and the seed are those of M5."""
    client = build_client({"provider": "mock"}, TRAVEL / "prompts", tmp_path / "cache.sqlite")
    try:
        requests = recording(client)
        mc = MCEIGSelector(client, seed=11)
        q = Question("budget")
        mc.imagine(Belief.prior(schema), q, "mid", 2)
        (request,) = requests
        key = json.dumps(q.to_dict(), sort_keys=True)
        assert request.seed == derive_seed(11, "imagine", key, "mid", 2) % 2**31
        assert set(request.context) == {"slot", "q", "value", "topic", "preference", "question"}
        assert len(mc._cases(Belief.prior(schema), q)) == len(schema.slot("budget").values)
        assert all(q.kind != IMPORTANCE for q, _ in mc.analytic.scores(Belief.prior(schema), []))
    finally:
        client.close()


def test_the_mock_imagine_uses_the_level(phone):
    slot = phone.slot("use")
    context = {"slot": slot, "q": Question("use", IMPORTANCE), "value": "major", "level": "major"}
    answers = [mock_imagine(context, random.Random(i)).answer for i in range(100)]
    assert answers.count("That is a must for me.") > 70


# ---------------------------------------------------------------- fingerprint


def test_runs_on_the_weighted_domain_read_the_importance_prompt():
    assert store.prompt_files_read(load_config(M15)) == [
        "imagine.txt", "phrase.txt", "simulate.txt", "styles.toml", "update.txt",
        "update_importance.txt",
    ]  # fmt: skip
    for name in ("m2_mock", "m3_mock", "m5_mock"):
        files = store.prompt_files_read(load_config(ROOT / "experiments" / f"{name}.toml"))
        assert "update_importance.txt" not in files
    m14 = load_config(ROOT / "experiments" / "m14_mock.toml")  # rule updater only
    assert store.prompt_files_read(m14) == []


# ---------------------------------------------------------------- the mock run (CI)


def test_the_weighted_mock_run_with_llm_roles(tmp_path):
    out = tmp_path / "m15"
    assert main(["run", str(M15), "--out", str(out), "--max-personas", "4", "--workers", "2"]) == 0
    assert check_health(out).ok
    episodes = [
        json.loads(line) for line in (out / "episodes.jsonl").read_text("utf-8").splitlines()
    ]
    turns = [(e["arm"], t) for e in episodes for t in e["turns"]]
    llm = [t for arm, t in turns if "upd=llm" in arm]
    assert any(t["question"]["kind"] == IMPORTANCE for t in llm)
    assert all("importance_scores" in t["parsed"] for t in llm if t["answer"])
    mc = [t for arm, t in turns if arm.startswith("sel=eig_mc")]
    assert any(t["question"]["kind"] == IMPORTANCE for t in mc)
    stats = json.loads((out / "llm_stats.json").read_text("utf-8"))
    assert set(stats["roles"]) == {"simulate", "update", "update_importance", "phrase", "imagine"}
    assert all(r["failed_calls"] == 0 for r in stats["roles"].values())
    with open(out / "summary.csv", encoding="utf-8", newline="") as f:
        assert "importance_mass" in next(csv.reader(f))

    run = load_run(out)
    assert default_metrics(run)[:3] == ["mass_on_truth", "map_accuracy", "importance_mass"]
    assert main(["analyze", str(out), "--no-figures"]) == 0
    assert "importance_mass" in (out / "analysis" / "results.md").read_text("utf-8")


def test_travel_tables_keep_their_metrics(tmp_path):
    out = tmp_path / "m3"
    assert main(["run", str(ROOT / "experiments" / "m3_eig.toml"), "--out", str(out),
                 "--max-personas", "3"]) == 0  # fmt: skip
    assert default_metrics(load_run(out)) == list(DEFAULT_METRICS)


# ---------------------------------------------------------------- calibration (Q35)


def test_calibration_asks_the_level_of_every_slot(phone, schema):
    persona = load_personas(PHONE / "personas.jsonl")[0]
    questions = calibration_questions(phone, persona, 15100)
    assert [q.slot for q in questions if q.kind == IMPORTANCE] == list(phone.slot_names)
    # Each comes right after its slot's value questions; size (two values) has one choice.
    assert [q.kind for q in questions if q.slot == "size"] == ["open", "choice", "yesno", "yesno",
                                                               IMPORTANCE]  # fmt: skip
    travel = load_personas(TRAVEL / "personas.jsonl")[0]
    assert all(q.kind != IMPORTANCE for q in calibration_questions(schema, travel, 7000))


def test_volunteered_reading(phone):
    prior = Belief.prior(phone)
    assert volunteered_reading(prior, prior, "use", "major") is None
    up = prior.update_importance("use", [0.1, 0.1, 1.0])
    assert volunteered_reading(prior, up, "use", "major") == 1.0
    assert volunteered_reading(prior, up, "use", "minor") == 0.0
    tie = prior.update_importance("use", [1.0, 1.0, 0.1])
    assert volunteered_reading(prior, tie, "use", "minor") == 0.5


def test_calibration_of_the_weighted_domain(tmp_path):
    result = calibrate(load_config(M15), tmp_path, workers=4, resamples=100)
    for reader in ("rule", "llm"):
        assert list(result["rho"][reader]) == ["open", "choice", "yesno", IMPORTANCE]
        importance = result["rho"][reader][IMPORTANCE]
        assert importance["answers"] == 12 * 5 and importance["chance"] == pytest.approx(
            1 / 3, abs=1e-4
        )
        assert 0.6 < importance["rho"] <= 1.0  # the mock answers at rho 0.8
        v = result["volunteered"][reader]
        assert 0.15 < v["read_rate"] < 0.35  # the mock volunteers a quarter of the time
        assert v["rho"] == 1.0 and v["read_rate_no_level"] == 0.0
    assert result["importance_prompt"]["file"] == "package:prompts/update_importance.txt"
    rows = [
        json.loads(line) for line in (tmp_path / "answers.jsonl").read_text("utf-8").splitlines()
    ]
    level_rows = [r for r in rows if r["question"]["kind"] == IMPORTANCE]
    persona = load_personas(PHONE / "personas.jsonl")[0]  # no preference on colour
    first = next(r for r in level_rows if r["persona"] == persona.id)
    assert first["question"]["slot"] == "colour" and first["truth"] == "minor"
    assert first["level"] is None and "volunteered" not in first


def test_travel_calibration_has_nothing_new(tmp_path):
    result = calibrate(load_config(ROOT / "experiments" / "m3_eig.toml"), tmp_path, resamples=50)
    assert "volunteered" not in result and "importance_prompt" not in result
    assert list(result["rho"]["rule"]) == ["open", "choice", "yesno"]
    first = json.loads((tmp_path / "answers.jsonl").read_text("utf-8").split("\n")[0])
    assert "level" not in first and "volunteered" not in first


# ---------------------------------------------------------------- demo and new-domain


def test_the_demo_shows_the_levels(phone, schema):
    belief = Belief.prior(phone).update_importance("use", [0.1, 0.1, 1.0])
    lines = belief_lines(phone, belief, asked="use")
    assert "  how much each matters:" in lines
    assert any(line.startswith("> use") and "major (E[w]" in line for line in lines)
    assert "  how much use matters:" in lines
    travel = "\n".join(belief_lines(schema, Belief.prior(schema), asked="budget"))
    assert "matters" not in travel


def test_the_template_has_a_commented_importance_example(tmp_path):
    text = SCHEMA_TEMPLATE.format(name="dinner", dir="x")
    assert "\n# [importance]\n" in text
    path = tmp_path / "schema.toml"
    path.write_text(text, encoding="utf-8")
    assert load_schema(path).importance is None  # commented out: off
    on = re.sub(r"(?m)^# (\[importance\]|levels = \[|    \{|\]$|prior = |question = )", r"\1", text)
    path.write_text(on, encoding="utf-8")
    schema = load_schema(path)
    assert schema.importance is not None
    assert schema.importance.level_names == ("minor", "normal", "major")
    assert template_question(schema.slot("price"), Question("price", IMPORTANCE)) == (
        "How much does price matter to you?"
    )


def test_the_new_files_are_where_the_docs_say(tmp_path: Path):
    assert (ROOT / "src" / "elicitor" / "prompts" / "update_importance.txt").read_bytes().count(
        b"\r"
    ) == 0
    job = (ROOT / "cluster" / "m15_importance.sbatch").read_text(encoding="utf-8")
    assert "experiments/m15_phone.toml" in job and "--gpus=1" in job
    for name in ("m15_phone", "m15_ollama"):
        config = load_config(ROOT / "experiments" / f"{name}.toml")
        assert config.domain == "phone" and config.split == "dev" and config.seed == 15100
    assert load_config(ROOT / "experiments" / "m15_phone.toml").llm["models"] == {
        "agent": "qwen3:32b",
        "user": "llama3.3:latest",
    }
