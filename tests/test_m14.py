"""Importance weights, the core without an LLM (SPEC Q28-Q31, M14): the `[importance]` table,
personas with a level per slot, the second distribution in the belief, the `importance` question
type with its answer model, oracle and rule updater, weighted ranking and metrics, the selectors
over both kinds of variable, and `evoi`. The weighted test domain is `tests/data/phone`. The last
part checks that travel, which has no `[importance]` table, is what it was.
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

import pytest

from elicitor import Session
from elicitor.answer_model import AnswerModel, parse_rho
from elicitor.belief import Belief, entropy
from elicitor.catalog import Item, load_catalog
from elicitor.cli import main
from elicitor.datagen import check_data
from elicitor.domains import check_domain
from elicitor.episode import Turn, run_episode
from elicitor.experiments import store
from elicitor.experiments.config import load_config
from elicitor.experiments.health import check_health
from elicitor.experiments.runner import SUMMARY_FIELDS, summary_fields
from elicitor.llm import build_client
from elicitor.metrics import belief_metrics, outcome_metrics
from elicitor.personas import (
    Persona,
    generate_personas,
    load_personas,
    stratified_by,
    true_weights,
)
from elicitor.phrasing import LLMPhraser, TemplatePhraser, template_question
from elicitor.questions import ALL_KINDS, IMPORTANCE, KINDS, Question, candidates, outcomes
from elicitor.recommender import Recommender, utility, violations
from elicitor.rng import derive_rng
from elicitor.schema import NO_PREFERENCE, Schema, load_schema
from elicitor.selectors import make_selector, unasked_questions
from elicitor.selectors.eig import EIGSelector
from elicitor.selectors.eig_mc import MCEIGSelector
from elicitor.selectors.evoi import EVOISelector
from elicitor.simulator.llm import LLMSimulator
from elicitor.simulator.oracle import OracleSimulator
from elicitor.updaters.llm import LLMUpdater
from elicitor.updaters.rule import RuleUpdater, find_levels
from tests.conftest import ROOT, TRAVEL

PHONE = ROOT / "tests" / "data" / "phone"
M14 = ROOT / "experiments" / "m14_mock.toml"

# Two slots that differ only in how much they are expected to matter: `a` is probably `low`
# (E[w] = 0.9 * 1 + 0.1 * 3 = 1.2), `b` probably `high` (E[w] = 2.8).
TINY = """\
domain = "tiny"

[importance]
levels = [
    { name = "low", weight = 1.0, label = "a small thing" },
    { name = "high", weight = 3.0, label = "a big thing" },
]

[slot.a]
kind = "categorical"
question = "Which a?"
importance_prior = [0.9, 0.1]
values = [{ name = "x", label = "ex" }, { name = "y", label = "why" }]

[slot.b]
kind = "categorical"
question = "Which b?"
importance_prior = [0.1, 0.9]
values = [{ name = "p", label = "pea" }, { name = "q", label = "queue" }]
"""


@pytest.fixture(scope="module")
def phone() -> Schema:
    return load_schema(PHONE / "schema.toml")


@pytest.fixture(scope="module")
def phone_catalog() -> list[Item]:
    return load_catalog(PHONE / "catalog.jsonl")


def write_schema(tmp_path: Path, text: str) -> Schema:
    path = tmp_path / "schema.toml"
    path.write_text(text, encoding="utf-8")
    return load_schema(path)


@pytest.fixture
def tiny(tmp_path) -> Schema:
    return write_schema(tmp_path, TINY)


def tiny_catalog() -> list[Item]:
    pairs = [("x", "p"), ("x", "q"), ("y", "p"), ("y", "q")]
    return [Item(f"i{k}", {"a": a, "b": b}) for k, (a, b) in enumerate(pairs)]


def turn(question: Question, belief: Belief) -> Turn:
    return Turn(1, question, "", "", {}, belief, {})


def certain(schema: Schema) -> dict[str, list[float]]:
    """Value distributions that put everything on each slot's first value."""
    return {s.name: [1.0] + [0.0] * (len(s.values) - 1) for s in schema.slots}


# ---------------------------------------------------------------- schema


def test_the_importance_table(phone):
    imp = phone.importance
    assert imp is not None
    assert imp.level_names == ("minor", "normal", "major") and imp.weights == (0.5, 1.0, 2.0)
    assert imp.prior == pytest.approx((0.3, 0.5, 0.2))
    assert imp.level("major").keywords[0] == "a must"  # the label is always a keyword
    # A slot holds the levels with its own prior, and how the question names it.
    assert phone.slot("size").importance == imp
    assert phone.slot("colour").importance.prior == pytest.approx((0.8, 0.15, 0.05))
    assert phone.slot("colour").importance.levels is imp.levels
    assert template_question(phone.slot("price"), Question("price", IMPORTANCE)) == (
        "How much does the price matter to you?"
    )


def test_the_default_topic_and_question(tiny):
    assert tiny.slot("a").topic == "a"
    assert template_question(tiny.slot("a"), Question("a", IMPORTANCE)) == (
        "How much does a matter to you?"
    )
    assert tiny.importance.prior == (0.5, 0.5)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("weight = 3.0", "weight = 1.0", "strictly increasing"),
        ("weight = 1.0", "weight = 0.0", "strictly increasing"),
        ('name = "high"', 'name = "low"', "duplicate level names"),
        ("importance_prior = [0.9, 0.1]", "importance_prior = [0.9, 0.1, 0.2]", "2 positive"),
        ("importance_prior = [0.9, 0.1]", "importance_prior = [1, 0]", "2 positive"),
        ("[slot.a]", 'question = "How much?"\n\n[slot.a]', "{topic}"),
        ("[slot.a]", "scale = 3\n\n[slot.a]", "unknown keys"),
        ('    { name = "high", weight = 3.0, label = "a big thing" },\n', "", "at least 2"),
        (', label = "a big thing"', "", "a name, a weight and a label"),
        ("importance_prior = [0.9, 0.1]", 'importance_prior = [0.9, 0.1]\ntopic = ""', "topic"),
    ],
)
def test_bad_importance_tables_are_refused(tmp_path, old, new, message):
    assert old in TINY
    with pytest.raises(ValueError, match=re.escape(message)):
        write_schema(tmp_path, TINY.replace(old, new, 1))


def test_importance_prior_needs_the_table(tmp_path):
    start, end = TINY.index("[importance]"), TINY.index("[slot.a]")
    with pytest.raises(ValueError, match="importance_prior needs an"):
        write_schema(tmp_path, TINY[:start] + TINY[end:])


# ---------------------------------------------------------------- personas and make-data


def test_the_committed_phone_data_is_what_make_data_writes():
    assert check_data(PHONE) == []
    report = check_domain(PHONE)
    assert report.ok and not report.warnings


def test_personas_have_a_level_exactly_where_they_have_a_preference(phone):
    personas = load_personas(PHONE / "personas.jsonl")
    assert len(personas) == 36
    for p in personas:
        wanted = {name for name, value in p.truth.items() if value != NO_PREFERENCE}
        assert set(p.importance) == wanted
        assert set(p.importance.values()) <= set(phone.importance.level_names)
        assert Persona.from_dict(p.to_dict()) == p
    assert any(len(p.importance) < len(phone.slots) for p in personas)


def test_levels_are_stratified_by_the_prior():
    names = ("minor", "normal", "major")
    draws = stratified_by(names, (0.3, 0.5, 0.2), 36, random.Random(0))
    # 10.8, 18, 7.2: the one draw left after rounding down goes to the largest remainder.
    assert [draws.count(v) for v in names] == [11, 18, 7]
    assert draws != sorted(draws, key=names.index)  # shuffled
    assert stratified_by(("a", "b"), (0.5, 0.5), 3, random.Random(1)).count("a") == 2


def test_adding_the_table_changes_no_value_and_no_style(tmp_path, phone):
    text = (PHONE / "schema.toml").read_text(encoding="utf-8")
    start, end = text.index("[importance]"), text.index("[slot.colour]")
    plain = re.sub(r"(?m)^importance_prior = .*\n", "", text[:start] + text[end:])
    without = write_schema(tmp_path, plain)
    assert without.importance is None
    d = phone.data
    args = (d["n_dev"], d["n_eval"], d["persona_seed"])
    weighted, unweighted = generate_personas(phone, *args), generate_personas(without, *args)
    assert [(p.id, p.split, p.style, p.truth) for p in weighted] == [
        (p.id, p.split, p.style, p.truth) for p in unweighted
    ]
    assert all(p.importance is None and "importance" not in p.to_dict() for p in unweighted)
    assert all("importance" in p.to_dict() for p in weighted)


def test_true_weights(phone, schema):
    truth = {
        "colour": NO_PREFERENCE,
        "size": "large",
        "use": "photos",
        "price": "mid",
        "storage": "s64",
    }
    importance = {"size": "minor", "use": "major", "price": "normal", "storage": "major"}
    assert true_weights(phone, truth, importance) == {
        "colour": 0.0,
        "size": 0.5,
        "use": 2.0,
        "price": 1.0,
        "storage": 2.0,
    }
    with pytest.raises(ValueError, match="no importance level"):
        true_weights(phone, truth, {"size": "minor"})
    travel = load_personas(TRAVEL / "personas.jsonl")[0]
    assert set(true_weights(schema, travel.truth, None).values()) == {1.0}


# ---------------------------------------------------------------- belief


def test_the_belief_has_a_level_distribution_per_slot(phone):
    belief = Belief.prior(phone)
    assert belief.has_importance
    assert belief.importance_probs("colour") == pytest.approx((0.8, 0.15, 0.05))
    assert belief.importance_prob("size", "normal") == pytest.approx(0.5)
    assert belief.expected_weight("price") == pytest.approx(0.1 * 0.5 + 0.3 + 0.6 * 2)
    assert belief.importance_entropy("size") == pytest.approx(entropy((0.3, 0.5, 0.2)))

    after = belief.update_importance("size", [0, 1, 1])
    assert after.importance_probs("size") == pytest.approx((0, 0.5 / 0.7, 0.2 / 0.7))
    assert after.probs("size") == belief.probs("size")  # the two distributions are independent
    assert belief.importance_probs("size") == pytest.approx((0.3, 0.5, 0.2))  # immutable
    # A value update keeps the levels, and the other way round.
    both = after.update("size", [1, 0, 0])
    assert both.importance_probs("size") == after.importance_probs("size")
    assert both.update_importance("colour", [1, 1, 5]).probs("size") == both.probs("size")
    assert set(belief.importance_dict()) == set(phone.slot_names)
    assert belief.importance_dict()["colour"] == {"minor": 0.8, "normal": 0.15, "major": 0.05}
    with pytest.raises(ValueError, match="rules out every level"):
        after.update_importance("size", [1, 0, 0])
    with pytest.raises(ValueError, match="bad importance likelihood"):
        belief.update_importance("size", [1, 1])


def test_confidence_needs_the_levels_too(phone):
    sure = certain(phone)
    assert not Belief(phone, sure).is_confident(0.9)  # the levels are still at their prior
    levels = dict.fromkeys(phone.slot_names, [0.0, 0.05, 0.95])
    assert Belief(phone, sure, levels).is_confident(0.9)
    levels["size"] = [0.2, 0.2, 0.6]
    assert not Belief(phone, sure, levels).is_confident(0.9)


# ---------------------------------------------------------------- the question and its model


def test_importance_is_one_more_candidate_per_slot(phone):
    for slot in phone.slots:
        with_it = candidates(slot, ALL_KINDS)
        assert with_it[:-1] == candidates(slot) == candidates(slot, KINDS)
        assert with_it[-1] == Question(slot.name, IMPORTANCE)
        assert outcomes(slot, with_it[-1]) == ("minor", "normal", "major")
    assert Question("size", IMPORTANCE).to_dict() == {"slot": "size", "kind": "importance"}
    with pytest.raises(ValueError, match="take no values"):
        Question("size", IMPORTANCE, ("compact",))


def test_rho_for_importance_questions():
    table = {"open": 0.5, "choice": 0.6, "yesno": 0.7}
    assert parse_rho(table) == table
    assert AnswerModel(table).rho_of(IMPORTANCE) == 0.5  # the open entry
    assert AnswerModel({**table, "importance": 0.9}).rho_of(IMPORTANCE) == 0.9
    assert AnswerModel(0.8).rho_of(IMPORTANCE) == 0.8
    with pytest.raises(ValueError, match="exactly the keys"):
        parse_rho({"open": 0.5, "importance": 0.9})


def test_the_answer_model_on_levels(phone):
    belief = Belief.prior(phone)
    q = Question("size", IMPORTANCE)
    exact = AnswerModel(1.0)
    assert exact.predictive(belief, q) == pytest.approx((0.3, 0.5, 0.2))
    assert exact.eig(belief, q) == pytest.approx(belief.importance_entropy("size"))
    assert exact.posterior(belief, q, "major") == pytest.approx((0, 0, 1))
    noisy = AnswerModel(0.7)
    assert 0 < noisy.eig(belief, q) < belief.importance_entropy("size")
    assert noisy.outcome_probs(phone.slot("size"), q, "normal") == pytest.approx((0.1, 0.8, 0.1))
    # P(minor | "major") = 0.3 * 0.1 / (0.3 * 0.1 + 0.5 * 0.1 + 0.2 * 0.8)
    assert noisy.posterior(belief, q, "major")[0] == pytest.approx(0.03 / 0.24)
    # A value question's posterior is the rule updater's belief after the same outcome.
    value_q = Question("use", "choice", ("photos", "games"))
    updated, _ = RuleUpdater(0.7).update(belief, value_q, "", "I'd pick taking photos.")
    assert noisy.posterior(belief, value_q, "photos") == pytest.approx(updated.probs("use"))


# ---------------------------------------------------------------- oracle and rule updater


def test_the_oracle_answers_and_the_rule_updater_reads(phone):
    persona = load_personas(PHONE / "personas.jsonl")[1]
    assert persona.importance["size"] == "major"
    oracle, updater = OracleSimulator(phone, rho=1.0), RuleUpdater(0.8)
    q = Question("size", IMPORTANCE)
    answer = oracle.respond(q, "", persona, random.Random(0))
    assert answer == "That is a must for me."
    prior = Belief.prior(phone)
    belief, parsed = updater.update(prior, q, "", answer)
    assert parsed == {
        "slot": "size",
        "importance": {"positive": ["major"], "negated": []},
        "matched": True,
    }
    eps = 0.2 / (3 * 0.8 + 0.2)  # three outcomes
    assert belief.importance_prob("size", "major") == pytest.approx(0.2 / (0.2 + 0.8 * eps))
    assert belief.probs("size") == prior.probs("size")
    before = belief_metrics(prior, persona.truth, persona.importance)["importance_mass"]
    assert belief_metrics(belief, persona.truth, persona.importance)["importance_mass"] > before


def test_every_level_is_read_back_and_noise_is_uniform(phone):
    persona = load_personas(PHONE / "personas.jsonl")[1]
    q = Question("use", IMPORTANCE)
    seen = set()
    oracle = OracleSimulator(phone, rho=0.0)  # every answer is a uniformly drawn level
    for k in range(40):
        answer = oracle.respond(q, "", persona, random.Random(k))
        positive, negated = find_levels(phone.importance, answer)
        assert len(positive) == 1 and not negated
        seen.add(positive[0])
    assert seen == set(phone.importance.level_names)


def test_no_preference_is_answered_with_the_lowest_level(phone):
    persona = load_personas(PHONE / "personas.jsonl")[0]
    assert persona.truth["colour"] == NO_PREFERENCE and "colour" not in persona.importance
    answer = OracleSimulator(phone).respond(
        Question("colour", IMPORTANCE), "", persona, random.Random(0)
    )
    assert answer == "That is nice to have for me."


def test_negated_and_unread_importance_answers(phone):
    prior = Belief.prior(phone)
    q = Question("size", IMPORTANCE)
    updater = RuleUpdater(0.8)
    belief, parsed = updater.update(prior, q, "", "Honestly it's not essential.")
    assert parsed["importance"] == {"positive": [], "negated": ["major"]} and parsed["matched"]
    assert belief.importance_prob("size", "major") < 0.2
    belief, parsed = updater.update(prior, q, "", "A large phone, I think.")
    assert parsed == {
        "slot": "size",
        "importance": {"positive": [], "negated": []},
        "matched": False,
    }
    assert belief is prior  # a value named in reply to an importance question is not read


def test_a_value_answer_can_volunteer_the_level(phone):
    persona = load_personas(PHONE / "personas.jsonl")[1]
    q = Question("use")
    plain = OracleSimulator(phone, rho=1.0)
    talkative = OracleSimulator(phone, rho=1.0, volunteer=1.0)
    assert plain.respond(q, "", persona, random.Random(3)) == "I'd like playing games."
    answer = talkative.respond(q, "", persona, random.Random(3))
    assert answer == "I'd like playing games. That is a must for me."

    prior = Belief.prior(phone)
    belief, parsed = RuleUpdater(0.8).update(prior, q, "", answer)
    assert parsed == {
        "slot": "use",
        "positive": ["games"],
        "negated": [],
        "importance": {"positive": ["major"], "negated": []},
        "matched": True,
    }
    assert belief.map_value("use") == "games"
    assert belief.importance_prob("use", "major") > prior.importance_prob("use", "major")
    # Without a level in the answer the record is the one of a schema without the table.
    belief, parsed = RuleUpdater(0.8).update(prior, q, "", "I'd like playing games.")
    assert parsed == {"slot": "use", "positive": ["games"], "negated": [], "matched": True}
    assert belief.importance_probs("use") == prior.importance_probs("use")
    # Only a level: the answer still counts as read.
    belief, parsed = RuleUpdater(0.8).update(prior, q, "", "Hard to say, but it's essential.")
    assert parsed["matched"] and parsed["positive"] == []
    assert belief.probs("use") == prior.probs("use")
    # A slot without a level has nothing to volunteer.
    no_pref = load_personas(PHONE / "personas.jsonl")[0]
    said = talkative.respond(Question("colour"), "", no_pref, random.Random(3))
    assert said == "I have no particular preference there."
    with pytest.raises(ValueError, match="volunteer"):
        OracleSimulator(phone, volunteer=1.5)


def test_volunteer_zero_draws_no_extra_random_number(phone):
    persona = load_personas(PHONE / "personas.jsonl")[1]
    q = Question("use")
    a, b = random.Random(5), random.Random(5)
    OracleSimulator(phone, rho=0.5).respond(q, "", persona, a)
    OracleSimulator(phone, rho=0.5, volunteer=0.5).respond(q, "", persona, b)
    assert a.random() != b.random()  # volunteering used one more number ...
    a, b = random.Random(5), random.Random(5)
    OracleSimulator(phone, rho=0.5).respond(q, "", persona, a)
    AnswerModel(0.5).sample(phone.slot("use"), q, persona.truth["use"], b)
    assert a.random() == b.random()  # ... and not volunteering uses exactly the model's


def test_check_domain_reports_level_keywords(tmp_path):
    domain = tmp_path / "phone"
    domain.mkdir()
    text = (PHONE / "schema.toml").read_text(encoding="utf-8")
    assert '"a bonus"' in text and '"big"' in text
    (domain / "schema.toml").write_text(
        text.replace('"a bonus"', '"a bonus", "essential"').replace('"big"', '"big", "a must"'),
        encoding="utf-8",
    )
    report = check_domain(domain)
    assert any("'essential' belongs to 2 levels (minor, major)" in e for e in report.errors)
    assert any(
        "'a must' of level major is also a value keyword in size" in w for w in report.warnings
    )


# ---------------------------------------------------------------- ranking and metrics


def test_weighted_utility_by_hand(phone):
    truth = {
        "colour": NO_PREFERENCE,
        "size": "large",
        "use": "photos",
        "price": "budget",
        "storage": "s64",
    }
    importance = {"size": "minor", "use": "major", "price": "normal", "storage": "major"}
    item = {"colour": "red", "size": "compact", "use": "photos", "price": "mid", "storage": "s256"}
    # size 0.5 * 0, use 2 * 1, price 1 * (1 - 1/2), storage 2 * 0; colour has weight 0.
    assert utility(phone, item, truth, importance) == pytest.approx(2.5 / 5.5)
    perfect = {**truth, "colour": "blue"}
    assert utility(phone, perfect, truth, importance) == 1.0
    # Violations are counted as without weights: every ordinal slot the item breaks.
    assert violations(phone, item, truth) == 2


def test_a_user_without_any_preference_gets_utility_one(tiny):
    truth = {"a": NO_PREFERENCE, "b": NO_PREFERENCE}
    assert utility(tiny, {"a": "x", "b": "q"}, truth, {}) == 1.0
    assert belief_metrics(Belief.prior(tiny), truth, {})["importance_mass"] == 1.0


def test_ranking_by_expected_weight_times_expected_match(tiny):
    rec = Recommender(tiny, tiny_catalog())
    # The belief leans to x on `a` and to q on `b`; `b` weighs more, so q decides first.
    values = {"a": [0.6, 0.2, 0.2], "b": [0.2, 0.6, 0.2]}
    belief = Belief(tiny, values)
    scores = rec.scores(belief)
    # item (x, p): 1.2 * (0.6 + 0.2) + 2.8 * (0.2 + 0.2)
    assert scores[0] == pytest.approx(1.2 * 0.8 + 2.8 * 0.4)
    assert [rec.catalog[i].id for i in rec.rank(belief)] == ["i1", "i3", "i0", "i2"]
    utilities = rec.expected_utilities(belief)
    assert utilities == pytest.approx([s / 4.0 for s in scores])  # divided by sum of E[w]
    assert all(0 <= u <= 1 for u in utilities)
    # With the weights the other way round, x decides first.
    flipped = Belief(tiny, values, {"a": [0.1, 0.9], "b": [0.9, 0.1]})
    assert [rec.catalog[i].id for i in rec.rank(flipped)] == ["i1", "i0", "i3", "i2"]


def test_outcome_metrics_use_the_weighted_utility(tiny):
    rec = Recommender(tiny, tiny_catalog())
    truth, importance = {"a": "x", "b": "q"}, {"a": "low", "b": "high"}
    assert rec.true_utilities(truth, importance) == pytest.approx([0.25, 1.0, 0.0, 0.75])
    out = outcome_metrics(rec, [3, 1, 0, 2], truth, importance)
    assert out["regret"] == pytest.approx(0.25) and out["hit@1"] == 0.0 and out["hit@5"] == 1.0
    # The cache is per (values, levels).
    assert rec.true_utilities(truth, {"a": "high", "b": "low"}) == pytest.approx(
        [0.75, 1.0, 0.0, 0.25]
    )


def test_importance_mass(phone):
    persona = load_personas(PHONE / "personas.jsonl")[0]  # no preference on colour
    belief = Belief.prior(phone)
    expected = [belief.importance_prob(slot, level) for slot, level in persona.importance.items()]
    metrics = belief_metrics(belief, persona.truth, persona.importance)
    assert len(expected) == 4
    assert metrics["importance_mass"] == pytest.approx(sum(expected) / 4)
    assert list(metrics)[:4] == ["mass_on_truth", "map_accuracy", "log_loss", "mean_entropy"]


# ---------------------------------------------------------------- the selectors already there


def test_fixed_random_and_max_entropy_ask_each_variable_once(phone):
    belief = Belief.prior(phone)
    names = phone.slot_names
    order = [*(Question(n) for n in names), *(Question(n, IMPORTANCE) for n in names)]
    assert unasked_questions(belief, []) == order

    history: list[Turn] = []
    fixed = make_selector("fixed")
    while (q := fixed.choose(belief, history, random.Random(0))) is not None:
        history.append(turn(q, belief))
    assert [t.question for t in history] == order

    history, rng = [], random.Random(4)
    pick = make_selector("random")
    while (q := pick.choose(belief, history, rng)) is not None:
        history.append(turn(q, belief))
    asked = [t.question for t in history]
    assert sorted(asked, key=order.index) == order and asked != order

    # colour's values (log2 6 bits) first; a slot's level (1.49 bits) only after the values of
    # use (2 bits) and of the three slots with three values (1.58 bits).
    history = []
    entropy_first = make_selector("max_entropy")
    for _ in range(6):
        history.append(turn(entropy_first.choose(belief, history, random.Random(0)), belief))
    assert [(t.question.slot, t.question.kind) for t in history] == [
        ("colour", "open"),
        ("use", "open"),
        ("size", "open"),
        ("price", "open"),
        ("storage", "open"),
        ("size", "importance"),
    ]


def test_entropy_choice_asks_the_level_when_it_is_the_most_uncertain(phone):
    belief = Belief(phone, certain(phone))
    q = make_selector("entropy_choice").choose(belief, [], random.Random(0))
    assert q == Question("size", IMPORTANCE)  # the first of the slots at the default prior
    first = make_selector("entropy_choice").choose(Belief.prior(phone), [], random.Random(0))
    assert first.slot == "colour" and first.kind == "choice"


def test_eig_scores_importance_questions_with_the_others(phone):
    belief = Belief.prior(phone)
    scored = dict(EIGSelector(rho=1.0).scores(belief, []))
    assert scored[Question("size", IMPORTANCE)] == pytest.approx(entropy((0.3, 0.5, 0.2)))
    assert len(scored) == sum(len(candidates(s, ALL_KINDS)) for s in phone.slots)
    # Once the values are known, only the levels are worth asking about.
    sure = Belief(phone, certain(phone))
    assert EIGSelector(rho=0.9).choose(sure, [], random.Random(0)).kind == IMPORTANCE
    # An explicit list of types restricts it, as before.
    only_values = EIGSelector(kinds=KINDS, rho=1.0).scores(belief, [])
    assert all(q.kind != IMPORTANCE for q, _ in only_values)
    assert all(q.kind == "open" for q, _ in make_selector("eig_open").scores(belief, []))


def test_the_llm_parts_do_not_take_importance_questions_yet(phone, tmp_path):
    client = build_client({"provider": "mock"}, PHONE / "prompts", tmp_path / "cache.sqlite")
    try:
        q = Question("size", IMPORTANCE)
        persona = load_personas(PHONE / "personas.jsonl")[0]
        with pytest.raises(ValueError, match="importance questions yet"):
            LLMUpdater(client).update(Belief.prior(phone), q, "How much?", "a lot")
        with pytest.raises(ValueError, match="importance questions yet"):
            LLMSimulator(phone, client, {}).respond(q, "How much?", persona, random.Random(0))
        with pytest.raises(ValueError, match="importance questions yet"):
            LLMPhraser(phone, client).render(q, random.Random(0))
        # eig_mc shortlists value questions only.
        mc = MCEIGSelector(client, seed=0)
        assert all(q.kind != IMPORTANCE for q, _ in mc.analytic.scores(Belief.prior(phone), []))
    finally:
        client.close()


# ---------------------------------------------------------------- evoi


def test_evoi_by_hand(tiny):
    """At the prior every item scores 1.2 * 2/3 + 2.8 * 2/3. A reliable answer about a slot's
    value lifts the best item's expected match on that slot from 2/3 to 1, so the question is
    worth a third of the slot's expected weight: 0.4 for `a`, 0.9333 for `b`."""
    selector = EVOISelector(Recommender(tiny, tiny_catalog()), rho=1.0)
    belief = Belief.prior(tiny)
    scores = selector.recommender.scores(belief)
    assert scores == pytest.approx([8 / 3] * 4)
    assert selector.evoi(belief, Question("a"), scores) == pytest.approx(1.2 / 3)
    assert selector.evoi(belief, Question("b"), scores) == pytest.approx(2.8 / 3)
    # With two concrete values a yes/no question settles the slot as well: after "no" the other
    # value or no preference is left, and the other value's item matches both.
    yes_no = selector.evoi(belief, Question("b", "yesno", ("p",)), scores)
    assert yes_no == pytest.approx(2.8 / 3)
    # Asking how much a slot matters cannot change the top item while every item matches it
    # equally: the weight moves every score by the same amount, up or down.
    assert selector.evoi(belief, Question("a", IMPORTANCE), scores) == pytest.approx(0)
    assert selector.evoi(belief, Question("b", IMPORTANCE), scores) == pytest.approx(0)

    # eig cannot tell the two slots apart (both log2 3 bits) and takes the first; evoi takes
    # the one that is expected to matter, and of its equally good questions the open one,
    # which has the larger EIG.
    assert make_selector("eig", rho=1.0).choose(belief, [], random.Random(0)) == Question("a")
    assert selector.choose(belief, [], random.Random(0)) == Question("b")


def test_evoi_of_an_importance_question(tiny):
    """Knowing a weight is worth something once two items trade one slot against another."""
    levels = {"a": [0.5, 0.5], "b": [0.5, 0.5]}  # E[w] = 2 on both slots
    # The user wants x, and q rather than p. (x, q) is ahead of (x, p) whatever `b` weighs.
    selector = EVOISelector(Recommender(tiny, tiny_catalog()), rho=1.0)
    belief = Belief(tiny, {"a": [1, 0, 0], "b": [0.4, 0.6, 0]}, levels)
    scores = selector.recommender.scores(belief)
    assert selector.evoi(belief, Question("b", IMPORTANCE), scores) == pytest.approx(0)

    # Two items: one has the wanted `a` and the wrong `b`, the other the reverse.
    catalog = [Item("keeps_a", {"a": "x", "b": "p"}), Item("gets_b", {"a": "y", "b": "q"})]
    selector = EVOISelector(Recommender(tiny, catalog), rho=1.0)
    belief = Belief(tiny, {"a": [1, 0, 0], "b": [0, 1, 0]}, levels)
    scores = selector.recommender.scores(belief)
    assert scores == pytest.approx([2.0, 2.0])  # they tie
    # b low (1): keeps_a 2 against gets_b 1. b high (3): 2 against 3. Expected best 2.5.
    assert selector.evoi(belief, Question("b", IMPORTANCE), scores) == pytest.approx(0.5)
    assert selector.choose(belief, [], random.Random(0)).kind == IMPORTANCE


def test_evoi_is_never_negative_and_ties_go_to_eig(phone, phone_catalog):
    selector = EVOISelector(Recommender(phone, phone_catalog), rho=0.8)
    prior = Belief.prior(phone)
    model = AnswerModel(0.8)
    for persona in load_personas(PHONE / "personas.jsonl")[:6]:
        belief = prior
        for name in ("use", "price"):
            likelihood = model.outcome_probs(phone.slot(name), Question(name), persona.truth[name])
            belief = belief.update(name, likelihood)
        assert all(value >= 0 for _, value, _ in selector.scores(belief, []))

    # With one item nothing can change the recommendation: every EVOI is 0, and the choice is
    # the question of largest EIG, the one `eig` asks.
    lonely = EVOISelector(Recommender(phone, phone_catalog[:1]), rho=0.8)
    assert all(value < 1e-12 for _, value, _ in lonely.scores(prior, []))
    eig = make_selector("eig", rho=0.8)
    history: list[Turn] = []
    for _ in range(4):
        q = lonely.choose(prior, history, random.Random(0))
        assert q == eig.choose(prior, history, random.Random(0))
        history.append(turn(q, prior))  # never the same question twice
    assert len({t.question for t in history}) == 4


def test_evoi_and_eig_choose_different_questions_for_a_reason(phone, phone_catalog):
    """The completion test of M14. At the prior `eig` asks about the colour: six values, the most
    bits to gain. `evoi` asks what the phone is for: fewer values, but most shoppers find it a
    must and few care about the colour, so its answer moves the best item's score further."""
    rho = {"open": 0.8, "choice": 0.85, "yesno": 0.9}
    belief = Belief.prior(phone)
    by_eig = make_selector("eig", rho=rho).choose(belief, [], random.Random(0))
    selector = make_selector("evoi", recommender=Recommender(phone, phone_catalog), rho=rho)
    by_evoi = selector.choose(belief, [], random.Random(0))
    assert (by_eig.slot, by_evoi.slot) == ("colour", "use")

    # The reason, in numbers: colour is the more uncertain slot, use the weightier one.
    assert belief.entropy("colour") > belief.entropy("use")
    assert belief.expected_weight("use") > 2 * belief.expected_weight("colour")
    scored = {q: (value, gain) for q, value, gain in selector.scores(belief, [])}
    assert scored[by_eig][1] > scored[by_evoi][1]  # eig's question gains more bits
    assert scored[by_evoi][0] > 1.5 * scored[by_eig][0]  # evoi's is worth more to the top item


def test_evoi_needs_a_catalog_and_runs_without_weights(phone, schema):
    with pytest.raises(ValueError, match="needs a catalog"):
        make_selector("evoi")
    with pytest.raises(ValueError, match="needs a catalog"):
        Session(phone, selector="evoi")
    with pytest.raises(ValueError, match="'evoi'"):
        make_selector("nonsense")
    # On travel every weight is 1; evoi is still defined and asks something.
    session = Session(schema, selector="evoi", catalog=load_catalog(TRAVEL / "catalog.jsonl"))
    assert session.next_question() is not None and session.pending.kind in KINDS


# ---------------------------------------------------------------- end to end


@pytest.mark.parametrize("selector", ["fixed", "max_entropy", "entropy_choice", "eig", "evoi"])
def test_a_session_matches_the_episode_on_the_weighted_domain(phone, phone_catalog, selector):
    persona = load_personas(PHONE / "personas.jsonl", split="eval")[2]
    simulator = OracleSimulator(phone, rho=0.8, volunteer=0.5)
    recommender = Recommender(phone, phone_catalog)
    seed, budget, tau = 11, 9, 0.9
    ep = run_episode(
        schema=phone,
        persona=persona,
        arm=f"sel={selector}",
        selector=make_selector(selector, recommender=recommender),
        updater=RuleUpdater(0.8),
        simulator=simulator,
        phraser=TemplatePhraser(phone),
        budget=budget,
        tau=tau,
        seed=seed,
        recommender=recommender,
    )
    session = Session(
        phone,
        selector=selector,
        updater=RuleUpdater(0.8),
        catalog=phone_catalog,
        budget=budget,
        tau=tau,
        seed=seed,
    )
    times_asked: dict[str, int] = {}
    while (text := session.next_question()) is not None:
        slot = session.pending.slot
        n = times_asked.get(slot, 0)
        times_asked[slot] = n + 1
        rng = derive_rng(seed, persona.id, "answer", slot, n)  # the episode's answer stream
        session.observe(simulator.respond(session.pending, text, persona, rng))

    assert len(ep.turns) == budget and session.stop_reason == ep.stop_reason
    for mine, theirs in zip(session.turns, ep.turns, strict=True):
        assert (mine.question, mine.text, mine.answer) == (
            theirs.question,
            theirs.text,
            theirs.answer,
        )
        assert mine.belief.to_dict() == theirs.belief.to_dict()
        assert mine.belief.importance_dict() == theirs.belief.importance_dict()
    assert [rec.item.id for rec in session.recommend(10)] == ep.recommended
    assert all(0 <= rec.expected_utility <= 1 for rec in session.recommend(10))

    record = ep.to_dict()
    assert "importance_mass" in record["final_metrics"]
    assert set(record["turns"][0]["importance"]) == set(phone.slot_names)
    assert 0 <= record["final_metrics"]["regret"] <= 1


def test_the_weighted_mock_experiment_runs_end_to_end(tmp_path):
    out = tmp_path / "m14"
    assert main(["run", str(M14), "--out", str(out), "--max-personas", "6"]) == 0
    with open(out / "summary.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 * 3  # selectors x budgets
    header = list(rows[0])
    assert header.index("importance_mass") == header.index("mean_entropy") + 1
    assert [h for h in header if h != "importance_mass"] == list(SUMMARY_FIELDS)
    assert not (out / "llm_stats.json").exists()  # no LLM anywhere
    assert check_health(out).ok

    lines = (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    episodes = [json.loads(line) for line in lines]
    assert len(episodes) == 6 * 2 * 3 * 6  # arms x replicates x budgets x personas
    turns = [t for e in episodes for t in e["turns"]]
    assert all(t["parsed"]["matched"] for t in turns)  # the rule updater reads every answer
    assert {t["question"]["kind"] for t in turns} == {"open", "choice", "yesno", "importance"}
    # Some answers to value questions volunteered the level, and it was read.
    assert any("importance" in t["parsed"] and "positive" in t["parsed"] for t in turns)
    for e in episodes:
        assert 0 <= e["final_metrics"]["regret"] <= 1
        assert 0 <= e["final_metrics"]["importance_mass"] <= 1
    # What the dialogue learns about the levels shows in the metric.
    by_arm = {(r["arm"], r["budget"]): float(r["importance_mass"]) for r in rows}
    assert by_arm[("sel=eig,upd=rule,phr=tpl", "8")] > by_arm[("sel=eig,upd=rule,phr=tpl", "3")]

    assert main(["analyze", str(out), "--no-figures"]) == 0
    assert "importance" in (out / "analysis" / "questions.csv").read_text(encoding="utf-8")


# ---------------------------------------------------------------- travel is untouched

# The first 16 hex digits of the fingerprints of the five CI runs at 292a4bf, the commit M14
# started from (version 0.1.0).
TRAVEL_FINGERPRINTS = {
    "m1_no_llm": "6d56f84e1a6e2b8f",
    "m2_mock": "486b920f2be120b4",
    "m3_eig": "42239a61f4ce12b6",
    "m3_mock": "60f539afc6fd263b",
    "m5_mock": "73609822c9558fe2",
}


def test_travel_fingerprints_are_unchanged(monkeypatch):
    monkeypatch.setattr(store, "__version__", "0.1.0")
    for name, expected in TRAVEL_FINGERPRINTS.items():
        config = load_config(ROOT / "experiments" / f"{name}.toml")
        assert store.fingerprint(config, None).startswith(expected), name
    monkeypatch.setattr(store, "__version__", "0.0.1")
    full = store.fingerprint(load_config(ROOT / "experiments" / "m5_full.toml"), None)
    assert full.startswith("1d7d03d877b0093a")


def test_travel_has_no_importance_anywhere(schema):
    assert schema.importance is None
    assert all(slot.importance is None for slot in schema.slots)
    belief = Belief.prior(schema)
    assert not belief.has_importance and belief.importance_dict() == {}
    assert belief.expected_weight("budget") == 1.0
    with pytest.raises(ValueError, match="no importance levels"):
        Belief(schema, {s.name: s.prior for s in schema.slots}, {})

    for slot in schema.slots:
        assert candidates(slot, ALL_KINDS) == candidates(slot)  # no importance question
    assert len(EIGSelector().scores(belief, [])) == sum(len(candidates(s)) for s in schema.slots)
    assert unasked_questions(belief, []) == [Question(name) for name in schema.slot_names]
    with pytest.raises(ValueError, match=r"no \[importance\] table"):
        template_question(schema.slot("budget"), Question("budget", IMPORTANCE))

    persona = load_personas(TRAVEL / "personas.jsonl")[0]
    assert persona.importance is None
    assert list(persona.to_dict()) == ["id", "split", "style", "truth", "backstory"]
    metrics = belief_metrics(belief, persona.truth)
    assert list(metrics) == ["mass_on_truth", "map_accuracy", "log_loss", "mean_entropy"]
    assert list(turn(Question("budget"), belief).to_dict()) == [
        "turn",
        "question",
        "text",
        "answer",
        "parsed",
        "leaks",
        "metrics",
        "belief",
    ]
    assert summary_fields([dict.fromkeys(SUMMARY_FIELDS, 0)]) == SUMMARY_FIELDS


def test_travel_utilities_and_ranking_are_the_plain_mean(schema):
    catalog = load_catalog(TRAVEL / "catalog.jsonl")
    rec = Recommender(schema, catalog)
    persona = load_personas(TRAVEL / "personas.jsonl")[3]
    n = len(schema.slots)
    belief = Belief.prior(schema).update("climate", [1, 0.1, 0.1, 0.1])
    # The unnormalized score is n times the expected utility, so the order is the same.
    assert rec.scores(belief) == pytest.approx([n * u for u in rec.expected_utilities(belief)])
    assert rec.true_utilities(persona.truth) == rec.true_utilities(persona.truth, None)
    assert rec.true_utilities(persona.truth)[0] == utility(schema, catalog[0].attrs, persona.truth)
    assert rec.true_utilities(persona.truth)[0] == pytest.approx(
        sum(true_match(s, catalog[0].attrs[s.name], persona.truth[s.name]) for s in schema.slots)
        / n
    )


def true_match(slot, item_value: str, wanted: str) -> float:
    """SPEC Q10, written out again."""
    if slot.kind == "categorical":
        return float(item_value == wanted or wanted == NO_PREFERENCE)
    return 1 - abs(slot.index(item_value) - slot.index(wanted)) / (len(slot.values) - 1)
