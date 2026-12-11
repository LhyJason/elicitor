"""M16: the laptop domain (SPEC Q36), its experiment files (Q37) and personas that follow a slot's
prior. Travel and the phone test domain must not notice any of it."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from elicitor import __version__
from elicitor.belief import Belief
from elicitor.catalog import load_catalog
from elicitor.datagen import check_data
from elicitor.domains import check_domain
from elicitor.experiments import store
from elicitor.experiments.config import load_config
from elicitor.personas import generate_personas, is_uniform, load_personas, stratified_by
from elicitor.recommender import Recommender
from elicitor.schema import NO_PREFERENCE, ORDINAL, load_schema
from elicitor.selectors import make_selector
from elicitor.selectors.evoi import EVOISelector
from elicitor.updaters import make_updater
from tests.conftest import ROOT, TRAVEL

LAPTOP = ROOT / "data" / "laptop"
PHONE = ROOT / "tests" / "data" / "phone"


@pytest.fixture(scope="module")
def laptop():
    return load_schema(LAPTOP / "schema.toml")


def test_version_is_the_release_version():
    assert __version__ == "0.2.0"


def test_laptop_shape(laptop):
    """The four ways the domain differs from travel (SPEC Q36)."""
    assert len(laptop.slots) == 14
    sizes = {s.name: len(s.concrete_values) for s in laptop.slots}
    assert min(sizes.values()) == 2 and max(sizes.values()) == 8
    assert sum(not is_uniform(s.prior) for s in laptop.slots) >= 10
    assert laptop.importance is not None
    priors = {s.name: s.importance.prior for s in laptop.slots}
    assert len(set(priors.values())) >= 8
    major = {name: p[-1] for name, p in priors.items()}
    assert max(major, key=major.get) == "budget"
    assert min(major, key=major.get) == "colour"
    # The most uncertain slot is the one that matters least.
    belief = Belief.prior(laptop)
    entropy = {s.name: belief.entropy(s.name) for s in laptop.slots}
    assert max(entropy, key=entropy.get) == "colour"
    assert laptop.wording.item == "laptop"


def test_laptop_folder_checks_and_has_no_prompts():
    assert check_data(LAPTOP) == []
    report = check_domain(LAPTOP)
    assert report.ok and not report.warnings, report.text()
    assert not (LAPTOP / "prompts").exists()


def test_level_keywords_are_not_value_keywords(laptop):
    level_words = {k for level in laptop.importance.levels for k in level.keywords}
    for slot in laptop.slots:
        for value in slot.values:
            assert not level_words & set(value.keywords), (slot.name, value.name)


def test_laptop_personas_follow_the_prior(laptop):
    personas = load_personas(LAPTOP / "personas.jsonl")
    assert len(personas) == 60
    assert Counter(p.split for p in personas) == {"dev": 12, "eval": 48}
    for slot in laptop.slots:
        counts = Counter(p.truth[slot.name] for p in personas)
        if is_uniform(slot.prior):  # the old draw: every value about equally often
            assert max(counts.values()) - min(counts.values()) <= 1, slot.name
        else:  # counts in proportion to the prior, by largest remainder
            expected = Counter(stratified_by(slot.value_names, slot.prior, 60, random.Random(0)))
            assert counts == expected, slot.name
        if slot.kind == ORDINAL:
            assert NO_PREFERENCE not in counts
    # Most shoppers want a battery that lasts all day; the colour is spread out.
    battery = Counter(p.truth["battery"] for p in personas)
    assert battery.most_common(1)[0] == ("all_day", 36)
    assert max(Counter(p.truth["colour"] for p in personas).values()) <= 7


def test_uniform_slots_are_drawn_as_before():
    """A uniform prior keeps the old draw, so travel's and the phone's files are unchanged."""
    assert check_data(TRAVEL) == []
    assert check_data(PHONE) == []
    travel = load_schema(TRAVEL / "schema.toml")
    assert all(is_uniform(s.prior) for s in travel.slots)
    a = generate_personas(travel, 12, 48, 1)
    b = generate_personas(travel, 12, 48, 1)
    assert a == b


def test_explicit_uniform_prior_is_the_default_draw(laptop):
    assert is_uniform((0.25, 0.25, 0.25, 0.25))
    assert not is_uniform((0.2, 0.3, 0.5))


def test_evoi_and_eig_part_at_the_prior(laptop):
    """The design check of SPEC Q36: `eig` asks about the colour, `evoi` about the main use."""
    catalog = load_catalog(LAPTOP / "catalog.jsonl")
    belief = Belief.prior(laptop)
    rho = {"open": 0.99, "choice": 0.97, "yesno": 0.85, "importance": 0.74}
    eig = make_selector("eig", rho=rho).choose(belief, [], random.Random(0))
    evoi = EVOISelector(Recommender(laptop, catalog), rho=rho).choose(belief, [], random.Random(0))
    assert eig.slot == "colour"
    assert evoi.slot == "use"


@pytest.mark.parametrize("name", ["m16_smoke", "m16_oracle"])
def test_m16_experiment_files_load(name):
    config = load_config(ROOT / "experiments" / f"{name}.toml")
    assert config.domain == "laptop" and config.split == "dev"
    assert len(store.fingerprint(config, None)) == 64


def test_m17_file_is_the_frozen_grid():
    """SPEC Q38: 11 arms on the eval personas, 5 replicates, K = 3 / 5 / 8, the 15 comparisons,
    and the rho measured by the M16 smoke job; the smoke's models and reading."""
    config = load_config(ROOT / "experiments" / "m17_full.toml")
    smoke = load_config(ROOT / "experiments" / "m16_smoke.toml")
    assert config.domain == "laptop" and config.split == "eval"
    assert config.replicates == 5 and list(config.budgets) == [3, 5, 8]
    assert config.selectors == smoke.selectors and config.updaters == smoke.updaters
    assert config.extra_arms == smoke.extra_arms
    comparisons = config.analysis["comparisons"]
    assert len(comparisons) == 15 and len({tuple(c) for c in comparisons}) == 15
    measured = {"open": 0.96, "choice": 0.95, "yesno": 0.87, "importance": 0.76}
    for name in ("eig", "evoi", "eig_mc"):
        assert config.selector_params[name]["rho"] == measured
    assert config.updater_params["rule"]["rho"] == {
        "open": 0.72,
        "choice": 0.73,
        "yesno": 0.54,
        "importance": 0.45,
    }
    assert config.updater_params["llm"] == {"volunteered": False}
    assert config.llm == smoke.llm
    assert len(store.fingerprint(config, None)) == 64


def test_smoke_reads_levels_from_importance_questions_only():
    """SPEC Q37: the LLM updater of the laptop runs does not read volunteered levels, and the
    agent is Qwen4."""
    config = load_config(ROOT / "experiments" / "m16_smoke.toml")
    assert config.updater_params["llm"] == {"volunteered": False}
    assert config.llm["models"]["agent"] == "qwen4:35b-a3b"
    assert config.llm["models"]["user"] == "llama3.3:latest"
    updater = make_updater("llm", client=object(), **config.updater_params["llm"])
    assert updater.volunteered is False
    # The laptop has no prompts of its own: the run reads the generic ones, which the
    # fingerprint hashes.
    assert {p.name for p in store.packaged_prompts(config)} >= {"update.txt", "simulate.txt"}
