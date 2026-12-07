"""Custom domains (SPEC Q24, Q25, M11): generic prompts with per-role fallback, the `[wording]`
table, the fingerprint over the packaged prompts a run reads, `new-domain`, `check-domain`, and a
domain's own catalog. Ends with a mock run, analysis and demo on a domain that has only a
`schema.toml`."""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
from pathlib import Path

import pytest

from elicitor import resources
from elicitor.catalog import Item, load_catalog, load_catalog_csv, save_catalog
from elicitor.cli import main
from elicitor.datagen import check_data, write_data
from elicitor.domains import check_domain, new_domain
from elicitor.experiments import store
from elicitor.experiments.config import load_config
from elicitor.experiments.health import check_health
from elicitor.llm import build_client
from elicitor.llm.roles import ROLE_NAMES, build_roles, load_prompt, value_lines
from elicitor.questions import Question
from elicitor.schema import load_schema
from elicitor.session import Session
from elicitor.updaters.llm import LLMUpdater
from tests.conftest import ROOT, TRAVEL

GENERIC = ROOT / "src" / "elicitor" / "prompts"
PROMPT_FILES = (*(f"{role}.txt" for role in ROLE_NAMES), "styles.toml")
PLACEHOLDER = re.compile(r"\$[a-z_]+\b")

MOCK_EXPERIMENT = """\
name = "{name}"
domain = "{domain}"
data_dir = "{data_dir}"
seed = 3
budgets = [2, 3]
selectors = ["max_entropy", "eig"]
updaters = ["rule", "llm"]
extra_arms = ["sel=eig_mc,upd=llm,phr=llm"]

[selector.eig_mc]
shortlist = 2
samples = 1

[simulator]
kind = "llm"

[llm]
provider = "mock"
"""


def make_domain(tmp_path: Path, name: str = "dinner", data: bool = True) -> Path:
    domain = tmp_path / "data" / name
    new_domain(domain)
    if data:
        write_data(domain)
    return domain


def edit_schema(domain: Path, old: str, new: str) -> None:
    path = domain / "schema.toml"
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def experiment(tmp_path: Path, domain: Path, name: str = "custom") -> Path:
    path = tmp_path / f"{name}.toml"
    text = MOCK_EXPERIMENT.format(name=name, domain=domain.name, data_dir=domain.parent.as_posix())
    path.write_text(text, encoding="utf-8")
    return path


def rendered(messages: list[dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in messages)


# ---------------------------------------------------------------- generic prompts


def test_every_generic_prompt_ships_and_parses():
    assert sorted(p.name for p in GENERIC.iterdir()) == sorted(PROMPT_FILES)
    for name in PROMPT_FILES[:-1]:
        load_prompt(GENERIC / name)
    from elicitor.personas import STYLES
    from elicitor.simulator.llm import load_styles

    styles = load_styles(GENERIC / "styles.toml")
    assert set(styles) == set(STYLES)
    for text in [*(p.read_text(encoding="utf-8") for p in GENERIC.iterdir())]:
        for word in ("travel", "trip", "holiday", "destination"):
            assert word not in text.lower()


def test_prompts_fall_back_per_role(tmp_path):
    domain = make_domain(tmp_path, data=False)
    roles = build_roles(domain / "prompts")  # the folder does not exist
    assert all(resources.is_generic(role.prompt.path) for role in roles.values())

    (domain / "prompts").mkdir()
    shutil.copy(TRAVEL / "prompts" / "phrase.txt", domain / "prompts" / "phrase.txt")
    roles = build_roles(domain / "prompts")
    assert roles["phrase"].prompt.path == domain / "prompts" / "phrase.txt"
    assert all(resources.is_generic(roles[name].prompt.path) for name in roles if name != "phrase")

    travel = build_roles(TRAVEL / "prompts")
    # Travel has every prompt it reads; `update_importance` (SPEC Q32) is never called on it, as
    # it has no [importance] table.
    assert not any(
        resources.is_generic(role.prompt.path)
        for name, role in travel.items()
        if name != "update_importance"
    )
    assert resources.prompt_file(TRAVEL / "prompts", "styles.toml").parent == TRAVEL / "prompts"
    assert resources.is_generic(resources.prompt_file(domain / "prompts", "styles.toml"))


def test_prompts_are_read_on_first_use(tmp_path):
    domain = make_domain(tmp_path)
    (domain / "prompts").mkdir()
    (domain / "prompts" / "judge.txt").write_text("no sections here\n", encoding="utf-8")
    schema = load_schema(domain / "schema.toml")
    client = build_client({"provider": "mock"}, domain / "prompts", None)  # no error yet
    slot = schema.slot("cuisine")
    belief = Session(schema).belief
    _, record = LLMUpdater(client).update(belief, Question("cuisine"), slot.question, "pizza")
    assert record["scores"]["italian"] == 9
    read = {name for name, role in client.roles.items() if role.prompt._prompt is not None}
    assert read == {"update"}
    with pytest.raises(ValueError, match="### system"):
        client.call("judge", {"profile": "x", "item": "y", "utility": 0.5})


def test_travel_messages_are_unchanged(schema):
    """Every travel role renders exactly what its file rendered before Q24, so the cache keys
    stay the same: the wording placeholders are extra keys no travel prompt uses."""
    roles = build_roles(TRAVEL / "prompts")
    context = {
        "slot_description": "d", "values": "- a: A", "question": "q?", "answer": "a",
        "no_preference_note": "\nnote", "no_preference_rule": "\nrule", "template": "t?",
        "kind_rule": "- k", "profile": "- p", "backstory": "", "style_guide": "s", "topic": "t",
        "preference": "p", "age": "40", "avoid_words": "w", "item": "- i", "first": "- f",
        "second": "- s",
    }  # fmt: skip
    for name, role in roles.items():
        if name == "update_importance":  # never called on travel (SPEC Q32)
            continue
        old = load_prompt(TRAVEL / "prompts" / f"{name}.txt").render(context)
        assert role.prompt.render(context) == old
        assert "rule" not in rendered(old).split()


def test_wording_fills_the_generic_prompts(tmp_path):
    domain = make_domain(tmp_path)
    schema = load_schema(domain / "schema.toml")
    assert (schema.wording.user, schema.wording.agent, schema.wording.item) == (
        "diner", "restaurant guide", "restaurant"
    )  # fmt: skip
    client = build_client({"provider": "mock"}, domain / "prompts", None)
    slot = schema.slot("cuisine")
    belief = Session(schema).belief
    requests = []
    original = client.provider.complete
    client.provider.complete = lambda request: requests.append(request) or original(request)
    LLMUpdater(client).update(belief, Question("cuisine"), slot.question, "pizza")
    text = rendered(requests[-1].messages)
    assert "the diner's answer to the restaurant guide" in text
    assert 'Score "no_preference" high when the diner says' in text
    assert "Choosing a restaurant for dinner." in text
    assert "traveller" not in text

    price = schema.slot("price")
    LLMUpdater(client).update(belief, Question("price"), price.question, "cheap")
    assert "no_preference" not in rendered(requests[-1].messages)  # ordinal: no such value


def test_every_generic_role_renders_from_its_callers_context(tmp_path):
    domain = make_domain(tmp_path)
    schema = load_schema(domain / "schema.toml")
    roles = build_roles(domain / "prompts")
    slot = schema.slot("cuisine")
    contexts = {
        "update": {"slot_description": slot.description, "values": value_lines(slot),
                   "question": slot.question, "answer": "pizza", "no_preference_note": "",
                   "no_preference_rule": ""},
        "update_importance": {"slot_description": slot.description, "levels": "- minor: m",
                              "question": "How much?", "answer": "a must"},
        "phrase": {"template": slot.question, "slot_description": slot.description,
                   "kind_rule": "- k"},
        "simulate": {"profile": "- p", "backstory": "", "style_guide": "s",
                     "question": slot.question, "topic": "food"},
        "imagine": {"topic": "food", "preference": "Italian food", "question": slot.question},
        "backstory": {"age": "40", "style_guide": "s", "avoid_words": "pizza"},
        "plan": {"item": "- cuisine: Italian food"},
        "judge": {"profile": "- p", "item": "- i"},
        "pair": {"profile": "- p", "first": "- f", "second": "- s"},
    }  # fmt: skip
    assert set(contexts) == set(ROLE_NAMES)
    for name, context in contexts.items():
        text = rendered(roles[name].prompt.render(context))
        assert not PLACEHOLDER.findall(text), name
    judge = rendered(roles["judge"].prompt.render(contexts["judge"]))
    assert "- For price, a near miss is better than a far miss." in judge
    assert "cuisine, atmosphere, price" in rendered(
        roles["backstory"].prompt.render(contexts["backstory"])
    )


def test_wording_defaults_and_checks(tmp_path):
    domain = make_domain(tmp_path, data=False)
    edit_schema(domain, 'user = "diner"\n', "")
    edit_schema(domain, 'agent = "restaurant guide"\n', "")
    edit_schema(domain, 'item = "restaurant"\n', "")
    edit_schema(domain, 'description = "Choosing a restaurant for dinner."\n', "")
    schema = load_schema(domain / "schema.toml")
    assert (schema.wording.user, schema.wording.agent, schema.wording.item) == (
        "user", "assistant", "option"
    )  # fmt: skip
    roles = build_roles(domain / "prompts")
    text = rendered(roles["plan"].prompt.render({"item": "- i"}))
    assert "Helping the user choose the right option." in text
    # The generic prompts never put "a" before a noun from [wording] ("a assistant").
    for path in GENERIC.glob("*.txt"):
        assert not re.search(r"\ban? \$(user|agent|item)_noun", path.read_text("utf-8")), path

    edit_schema(domain, "[wording]\n", '[wording]\nshop = "x"\n')
    with pytest.raises(ValueError, match="wording"):
        load_schema(domain / "schema.toml")


def test_near_miss_rule_needs_an_ordinal_slot(tmp_path):
    from elicitor.llm.roles import prompt_constants

    schema = load_schema(TRAVEL / "schema.toml")
    assert prompt_constants(schema)["near_miss_rule"] == (
        "\n- For budget and trip length, a near miss is better than a far miss."
    )
    categorical = dataclasses.replace(
        schema, slots=tuple(s for s in schema.slots if s.kind == "categorical")
    )
    assert prompt_constants(categorical)["near_miss_rule"] == ""


# ---------------------------------------------------------------- fingerprint


def test_travel_fingerprint_is_unchanged(monkeypatch):
    """SPEC Q24: travel reads no packaged prompt; under 0.0.1 m5_full keeps its published
    fingerprint (results_summary/m5_full/results.md)."""
    for name in ("m1_no_llm", "m2_mock", "m3_mock", "m5_mock", "m5_full", "demo"):
        assert store.packaged_prompts(load_config(ROOT / "experiments" / f"{name}.toml")) == []
    monkeypatch.setattr(store, "__version__", "0.0.1")
    fp = store.fingerprint(load_config(ROOT / "experiments" / "m5_full.toml"), None)
    assert fp.startswith("1d7d03d877b0093a")


def test_fingerprint_hashes_the_packaged_prompts_a_run_reads(tmp_path, monkeypatch):
    domain = make_domain(tmp_path)
    generic = tmp_path / "generic"
    shutil.copytree(GENERIC, generic)
    monkeypatch.setattr(resources, "generic_prompts_dir", lambda: generic)
    config = load_config(experiment(tmp_path, domain))
    rule_only = dataclasses.replace(
        config, selectors=("max_entropy",), updaters=("rule",), extra_arms=(),
        simulator={"kind": "oracle"},
    )  # fmt: skip
    assert store.prompt_files_read(config) == [
        "imagine.txt", "phrase.txt", "simulate.txt", "styles.toml", "update.txt"
    ]  # fmt: skip
    assert store.prompt_files_read(rule_only) == []
    before = store.fingerprint(config, None), store.fingerprint(rule_only, None)

    def touch(name: str) -> None:
        with open(generic / name, "a", encoding="utf-8") as f:
            f.write("\n")

    touch("judge.txt")  # no run reads it
    assert (store.fingerprint(config, None), store.fingerprint(rule_only, None)) == before
    touch("update.txt")
    assert store.fingerprint(config, None) != before[0]
    assert store.fingerprint(rule_only, None) == before[1]

    # A prompt of the domain's own replaces the packaged one in the fingerprint.
    changed = store.fingerprint(config, None)
    (domain / "prompts").mkdir()
    shutil.copy(GENERIC / "update.txt", domain / "prompts" / "update.txt")
    own = store.fingerprint(config, None)
    assert own != changed
    touch("update.txt")
    assert store.fingerprint(config, None) == own


# ---------------------------------------------------------------- new-domain, check-domain


def test_new_domain_writes_a_schema_that_checks(tmp_path, capsys):
    folder = tmp_path / "data" / "dinner"
    assert main(["new-domain", str(folder)]) == 0
    assert [p.name for p in folder.iterdir()] == ["schema.toml"]
    assert "check-domain" in capsys.readouterr().out
    assert main(["new-domain", str(folder)]) == 2  # never overwrites

    schema = load_schema(folder / "schema.toml")
    assert schema.domain == "dinner"
    assert [s.kind for s in schema.slots] == ["categorical", "categorical", "ordinal"]

    report = check_domain(folder)
    assert report.ok and len(report.warnings) == 2  # personas and catalog not generated yet
    assert sum(n.startswith("turn ") for n in report.notes) == 3
    write_data(folder)
    assert check_data(folder) == []
    assert main(["check-domain", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "OK, 0 warning(s)" in out and "prompts from the domain: none" in out


def test_check_domain_on_travel():
    report = check_domain(TRAVEL)
    assert report.ok and report.warnings == []
    assert "prompts from the package: none" in report.notes


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"pasta", "pizza"]', '"pasta", "pizza", "sushi"]', "keyword 'sushi' belongs to 2 values"),
        ('"either way"', '"italian"', "keyword 'italian' belongs to 2 values"),
        ('question = "What kind of food are you in the mood for?"', 'question = " "', "empty"),
        ('kind = "categorical"\ndescription = "How', 'description = "How', "missing 'kind'"),
        ("catalog_size = 100", "catalog_size = 100\nsize = 3", "unknown keys ['size']"),
    ],
)
def test_check_domain_finds_errors(tmp_path, old, new, message):
    domain = make_domain(tmp_path)
    edit_schema(domain, old, new)
    report = check_domain(domain)
    assert not report.ok
    assert any(message in error for error in report.errors), report.errors
    assert main(["check-domain", str(domain)]) == 1


def test_check_domain_warnings(tmp_path):
    domain = make_domain(tmp_path)
    edit_schema(domain, '"quiet", "calm", "intimate"', '"quiet", "calm", "intimate", "pizza"')
    edit_schema(domain, 'description = "How the place should feel."\n', "")
    edit_schema(domain, "n_eval = 48", "n_eval = 44")
    report = check_domain(domain)
    assert report.ok
    text = "\n".join(report.warnings)
    assert "keyword 'pizza' is in several slots (atmosphere, cuisine)" in text
    assert "slot atmosphere: no description" in text
    assert "personas.jsonl is out of date" in text
    assert "catalog.jsonl" not in text  # n_eval does not change the catalog


def test_check_domain_reads_the_domains_own_prompts(tmp_path):
    domain = make_domain(tmp_path)
    prompts = domain / "prompts"
    prompts.mkdir()
    shutil.copy(GENERIC / "update.txt", prompts / "update.txt")
    (prompts / "pair.txt").write_text("### system\nonly a system part\n", encoding="utf-8")
    (prompts / "styles.toml").write_text('direct = "plain"\n', encoding="utf-8")
    report = check_domain(domain)
    assert "prompts from the domain: update.txt, pair.txt, styles.toml" in report.notes
    assert len(report.errors) == 2
    assert "pair.txt" in report.errors[0] and "### user" in report.errors[0]
    assert "styles.toml" in report.errors[1] and "indifferent" in report.errors[1]


def test_check_domain_without_a_schema(tmp_path):
    report = check_domain(tmp_path / "nothing")
    assert not report.ok and "new-domain" in report.errors[0]


# ---------------------------------------------------------------- own catalog


def write_csv(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_load_catalog_csv(tmp_path):
    schema = load_schema(make_domain(tmp_path, data=False) / "schema.toml")
    path = write_csv(
        tmp_path / "c.csv",
        ["id,cuisine,atmosphere,price", "r1,italian,quiet,low", "", "r2, mexican ,lively,high"],
    )
    items = load_catalog_csv(path, schema)
    assert items == [
        Item("r1", {"cuisine": "italian", "atmosphere": "quiet", "price": "low"}),
        Item("r2", {"cuisine": "mexican", "atmosphere": "lively", "price": "high"}),
    ]
    # Columns in any order; the item's attributes follow the schema's slot order.
    path = write_csv(tmp_path / "d.csv", ["price,id,atmosphere,cuisine", "mid,x,casual,japanese"])
    assert list(load_catalog_csv(path, schema)[0].attrs) == ["cuisine", "atmosphere", "price"]

    session = Session(schema, catalog=items, budget=1)
    session.next_question()
    session.observe("pizza, please")
    assert session.recommend(1)[0].item.id == "r1"


def test_load_catalog_csv_reports_every_bad_row(tmp_path):
    schema = load_schema(make_domain(tmp_path, data=False) / "schema.toml")
    path = write_csv(
        tmp_path / "c.csv",
        [
            "id,cuisine,atmosphere,price",
            "r1,italian,quiet,low",
            "r2,thai,quiet,low",
            "r1,italian,quiet,mid",
            ",italian,no_preference,low",
            "r4,italian,quiet",
        ],
    )
    with pytest.raises(ValueError) as exc:
        load_catalog_csv(path, schema)
    message = str(exc.value)
    assert "4 bad rows" in message
    assert "line 3: cuisine: 'thai' is not one of ['italian', 'japanese', 'mexican']" in message
    assert "line 4: id 'r1' already on line 2" in message
    assert "line 5: empty id; atmosphere: 'no_preference' is not one of" in message
    assert "line 6: 3 cells, the header has 4" in message

    bad_header = write_csv(tmp_path / "h.csv", ["id,cuisine,mood,price", "r1,italian,quiet,low"])
    with pytest.raises(ValueError, match=r"line 1: .*missing \['atmosphere'\]; unknown \['mood'\]"):
        load_catalog_csv(bad_header, schema)


def test_provided_catalog_is_left_alone(tmp_path):
    domain = make_domain(tmp_path, data=False)
    edit_schema(domain, "catalog_seed = 2\ncatalog_size = 100\n", "")
    edit_schema(domain, '# catalog = "provided"', 'catalog = "provided"')
    schema = load_schema(domain / "schema.toml")
    assert schema.catalog_source == "provided"
    csv_path = write_csv(tmp_path / "c.csv", ["id,cuisine,atmosphere,price", "a,italian,quiet,low"])
    save_catalog(domain / "catalog.jsonl", load_catalog_csv(csv_path, schema))
    hand_written = (domain / "catalog.jsonl").read_bytes()
    assert [p.name for p in write_data(domain)] == ["personas.jsonl"]
    assert (domain / "catalog.jsonl").read_bytes() == hand_written
    assert check_data(domain) == []
    assert check_domain(domain).ok

    save_catalog(domain / "catalog.jsonl", [Item("a", {"cuisine": "thai"})])
    errors = check_domain(domain).errors
    assert len(errors) == 1 and errors[0].startswith("catalog.jsonl, item 1: cuisine: 'thai'")
    assert "no value for slot 'atmosphere'; no value for slot 'price'" in errors[0]

    edit_schema(domain, 'catalog = "provided"', 'catalog = "bought"')
    with pytest.raises(ValueError, match="catalog must be"):
        load_schema(domain / "schema.toml")


def test_generated_catalog_needs_its_data_keys(tmp_path):
    domain = make_domain(tmp_path, data=False)
    edit_schema(domain, "catalog_size = 100\n", "")
    with pytest.raises(ValueError, match="needs catalog_size"):
        write_data(domain)


# ---------------------------------------------------------------- end to end


def test_mock_run_analyze_and_demo_on_a_schema_only_domain(tmp_path, monkeypatch, capsys):
    """SPEC M11: a domain with only a schema.toml runs every LLM path on the mock backend."""
    domain = tmp_path / "data" / "dinner"
    assert main(["new-domain", str(domain)]) == 0
    assert main(["make-data", str(domain)]) == 0
    assert sorted(p.name for p in domain.iterdir()) == [
        "catalog.jsonl", "personas.jsonl", "schema.toml"
    ]  # fmt: skip
    path = experiment(tmp_path, domain)
    out = tmp_path / "results" / "custom"
    assert main(["run", str(path), "--out", str(out), "--max-personas", "4"]) == 0
    stats = json.loads((out / "llm_stats.json").read_text(encoding="utf-8"))["roles"]
    assert set(stats) == {"update", "phrase", "simulate", "imagine"}
    for role in stats.values():
        assert role["parse_failures"] == 0 and role["failed_calls"] == 0
    episodes = load_episodes(out)
    assert len(episodes) == 5 * 2 * 4  # arms x budgets x personas
    assert check_health(out).ok
    state = json.loads((out / "run_state.json").read_text(encoding="utf-8"))
    assert state["fingerprint"] == store.fingerprint(load_config(path), 4)

    assert main(["analyze", str(out), "--no-figures"]) == 0
    assert (out / "analysis" / "results.md").exists()

    answers = iter(["pizza", "somewhere lively", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    capsys.readouterr()
    assert main(["demo", str(path), "--updater", "llm", "--phraser", "llm", "--budget", "3"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("Choosing a restaurant for dinner.")
    assert "Top recommendations" in text and "cuisine=" in text


def load_episodes(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "episodes.jsonl").read_text("utf-8").splitlines()]


def test_packaged_resources_and_travel_catalog_untouched():
    assert resources.generic_prompts_dir() == GENERIC.resolve()
    assert load_catalog(TRAVEL / "catalog.jsonl")  # still the generated catalog
    assert load_schema(TRAVEL / "schema.toml").catalog_source == "generated"
