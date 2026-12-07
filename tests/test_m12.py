"""M12: travel's calibration answers read by its own and the generic `update` prompt (SPEC Q26)."""

import dataclasses
import hashlib
import json
import shutil
import threading

import pytest

from elicitor import resources
from elicitor.calibration import (
    GENERIC,
    calibrate,
    compare_runs,
    difference,
    format_comparison,
)
from elicitor.cli import main
from elicitor.experiments.config import load_config
from elicitor.llm import client as client_module
from elicitor.llm.client import LLMClient
from elicitor.llm.providers import MockProvider
from elicitor.llm.roles import ROLE_NAMES, build_roles
from tests.conftest import ROOT, TRAVEL
from tests.test_llm_layer import update_context

PROMPTS = TRAVEL / "prompts"
M5_MOCK = ROOT / "experiments" / "m5_mock.toml"
M5_SMOKE = ROOT / "experiments" / "m5_smoke.toml"
M3_EIG = ROOT / "experiments" / "m3_eig.toml"
M12_OLLAMA = ROOT / "experiments" / "m12_ollama.toml"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- roles


def test_generic_roles_read_the_package_prompt_and_the_others_stay(schema):
    own = build_roles(PROMPTS)
    mixed = build_roles(PROMPTS, generic={"update"})
    assert mixed["update"].prompt.path == resources.generic_prompts_dir() / "update.txt"
    for name in ROLE_NAMES:
        if name == "update_importance":  # travel has no file of its own (SPEC Q32)
            assert mixed[name].prompt.path == own[name].prompt.path
            assert resources.is_generic(own[name].prompt.path)
        elif name != "update":
            assert mixed[name].prompt.path == own[name].prompt.path == PROMPTS / f"{name}.txt"
    context = {**update_context(schema), "no_preference_rule": ""}
    travel = own["update"].prompt.render(context)
    generic = mixed["update"].prompt.render(context)
    # Travel's schema has no [wording]: the default nouns and travel's description.
    assert "traveller's answer to a travel agent" in travel[0]["content"]
    assert "the user's answer to the assistant" in generic[0]["content"]
    assert "The conversation is about: Planning a holiday trip" in generic[0]["content"]
    # The question, the values and the answer reach both prompts alike.
    for part in (context["question"], context["answer"], context["values"]):
        assert part in travel[1]["content"] and part in generic[1]["content"]


def test_generic_roles_reject_unknown_names():
    with pytest.raises(ValueError, match="unknown roles"):
        build_roles(PROMPTS, generic={"updates"})


def test_a_sibling_shares_provider_cache_and_models_but_not_statistics(tmp_path, schema):
    from elicitor.llm.cache import ReplyCache

    models = {"agent": "m", "user": "m"}
    parent = LLMClient(build_roles(PROMPTS), MockProvider(), models, ReplyCache(tmp_path / "c"))
    child = parent.sibling(build_roles(PROMPTS, generic={"update"}))
    assert child.provider is parent.provider and child.cache is parent.cache
    assert child.models == parent.models
    context = {**update_context(schema), "no_preference_rule": ""}
    parent.call("update", context)
    child.call("update", context)
    child.call("update", context)  # the generic prompt's own cache entry
    assert parent.stats["update"].calls == 1 and parent.stats["update"].cache_hits == 0
    assert child.stats["update"].calls == 2 and child.stats["update"].cache_hits == 1
    parent.close()


# ---------------------------------------------------------------- calibration


class Recording(MockProvider):
    """The mock, logging the role and the system message of every request, in order."""

    def __init__(self):
        self.log = []
        self._lock = threading.Lock()

    def complete(self, request):
        with self._lock:
            self.log.append((request.role.name, request.messages[0]["content"]))
        return super().complete(request)


@pytest.fixture
def recording(monkeypatch):
    provider = Recording()
    monkeypatch.setattr(client_module, "make_provider", lambda name, **params: provider)
    return provider


def test_generic_calibration_reads_the_same_answers_with_both_prompts(tmp_path, recording):
    result = calibrate(load_config(M5_MOCK), tmp_path, workers=4, resamples=200, generic=True)
    assert set(result["rho"]) == {"rule", "llm", GENERIC}
    rows = [json.loads(line) for line in (tmp_path / "answers.jsonl").read_text("utf-8").split("\n")
            if line]  # fmt: skip
    assert len(rows) == result["answers"] == 540
    # The mock scores from the answer, not the prompt, so the two LLM readers agree everywhere.
    assert all(r["correct"]["llm"] == r["correct"][GENERIC] for r in rows)
    assert result["rho"]["llm"] == result["rho"][GENERIC]
    for d in result["generic_minus_llm"].values():
        assert d == {"difference": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    # Each reader sent its own prompt: the generic one is not a cache hit on travel's.
    systems = {}
    for role, system in recording.log:
        systems.setdefault(role, set()).add(system.split("\n")[0])
    assert any("traveller's answer to a travel agent" in s for s in systems["update"])
    assert any("the user's answer to the assistant" in s for s in systems["update"])
    main_update = result["llm"]["roles"]["update"]
    generic_update = result[GENERIC]["roles"]["update"]
    assert main_update["calls"] == generic_update["calls"] == 540
    assert generic_update["attempts"] == main_update["attempts"] > 0
    assert set(result[GENERIC]["roles"]) == {"update"}  # the simulator counts once, in "llm"
    assert result["llm"]["roles"]["simulate"]["calls"] == 540
    assert result["prompts"] == {
        "llm": {"file": "travel:prompts/update.txt", "sha256": sha(PROMPTS / "update.txt")},
        GENERIC: {
            "file": "package:prompts/update.txt",
            "sha256": sha(resources.generic_prompts_dir() / "update.txt"),
        },
    }


def test_calibration_asks_every_question_before_reading_any_answer(tmp_path, recording):
    calibrate(load_config(M5_MOCK), tmp_path, workers=4, resamples=50, generic=True)
    roles = [role for role, _ in recording.log]
    first_update = roles.index("update")
    assert set(roles[:first_update]) == {"simulate"}
    assert "simulate" not in roles[first_update:]


def test_without_generic_calibration_writes_what_it_did(tmp_path):
    result = calibrate(load_config(M5_MOCK), tmp_path, workers=4, resamples=50)
    assert list(result) == [
        "name", "simulator", "models", "personas", "answers", "leak_rate", "rho", "llm"
    ]  # fmt: skip
    first = json.loads((tmp_path / "answers.jsonl").read_text("utf-8").split("\n")[0])
    assert set(first["correct"]) == {"rule", "llm"}


def test_generic_calibration_needs_an_llm(tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["calibrate", str(M3_EIG), "--generic", "--out", str(out)]) == 2
    assert "--generic needs an [llm] table" in capsys.readouterr().err
    assert not out.exists()


def test_the_cli_prints_the_paired_difference(tmp_path, capsys):
    args = ["calibrate", str(M5_MOCK), "--generic", "--workers", "4", "--out", str(tmp_path)]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "llm_generic - llm, the same answers (paired):" in out
    assert "llm_generic reads package:prompts/update.txt" in out


def test_the_paired_difference_resamples_personas_together():
    rows = []
    for p in range(6):
        for i in range(4):
            rows.append({
                "persona": f"p{p}", "question": {"kind": "yesno"}, "outcomes": 2,
                "correct": {"a": 1.0, "b": 1.0 if i < 3 or p % 2 else 0.0},
            })  # fmt: skip
    d = difference(rows, "a", "b", "yesno", resamples=300)
    # a reads every answer right (rho 1); b misses one in four for half the personas.
    assert d["difference"] == pytest.approx(-0.25)
    assert d["ci_low"] <= d["difference"] <= d["ci_high"] <= 0


# ---------------------------------------------------------------- the M12 files


def test_the_m12_job_runs_the_m5_calibration_file():
    """The acceptance job reads the file of the published measurement (SPEC Q26)."""
    job = (ROOT / "cluster" / "m12_generic.sbatch").read_text(encoding="utf-8")
    assert 'CONFIG="${1:-experiments/m5_smoke.toml}"' in job
    assert "calibrate" in job and "--generic" in job
    assert "#SBATCH --gpus=1" in job
    smoke = load_config(M5_SMOKE)
    assert smoke.seed == 7000 and smoke.simulator == {"kind": "llm"}
    assert smoke.llm["models"] == {"agent": "qwen3:32b", "user": "llama3.3:latest"}


def test_the_local_sanity_file_asks_the_same_questions():
    local, smoke = load_config(M12_OLLAMA), load_config(M5_SMOKE)
    for field in ("domain", "seed", "simulator"):
        assert getattr(local, field) == getattr(smoke, field)
    assert local.updater_params.get("llm") == smoke.updater_params.get("llm")
    assert local.llm["provider"] == "ollama"


# ---------------------------------------------------------------- exploratory: Qwen4


M12_QWEN4 = ROOT / "experiments" / "m12_qwen4.toml"


def test_the_qwen4_file_is_m5_smoke_with_another_agent_model():
    qwen4, smoke = load_config(M12_QWEN4), load_config(M5_SMOKE)
    assert qwen4.llm["models"] == {"agent": "qwen4:35b-a3b", "user": "llama3.3:latest"}
    llm = {**qwen4.llm, "models": smoke.llm["models"]}
    same = dataclasses.replace(qwen4, name=smoke.name, llm=llm, source=smoke.source)
    assert same == smoke


def test_a_second_model_reads_the_same_answers_from_the_first_runs_cache(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    config = load_config(M5_MOCK)
    calibrate(config, first, workers=4, resamples=100, generic=True)
    second.mkdir()
    shutil.copy(first / "llm_cache.sqlite", second / "llm_cache.sqlite")
    other = dataclasses.replace(
        config, llm={**config.llm, "models": {"agent": "mock-b", "user": "mock"}}
    )
    result = calibrate(other, second, workers=4, resamples=100, generic=True)
    assert result["llm"]["roles"]["simulate"]["attempts"] == 0  # every answer from the cache
    assert result["llm"]["roles"]["update"]["attempts"] > 0  # read anew by the other model
    assert result[GENERIC]["roles"]["update"]["attempts"] > 0

    comparison = compare_runs(first, second, resamples=100)
    assert comparison["same_answers"] and comparison["simulator_requests_in_other"] == 0
    assert set(comparison["readers"]) == {"llm", GENERIC}
    for entry in comparison["readers"].values():
        assert entry["rho_base"] == entry["rho_other"]  # the mock ignores the model name
        for d in entry["other_minus_base"].values():
            assert d == {"difference": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        assert entry["update_other"]["parse_failure_rate"] == 0.0
        assert entry["update_other"]["seconds_per_request"] is not None
    text = format_comparison(comparison)
    assert "mock (base) and mock-b (other)" in text and "the same answers: yes" in text


def test_the_comparison_is_not_paired_when_the_answers_differ(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    config = load_config(M5_MOCK)
    calibrate(config, first, workers=4, resamples=50, generic=True)
    shutil.copytree(first, second)
    rows = (second / "answers.jsonl").read_text("utf-8").splitlines()
    row = json.loads(rows[0])
    row["answer"] += " Or not."
    (second / "answers.jsonl").write_text(
        "\n".join([json.dumps(row), *rows[1:]]) + "\n", encoding="utf-8"
    )
    comparison = compare_runs(first, second, resamples=50)
    assert not comparison["same_answers"]
    assert all("other_minus_base" not in e for e in comparison["readers"].values())
    assert "NO, no paired difference" in format_comparison(comparison)


def test_no_job_pipes_data_into_a_program_read_from_standard_input():
    # `cmd | python - <<'PY'` gives standard input to the here-document, so the program reads
    # nothing from cmd: the first Qwen4 attempt stopped on that (SPEC M12 row).
    for script in sorted((ROOT / "cluster").glob("*.sh")) + sorted(
        (ROOT / "cluster").glob("*.sbatch")
    ):
        for number, line in enumerate(script.read_text(encoding="utf-8").splitlines(), 1):
            if "<<" in line and "python -" in line:
                assert "| python" not in line, f"{script.name}:{number}"


def test_the_qwen4_job_checks_before_it_reads():
    job = (ROOT / "cluster" / "m12_qwen4.sbatch").read_text(encoding="utf-8")
    assert 'CONFIG="${1:-experiments/m12_qwen4.toml}"' in job
    assert 'base="results/m12_generic"' in job and 'min_version="0.40.21"' in job
    assert "#SBATCH --gpus=1" in job and "--generic" in job
    # The preflight comes before the calibration; the acceptance job's cache is copied first.
    assert job.index("think_probe") < job.index("elicitor calibrate")
    assert job.index('cp "$base/llm_cache.sqlite"') < job.index("elicitor calibrate")
    # Served from a copy on the node's own disk, with llama-server held to the job's cores.
    assert 'cp -r "$QWEN4_MODELS" "$models"' in job and 'OLLAMA_MODELS="$models"' in job
    assert job.index('cp -r "$QWEN4_MODELS"') < job.index("ollama serve")
    assert job.index("trap ") < job.index('cp -r "$QWEN4_MODELS"')  # the copy is always removed
    assert 'LLAMA_ARG_THREADS="${SLURM_CPUS_PER_TASK:-8}"' in job
