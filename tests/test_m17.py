"""M17: the cluster job of the full laptop run (SPEC M17). The experiment file is frozen in M16
(tests/test_m16.py checks its grid); this checks that the job runs that file the way the smoke
job ran its own."""

from __future__ import annotations

import pytest

from elicitor import __version__
from elicitor.belief import Belief
from elicitor.experiments.config import load_config
from elicitor.llm import build_client
from elicitor.questions import IMPORTANCE, Question
from elicitor.schema import load_schema
from elicitor.selectors import selector_params
from elicitor.selectors.eig_mc import MCEIGSelector
from elicitor.session import Session
from tests.conftest import ROOT

JOB = ROOT / "cluster" / "m17_full.sbatch"
PHONE = ROOT / "tests" / "data" / "phone"


def test_the_full_job_runs_the_frozen_file_on_four_gpus_for_twelve_hours():
    job = JOB.read_text(encoding="utf-8")
    assert 'CONFIG="${1:-experiments/m17_full.toml}"' in job
    assert "#SBATCH --gpus=4" in job and "#SBATCH --time=12:00:00" in job
    assert "export AGENT_GPUS=2 USER_GPUS=2" in job and "export REQUIRE_GPU=1" in job
    assert JOB.read_bytes().count(b"\r") == 0


def test_the_full_job_serves_qwen4_as_the_smoke_job_did():
    job = JOB.read_text(encoding="utf-8")
    assert 'min_version="0.40.21"' in job
    assert 'export AGENT_OLLAMA="${QWEN4_OLLAMA_DIR:+$QWEN4_OLLAMA_DIR/}ollama"' in job
    # Qwen4 is copied to the node's own disk before the servers start, and always removed.
    assert job.index("trap ") < job.index('cp -r "$QWEN4_MODELS" "$AGENT_MODELS_DIR"')
    assert job.index('cp -r "$QWEN4_MODELS"') < job.index("source cluster/serve_models.sh")
    assert "SERVER_THREADS=" in job


def test_the_full_job_checks_the_frozen_inputs_before_it_runs_and_never_writes_them():
    job = JOB.read_text(encoding="utf-8")
    run = job.index('elicitor run "$CONFIG"')
    for check in ("make-data data/laptop --check", "backstories.jsonl", '__version__ == "0.2.0"'):
        assert job.index(check) < run, check
    assert "make-backstories" not in job and "--fresh" not in job  # resumes, never rewrites
    assert job.index("elicitor health") > run
    assert "--publish" not in job  # published on the laptop from the copy brought back
    assert "--exclude=llm_cache.sqlite" in job


def test_the_frozen_file_is_the_one_the_job_runs():
    config = load_config(ROOT / "experiments" / "m17_full.toml")
    assert __version__ == "0.2.0"
    assert config.name == "m17_full" and config.domain == "laptop" and config.split == "eval"
    assert len(config.arms) == 11 and config.replicates == 5
    assert config.llm["models"] == {"agent": "qwen4:35b-a3b", "user": "llama3.3:latest"}


# ---------------------------------------------------------------- eig_mc's reader (SPEC Q39)


def test_eig_mc_takes_volunteered_from_the_llm_updater():
    assert selector_params("eig_mc", {"shortlist": 5}, {"volunteered": False}) == {
        "shortlist": 5,
        "volunteered": False,
    }
    assert selector_params("eig_mc", {}, {}) == {"volunteered": True}  # the default, as before
    assert selector_params("eig", {"rho": 0.9}, {"volunteered": False}) == {"rho": 0.9}
    with pytest.raises(ValueError, match="updater.llm"):
        selector_params("eig_mc", {"volunteered": False}, {})


def test_eig_mc_without_volunteered_reads_no_level_from_a_value_answer(tmp_path):
    phone = load_schema(PHONE / "schema.toml")
    belief = Belief.prior(phone)
    for volunteered, roles in ((True, {"update", "update_importance"}), (False, {"update"})):
        cache = tmp_path / f"cache-{volunteered}.sqlite"  # every request reaches the provider
        client = build_client({"provider": "mock"}, PHONE / "prompts", cache)
        try:
            mc = MCEIGSelector(client, seed=0, volunteered=volunteered)
            assert mc.reader.volunteered is volunteered
            sent: list = []
            original = client.provider.complete
            client.provider.complete = lambda r, o=original, s=sent: s.append(r) or o(r)
            mc.estimate(belief, Question("use"))
            assert {r.role.name for r in sent} - {"imagine"} == roles
            # An importance question is still read for its level, whatever the setting.
            sent.clear()
            assert mc.estimate(belief, Question("use", IMPORTANCE)) > 0
            assert "update_importance" in {r.role.name for r in sent}
        finally:
            client.close()


def test_the_runner_and_the_session_give_eig_mc_the_llm_updaters_setting(tmp_path):
    config = load_config(ROOT / "experiments" / "m17_full.toml")
    assert config.updater_params["llm"]["volunteered"] is False
    assert "volunteered" not in config.selector_params["eig_mc"]
    client = build_client({"provider": "mock"}, PHONE / "prompts", tmp_path / "cache.sqlite")
    try:
        phone = load_schema(PHONE / "schema.toml")
        for updater, params, expected in (
            ("llm", {"volunteered": False}, False),
            ("llm", {}, True),
            ("rule", {"rho": 0.7}, True),
        ):
            session = Session(
                phone, selector="eig_mc", updater=updater, client=client, updater_params=params
            )
            assert session.selector.reader.volunteered is expected
    finally:
        client.close()
