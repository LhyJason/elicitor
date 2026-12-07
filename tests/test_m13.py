"""M13 (SPEC Q27): the question table of `analyze` and the post-hoc `explain-mc` analysis."""

import csv
import dataclasses
import json
import sqlite3

import pytest

from elicitor.analysis.explain_mc import (
    ARM_A,
    ARM_B,
    _replay,
    explain,
    load_setting,
    rebuild_beliefs,
    swap_table,
)
from elicitor.analysis.report import RefusedToPublish, analyze, load_run, question_table
from elicitor.cli import main
from elicitor.experiments.config import Arm, load_config, parse_config
from elicitor.experiments.runner import run_experiment
from tests.conftest import ROOT

M3_EIG = ROOT / "experiments" / "m3_eig.toml"
M5_MOCK = ROOT / "experiments" / "m5_mock.toml"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def mc_run(tmp_path_factory):
    """A small mock run with the two arms of Q27 and a rule arm, at K = 5."""
    out = tmp_path_factory.mktemp("mc_run")
    config = dataclasses.replace(
        load_config(M5_MOCK),
        budgets=(5,),
        selectors=("eig",),
        updaters=("rule", "llm"),
        extra_arms=(Arm.parse(ARM_A),),
        arm_budgets={},
    )
    run_experiment(config, out, max_personas=4)
    return out


@pytest.fixture(scope="module")
def oracle_run(tmp_path_factory):
    """`eig` and `fixed` with the rule updater, answered by the oracle (ρ as the selectors')."""
    out = tmp_path_factory.mktemp("oracle_run")
    config = dataclasses.replace(
        load_config(M3_EIG), budgets=(5,), replicates=2, selectors=("eig", "fixed")
    )
    run_experiment(config, out, max_personas=4)
    return out


# ---------------------------------------------------------------- analyze: questions.csv


def test_question_table_counts_every_turn(mc_run):
    run = load_run(mc_run)
    rows = question_table(run)
    for arm in run.arms:
        mine = [r for r in rows if r["arm"] == arm]
        episodes = [e for e in run.episodes if e["arm"] == arm]
        assert sum(r["episodes_asking"] for r in mine) == sum(len(e["turns"]) for e in episodes)
        assert {r["episodes"] for r in mine} == {len(episodes)}
        for turn in {r["turn"] for r in mine}:
            share = sum(r["share"] for r in mine if r["turn"] == turn)
            assert share == pytest.approx(
                sum(len(e["turns"]) >= turn for e in episodes) / len(episodes)
            )


def test_analyze_only_adds_the_question_table(mc_run, tmp_path, monkeypatch):
    import elicitor.analysis.report as report

    analyze(mc_run, out=tmp_path / "new", make_figures=False)
    monkeypatch.setattr(report, "question_table", lambda run: [])
    analyze(mc_run, out=tmp_path / "old", make_figures=False)
    new = sorted(p.name for p in (tmp_path / "new").iterdir())
    old = sorted(p.name for p in (tmp_path / "old").iterdir())
    assert set(new) == set(old)
    for name in old:
        if name != "questions.csv":
            assert (tmp_path / "new" / name).read_bytes() == (tmp_path / "old" / name).read_bytes()
    assert "questions.csv" not in (tmp_path / "new" / "results.md").read_text(encoding="utf-8")
    header = (tmp_path / "new" / "questions.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == "arm,budget,turn,slot,kind,episodes_asking,episodes,share"


# ---------------------------------------------------------------- the setting and beliefs


def test_parse_config_reads_text_as_if_at_a_path(tmp_path):
    text = M5_MOCK.read_text(encoding="utf-8")
    config = parse_config(text, ROOT / "experiments" / "anything.toml")
    assert config == load_config(M5_MOCK)
    assert config.data_dir == (ROOT / "data").resolve()


@pytest.mark.parametrize("arm", [ARM_A, "sel=eig,upd=rule,phr=tpl"])
def test_beliefs_are_rebuilt_from_the_readings(mc_run, arm):
    run = load_run(mc_run)
    setting = load_setting(run, ROOT)
    updater = Arm.parse(arm).updater
    params = setting.config.updater_params.get(updater, {})
    for e in [e for e in run.episodes if e["arm"] == arm]:
        beliefs = rebuild_beliefs(setting.schema, e, updater, params)
        assert len(beliefs) == len(e["turns"]) + 1


def test_a_belief_that_does_not_match_is_an_error(mc_run):
    run = load_run(mc_run)
    setting = load_setting(run, ROOT)
    episode = json.loads(json.dumps(next(e for e in run.episodes if e["arm"] == ARM_A)))
    stored = episode["turns"][1]["belief"]
    slot = next(iter(stored))
    value = next(iter(stored[slot]))
    stored[slot][value] += 0.01
    with pytest.raises(ValueError, match="rebuilt belief"):
        rebuild_beliefs(setting.schema, episode, "llm", {})


# ---------------------------------------------------------------- explain-mc


def test_explain_writes_every_table_and_matches_the_run(mc_run):
    written = explain(mc_run, root=ROOT, resamples=200)
    names = {p.name for p in written}
    assert names == {
        "slots.csv", "violations.csv", "kinds.csv", "mc_scores.csv", "mc_gap.csv", "swaps.csv",
        "reading.csv", "replay.csv", "summary.md",
    }  # fmt: skip
    out = mc_run / "analysis" / "explain_mc"
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Turns of A rescored: 20;" in summary  # 4 personas x 5 turns
    assert "differs from the recorded question in 0" in summary
    assert "without a cached reply: 0" in summary

    scores = read_csv(out / "mc_scores.csv")
    turns = {(r["persona"], r["turn"]) for r in scores}
    assert len(turns) == 20
    for key in turns:
        rows = [r for r in scores if (r["persona"], r["turn"]) == key]
        assert sum(int(r["chosen"]) for r in rows) == 1
        assert [r for r in rows if r["chosen"] == "1"] == [r for r in rows if r["asked"] == "1"]
        assert [int(r["rank"]) for r in rows] == list(range(1, len(rows) + 1))

    gap = read_csv(out / "mc_gap.csv")
    assert sum(int(r["chosen"]) for r in gap) == 20
    assert sum(int(r["shortlisted"]) for r in gap) == len(scores)

    # The recorded mode repeats the run's own final metrics.
    run = load_run(mc_run)
    replay = read_csv(out / "replay.csv")
    recorded = {r["metric"]: r for r in replay if r["mode"] == "recorded"}
    for arm, column in ((ARM_A, "mean_a"), (ARM_B, "mean_b")):
        finals = [e["final_metrics"]["mass_on_truth"] for e in run.episodes if e["arm"] == arm]
        expected = sum(finals) / len(finals)
        assert float(recorded["mass_on_truth"][column]) == pytest.approx(expected, abs=1e-5)
    assert {r["mode"] for r in replay} == {"recorded", "analytic", "rule_reader"}

    slots = read_csv(out / "slots.csv")
    for r in slots:
        by_turn = [float(r[f"asked_by_{t}"]) for t in range(1, 6)]
        assert by_turn == sorted(by_turn)
    violations = read_csv(out / "violations.csv")
    for arm in run.arms:
        rows = [r for r in violations if r["arm"] == arm]
        assert sum(int(r["episodes"]) for r in rows) == 4
    # The Monte Carlo estimate belongs to arm A only, never to B's turns at the same place.
    reading = read_csv(out / "reading.csv")
    assert {r["estimate"] for r in reading if r["arm"] == ARM_B} == {"nan"}
    assert all(r["estimate"] != "nan" for r in reading if r["arm"] == ARM_A)
    kinds = read_csv(out / "kinds.csv")
    for r in kinds:
        if r["turn"] == "all":
            assert sum(float(r[k]) for k in ("open", "choice", "yesno")) == pytest.approx(1)


def test_missing_cache_entries_are_counted_not_requested(mc_run, tmp_path):
    copy = tmp_path / "run"
    copy.mkdir()
    for path in mc_run.iterdir():
        if path.is_file():
            (copy / path.name).write_bytes(path.read_bytes())
    (copy / "cells").mkdir()
    for path in (mc_run / "cells").iterdir():
        (copy / "cells" / path.name).write_bytes(path.read_bytes())
    with sqlite3.connect(copy / "llm_cache.sqlite") as db:
        removed = db.execute("DELETE FROM replies WHERE role = 'imagine'").rowcount
    assert removed > 0
    explain(copy, out=tmp_path / "out", root=ROOT, resamples=50)
    summary = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "without a cached reply: 0" not in summary


def test_without_a_cache_the_monte_carlo_tables_are_skipped(oracle_run, tmp_path):
    written = explain(
        oracle_run,
        out=tmp_path,
        arm_a="sel=eig,upd=rule,phr=tpl",
        arm_b="sel=fixed,upd=rule,phr=tpl",
        root=ROOT,
        resamples=50,
    )
    assert "mc_scores.csv" not in {p.name for p in written}
    assert "not computed" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_analytic_replay_of_an_oracle_run_repeats_it(oracle_run):
    """Under the oracle with the selectors' ρ and the rule updater with the same ρ, replaying an
    episode's questions gives back its final metrics exactly (common random numbers, §11)."""
    run = load_run(oracle_run)
    setting = load_setting(run, ROOT)
    rho = setting.config.selector_params["eig"]["rho"]
    rule_rho = setting.config.updater_params["rule"]["rho"]
    assert setting.config.simulator["rho"] == rho == rule_rho
    for e in run.episodes:
        final = _replay(setting, e, "analytic", rho, rule_rho)
        for metric in ("mass_on_truth", "violations", "regret"):
            assert final[metric] == pytest.approx(e["final_metrics"][metric], abs=1e-6)
        again = _replay(setting, e, "rule_reader", rho, rule_rho)
        truth_mass = e["final_metrics"]["mass_on_truth"]
        assert again["mass_on_truth"] == pytest.approx(truth_mass, abs=1e-6)


def test_swap_table_counts_overturned_choices():
    def row(turn, rank, slot, chosen):
        return {"persona": "p", "replicate": 0, "turn": turn, "rank": rank, "slot": slot,
                "kind": "open", "chosen": chosen}  # fmt: skip

    scores = [
        row(1, 1, "budget", 1), row(1, 2, "pace", 0),
        row(2, 1, "pace", 0), row(2, 2, "trip_length", 1),
        row(3, 1, "pace", 0), row(3, 2, "trip_length", 1),
    ]  # fmt: skip
    (swap,) = swap_table(scores)
    assert (swap["analytic_slot"], swap["chosen_slot"], swap["turns"]) == (
        "pace", "trip_length", 2,
    )  # fmt: skip
    assert swap["share_of_turns"] == pytest.approx(2 / 3)


def test_explain_refuses_committed_paths_for_a_mock_run(mc_run, tmp_path):
    with pytest.raises(RefusedToPublish):
        explain(mc_run, out=tmp_path / "results_summary" / "x", root=ROOT)
    assert not (tmp_path / "results_summary").exists()


def test_cli_explain_mc(mc_run, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert main(["explain-mc", str(mc_run), "--out", str(tmp_path)]) == 0
    assert "replay.csv" in capsys.readouterr().out
    assert main(["explain-mc", str(mc_run), "--budget", "3"]) == 2
    assert "no finished episodes" in capsys.readouterr().err


def test_the_fallback_rerun_keeps_every_setting_of_the_full_run():
    full = load_config(ROOT / "experiments" / "m5_full.toml")
    rerun = load_config(ROOT / "experiments" / "m13_rerun.toml")
    assert [a.name for a in rerun.arms] == [ARM_B, ARM_A] and rerun.budgets == (5,)
    for name in ("domain", "split", "seed", "replicates", "tau", "simulator", "llm"):
        assert getattr(rerun, name) == getattr(full, name), name
    for selector in ("eig", "eig_mc"):
        assert rerun.selector_params[selector] == full.selector_params[selector]
    assert rerun.updater_params == full.updater_params
    job = (ROOT / "cluster" / "m13_rerun.sbatch").read_text(encoding="utf-8")
    assert "experiments/m13_rerun.toml" in job and "elicitor explain-mc" in job
