"""Tests for the shared command line (``experiment.commands``).

A fake config and a fake shard function, so these exercise the CLI itself.
The multi-worker sweep is the exception: it writes a real ``run.py`` and
invokes it, because spawning workers and handing them the plan is the part that
only happens across processes.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pickle
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

import experiment as experiment_package
from experiment import chain
from experiment.commands import _split_cluster_flags, parse_overrides, run
from experiment.design import Component, Experiment, SlurmResources
from experiment.plan import Phase, Shard, plan_experiment
from experiment.results import (
    ResultWriter,
    _part_path,
    completed,
    load_metric,
    load_runs,
    stored_runs,
)

PACKAGE_ROOT = Path(experiment_package.__file__).resolve().parents[1]


@dataclasses.dataclass(frozen=True)
class Cfg:
    LR: float = 1e-3
    NAME: str = "dqn"


def process(configs, seeds, record):
    return [{"reward": (np.arange(2), np.arange(2.0) + seed)} for seed in seeds]


def refuse(configs, seeds, record):
    raise AssertionError("nothing should have been computed")


def recompute(configs, seeds, record):
    return [{"reward": (np.arange(2), np.full(2, -1.0))} for _ in seeds]


def rewards(experiment, component):
    run_ids = load_runs(experiment, component).sort("seed")["run_id"].to_list()
    loaded = load_metric(experiment, component, "reward", run_ids)
    return [values.tolist() for _, values in loaded]


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    return Experiment(
        name="toy",
        results_dir=tmp_path,
        components=[
            Component(
                name="a", config=Cfg(), sweep={"LR": [1.0, 2.0]},
                seeds=[0, 1, 2], shard_size=2,
            ),
            Component(name="b", config=Cfg(NAME="ddqn"), seeds=[0, 1], shard_size=1),
        ],
    )


@pytest.fixture
def single_component(tmp_path) -> Experiment:
    return Experiment(
        name="solo",
        results_dir=tmp_path,
        components=[Component(name="only", config=Cfg(), seeds=[0, 1])],
    )


# --- assignments ------------------------------------------------------------


def test_assignments_split_on_the_first_equals():
    assert parse_overrides(["A.B=x=y"]) == {"A.B": "x=y"}


def test_a_repeated_path_keeps_the_last_value():
    assert parse_overrides(["A=1", "A=2"]) == {"A": "2"}


@pytest.mark.parametrize("bad", ["nope", "=5"])
def test_a_malformed_assignment_is_rejected(bad):
    with pytest.raises(SystemExit, match="PATH=VALUE"):
        parse_overrides([bad])


# --- dispatch ---------------------------------------------------------------


@pytest.mark.parametrize("argv", [[], ["bogus"]])
def test_a_mode_is_required(experiment, argv):
    with pytest.raises(SystemExit, match="mode is required"):
        run(experiment, refuse, argv)


def test_wip_is_taken_out_of_a_modes_arguments():
    rest, cluster = _split_cluster_flags(["single", "--wip", "--slurm", "--seed", "0"])

    assert rest == ["single", "--seed", "0"]
    assert cluster.wip


def test_a_dispatch_is_not_wip_by_default():
    _, cluster = _split_cluster_flags(["single", "--slurm"])

    assert not cluster.wip


@pytest.mark.parametrize("argv", [
    ["single", "--wip"],
    ["sweep", "--wip"],
    ["status", "--slurm", "--wip"],
    ["sync", "--wip"],
    ["queue", "--slurm", "--wip"],
    ["logs", "--wip"],
])
def test_wip_is_refused_where_it_would_do_nothing(experiment, argv):
    with pytest.raises(SystemExit, match="--wip only applies"):
        run(experiment, refuse, argv)


def test_chk_is_taken_out_of_a_modes_arguments():
    rest, cluster = _split_cluster_flags(["sweep", "--slurm", "--chk=3", "--seed"])

    assert rest == ["sweep", "--seed"]
    assert cluster.chain == 3


def test_a_dispatch_does_not_checkpoint_by_default():
    _, cluster = _split_cluster_flags(["sweep", "--slurm"])

    assert cluster.chain == 1


@pytest.mark.parametrize("argv", [
    ["sweep", "--slurm", "--chk"],
    ["sweep", "--slurm", "--chk", "0"],
    ["sweep", "--slurm", "--chk=x"],
])
def test_chk_needs_a_count_of_at_least_one(argv):
    with pytest.raises(SystemExit, match="--chk needs"):
        _split_cluster_flags(argv)


@pytest.mark.parametrize("argv", [
    ["sweep", "--chk", "2"],
    ["single", "--slurm", "--chk", "2"],
])
def test_chk_is_refused_where_it_would_do_nothing(experiment, argv):
    """Only a cluster sweep has a job that ends before its runs do."""
    with pytest.raises(SystemExit, match="--chk only applies"):
        run(experiment, refuse_with_resume, argv)


def refuse_with_resume(configs, seeds, record, resume):
    raise AssertionError("nothing should have been computed")


@pytest.mark.parametrize("selection", [
    ["--component", "a"],
    ["--component", "b", "--shard-size", "2"],
], ids=["component", "override"])
def test_chk_needs_shards_of_one_run(experiment, selection):
    """Checkpoints are kept per run, so a shard of several runs is refused
    before anything is submitted, whether it comes from the component or
    the command line.
    """
    argv = ["sweep", "--slurm", "--chk", "2", *selection]

    with pytest.raises(SystemExit, match="needs shards of one run"):
        run(experiment, refuse_with_resume, argv)


# --- single -----------------------------------------------------------------


def test_single_stores_one_run(experiment):
    run(experiment, process, ["single", "--component", "b", "--seed", "1"])
    assert {k: len(v) for k, v in completed(experiment).items()} == {"a": 0, "b": 1}


def test_single_uses_the_base_config_not_the_sweep(experiment):
    run(experiment, process, ["single", "--component", "a", "--seed", "0"])
    assert load_runs(experiment, "a")["LR"].to_list() == [1e-3]


def test_single_skips_a_run_it_already_has(experiment, capsys):
    run(experiment, process, ["single", "--component", "b", "--seed", "0"])
    capsys.readouterr()
    run(experiment, refuse, ["single", "--component", "b", "--seed", "0"])
    assert "already stored" in capsys.readouterr().out


def test_single_applies_an_override(experiment):
    run(experiment, process, ["single", "--component", "b", "--set", "LR=0.5"])
    assert load_runs(experiment, "b")["LR"].to_list() == [0.5]


def test_single_may_omit_the_component_when_there_is_one(single_component):
    run(single_component, process, ["single", "--seed", "1"])
    assert len(completed(single_component)["only"]) == 1


def test_single_needs_a_component_when_there_is_a_choice(experiment):
    with pytest.raises(SystemExit, match="needs --component"):
        run(experiment, refuse, ["single"])


def test_single_rejects_an_unknown_component(experiment):
    with pytest.raises(SystemExit, match="nope"):
        run(experiment, refuse, ["single", "--component", "nope"])


def test_single_fresh_recomputes_only_its_own_run(experiment):
    run(experiment, process, ["sweep", "--component", "b"])
    argv = ["single", "--component", "b", "--seed", "1", "--fresh", "--yes"]
    run(experiment, recompute, argv)
    assert rewards(experiment, "b") == [[0.0, 1.0], [-1.0, -1.0]]


def test_single_fresh_without_yes_previews(experiment, capsys):
    run(experiment, process, ["single", "--component", "b", "--seed", "0"])
    capsys.readouterr()
    run(experiment, refuse, ["single", "--component", "b", "--fresh"])
    assert "pass --yes" in capsys.readouterr().out
    assert rewards(experiment, "b") == [[0.0, 1.0]]


# --- sweep ------------------------------------------------------------------


def test_sweep_runs_everything(experiment):
    run(experiment, process, ["sweep"])
    assert {k: len(v) for k, v in completed(experiment).items()} == {"a": 6, "b": 2}


def test_sweep_expands_the_sweep(experiment):
    run(experiment, process, ["sweep"])
    assert sorted(set(load_runs(experiment, "a")["LR"].to_list())) == [1.0, 2.0]


def test_a_finished_sweep_recomputes_nothing(experiment, capsys):
    run(experiment, process, ["sweep"])
    capsys.readouterr()
    run(experiment, refuse, ["sweep"])
    assert "nothing to run" in capsys.readouterr().out


def test_sweep_resumes_only_what_is_missing(experiment):
    run(experiment, process, ["sweep", "--component", "b"])
    run(experiment, process, ["sweep"])
    assert {k: len(v) for k, v in completed(experiment).items()} == {"a": 6, "b": 2}


def test_sweep_can_be_restricted_to_a_component(experiment):
    run(experiment, process, ["sweep", "--component", "b"])
    assert {k: len(v) for k, v in completed(experiment).items()} == {"a": 0, "b": 2}


def test_sweep_overrides_lose_to_the_sweep_but_beat_the_base(experiment):
    run(experiment, process, ["sweep", "--set", "LR=9", "--set", "NAME=x"])
    frame = load_runs(experiment, "a")
    assert sorted(set(frame["LR"].to_list())) == [1.0, 2.0]
    assert set(frame["NAME"].to_list()) == {"x"}


def test_sweep_leaves_no_parts_behind(experiment, tmp_path):
    run(experiment, process, ["sweep"])
    assert not (tmp_path / "toy.parts").exists()


def test_sweep_fresh_recomputes_only_the_named_component(experiment):
    run(experiment, process, ["sweep"])
    run(experiment, recompute, ["sweep", "--component", "b", "--fresh", "--yes"])
    assert rewards(experiment, "b") == [[-1.0, -1.0], [-1.0, -1.0]]
    assert len(completed(experiment)["a"]) == 6


def test_sweep_fresh_drops_runs_of_earlier_configs(experiment):
    run(experiment, process, ["single", "--component", "b", "--set", "LR=0.5"])
    run(experiment, process, ["sweep", "--component", "b", "--fresh", "--yes"])
    assert load_runs(experiment, "b")["LR"].to_list() == [1e-3, 1e-3]


def test_sweep_fresh_clears_components_no_longer_declared(experiment):
    run(experiment, process, ["sweep"])
    narrowed = dataclasses.replace(experiment, components=experiment.components[1:])
    run(narrowed, process, ["sweep", "--fresh", "--yes"])
    assert completed(experiment)["a"] == set()
    assert len(completed(experiment)["b"]) == 2


def test_a_fresh_dispatch_without_yes_keeps_local_results(experiment, capsys):
    run(experiment, process, ["sweep"])
    capsys.readouterr()
    run(experiment, refuse, ["sweep", "--slurm", "--fresh"])
    assert "pass --yes" in capsys.readouterr().out
    assert len(completed(experiment)["a"]) == 6


def test_sweep_fresh_without_yes_previews(experiment, capsys):
    run(experiment, process, ["sweep"])
    capsys.readouterr()
    run(experiment, refuse, ["sweep", "--fresh"])
    assert "pass --yes" in capsys.readouterr().out
    assert len(completed(experiment)["a"]) == 6


def test_a_fresh_plan_step_clears_the_named_components_checkpoints(
    experiment, tmp_path, monkeypatch
):
    """On the cluster the plan job carries out --fresh, so leftover checkpoints
    of the components it starts over are gone before any run resumes them,
    and other components' checkpoints are kept.
    """
    root = tmp_path / "checkpoints"
    monkeypatch.setenv("EXPERIMENT_CHECKPOINTS", str(root))
    for component in ("a", "b"):
        (root / "toy" / component / "run").mkdir(parents=True)

    run(experiment, refuse, [
        "sweep", "--fresh", "--yes", "--component", "a",
        "--write-plan", str(tmp_path / "plan.pickle"), "--num-workers", "1",
    ])

    assert not (root / "toy" / "a").exists()
    assert (root / "toy" / "b" / "run").is_dir()


# --- a sweep split into steps -----------------------------------------------


def shards_of(share: list[Phase]) -> list[Shard]:
    return [shard for phase in share for slot in phase.slots for shard in slot]


def plan_file(experiment, tmp_path, workers, *extra) -> list:
    """Do the plan step and read back what the workers would be given."""
    path = tmp_path / "plan.pickle"
    run(
        experiment, refuse,
        ["sweep", "--write-plan", str(path), "--num-workers", str(workers), *extra],
    )
    return pickle.loads(path.read_bytes())


def test_the_plan_step_computes_no_runs(experiment, tmp_path):
    plan_file(experiment, tmp_path, 3)
    assert completed(experiment) == {"a": set(), "b": set()}


def test_the_plan_step_gives_every_worker_a_share(experiment, tmp_path):
    """A cluster array is sized before the plan exists, so none may be missing."""
    assert len(plan_file(experiment, tmp_path, 16)) == 16


def test_the_plan_step_covers_every_run(experiment, tmp_path):
    shares = plan_file(experiment, tmp_path, 3)
    assert sum(len(shard) for share in shares for shard in shards_of(share)) == 8


def test_the_plan_step_gives_each_worker_one_slot_per_component(
    experiment, tmp_path
):
    shares = plan_file(experiment, tmp_path, 1)
    assert [len(phase.slots) for phase in shares[0]] == [1, 1]


def test_parallel_shards_sets_every_components_slots(experiment, tmp_path):
    shares = plan_file(experiment, tmp_path, 1, "--parallel-shards", "2")
    assert [len(phase.slots) for phase in shares[0]] == [2, 2]


def test_parallel_shards_below_one_is_refused(experiment, tmp_path):
    with pytest.raises(SystemExit):
        plan_file(experiment, tmp_path, 1, "--parallel-shards", "0")


def test_a_worker_runs_only_its_own_share(experiment, tmp_path):
    shares = plan_file(experiment, tmp_path, 3)
    path = tmp_path / "plan.pickle"
    run(experiment, process, ["sweep", "--plan", str(path), "--worker-index", "0"])
    expected = sum(len(shard) for shard in shards_of(shares[0]))
    assert sum(len(v) for v in completed(experiment).values()) == expected


def test_a_worker_without_an_index_is_refused(experiment, tmp_path):
    plan_file(experiment, tmp_path, 3)
    path = tmp_path / "plan.pickle"
    with pytest.raises(SystemExit, match="needs --worker-index"):
        run(experiment, refuse, ["sweep", "--plan", str(path)])


def test_the_steps_together_do_what_one_sweep_does(experiment, tmp_path):
    path = tmp_path / "plan.pickle"
    for index in range(len(plan_file(experiment, tmp_path, 3))):
        run(
            experiment, process,
            ["sweep", "--plan", str(path), "--worker-index", str(index)],
        )
    run(experiment, process, ["sweep", "--merge-only"])
    assert {k: len(v) for k, v in completed(experiment).items()} == {"a": 6, "b": 2}
    assert not (tmp_path / "toy.parts").exists()


def test_an_empty_share_writes_no_part(experiment, tmp_path):
    path = tmp_path / "plan.pickle"
    shares = plan_file(experiment, tmp_path, 16)
    empty = next(i for i, share in enumerate(shares) if not share)
    run(
        experiment, process,
        ["sweep", "--plan", str(path), "--worker-index", str(empty)],
    )
    assert not list((tmp_path / "toy.parts").rglob(f"part-{empty}.db"))


# --- a checkpointed chain ---------------------------------------------------


def write_chain(
    tmp_path: Path, links: int, accounts: Sequence[str] = ("def-a",)
) -> Path:
    path = tmp_path / "run" / "chain.json"
    path.parent.mkdir()
    plan = ["--write-plan", str(path.with_name("plan.pickle")), "--num-workers", "3"]
    path.write_text(chain.dumps(chain.Chain(
        links=links,
        name="sweep-toy_x",
        plan=plan,
        sweeps=[
            chain.Job(flags=[f"--account={account}"], wrap="sweep-command")
            for account in accounts
        ],
        merge=chain.Job(flags=["--job-name=merge"], wrap="merge-command"),
    )))
    return path


def merge_link(experiment: Experiment, path: Path) -> None:
    run(experiment, refuse, ["sweep", "--merge-only", "--chain", str(path)])


def flag(call: list[str], name: str) -> str:
    return next(arg.split("=", 1)[1] for arg in call if arg.startswith(f"{name}="))


def test_a_merge_job_resubmits_the_workers_with_runs_left(
    experiment, tmp_path, sbatch_calls
):
    """The new array covers exactly the workers the replanned plan gives a share."""
    path = write_chain(tmp_path, links=2)

    merge_link(experiment, path)

    shares = pickle.loads(path.with_name("plan.pickle").read_bytes())
    sweep, _ = sbatch_calls()
    workers = [str(index) for index, share in enumerate(shares) if share]
    assert flag(sweep, "--array") == ",".join(workers)
    assert sweep[-2:] == ["--wrap", "sweep-command"]


def test_each_resubmitted_array_is_named_after_its_link(
    experiment, tmp_path, sbatch_calls
):
    """A link's tasks claim their runs under that name, apart from other links'."""
    path = write_chain(tmp_path, links=3)

    merge_link(experiment, path)
    merge_link(experiment, path)

    second, _, third, _ = sbatch_calls()
    assert flag(second, "--job-name") == "sweep-toy_x-2"
    assert flag(third, "--job-name") == "sweep-toy_x-3"


def test_a_resubmitted_merge_waits_for_its_array_however_it_ends(
    experiment, tmp_path, sbatch_calls
):
    """afterany, so the merge also runs once tasks were killed at the time limit."""
    path = write_chain(tmp_path, links=2)

    merge_link(experiment, path)

    _, merge = sbatch_calls()
    assert flag(merge, "--dependency") == "afterany:100"
    assert merge[-2:] == ["--wrap", "merge-command"]


def test_runs_the_last_array_finished_are_not_resubmitted(
    experiment, tmp_path, sbatch_calls
):
    """Only the runs a job's time limit cut short are planned again."""
    path = write_chain(tmp_path, links=2)
    plan_file(experiment, tmp_path, 1, "--component", "b")
    worker = ["sweep", "--plan", str(tmp_path / "plan.pickle"), "--worker-index", "0"]
    run(experiment, process, worker)

    merge_link(experiment, path)

    shares = pickle.loads(path.with_name("plan.pickle").read_bytes())
    runs = sum(len(shard) for share in shares for shard in shards_of(share))
    assert runs == 6


def test_a_finished_chain_submits_nothing(experiment, tmp_path, sbatch_calls, capsys):
    path = write_chain(tmp_path, links=2)
    run(experiment, process, ["sweep"])

    merge_link(experiment, path)

    assert sbatch_calls() == []
    assert "every run is stored" in capsys.readouterr().out


def test_a_chain_stops_after_its_last_sweep_job(
    experiment, tmp_path, sbatch_calls, capsys
):
    """Runs that never finish are resubmitted at most links - 1 times."""
    path = write_chain(tmp_path, links=2)
    merge_link(experiment, path)

    merge_link(experiment, path)

    assert len(sbatch_calls()) == 2
    assert "used all 2 sweep job(s)" in capsys.readouterr().out


def test_a_chain_of_one_sweep_job_never_resubmits(experiment, tmp_path, sbatch_calls):
    path = write_chain(tmp_path, links=1)

    merge_link(experiment, path)

    assert sbatch_calls() == []


def test_a_link_resubmits_its_array_under_every_account(
    experiment, tmp_path, sbatch_calls
):
    path = write_chain(tmp_path, links=2, accounts=("def-a", "def-b"))

    merge_link(experiment, path)

    first, second, merge = sbatch_calls()
    assert (flag(first, "--account"), flag(second, "--account")) == ("def-a", "def-b")
    assert flag(merge, "--dependency") == "afterany:100:101"


def test_a_link_under_several_accounts_counts_once(
    experiment, tmp_path, sbatch_calls
):
    path = write_chain(tmp_path, links=3, accounts=("def-a", "def-b", "def-c"))

    merge_link(experiment, path)
    merge_link(experiment, path)

    assert len(sbatch_calls()) == 8, "the third link was not submitted"


def test_a_merge_job_logs_the_jobs_it_submits(experiment, tmp_path, sbatch_calls):
    path = write_chain(tmp_path, links=2)

    merge_link(experiment, path)

    assert chain.submitted(path) == ["100", "101"]


# --- status -----------------------------------------------------------------


def test_status_counts_an_untouched_experiment(experiment, capsys):
    run(experiment, refuse, ["status"])
    out = capsys.readouterr().out
    assert "8 run(s), 0 done, 8 pending" in out


def test_status_counts_what_has_been_run(experiment, capsys):
    run(experiment, process, ["sweep", "--component", "b"])
    capsys.readouterr()
    run(experiment, refuse, ["status"])
    assert "8 run(s), 2 done, 6 pending" in capsys.readouterr().out


def test_status_reports_the_useful_worker_count(experiment, capsys):
    run(experiment, refuse, ["status", "--shard-size", "1"])
    assert "--num-workers 8" in capsys.readouterr().out


def test_status_counts_workers_by_the_shards_each_runs_at_once(
    experiment, capsys
):
    run(
        experiment, refuse,
        ["status", "--shard-size", "1", "--parallel-shards", "4"],
    )
    assert "--num-workers 3" in capsys.readouterr().out


def test_status_says_nothing_about_workers_when_finished(experiment, capsys):
    run(experiment, process, ["sweep"])
    capsys.readouterr()
    run(experiment, refuse, ["status"])
    assert "num-workers" not in capsys.readouterr().out


def slurm_status(
    experiment, tmp_path, capsys, toml: str, flags: Sequence[str] = ()
) -> str:
    config = tmp_path / "cluster.toml"
    config.write_text(toml)
    argv = ["status", "--slurm", "--slurm-config", str(config), *flags]
    run(experiment, refuse, argv)
    return capsys.readouterr().out.strip().splitlines()[-1]


def test_status_with_slurm_reports_what_a_dispatch_would_request(
    experiment, tmp_path, capsys
):
    experiment = dataclasses.replace(
        experiment, slurm=SlurmResources(time="9:00:00", gpus=1, mps=True)
    )

    resources = slurm_status(experiment, tmp_path, capsys, (
        '[clusters.cedar]\naccount = ["def-a"]\n'
        '[slurm]\ntime = "1:00:00"\nmem_per_cpu = "4G"\n'
    ))

    assert resources == (
        "[toy] gpu venv, mps, account def-a: --time=9:00:00 "
        "--mem-per-cpu=4G --gpus-per-node=1"
    )


def test_status_with_slurm_reports_no_mps_for_a_cpu_job(
    experiment, tmp_path, capsys
):
    resources = slurm_status(experiment, tmp_path, capsys, (
        '[clusters.cedar]\naccount = ["def-a"]\n[slurm]\nmps = true\n'
    ))

    assert resources == "[toy] cpu venv, account def-a:"


def test_status_with_slurm_reports_every_account_a_dispatch_may_use(
    experiment, tmp_path, capsys
):
    resources = slurm_status(experiment, tmp_path, capsys, (
        '[clusters.cedar]\naccount = ["def-a", "def-b"]\n'
    ))

    assert resources == "[toy] cpu venv, account def-a or def-b:"


def test_status_with_slurm_needs_an_account(experiment, tmp_path, capsys):
    with pytest.raises(SystemExit, match="no Slurm account"):
        slurm_status(
            experiment, tmp_path, capsys,
            '[clusters.cedar]\n[slurm]\ntime = "1:00:00"\n',
        )


TWO_ACCOUNTS = (
    'default = "cedar"\n'
    '[clusters.cedar]\naccount = ["def-a"]\n'
    '[clusters.fir]\naccount = ["def-b"]\n'
)


def test_status_with_slurm_reports_the_default_clusters_account(
    experiment, tmp_path, capsys
):
    resources = slurm_status(experiment, tmp_path, capsys, TWO_ACCOUNTS)

    assert resources == "[toy] cpu venv, account def-a:"


@pytest.mark.parametrize("flags", [["--cluster", "fir"], ["--cluster=fir"]])
def test_status_with_slurm_reports_the_named_clusters_account(
    experiment, tmp_path, capsys, flags
):
    resources = slurm_status(experiment, tmp_path, capsys, TWO_ACCOUNTS, flags)

    assert resources == "[toy] cpu venv, account def-b:"


def test_status_with_slurm_reports_the_experiments_clusters_account(
    experiment, tmp_path, capsys
):
    experiment = dataclasses.replace(experiment, cluster="fir")

    resources = slurm_status(experiment, tmp_path, capsys, TWO_ACCOUNTS)

    assert resources == "[toy] cpu venv, account def-b:"


def test_a_cluster_flag_overrides_the_experiments_cluster(
    experiment, tmp_path, capsys
):
    experiment = dataclasses.replace(experiment, cluster="fir")

    resources = slurm_status(
        experiment, tmp_path, capsys, TWO_ACCOUNTS, ["--cluster", "cedar"]
    )

    assert resources == "[toy] cpu venv, account def-a:"


def test_a_cluster_flag_without_a_name_is_refused(experiment):
    with pytest.raises(SystemExit, match="--cluster needs a name"):
        run(experiment, refuse, ["status", "--slurm", "--cluster"])


def test_status_without_slurm_reports_no_resources(experiment, capsys):
    run(experiment, refuse, ["status"])
    assert "venv" not in capsys.readouterr().out


# --- delete -------------------------------------------------------------------


def test_delete_previews_without_yes(experiment, capsys):
    run(experiment, process, ["single", "--component", "b", "--seed", "0"])
    capsys.readouterr()
    run(experiment, refuse, ["delete", "--component", "b", "--seed", "0"])
    assert "pass --yes" in capsys.readouterr().out
    assert len(completed(experiment)["b"]) == 1


def test_delete_with_yes_removes_the_run(experiment):
    run(experiment, process, ["single", "--component", "b", "--seed", "0"])
    run(experiment, refuse, ["delete", "--component", "b", "--seed", "0", "--yes"])
    assert completed(experiment)["b"] == set()


def test_delete_resolves_every_sweep_point_for_a_seed(experiment):
    run(experiment, process, ["sweep", "--component", "a"])
    run(experiment, refuse, ["delete", "--component", "a", "--seed", "0", "--yes"])
    assert len(completed(experiment)["a"]) == 4


def test_delete_removes_every_given_seed(experiment):
    run(experiment, process, ["sweep", "--component", "a"])
    run(
        experiment, refuse,
        ["delete", "--component", "a", "--seed", "0", "1", "--yes"],
    )
    assert set(load_runs(experiment, "a")["seed"]) == {2}


def test_delete_by_run_id_bypasses_resolution(experiment):
    run(experiment, process, ["single", "--component", "b", "--seed", "0"])
    run_id = load_runs(experiment, "b")["run_id"][0]
    run(experiment, refuse, ["delete", "--component", "b", "--run-id", run_id, "--yes"])
    assert completed(experiment)["b"] == set()


def test_delete_removes_every_given_run_id(experiment):
    run(experiment, process, ["sweep", "--component", "a"])
    first, second, *rest = load_runs(experiment, "a")["run_id"]
    argv = ["delete", "--component", "a", "--run-id", first, second, "--yes"]
    run(experiment, refuse, argv)
    assert completed(experiment)["a"] == set(rest)


def test_delete_run_id_needs_a_component(experiment):
    with pytest.raises(SystemExit, match="needs --component"):
        run(experiment, refuse, ["delete", "--run-id", "whatever"])


def test_delete_without_seed_or_run_id_removes_the_whole_component(experiment):
    run(experiment, process, ["sweep"])
    run(experiment, refuse, ["delete", "--component", "a", "--yes"])
    assert completed(experiment)["a"] == set()
    assert len(completed(experiment)["b"]) == 2


def test_deleting_a_component_reaches_runs_lacking_a_recorded_metric(experiment):
    """A run stored before its component asked for a new metric is unfinished,
    but deleting the component still removes it.
    """
    run(experiment, process, ["sweep"])
    a, b = experiment.components
    asking = dataclasses.replace(
        experiment, components=[dataclasses.replace(a, record={"loss": None}), b]
    )

    run(asking, refuse, ["delete", "--component", "a", "--yes"])

    assert stored_runs(asking)["a"] == set()


def test_delete_needs_a_component(experiment):
    with pytest.raises(SystemExit, match="needs --component"):
        run(experiment, refuse, ["delete"])


def test_delete_with_no_matches_reports_none(experiment, capsys):
    run(experiment, refuse, ["delete", "--component", "b", "--seed", "5"])
    assert "no matching run" in capsys.readouterr().out


# --- workers across processes -----------------------------------------------


RUN_PY = '''\
import dataclasses
from pathlib import Path

import numpy as np

from experiment.commands import run
from experiment.design import Component, Experiment


@dataclasses.dataclass(frozen=True)
class Cfg:
    LR: float = 1e-3


def process(configs, seeds, record):
    return [{"reward": (np.arange(2), np.arange(2.0) + s)} for s in seeds]


EXPERIMENT = Experiment(
    name="toy",
    results_dir=Path(__file__).parent / "results",
    components=[
        Component(name="a", config=Cfg(), sweep={"LR": [1.0, 2.0]},
                  seeds=list(range(6)), shard_size=2),
        Component(name="b", config=Cfg(), seeds=[0, 1], shard_size=1),
    ],
)

if __name__ == "__main__":
    run(EXPERIMENT, process)
'''


@pytest.fixture
def run_py(tmp_path) -> Path:
    script = tmp_path / "run.py"
    script.write_text(textwrap.dedent(RUN_PY))
    return script


def attempt(script: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    """Run a real experiment script the way a user would."""
    env = {**os.environ, "PYTHONPATH": str(PACKAGE_ROOT)}
    return subprocess.run(
        [sys.executable, str(script), *argv],
        capture_output=True, text=True, env=env, check=False,
    )


def invoke(script: Path, *argv: str) -> str:
    done = attempt(script, *argv)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_a_sweep_across_worker_processes_runs_everything(run_py):
    invoke(run_py, "sweep", "--num-workers", "4")
    assert "14 run(s), 14 done, 0 pending" in invoke(run_py, "status")


def test_every_worker_takes_a_share(run_py):
    out = invoke(run_py, "sweep", "--num-workers", "4")
    assert sum(f"worker {index} stored" in out for index in range(4)) == 4


def test_workers_do_not_duplicate_each_others_runs(run_py):
    invoke(run_py, "sweep", "--num-workers", "4")
    stored = [
        line for line in invoke(run_py, "status").splitlines() if line.startswith("[")
    ]
    assert stored == [
        "[a] 12 run(s): 12 done, 0 pending in 0 shard(s)",
        "[b] 2 run(s): 2 done, 0 pending in 0 shard(s)",
    ]


def test_the_plan_file_is_cleaned_up(run_py, tmp_path):
    invoke(run_py, "sweep", "--num-workers", "4")
    assert not (tmp_path / "results" / "toy.parts").exists()


def test_a_pool_is_capped_at_the_number_of_shards(run_py):
    out = invoke(run_py, "sweep", "--component", "b", "--num-workers", "16")
    assert "across 2 worker(s)" in out


# --- parallel slots -----------------------------------------------------------


SLOTTED_RUN_PY = '''\
import dataclasses
import os
import time
from pathlib import Path

import numpy as np

from experiment.commands import run
from experiment.design import Component, Experiment

RESULTS = Path(__file__).parent / "results"


@dataclasses.dataclass(frozen=True)
class Cfg:
    LR: float = 1e-3


def process(configs, seeds, record):
    # Every shard waits until a second one has started, which only happens when
    # shards run at the same time.
    started = RESULTS / "started"
    started.mkdir(parents=True, exist_ok=True)
    (started / str(seeds[0])).touch()
    if seeds[0] == int(os.environ.get("FAIL_SEED", -1)):
        raise RuntimeError("this shard fails")
    deadline = time.monotonic() + 30
    while len(list(started.iterdir())) < 2:
        if time.monotonic() > deadline:
            raise TimeoutError("no other shard started")
        time.sleep(0.01)
    return [{"reward": (np.arange(2), np.arange(2.0) + s)} for s in seeds]


EXPERIMENT = Experiment(
    name="toy",
    results_dir=RESULTS,
    components=[
        Component(name="a", config=Cfg(), seeds=[0, 1, 2, 3], shard_size=1,
                  parallel_shards=2),
    ],
)

if __name__ == "__main__":
    run(EXPERIMENT, process)
'''


@pytest.fixture
def slotted_run_py(tmp_path) -> Path:
    script = tmp_path / "run.py"
    script.write_text(textwrap.dedent(SLOTTED_RUN_PY))
    return script


def test_a_components_slots_run_at_the_same_time(slotted_run_py):
    out = invoke(slotted_run_py, "sweep")
    assert "worker 0-0 stored 2 run(s)" in out
    assert "worker 0-1 stored 2 run(s)" in out
    assert "4 run(s), 4 done, 0 pending" in invoke(slotted_run_py, "status")


def test_slots_run_within_each_of_several_workers(slotted_run_py):
    invoke(slotted_run_py, "sweep", "--num-workers", "2")
    assert "4 run(s), 4 done, 0 pending" in invoke(slotted_run_py, "status")


def test_slot_parts_are_merged(slotted_run_py, tmp_path):
    invoke(slotted_run_py, "sweep")
    assert not (tmp_path / "results" / "toy.parts").exists()


def test_slots_leave_another_dispatchs_slot_file_alone(slotted_run_py, tmp_path):
    """A slot file of a concurrent dispatch's task with the same index is neither
    read, overwritten nor removed, so both dispatches run their own shards.
    """
    parts = tmp_path / "results" / "toy.parts"
    parts.mkdir(parents=True)
    other = parts / "slots-0.pickle"
    other.write_bytes(b"another dispatch's slots")

    invoke(slotted_run_py, "sweep")

    assert "4 run(s), 4 done, 0 pending" in invoke(slotted_run_py, "status")
    assert other.read_bytes() == b"another dispatch's slots"


def test_a_failing_slot_keeps_its_siblings_results(
    slotted_run_py, monkeypatch
):
    monkeypatch.setenv("FAIL_SEED", "1")
    assert attempt(slotted_run_py, "sweep").returncode != 0
    assert "4 run(s), 2 done, 2 pending" in invoke(slotted_run_py, "status")


# --- shard functions that can checkpoint ----------------------------------------


CHECKPOINTING_RUN_PY = '''\
import dataclasses
from pathlib import Path

import numpy as np

from experiment.commands import run
from experiment.design import Component, Experiment


@dataclasses.dataclass(frozen=True)
class Cfg:
    LR: float = 1e-3


def process(configs, seeds, record, resume=None):
    assert resume is None
    return [{"reward": (np.arange(2), np.arange(2.0) + s)} for s in seeds]


EXPERIMENT = Experiment(
    name="toy",
    results_dir=Path(__file__).parent / "results",
    components=[
        Component(name="a", config=Cfg(), seeds=[0, 1, 2, 3], shard_size=1,
                  parallel_shards=2),
    ],
)

if __name__ == "__main__":
    run(EXPERIMENT, process)
'''


@pytest.fixture
def checkpointing_run_py(tmp_path) -> Path:
    script = tmp_path / "run.py"
    script.write_text(textwrap.dedent(CHECKPOINTING_RUN_PY))
    return script


def test_a_local_sweep_runs_a_checkpointing_shard_function_in_one_go(
    checkpointing_run_py,
):
    """Without a cluster job to resume in, a sweep gives the shard function no
    resume, so it computes each run in one go.
    """
    invoke(checkpointing_run_py, "sweep", "--num-workers", "2")

    assert "4 run(s), 4 done, 0 pending" in invoke(checkpointing_run_py, "status")


STOPPABLE_RUN_PY = '''\
import dataclasses
import time
from pathlib import Path

from experiment.checkpoints import UNFINISHED
from experiment.commands import run
from experiment.design import Component, Experiment


@dataclasses.dataclass(frozen=True)
class Cfg:
    LR: float = 1e-3


def process(configs, seeds, record, resume):
    started = Path(__file__).parent / "started"
    started.mkdir(exist_ok=True)
    (started / str(seeds[0])).touch()
    while not resume.should_stop():
        time.sleep(0.01)
    (resume.directory / "state").write_text("halfway")
    return UNFINISHED


EXPERIMENT = Experiment(
    name="toy",
    results_dir=Path(__file__).parent / "results",
    components=[
        Component(name="a", config=Cfg(), seeds=[0, 1, 2, 3], shard_size=1,
                  parallel_shards=2),
    ],
)

if __name__ == "__main__":
    run(EXPERIMENT, process)
'''


@pytest.fixture
def stoppable_run_py(tmp_path) -> Path:
    script = tmp_path / "run.py"
    script.write_text(textwrap.dedent(STOPPABLE_RUN_PY))
    return script


def wait_for(condition, timeout=60.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.05)


def test_sigusr1_checkpoints_the_runs_of_every_slot(stoppable_run_py, tmp_path):
    """Slurm signals only the job's own process, which must pass the signal on
    to its slot processes, so every running run checkpoints and no new run
    starts before the job ends.
    """
    root = tmp_path / "checkpoints"
    plan = tmp_path / "plan.pickle"
    invoke(stoppable_run_py, "sweep", "--write-plan", str(plan), "--num-workers", "1")
    env = {
        **os.environ,
        "PYTHONPATH": str(PACKAGE_ROOT),
        "EXPERIMENT_CHECKPOINTS": str(root),
    }
    worker = subprocess.Popen(
        [
            sys.executable, str(stoppable_run_py), "sweep", "--plan", str(plan),
            "--worker-index", "0", "--checkpoint",
        ],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    )
    started = tmp_path / "started"
    try:
        wait_for(lambda: started.is_dir() and len(list(started.iterdir())) == 2)

        worker.send_signal(signal.SIGUSR1)
        _, err = worker.communicate(timeout=60)
    finally:
        # Slots that never hear the signal would otherwise spin on forever.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(worker.pid, signal.SIGKILL)

    assert worker.returncode == 0, err
    assert len(list(started.iterdir())) == 2
    assert len(list(root.glob("toy/a/*/state"))) == 2
    assert "4 run(s), 0 done, 4 pending" in invoke(stoppable_run_py, "status")


# --- merging only what was run ----------------------------------------------------


def parts_in_flight(experiment, component):
    """Store a component's runs in a part, as another sweep still writing does."""
    with ResultWriter(experiment, "9") as writer:
        for shard in plan_experiment(experiment, components=[component]):
            writer.save(shard, process(shard.configs, shard.seeds, {}))
    return _part_path(experiment, component, "9")


def test_a_single_run_merges_only_its_own_component(experiment):
    """Another sweep may still be writing the other components' parts."""
    in_flight = parts_in_flight(experiment, "b")

    run(experiment, process, ["single", "--component", "a"])

    assert in_flight.exists()


def test_a_sweep_of_some_components_merges_only_those(experiment):
    """A sweep scoped to one component leaves another's parts in place."""
    in_flight = parts_in_flight(experiment, "b")

    run(experiment, process, ["sweep", "--component", "a"])

    assert in_flight.exists()
    assert completed(experiment)["a"] != set()
