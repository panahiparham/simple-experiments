from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from experiment.checkpoints import UNFINISHED
from experiment.design import Checkpointing, Component, Experiment
from experiment.plan import plan_experiment
from experiment.results import completed, load_metric, load_runs
from experiment.runner import Resumable, run_shards


@dataclasses.dataclass(frozen=True)
class Cfg:
    LR: float = 1.0


def test_each_shard_gets_its_components_recording_spec(tmp_path):
    """A shard function is handed the spec of the component its shard belongs
    to, so components of one experiment can ask for different metrics.
    """
    experiment = Experiment(
        name="toy",
        components=[
            Component(name="a", config=Cfg(1.0), seeds=[0], record={"loss": 1}),
            Component(name="b", config=Cfg(2.0), seeds=[0], record={"q": 2}),
        ],
        results_dir=tmp_path,
    )
    seen = {}

    def process(configs, seeds, record):
        seen[configs[0].LR] = record
        return [{"x": (np.arange(1), np.zeros(1))} for _ in seeds]

    run_shards(experiment, plan_experiment(experiment), process)

    assert seen == {1.0: {"loss": 1}, 2.0: {"q": 2}}


# --- checkpointing ---------------------------------------------------------------


def chunked_experiment(tmp_path, chunks=3):
    return Experiment(
        name="toy",
        components=[Component(name="a", config=Cfg(), seeds=[0, 1])],
        results_dir=tmp_path / "results",
        checkpointing=Checkpointing(chunks=chunks),
    )


class CountingProcess:
    def __init__(self):
        self.calls = 0
        self.directories = set()

    def __call__(self, configs, seeds, record, resume):
        self.calls += 1
        self.directories.add(resume.directory)
        checkpoint = resume.directory / "chunks.json"
        done = json.loads(checkpoint.read_text()) if checkpoint.exists() else 0
        done += 1
        if done < resume.chunks:
            checkpoint.write_text(json.dumps(done))
            return UNFINISHED
        return [{"chunks": (np.arange(1), np.array([done]))} for _ in seeds]


def stored_chunks(experiment):
    runs = load_runs(experiment, "a")["run_id"].to_list()
    return [int(pair[1][0]) for pair in load_metric(experiment, "a", "chunks", runs)]


def test_a_resumable_shard_runs_every_chunk_when_not_limited_to_one(tmp_path):
    """Locally there is no chain of jobs, so every chunk runs in one call and
    the runs are stored, resumed from each chunk's checkpoint in turn.
    """
    experiment = chunked_experiment(tmp_path, chunks=3)
    process = CountingProcess()

    saved = run_shards(experiment, plan_experiment(experiment), Resumable(process))

    assert saved == 2
    assert process.calls == 3
    assert stored_chunks(experiment) == [3, 3]


def test_a_stored_shards_checkpoints_are_deleted(tmp_path):
    """A checkpoint is only needed until its runs are stored."""
    experiment = chunked_experiment(tmp_path)
    process = CountingProcess()

    run_shards(experiment, plan_experiment(experiment), Resumable(process))

    assert [path.exists() for path in process.directories] == [False]


def test_one_chunk_leaves_the_shard_unfinished_with_its_checkpoint(tmp_path):
    """A job of a chain advances each shard by one chunk and stores nothing
    until the last, leaving the checkpoint for the next job.
    """
    experiment = chunked_experiment(tmp_path, chunks=3)
    shards = plan_experiment(experiment)
    process = CountingProcess()

    saved = run_shards(experiment, shards, Resumable(process), one_chunk=True)

    assert saved == 0
    assert completed(experiment)["a"] == set()
    (directory,) = process.directories
    assert json.loads((directory / "chunks.json").read_text()) == 1


def test_a_chain_of_one_chunk_jobs_finishes_after_the_last_chunk(tmp_path):
    """Each job of a chain resumes where the one before it stopped, so as many
    one-chunk jobs as there are chunks store the runs.
    """
    experiment = chunked_experiment(tmp_path, chunks=3)
    shards = plan_experiment(experiment)
    process = CountingProcess()

    saved = [
        run_shards(experiment, shards, Resumable(process), one_chunk=True)
        for _ in range(3)
    ]

    assert saved == [0, 0, 2]
    assert stored_chunks(experiment) == [3, 3]


def test_a_job_after_the_last_chunk_skips_the_stored_shard(tmp_path):
    """A spare job at the end of a chain finds the runs stored and computes
    nothing.
    """
    experiment = chunked_experiment(tmp_path, chunks=1)
    shards = plan_experiment(experiment)
    process = CountingProcess()
    run_shards(experiment, shards, Resumable(process), one_chunk=True)

    saved = run_shards(experiment, shards, Resumable(process), one_chunk=True)

    assert saved == 0
    assert process.calls == 1


def test_a_checkpoint_from_other_code_is_discarded(tmp_path, monkeypatch):
    """A checkpoint written by another commit may not fit this one's state, so
    the shard starts over instead of resuming it.
    """
    experiment = chunked_experiment(tmp_path, chunks=3)
    shards = plan_experiment(experiment)
    process = CountingProcess()
    monkeypatch.setenv("EXPERIMENT_CODE", "old")
    run_shards(experiment, shards, Resumable(process), one_chunk=True)

    monkeypatch.setenv("EXPERIMENT_CODE", "new")
    run_shards(experiment, shards, Resumable(process), one_chunk=True)

    (directory,) = process.directories
    assert json.loads((directory / "chunks.json").read_text()) == 1


def test_checkpoints_go_under_the_configured_root(tmp_path, monkeypatch):
    """Cluster jobs keep checkpoints wherever the cluster config puts them,
    such as scratch space, rather than next to the results.
    """
    monkeypatch.setenv("EXPERIMENT_CHECKPOINTS", str(tmp_path / "scratch"))
    experiment = chunked_experiment(tmp_path)
    process = CountingProcess()

    run_shards(
        experiment, plan_experiment(experiment), Resumable(process), one_chunk=True
    )

    (directory,) = process.directories
    assert directory.is_relative_to(tmp_path / "scratch" / "toy")


def test_a_shard_unfinished_after_every_chunk_is_an_error(tmp_path):
    """A shard function that never finishes would otherwise loop forever."""
    experiment = chunked_experiment(tmp_path, chunks=2)

    def never_done(configs, seeds, record, resume):
        return UNFINISHED

    with pytest.raises(ValueError, match="unfinished after 2 chunk"):
        run_shards(experiment, plan_experiment(experiment), Resumable(never_done))


def test_checkpointing_needs_a_resumable_shard_function(tmp_path):
    """A plain shard function would compute each run in one go, ignoring the
    chunks the experiment asks for.
    """
    experiment = chunked_experiment(tmp_path)

    with pytest.raises(ValueError, match="must be wrapped in Resumable"):
        run_shards(
            experiment,
            plan_experiment(experiment),
            lambda configs, seeds, record: [{} for _ in seeds],
        )


def test_a_resumable_shard_function_needs_checkpointing(tmp_path):
    """Without checkpointing there are no chunks for it to compute."""
    experiment = dataclasses.replace(
        chunked_experiment(tmp_path), checkpointing=None
    )

    with pytest.raises(ValueError, match="must not be wrapped in Resumable"):
        run_shards(
            experiment, plan_experiment(experiment), Resumable(CountingProcess())
        )
