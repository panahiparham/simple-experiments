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


@pytest.fixture
def cluster_job(tmp_path, monkeypatch):
    """A cluster job's environment, which says where checkpoints go."""
    root = tmp_path / "checkpoints"
    monkeypatch.setenv("EXPERIMENT_CHECKPOINTS", str(root))
    return root


class CountingProcess:
    def __init__(self):
        self.calls = []

    def __call__(self, configs, seeds, record, resume):
        self.calls.append(resume)
        checkpoint = resume.directory / "chunks.json"
        done = json.loads(checkpoint.read_text()) if checkpoint.exists() else 0
        done += 1
        if done < resume.chunks:
            checkpoint.write_text(json.dumps(done))
            return UNFINISHED
        return [{"chunks": (np.arange(1), np.array([done]))} for _ in seeds]

    @property
    def directories(self):
        return {resume.directory for resume in self.calls}


def stored_chunks(experiment):
    runs = load_runs(experiment, "a")["run_id"].to_list()
    return [int(pair[1][0]) for pair in load_metric(experiment, "a", "chunks", runs)]


def advance(experiment, process):
    """One cluster job of a chain."""
    shards = plan_experiment(experiment)
    return run_shards(experiment, shards, Resumable(process), one_chunk=True)


def test_a_local_checkpointed_shard_runs_in_one_go(tmp_path):
    """Locally there is no chain, so a run is computed as one chunk whose
    scratch folder is gone afterwards; nothing is left to resume from code
    that may since have changed.
    """
    experiment = chunked_experiment(tmp_path, chunks=3)
    process = CountingProcess()

    saved = run_shards(experiment, plan_experiment(experiment), Resumable(process))

    assert saved == 2
    assert [resume.chunks for resume in process.calls] == [1]
    assert stored_chunks(experiment) == [1, 1]
    assert [path.exists() for path in process.directories] == [False]


def test_a_local_shard_left_unfinished_is_an_error(tmp_path):
    """Computed in one go, a shard has no later chunk to finish in."""
    experiment = chunked_experiment(tmp_path, chunks=2)

    def never_done(configs, seeds, record, resume):
        return UNFINISHED

    with pytest.raises(ValueError, match="unfinished after its only chunk"):
        run_shards(experiment, plan_experiment(experiment), Resumable(never_done))


def test_one_chunk_leaves_the_shard_unfinished_with_its_checkpoint(
    tmp_path, cluster_job
):
    """A job of a chain advances each shard by one chunk and stores nothing
    until the last, leaving the checkpoint for the next job.
    """
    experiment = chunked_experiment(tmp_path, chunks=3)
    process = CountingProcess()

    saved = advance(experiment, process)

    assert saved == 0
    assert completed(experiment)["a"] == set()
    (directory,) = process.directories
    assert json.loads((directory / "chunks.json").read_text()) == 1


def test_a_chain_of_one_chunk_jobs_finishes_after_the_last_chunk(
    tmp_path, cluster_job
):
    """Each job of a chain resumes where the one before it stopped, so as many
    one-chunk jobs as there are chunks store the runs.
    """
    experiment = chunked_experiment(tmp_path, chunks=3)
    process = CountingProcess()

    saved = [advance(experiment, process) for _ in range(3)]

    assert saved == [0, 0, 2]
    assert stored_chunks(experiment) == [3, 3]


def test_a_stored_shards_checkpoints_are_deleted(tmp_path, cluster_job):
    """A checkpoint is only needed until its runs are stored, and the folders
    holding it go too once empty, leaving the checkpoint root as it was.
    """
    experiment = chunked_experiment(tmp_path, chunks=2)
    process = CountingProcess()

    for _ in range(2):
        advance(experiment, process)

    assert [path.exists() for path in process.directories] == [False]
    assert list(cluster_job.iterdir()) == []


def test_a_finished_experiment_leaves_others_checkpoints(tmp_path, cluster_job):
    """Experiments share the checkpoint root, so cleaning up after one must not
    touch another's checkpoint still in use.
    """
    other = dataclasses.replace(
        chunked_experiment(tmp_path / "other", chunks=2), name="other"
    )
    advance(other, CountingProcess())
    experiment = chunked_experiment(tmp_path, chunks=2)
    process = CountingProcess()

    for _ in range(2):
        advance(experiment, process)

    assert sorted(path.name for path in cluster_job.iterdir()) == ["other"]


def test_a_job_after_the_last_chunk_skips_the_stored_shard(tmp_path, cluster_job):
    """A spare job at the end of a chain finds the runs stored and computes
    nothing.
    """
    experiment = chunked_experiment(tmp_path, chunks=1)
    process = CountingProcess()
    advance(experiment, process)

    saved = advance(experiment, process)

    assert saved == 0
    assert len(process.calls) == 1


def test_a_checkpoint_from_other_code_is_discarded(
    tmp_path, cluster_job, monkeypatch
):
    """A checkpoint written by another commit may not fit this one's state, so
    the shard starts over instead of resuming it.
    """
    experiment = chunked_experiment(tmp_path, chunks=3)
    process = CountingProcess()
    monkeypatch.setenv("EXPERIMENT_CODE", "old")
    advance(experiment, process)

    monkeypatch.setenv("EXPERIMENT_CODE", "new")
    advance(experiment, process)

    (directory,) = process.directories
    assert json.loads((directory / "chunks.json").read_text()) == 1


def test_checkpoints_go_under_the_configured_root(tmp_path, cluster_job):
    """Cluster jobs keep checkpoints wherever the cluster config puts them,
    such as scratch space, rather than next to the results.
    """
    experiment = chunked_experiment(tmp_path)
    process = CountingProcess()

    advance(experiment, process)

    (directory,) = process.directories
    assert directory.is_relative_to(cluster_job / "toy")


def test_a_chain_job_needs_a_checkpoint_root(tmp_path, monkeypatch):
    """Only cluster jobs keep checkpoints, and they say where."""
    monkeypatch.delenv("EXPERIMENT_CHECKPOINTS", raising=False)
    experiment = chunked_experiment(tmp_path)

    with pytest.raises(ValueError, match="EXPERIMENT_CHECKPOINTS is not set"):
        advance(experiment, CountingProcess())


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
