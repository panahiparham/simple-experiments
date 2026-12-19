from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from experiment.checkpoints import UNFINISHED
from experiment.design import Checkpointing, Component, Experiment
from experiment.plan import plan_experiment
from experiment.results import load_metric, load_runs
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
