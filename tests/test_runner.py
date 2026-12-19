from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from experiment.checkpoints import UNFINISHED
from experiment.design import Component, Experiment
from experiment.plan import plan_experiment
from experiment.results import completed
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


# --- resumable shard functions ---------------------------------------------------


def experiment_at(tmp_path):
    return Experiment(
        name="toy",
        components=[Component(name="a", config=Cfg(), seeds=[0, 1])],
        results_dir=tmp_path / "results",
    )


class RecordingProcess:
    def __init__(self):
        self.calls = []

    def __call__(self, configs, seeds, record, resume):
        self.calls.append(resume)
        return [{"x": (np.arange(1), np.array([seed]))} for seed in seeds]


def test_a_resumable_shard_runs_in_one_go(tmp_path):
    """Without a cluster job to resume in, a run is computed in one go whose
    scratch folder is gone afterwards; nothing is left to resume from code
    that may since have changed.
    """
    experiment = experiment_at(tmp_path)
    process = RecordingProcess()

    saved = run_shards(experiment, plan_experiment(experiment), Resumable(process))

    assert saved == 2
    assert len(process.calls) == 1
    assert not process.calls[0].directory.exists()
    assert len(completed(experiment)["a"]) == 2


def test_a_resumable_shard_left_unfinished_is_an_error(tmp_path):
    """Computed in one go, a shard has no later job to finish in."""
    experiment = experiment_at(tmp_path)

    def never_done(configs, seeds, record, resume):
        return UNFINISHED

    with pytest.raises(ValueError, match="unfinished after computing it in one go"):
        run_shards(experiment, plan_experiment(experiment), Resumable(never_done))
