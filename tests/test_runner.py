from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from experiment.checkpoints import UNFINISHED
from experiment.design import Component, Experiment
from experiment.plan import plan_experiment
from experiment.results import completed, load_metric, load_runs
from experiment.runner import run_shards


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


# --- shard functions that can checkpoint ------------------------------------------


def experiment_at(tmp_path):
    return Experiment(
        name="toy",
        components=[Component(name="a", config=Cfg(), seeds=[0, 1])],
        results_dir=tmp_path / "results",
    )


class RecordingProcess:
    def __init__(self):
        self.calls = []

    def __call__(self, configs, seeds, record, resume=None):
        self.calls.append(resume)
        return [{"x": (np.arange(1), np.array([seed]))} for seed in seeds]


def test_a_shard_whose_job_never_stops_gets_no_resume(tmp_path):
    """Without a job that can end early, a shard function that could
    checkpoint is called as any other and computes its runs in one go.
    """
    experiment = experiment_at(tmp_path)
    process = RecordingProcess()

    saved = run_shards(experiment, plan_experiment(experiment), process)

    assert saved == 2
    assert process.calls == [None]
    assert len(completed(experiment)["a"]) == 2


def test_a_shard_left_unfinished_without_a_stop_is_an_error(tmp_path):
    """Its job was not ending, so no later job would finish the runs."""
    experiment = experiment_at(tmp_path)

    def never_done(configs, seeds, record, resume=None):
        return UNFINISHED

    with pytest.raises(ValueError, match="unfinished although its job"):
        run_shards(experiment, plan_experiment(experiment), never_done)


# --- stopping at the end of a job -------------------------------------------------


def never_ending():
    return False


class StepProcess:
    """Takes its steps, checkpointing the step it reached once the job ends."""

    def __init__(self, steps=2):
        self.steps = steps
        self.started = []
        self.resumed_from = []
        self.finished = []

    def __call__(self, configs, seeds, record, resume):
        self.started.append(seeds[0])
        state = resume.directory / "step"
        step = int(state.read_text()) if state.exists() else 0
        self.resumed_from.append(step)
        while step < self.steps:
            step += 1
            if resume.should_stop():
                state.write_text(str(step))
                return UNFINISHED
        self.finished.append(seeds[0])
        return [{"steps": (np.arange(1), np.array([step]))} for _ in seeds]


def one_run_shards(tmp_path):
    experiment = Experiment(
        name="toy",
        components=[Component(name="a", config=Cfg(), seeds=[0, 1], shard_size=1)],
        results_dir=tmp_path / "results",
    )
    return experiment, plan_experiment(experiment)


@pytest.fixture
def checkpoint_root(tmp_path, monkeypatch):
    root = tmp_path / "checkpoints"
    monkeypatch.setenv("EXPERIMENT_CHECKPOINTS", str(root))
    return root


def test_a_run_stopped_mid_way_resumes_in_the_next_job(tmp_path, checkpoint_root):
    """A run interrupted by the end of one job continues from its checkpoint
    in the next, and its checkpoint is deleted once its result is stored.
    """
    experiment, shards = one_run_shards(tmp_path)
    first, after = StepProcess(), StepProcess()

    def ending_once_started():
        return bool(first.started)

    stopped = run_shards(
        experiment, shards[:1], first, stop=ending_once_started
    )
    resumed = run_shards(experiment, shards[:1], after, stop=never_ending)

    assert (stopped, resumed) == (0, 1)
    assert after.resumed_from == [1]
    runs = load_runs(experiment, "a")["run_id"].to_list()
    [(_, steps)] = load_metric(experiment, "a", "steps", runs)
    assert steps.tolist() == [2]
    assert not (checkpoint_root / "toy").exists()


def test_no_run_starts_once_the_job_is_ending(tmp_path, checkpoint_root):
    """A run started now could only checkpoint no progress, so it is left for
    the next job to start fresh.
    """
    experiment, shards = one_run_shards(tmp_path)
    process = StepProcess()

    def ending_after_first_run():
        return bool(process.finished)

    saved = run_shards(
        experiment, shards, process, stop=ending_after_first_run
    )

    assert saved == 1
    assert process.started == [shards[0].seeds[0]]


def test_a_stoppable_shard_holds_one_run(tmp_path, checkpoint_root):
    """Checkpoints are kept per run, so a shard of several runs cannot be split
    across them.
    """
    experiment = experiment_at(tmp_path)

    with pytest.raises(ValueError, match="a stoppable shard holds one run"):
        run_shards(
            experiment,
            plan_experiment(experiment),
            StepProcess(),
            stop=never_ending,
        )
