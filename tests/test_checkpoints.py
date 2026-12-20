from __future__ import annotations

import dataclasses

import pytest

from experiment import checkpoints
from experiment.design import Component, Experiment
from experiment.plan import Run


@dataclasses.dataclass(frozen=True)
class Cfg:
    LR: float = 1.0


@pytest.fixture
def experiment(tmp_path):
    return Experiment(
        name="toy",
        components=[Component(name="a", config=Cfg(), seeds=[0, 1])],
        results_dir=tmp_path / "results",
    )


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "checkpoints"
    monkeypatch.setenv("EXPERIMENT_CHECKPOINTS", str(root))
    monkeypatch.setenv("EXPERIMENT_CODE", "abc123")
    return root


FIRST = Run(Cfg(), 0)
SECOND = Run(Cfg(), 1)


class TestPrepare:
    def test_each_run_gets_its_own_folder_under_the_root(self, experiment, root):
        """A run's folder is found by its id, whichever shard it is packed in."""
        directory = checkpoints.prepare(experiment, "a", FIRST)

        assert directory == root / "toy" / "a" / FIRST.id
        assert directory.is_dir()
        assert checkpoints.prepare(experiment, "a", SECOND) != directory

    def test_a_checkpoint_from_the_same_code_is_kept(self, experiment, root):
        """A later job of the same dispatch resumes what the last one wrote."""
        directory = checkpoints.prepare(experiment, "a", FIRST)
        (directory / "state").write_text("halfway")

        again = checkpoints.prepare(experiment, "a", FIRST)

        assert (again / "state").read_text() == "halfway"

    def test_a_checkpoint_from_other_code_is_discarded(
        self, experiment, root, monkeypatch
    ):
        """Another commit's state may not fit this code, so the run restarts."""
        directory = checkpoints.prepare(experiment, "a", FIRST)
        (directory / "state").write_text("halfway")
        monkeypatch.setenv("EXPERIMENT_CODE", "def456")

        again = checkpoints.prepare(experiment, "a", FIRST)

        assert not (again / "state").exists()

    def test_a_job_without_a_checkpoint_root_is_refused(
        self, experiment, monkeypatch
    ):
        """Only cluster jobs keep checkpoints, and they say where."""
        monkeypatch.delenv("EXPERIMENT_CHECKPOINTS", raising=False)

        with pytest.raises(ValueError, match="EXPERIMENT_CHECKPOINTS is not set"):
            checkpoints.prepare(experiment, "a", FIRST)


class TestDiscard:
    def test_the_last_run_takes_its_empty_parents_with_it(self, experiment, root):
        """Nothing is left behind under the root once every run is stored."""
        checkpoints.prepare(experiment, "a", FIRST)

        checkpoints.discard(experiment, "a", FIRST)

        assert not (root / "toy").exists()

    def test_another_runs_checkpoint_is_kept(self, experiment, root):
        """Discarding one run leaves the others resumable."""
        checkpoints.prepare(experiment, "a", FIRST)
        other = checkpoints.prepare(experiment, "a", SECOND)

        checkpoints.discard(experiment, "a", FIRST)

        assert not (root / "toy" / "a" / FIRST.id).exists()
        assert other.is_dir()


class TestClear:
    @pytest.fixture
    def two_components(self, tmp_path):
        return Experiment(
            name="toy",
            components=[
                Component(name="a", config=Cfg(), seeds=[0]),
                Component(name="b", config=Cfg(), seeds=[0]),
            ],
            results_dir=tmp_path / "results",
        )

    def test_clearing_a_component_leaves_the_others(self, two_components, root):
        """--fresh on one component starts only that component over."""
        checkpoints.prepare(two_components, "a", FIRST)
        kept = checkpoints.prepare(two_components, "b", FIRST)

        checkpoints.clear(two_components, ["a"])

        assert not (root / "toy" / "a").exists()
        assert kept.is_dir()

    def test_clearing_without_components_clears_the_experiment(
        self, two_components, root
    ):
        """Components the experiment no longer declares go too."""
        checkpoints.prepare(two_components, "a", FIRST)
        (root / "toy" / "dropped").mkdir()

        checkpoints.clear(two_components, None)

        assert not (root / "toy").exists()

    def test_clearing_no_components_clears_nothing(self, two_components, root):
        kept = checkpoints.prepare(two_components, "a", FIRST)

        checkpoints.clear(two_components, [])

        assert kept.is_dir()

    def test_clearing_outside_a_cluster_job_does_nothing(
        self, two_components, monkeypatch
    ):
        """Only cluster jobs keep checkpoints, so a local --fresh has none."""
        monkeypatch.delenv("EXPERIMENT_CHECKPOINTS", raising=False)

        checkpoints.clear(two_components, None)
