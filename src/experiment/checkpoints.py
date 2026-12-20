"""Where a checkpointed run keeps its checkpoint between cluster jobs.

The harness owns a folder per run and nothing inside it but ``harness.json``,
which records the code that wrote the checkpoint. What a checkpoint holds, and
how it is laid out, is the project's business: the harness hands the folder to
the shard function and only ever deletes it.

Checkpoints exist only in cluster jobs, which set ``$EXPERIMENT_CHECKPOINTS``;
folders live under ``$EXPERIMENT_CHECKPOINTS/<experiment>/<component>/<run id>/``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path

from experiment.design import Experiment
from experiment.plan import Run

__all__ = ["UNFINISHED", "Resume", "Unfinished", "clear", "discard", "prepare"]

_HARNESS_FILE = "harness.json"


@dataclasses.dataclass(frozen=True)
class Resume:
    """What a checkpointed shard function is handed besides its runs.

    Attributes:
        directory: The run's checkpoint folder, which exists.
        should_stop: Whether the job is about to end, so the function should
            write a checkpoint and return ``UNFINISHED`` at its next chance.
    """

    directory: Path
    should_stop: Callable[[], bool]


class Unfinished:
    """The type of :data:`UNFINISHED`."""

    def __repr__(self) -> str:
        return "UNFINISHED"


# What a checkpointed shard function returns when it stops before its runs are
# complete, once it has written a checkpoint to resume them from.
UNFINISHED = Unfinished()


def _directory(experiment: Experiment, component: str, run: Run) -> Path:
    configured = os.environ.get("EXPERIMENT_CHECKPOINTS")
    if not configured:
        raise ValueError(
            "EXPERIMENT_CHECKPOINTS is not set; checkpoints are kept only by "
            "cluster jobs, which set it"
        )
    return Path(configured) / experiment.name / component / run.id


def prepare(experiment: Experiment, component: str, run: Run) -> Path:
    """The run's checkpoint folder, emptied if other code wrote it.

    Code is told apart by ``$EXPERIMENT_CODE``, the commit a cluster job runs.
    A checkpoint from another commit may not fit this one's state, so the run
    starts over rather than resuming it.

    Returns:
        The folder, which exists and records the current code.
    """
    directory = _directory(experiment, component, run)
    stamp = {"code": os.environ.get("EXPERIMENT_CODE", "")}
    marker = directory / _HARNESS_FILE
    if marker.is_file() and json.loads(marker.read_text()) == stamp:
        return directory

    shutil.rmtree(directory, ignore_errors=True)
    try:
        directory.mkdir(parents=True)
    except FileNotFoundError:
        # A run finishing meanwhile removed a parent this had just created.
        directory.mkdir(parents=True)
    marker.write_text(json.dumps(stamp))
    return directory


def discard(experiment: Experiment, component: str, run: Run) -> None:
    """Delete the run's checkpoint folder, once its result is stored, and its
    component's and experiment's folders once nothing is left in them.
    """
    directory = _directory(experiment, component, run)
    shutil.rmtree(directory, ignore_errors=True)
    for parent in (directory.parent, directory.parent.parent):
        try:
            parent.rmdir()
        except OSError:
            return  # another run still keeps a checkpoint there


def clear(experiment: Experiment, components: list[str] | None) -> None:
    """Delete the checkpoints of ``components``, or with ``None`` every
    checkpoint of the experiment, so their runs start over.

    Outside a cluster job ``$EXPERIMENT_CHECKPOINTS`` is unset and there are no
    checkpoints to delete.
    """
    configured = os.environ.get("EXPERIMENT_CHECKPOINTS")
    if not configured:
        return
    root = Path(configured) / experiment.name
    targets = [root] if components is None else [root / c for c in components]
    for directory in targets:
        shutil.rmtree(directory, ignore_errors=True)
