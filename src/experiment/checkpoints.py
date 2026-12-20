"""Where a checkpointed run keeps its checkpoint between cluster jobs.

The harness owns a folder per run. What a checkpoint holds, and how it is laid
out, is the project's business: the harness hands the folder to the shard
function and only ever deletes it. Like a stored result, a checkpoint belongs
to its run, not to the code that wrote it; ``--fresh`` starts runs over.

Checkpoints exist only in cluster jobs, which set ``$EXPERIMENT_CHECKPOINTS``;
folders live under ``$EXPERIMENT_CHECKPOINTS/<experiment>/<component>/<run id>/``.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
from collections.abc import Callable
from pathlib import Path

from experiment.design import Experiment
from experiment.plan import Run

__all__ = ["UNFINISHED", "Resume", "Unfinished", "clear", "discard", "prepare"]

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
    """The run's checkpoint folder, holding whatever checkpoint it has.

    Returns:
        The folder, which exists.
    """
    directory = _directory(experiment, component, run)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except FileNotFoundError:
        # A run finishing meanwhile removed a parent this had just created.
        directory.mkdir(parents=True, exist_ok=True)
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
