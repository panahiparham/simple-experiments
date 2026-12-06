"""Where a checkpointed shard keeps its checkpoints between chunks.

The harness owns a folder per shard and nothing inside it but ``harness.json``,
which records the code that wrote the checkpoints. What a checkpoint holds, and
how it is laid out, is the project's business: the harness hands the folder to
the shard function and only ever deletes it.

Checkpoints exist only in cluster jobs, which set ``$EXPERIMENT_CHECKPOINTS``;
folders live under ``$EXPERIMENT_CHECKPOINTS/<experiment>/``. Locally, a
checkpointed run is computed in one go and keeps no checkpoint.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from pathlib import Path

from experiment.design import Experiment
from experiment.plan import Shard

__all__ = ["UNFINISHED", "Resume", "Unfinished", "discard", "prepare"]

_HARNESS_FILE = "harness.json"


@dataclasses.dataclass(frozen=True)
class Resume:
    """What a checkpointed shard function is handed besides its runs.

    Attributes:
        directory: The shard's checkpoint folder, which exists. Anything in it
            besides ``harness.json`` was written by an earlier chunk.
        chunks: How many chunks each run of the shard is split into.
    """

    directory: Path
    chunks: int


class Unfinished:
    """The type of :data:`UNFINISHED`."""

    def __repr__(self) -> str:
        return "UNFINISHED"


# What a checkpointed shard function returns after a chunk that left its runs
# unfinished, once it has written a checkpoint to resume them from.
UNFINISHED = Unfinished()


def _root(experiment: Experiment) -> Path:
    configured = os.environ.get("EXPERIMENT_CHECKPOINTS")
    if not configured:
        raise ValueError(
            "EXPERIMENT_CHECKPOINTS is not set; checkpoints are kept only by "
            "cluster jobs, which set it"
        )
    return Path(configured) / experiment.name


def _directory(experiment: Experiment, shard: Shard) -> Path:
    runs = json.dumps([run.id for run in shard.runs])
    name = hashlib.sha256(runs.encode()).hexdigest()[:16]
    return _root(experiment) / shard.component / name


def prepare(experiment: Experiment, shard: Shard) -> Path:
    """The shard's checkpoint folder, emptied if other code wrote it.

    Code is told apart by ``$EXPERIMENT_CODE``, the commit a cluster job runs.
    A checkpoint from another commit may not fit this one's state, so the shard
    starts over rather than resuming it.

    Args:
        experiment: The experiment the shard belongs to.
        shard: The shard to resume.

    Returns:
        The folder, which exists and records the current code.
    """
    directory = _directory(experiment, shard)
    stamp = {
        "code": os.environ.get("EXPERIMENT_CODE", ""),
        "runs": [run.id for run in shard.runs],
    }
    marker = directory / _HARNESS_FILE
    if marker.is_file() and json.loads(marker.read_text()) == stamp:
        return directory

    shutil.rmtree(directory, ignore_errors=True)
    _make(directory)
    marker.write_text(json.dumps(stamp))
    return directory


def _make(directory: Path) -> None:
    try:
        directory.mkdir(parents=True)
    except FileNotFoundError:
        # A shard finishing meanwhile removed a parent this had just created.
        directory.mkdir(parents=True)


def discard(experiment: Experiment, shard: Shard) -> None:
    """Delete the shard's checkpoint folder, once its results are stored, and
    its component's and experiment's folders once nothing is left in them.
    """
    directory = _directory(experiment, shard)
    shutil.rmtree(directory, ignore_errors=True)
    for parent in (directory.parent, directory.parent.parent):
        try:
            parent.rmdir()
        except OSError:
            return  # another shard still keeps a checkpoint there
