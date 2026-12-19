"""Computing shards and storing what comes back.

The harness never computes a run itself. It decides which runs are outstanding,
packs them into shards, hands each shard to the function the project supplied,
and stores the results. This module is that loop, and the only place the two
sides meet.
"""

from __future__ import annotations

import dataclasses
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from experiment import checkpoints
from experiment.checkpoints import Resume, Unfinished
from experiment.design import Experiment
from experiment.plan import Shard
from experiment.results import ResultWriter

__all__ = ["Process", "Resumable", "ResumableShardFn", "ShardFn", "run_shards"]


# process(configs, seeds, record) -> one result mapping per run, in the order
# given. ``record`` is the shard's component's recording spec. Everything the
# harness knows about how a run is computed is on this line.
ShardFn = Callable[
    [Sequence[Any], Sequence[int], Mapping[str, object]], Sequence[dict]
]

# A shard function that can resume its runs from the checkpoint in
# ``Resume.directory``, if there is one. It returns the results once the runs are
# complete, and otherwise writes a checkpoint there and returns ``UNFINISHED``.
ResumableShardFn = Callable[
    [Sequence[Any], Sequence[int], Mapping[str, object], Resume],
    Sequence[dict] | Unfinished,
]


@dataclasses.dataclass(frozen=True)
class Resumable:
    """Marks a shard function as able to resume its runs from a checkpoint.

    Attributes:
        process: The project's resumable shard function.
    """

    process: ResumableShardFn


# What a project hands the harness to compute its shards.
Process = ShardFn | Resumable


def run_shards(
    experiment: Experiment,
    shards: Sequence[Shard],
    process: Process,
    *,
    part: str = "0",
    stop: Callable[[], bool] | None = None,
) -> int:
    """Compute a list of shards and store their results.

    Results are written and committed a shard at a time, so a run that is
    interrupted keeps everything its finished shards produced.

    A :class:`Resumable` shard function computes each shard in one go, with a
    scratch folder that is deleted afterwards, unless ``stop`` is given.

    Args:
        experiment: The experiment the shards belong to.
        shards: The shards this worker is to compute, in order.
        process: The project's shard function, plain or :class:`Resumable`.
        part: Names the part this worker writes to.
        stop: Whether the job is about to end. With it, each run resumes from
            and checkpoints to its own folder, a run left unfinished keeps its
            checkpoint, and no shard is started once it returns ``True``.

    Returns:
        The number of runs stored.

    Raises:
        ValueError: If ``process`` does not return one result per run, returns
            ``UNFINISHED`` from a shard computed in one go, or is given ``stop``
            without being :class:`Resumable`, or with a shard of several runs.
    """
    if stop is not None:
        if not isinstance(process, Resumable):
            raise ValueError("only a Resumable shard function can be stopped")
        return _run_until_stopped(experiment, shards, process, part, stop)
    if isinstance(process, Resumable):
        return _run_in_one_go(experiment, shards, process, part)

    saved = 0
    with ResultWriter(experiment, part) as writer:
        for shard in shards:
            record = experiment.component(shard.component).record
            results = process(shard.configs, shard.seeds, record)
            saved += writer.save(shard, list(results))
    return saved


def _run_in_one_go(
    experiment: Experiment, shards: Sequence[Shard], process: Resumable, part: str
):
    """Compute each shard in one go, keeping no checkpoint."""
    saved = 0
    with ResultWriter(experiment, part) as writer:
        for shard in shards:
            record = experiment.component(shard.component).record
            with tempfile.TemporaryDirectory(prefix="experiment-run-") as scratch:
                resume = Resume(Path(scratch), should_stop=_never)
                results = process.process(shard.configs, shard.seeds, record, resume)
            if isinstance(results, Unfinished):
                raise ValueError(
                    f"shard of component {shard.component!r} is unfinished "
                    "after computing it in one go"
                )
            saved += writer.save(shard, list(results))
    return saved


def _never():
    return False


def _run_until_stopped(
    experiment: Experiment,
    shards: Sequence[Shard],
    process: Resumable,
    part: str,
    stop: Callable[[], bool],
):
    """Compute one-run shards from their checkpoints until ``stop`` says the job
    is ending, storing those that finish.
    """
    saved = 0
    with ResultWriter(experiment, part) as writer:
        for shard in shards:
            if len(shard) != 1:
                raise ValueError(
                    f"shard of component {shard.component!r} has {len(shard)} "
                    "runs; a stoppable shard holds one run"
                )
            # Starting a run now would only write a checkpoint of no progress.
            if stop():
                break
            run = shard.runs[0]
            record = experiment.component(shard.component).record
            directory = checkpoints.prepare(experiment, shard.component, run)
            resume = Resume(directory, should_stop=stop)
            results = process.process(shard.configs, shard.seeds, record, resume)
            if isinstance(results, Unfinished):
                continue
            saved += writer.save(shard, list(results))
            checkpoints.discard(experiment, shard.component, run)
    return saved
