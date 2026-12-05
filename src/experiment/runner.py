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
from experiment.results import ResultWriter, completed

__all__ = ["Process", "Resumable", "ResumableShardFn", "ShardFn", "run_shards"]


# process(configs, seeds, record) -> one result mapping per run, in the order
# given. ``record`` is the shard's component's recording spec. Everything the
# harness knows about how a run is computed is on this line.
ShardFn = Callable[
    [Sequence[Any], Sequence[int], Mapping[str, object]], Sequence[dict]
]

# The shard function of an experiment with checkpointing. It computes one more
# chunk of its runs, resuming from the checkpoint in ``Resume.directory`` if
# there is one. It returns the results once the runs are complete, and otherwise
# writes a checkpoint there and returns ``UNFINISHED``.
ResumableShardFn = Callable[
    [Sequence[Any], Sequence[int], Mapping[str, object], Resume],
    Sequence[dict] | Unfinished,
]


@dataclasses.dataclass(frozen=True)
class Resumable:
    """Marks a shard function as computing its runs a chunk at a time.

    An experiment with checkpointing is run with ``Resumable(process)``, and one
    without it with a plain :data:`ShardFn`.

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
    one_chunk: bool = False,
) -> int:
    """Compute a list of shards and store their results.

    Results are written and committed a shard at a time, so a run that is
    interrupted keeps everything its finished shards produced.

    A checkpointed experiment's shards are computed in one go, as a single
    chunk with a scratch folder that is deleted afterwards, unless
    ``one_chunk`` makes this a cluster job of a chain.

    Args:
        experiment: The experiment the shards belong to.
        shards: The shards this worker is to compute, in order.
        process: The project's shard function, wrapped in :class:`Resumable`
            exactly when the experiment has checkpointing.
        part: Names the part this worker writes to.
        one_chunk: With checkpointing, compute one more of each shard's chunks
            from its checkpoint, as a cluster job of a chain does. Shards
            whose runs are already stored are skipped, and a shard's
            checkpoints are deleted once its results are stored.

    Returns:
        The number of runs stored.

    Raises:
        ValueError: If ``process`` is not wrapped in :class:`Resumable` exactly
            when the experiment has checkpointing, does not return one result
            per run, or returns ``UNFINISHED`` from a shard computed in one go.
    """
    if isinstance(process, Resumable):
        if experiment.checkpointing is None:
            raise ValueError(
                f"experiment {experiment.name!r} has no checkpointing, so its "
                "shard function must not be wrapped in Resumable"
            )
        if one_chunk:
            return _advance_shards(experiment, shards, process, part)
        return _run_in_one_go(experiment, shards, process, part)
    if experiment.checkpointing is not None:
        raise ValueError(
            f"experiment {experiment.name!r} has checkpointing, so its shard "
            "function must be wrapped in Resumable"
        )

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
    """Compute each shard as one chunk, keeping no checkpoint."""
    saved = 0
    with ResultWriter(experiment, part) as writer:
        for shard in shards:
            record = experiment.component(shard.component).record
            with tempfile.TemporaryDirectory(prefix="experiment-chunk-") as scratch:
                resume = Resume(Path(scratch), chunks=1)
                results = process.process(shard.configs, shard.seeds, record, resume)
            if isinstance(results, Unfinished):
                raise ValueError(
                    f"shard of component {shard.component!r} is unfinished after "
                    "its only chunk"
                )
            saved += writer.save(shard, list(results))
    return saved


def _advance_shards(
    experiment: Experiment, shards: Sequence[Shard], process: Resumable, part: str
):
    """Compute one more chunk of each shard, storing those that finish."""
    checkpointing = experiment.checkpointing
    if checkpointing is None:
        raise ValueError(f"experiment {experiment.name!r} has no checkpointing")

    saved = 0
    done = completed(experiment)
    with ResultWriter(experiment, part) as writer:
        for shard in shards:
            if all(run.id in done[shard.component] for run in shard.runs):
                checkpoints.discard(experiment, shard)
                continue
            record = experiment.component(shard.component).record
            directory = checkpoints.prepare(experiment, shard)
            resume = Resume(directory, checkpointing.chunks)
            results = process.process(shard.configs, shard.seeds, record, resume)
            if isinstance(results, Unfinished):
                continue
            saved += writer.save(shard, list(results))
            checkpoints.discard(experiment, shard)
    return saved
