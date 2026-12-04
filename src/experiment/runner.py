"""Computing shards and storing what comes back.

The harness never computes a run itself. It decides which runs are outstanding,
packs them into shards, hands each shard to the function the project supplied,
and stores the results. This module is that loop, and the only place the two
sides meet.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from experiment import checkpoints
from experiment.checkpoints import UNFINISHED, Resume, Unfinished
from experiment.design import Checkpointing, Experiment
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

    With checkpointing, a shard whose runs are already stored is skipped, and
    a shard's checkpoints are deleted once its results are stored.

    Args:
        experiment: The experiment the shards belong to.
        shards: The shards this worker is to compute, in order.
        process: The project's shard function, wrapped in :class:`Resumable`
            exactly when the experiment has checkpointing.
        part: Names the part this worker writes to.
        one_chunk: With checkpointing, compute only one more chunk of each
            shard, as a cluster job of a chain does, rather than every chunk.

    Returns:
        The number of runs stored.

    Raises:
        ValueError: If ``process`` is not wrapped in :class:`Resumable` exactly
            when the experiment has checkpointing, does not return one result
            per run, or leaves a shard unfinished after every one of its
            chunks.
    """
    if isinstance(process, Resumable):
        return _resume_shards(experiment, shards, process, part, one_chunk)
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


def _resume_shards(
    experiment: Experiment,
    shards: Sequence[Shard],
    process: Resumable,
    part: str,
    one_chunk: bool,
):
    """Advance each shard by its chunks, storing those that finish."""
    checkpointing = experiment.checkpointing
    if checkpointing is None:
        raise ValueError(
            f"experiment {experiment.name!r} has no checkpointing, so its shard "
            "function must not be wrapped in Resumable"
        )

    saved = 0
    done = completed(experiment)
    with ResultWriter(experiment, part) as writer:
        for shard in shards:
            if all(run.id in done[shard.component] for run in shard.runs):
                checkpoints.discard(experiment, shard)
                continue
            results = _resume(experiment, checkpointing, shard, process, one_chunk)
            if isinstance(results, Unfinished):
                continue
            saved += writer.save(shard, list(results))
            checkpoints.discard(experiment, shard)
    return saved


def _resume(
    experiment: Experiment,
    checkpointing: Checkpointing,
    shard: Shard,
    process: Resumable,
    one_chunk: bool,
):
    """Run a shard's chunks until it finishes, or for one chunk."""
    record = experiment.component(shard.component).record
    chunks = checkpointing.chunks
    resume = Resume(checkpoints.prepare(experiment, shard), chunks)
    for _ in range(1 if one_chunk else chunks):
        results = process.process(shard.configs, shard.seeds, record, resume)
        if not isinstance(results, Unfinished):
            return results
    if one_chunk:
        return UNFINISHED
    raise ValueError(
        f"shard of component {shard.component!r} is unfinished after "
        f"{chunks} chunk(s)"
    )
