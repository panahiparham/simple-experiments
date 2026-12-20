"""Computing shards and storing what comes back.

The harness never computes a run itself. It decides which runs are outstanding,
packs them into shards, hands each shard to the function the project supplied,
and stores the results. This module is that loop, and the only place the two
sides meet.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from experiment import checkpoints
from experiment.checkpoints import Resume, Unfinished
from experiment.design import Experiment
from experiment.plan import Shard
from experiment.results import ResultWriter

__all__ = ["Process", "run_shards"]


# process(configs, seeds, record) -> one result mapping per run, in the order
# given. ``record`` is the shard's component's recording spec. A stopped shard
# also gets ``resume=``: the function resumes its run from the checkpoint in
# ``Resume.directory``, if there is one, and returns the results once the run
# is complete, or writes a checkpoint there and returns ``UNFINISHED`` once
# ``Resume.should_stop()`` says the job is ending. Everything the harness knows
# about how a run is computed is here.
Process = Callable[..., Sequence[dict] | Unfinished]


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

    Args:
        experiment: The experiment the shards belong to.
        shards: The shards this worker is to compute, in order.
        process: The project's shard function.
        part: Names the part this worker writes to.
        stop: Whether the job is about to end. With it, ``process`` gets
            ``resume=``, each run resumes from and checkpoints to its own
            folder, a run left unfinished keeps its checkpoint, and no shard is
            started once it returns ``True``.

    Returns:
        The number of runs stored.

    Raises:
        ValueError: If ``process`` does not return one result per run, returns
            ``UNFINISHED`` without ``stop``, or is given ``stop`` with a shard
            of several runs.
    """
    if stop is not None:
        return _run_until_stopped(experiment, shards, process, part, stop)

    saved = 0
    with ResultWriter(experiment, part) as writer:
        for shard in shards:
            record = experiment.component(shard.component).record
            results = process(shard.configs, shard.seeds, record)
            if isinstance(results, Unfinished):
                raise ValueError(
                    f"shard of component {shard.component!r} is unfinished "
                    "although its job was not stopping"
                )
            saved += writer.save(shard, list(results))
    return saved


def _run_until_stopped(
    experiment: Experiment,
    shards: Sequence[Shard],
    process: Process,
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
            results = process(shard.configs, shard.seeds, record, resume=resume)
            if isinstance(results, Unfinished):
                continue
            saved += writer.save(shard, list(results))
            checkpoints.discard(experiment, shard.component, run)
    return saved
