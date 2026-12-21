"""The command line every experiment's ``run.py`` shares.

One entry point with a mode as its first argument. The same command means the
same thing whether the work happens here or on a cluster - ``--slurm`` is the
only difference between running a sweep locally and running it as a cluster
array.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import pickle
import signal
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

from experiment import chain, checkpoints, slurm
from experiment.design import Component, Experiment
from experiment.plan import (
    Phase,
    assign_slots,
    component_runs,
    pack_shards,
    plan_experiment,
)
from experiment.results import (
    _mirrored_clusters,
    _mirrored_runs,
    _parts_dir,
    clear_results,
    completed,
    delete_runs,
    merge_parts,
    stored_runs,
)
from experiment.runner import Process, run_shards

__all__ = ["parse_overrides", "run"]


MODES = ("single", "sweep", "status", "delete", "queue", "sync", "logs")


def parse_overrides(assignments: Sequence[str]) -> dict[str, str]:
    """Parse ``--set PATH=VALUE`` assignments into a mapping.

    Values stay as text here. They are read as the type of the field they
    replace when they reach a component's config, so one override can span
    components that type the same path differently.

    Args:
        assignments: The ``PATH=VALUE`` strings as given on the command line.

    Returns:
        A ``{dotted path: text value}`` mapping. A path given twice keeps the
        last value.

    Raises:
        SystemExit: If an assignment has no ``=``, or names no path.
    """
    overrides: dict[str, str] = {}
    for assignment in assignments:
        path, separator, value = assignment.partition("=")
        if not separator or not path.strip():
            raise SystemExit(
                f"--set expects PATH=VALUE, e.g. --set AGENT_HYPERS.LR=0.001; "
                f"got {assignment!r}"
            )
        overrides[path.strip()] = value
    return overrides


def _add_override_flag(parser: argparse.ArgumentParser) -> None:
    """Add the ``--set`` flag, which every mode that runs work accepts."""
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="override a config field, e.g. --set AGENT_HYPERS.LR=0.001",
    )


def _add_fresh_flags(parser: argparse.ArgumentParser) -> None:
    """Add ``--fresh``, and the ``--yes`` it needs before deleting anything."""
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--yes", action="store_true")


def _start_fresh(
    experiment: Experiment, targets: dict[str, list[str]] | None, *, yes: bool
) -> bool:
    """Delete the stored runs a ``--fresh`` run replaces.

    ``None`` targets every stored result, including those of components the
    experiment no longer declares.

    Returns:
        Whether to go ahead. Without ``yes`` the targets are only reported.
    """
    if targets is None:
        if yes:
            clear_results(experiment)
        verb = "deleted" if yes else "would delete"
        print(f"[{experiment.name}] {verb} every stored result")
    for component, run_ids in (targets or {}).items():
        label = f"[{experiment.name}:{component}]"
        if not yes:
            print(f"{label} would delete {len(run_ids)} run(s)")
            continue
        removed = delete_runs(experiment, component, run_ids)
        print(f"{label} deleted {removed} run(s)")
    if not yes:
        print(f"[{experiment.name}] pass --yes to delete them and run fresh")
    return yes


def _at_least_one(text: str) -> int:
    """Read a command-line count that must be at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1; got {value}")
    return value


def _one_component(experiment: Experiment, name: str | None) -> Component:
    """Pick the component a single run belongs to.

    Args:
        experiment: The experiment being run.
        name: The requested component, or ``None`` to take the only one.

    Returns:
        The component.

    Raises:
        SystemExit: If the name is unknown, or omitted when there is a choice.
    """
    if name is not None:
        try:
            return experiment.component(name)
        except KeyError as error:
            raise SystemExit(str(error)) from None
    if len(experiment.components) == 1:
        return experiment.components[0]
    defined = sorted(c.name for c in experiment.components)
    raise SystemExit(
        f"[{experiment.name}] single needs --component NAME (one of: {defined})"
    )


def _single_parser() -> argparse.ArgumentParser:
    """The options ``single`` takes."""
    parser = argparse.ArgumentParser(prog="run.py single")
    parser.add_argument("--component", default=None)
    parser.add_argument("--seed", type=int, default=0)
    _add_override_flag(parser)
    _add_fresh_flags(parser)
    return parser


def _single_only(experiment: Experiment, args: argparse.Namespace) -> Component:
    """The component a single run uses: its base config, for one seed."""
    component = _one_component(experiment, args.component)
    return dataclasses.replace(
        component, sweep={}, seeds=(args.seed,), shard_size=None
    )


def _single(experiment: Experiment, process: Process, argv: list[str]) -> None:
    """Run one seed of one component, from its base config.

    The component's sweep is ignored - a single run is the base config, plus
    whatever ``--set`` overrides were given.
    """
    args = _single_parser().parse_args(argv)

    if args.fresh:
        targets = _fresh_targets(experiment, "single", args)
        if not _start_fresh(experiment, targets, yes=args.yes):
            return

    only = _single_only(experiment, args)
    scoped = dataclasses.replace(experiment, components=(only,))
    overrides = parse_overrides(args.overrides)
    shards = plan_experiment(scoped, done=completed(scoped), overrides=overrides)
    label = f"[{experiment.name}:{only.name}]"
    if not shards:
        print(f"{label} seed {args.seed} is already stored")
        return

    saved = run_shards(experiment, shards, process)
    merge_parts(experiment, [only.name])
    print(f"{label} stored {saved} run(s) for seed {args.seed}")


def _delete_targets(
    experiment: Experiment, args: argparse.Namespace
) -> tuple[str, list[str]]:
    """Resolve what ``delete`` should act on: a component name and run ids.

    ``--run-id`` bypasses recomputing the component's current runs entirely,
    for a run whose config has since changed and so no longer resolves to the
    same id. Without ``--seed`` or ``--run-id``, every stored run of the
    component is targeted, including ones from earlier configs.

    Raises:
        SystemExit: If the given flags don't identify a component.
    """
    if args.run_ids is not None and args.component is None:
        raise SystemExit("--run-id needs --component")
    if args.run_ids is not None:
        return args.component, list(args.run_ids)

    if args.component is None:
        raise SystemExit("delete needs --component")
    picked = _one_component(experiment, args.component)
    if args.seeds is None:
        return picked.name, sorted(stored_runs(experiment)[picked.name])
    overrides = parse_overrides(args.overrides)
    seeds = set(args.seeds)
    targets = [run.id for run in component_runs(picked, overrides) if run.seed in seeds]
    return picked.name, targets


def _delete(experiment: Experiment, cluster: _Cluster, argv: list[str]) -> None:
    """Delete stored runs, targeted by component+seed or given directly by id.

    Runs mirrored from a cluster are deleted there too, or the next sync would
    bring them back. A sync of each first finds the runs it has finished since
    the last.
    """
    parser = argparse.ArgumentParser(prog="run.py delete")
    parser.add_argument("--component", default=None)
    parser.add_argument("--seed", dest="seeds", type=int, nargs="+", default=None)
    parser.add_argument("--run-id", dest="run_ids", nargs="+", default=None)
    parser.add_argument("--yes", action="store_true")
    _add_override_flag(parser)
    args = parser.parse_args(argv)

    mirrored = _mirrored_clusters(experiment)
    if mirrored and args.yes and slurm.is_queued(
        label=experiment.name, config_path=cluster.config
    ):
        raise SystemExit(
            f"[{experiment.name}] jobs are still queued on the cluster and could "
            "store these runs again; delete once they finish"
        )
    for name in mirrored:
        slurm.fetch(experiment, config_path=cluster.config, cluster=name)

    component, targets = _delete_targets(experiment, args)

    label = f"[{experiment.name}:{component}]"
    if not targets:
        print(f"{label} no matching run(s)")
        return
    if not args.yes:
        for target in targets:
            print(f"{label} would delete {target}")
        print(f"{label} {len(targets)} run(s); pass --yes to delete")
        return

    for name in mirrored:
        on_cluster = sorted(set(targets) & _mirrored_runs(experiment, component, name))
        if not on_cluster:
            continue
        removed = slurm.delete_runs(
            experiment, component, on_cluster, config_path=cluster.config, cluster=name
        )
        print(f"{label} deleted {removed} run(s) on {name}")
    removed = delete_runs(experiment, component, targets)
    print(f"{label} deleted {removed} run(s)")


def _sweep_parser() -> argparse.ArgumentParser:
    """The options ``sweep`` takes, as launcher and as worker."""
    parser = argparse.ArgumentParser(prog="run.py sweep")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--parallel-shards", type=_at_least_one, default=None)
    parser.add_argument("--component", nargs="+", default=None)
    _add_override_flag(parser)
    _add_fresh_flags(parser)
    # A local sweep does all three steps itself. A cluster sweep schedules them
    # as separate jobs, so each is reachable on its own: decide the plan once,
    # work through it in parallel, then merge what the workers wrote. Set by the
    # launcher, not by hand.
    parser.add_argument("--write-plan", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--plan", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker-index", type=int, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument("--part", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--merge-only", action="store_true", help=argparse.SUPPRESS
    )
    # A worker of a checkpointed cluster job: runs resume from their
    # checkpoints and stop when the job is about to end.
    parser.add_argument("--checkpoint", action="store_true", help=argparse.SUPPRESS)
    # A merge job of a checkpointed chain: resubmits the runs left unfinished.
    parser.add_argument("--chain", default=None, help=argparse.SUPPRESS)
    return parser


class _JobEnd:
    """Set by the SIGUSR1 Slurm sends a checkpointed job before its time limit,
    and passed on to the processes running the worker's slots.
    """

    def __init__(self) -> None:
        self.ending = False
        self._children: list[subprocess.Popen] = []

    def __call__(self, signum: int, frame: FrameType | None) -> None:
        self.ending = True
        for child in self._children:
            child.send_signal(signum)

    def adopt(self, child: subprocess.Popen) -> None:
        self._children.append(child)
        if self.ending:
            child.send_signal(signal.SIGUSR1)

    def stop(self) -> bool:
        return self.ending


def _run_workers(
    plan_path: Path, parts: list[str], job_end: _JobEnd | None = None
) -> None:
    """Run one child process per worker and wait for all of them.

    Each child re-invokes this experiment's ``run.py``, so it inherits whatever
    environment the parent was started with - single-threaded XLA included.

    Raises:
        SystemExit: If any worker exits non-zero.
    """
    checkpoint = ["--checkpoint"] if job_end else []
    children = []
    for index, part in enumerate(parts):
        child = subprocess.Popen(
            [
                sys.executable,
                sys.argv[0],
                "sweep",
                "--plan",
                str(plan_path),
                "--worker-index",
                str(index),
                "--part",
                part,
                *checkpoint,
            ]
        )
        children.append(child)
        if job_end:
            job_end.adopt(child)
    codes = [child.wait() for child in children]
    if any(codes):
        raise SystemExit(f"worker(s) failed with exit codes {codes}")


def _run_slots(
    experiment: Experiment, phase: Phase, part: str, job_end: _JobEnd | None
) -> None:
    """Run each of a phase's slots in its own process and wait for all of them.

    Each slot is handed a one-slot phase, so it runs its shards in turn like any
    worker and writes a part of its own.
    """
    directory = _parts_dir(experiment)
    directory.mkdir(parents=True, exist_ok=True)
    # Tasks of concurrent dispatches share a part name, so the slot file needs
    # a name of its own or one task could hand another its shards.
    handle, name = tempfile.mkstemp(
        dir=directory, prefix=f"slots-{part}-", suffix=".pickle"
    )
    path = Path(name)
    with os.fdopen(handle, "wb") as file:
        pickle.dump([[Phase(phase.component, (slot,))] for slot in phase.slots], file)
    try:
        parts = [f"{part}-{index}" for index in range(len(phase.slots))]
        _run_workers(path, parts, job_end)
    finally:
        path.unlink(missing_ok=True)


def _run_phases(
    experiment: Experiment,
    phases: list[Phase],
    process: Process,
    part: str,
    job_end: _JobEnd | None = None,
) -> tuple[int, int]:
    """Run a worker's phases in turn.

    Returns:
        The runs stored and the shards run by this process. Slot processes
        report their own.
    """
    stop = job_end.stop if job_end else None
    saved = ran = 0
    for phase in phases:
        if job_end and job_end.ending:
            break
        if len(phase.slots) == 1:
            shards = phase.slots[0]
            saved += run_shards(experiment, shards, process, part=part, stop=stop)
            ran += len(shards)
            continue
        _run_slots(experiment, phase, part, job_end)
    return saved, ran


def _fresh_targets(
    experiment: Experiment, mode: str, args: argparse.Namespace
) -> dict[str, list[str]] | None:
    """What ``--fresh`` deletes for a mode's arguments; ``None`` is everything.

    A single run replaces its own run, and a sweep the named components whole,
    or with none named the entire store.
    """
    if mode == "single":
        only = _single_only(experiment, args)
        overrides = parse_overrides(args.overrides)
        return {only.name: [run.id for run in component_runs(only, overrides)]}
    if args.component is None:
        return None
    stored = stored_runs(experiment)
    picked = _select(experiment, args.component)
    return {c.name: sorted(stored[c.name]) for c in picked}


def _merge(experiment: Experiment, args: argparse.Namespace) -> None:
    """Merge what a cluster sweep's workers wrote."""
    merged = merge_parts(experiment, args.component)
    print(f"[{experiment.name}] merged {merged} run(s)")
    if args.chain is not None:
        _continue_chain(experiment, Path(args.chain))


def _plan(experiment: Experiment, args: argparse.Namespace):
    """The shards a sweep's arguments still leave to run."""
    return plan_experiment(
        experiment,
        done=completed(experiment),
        overrides=parse_overrides(args.overrides),
        components=args.component,
        shard_size=args.shard_size,
    )


def _write_plan(experiment: Experiment, args: argparse.Namespace):
    """Write each cluster worker's share of the plan to ``args.write_plan``."""
    plan = _plan(experiment, args)
    # One entry per worker, uncapped: a cluster array is sized when it is
    # submitted, which is before this runs, so every task must find a share
    # waiting for it even if that share is empty.
    path = Path(args.write_plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    assignments = assign_slots(
        experiment, plan, max(1, args.num_workers),
        parallel_shards=args.parallel_shards,
    )
    path.write_bytes(pickle.dumps(assignments))
    runs = sum(len(shard) for shard in plan)
    print(
        f"[{experiment.name}] planned {runs} run(s) in {len(plan)} shard(s) "
        f"for {args.num_workers} worker(s) -> {path}"
    )
    return assignments


def _continue_chain(experiment: Experiment, path: Path) -> None:
    """Replan a checkpointed chain's unfinished runs and submit its next link."""
    spec = chain.read(path)
    plan_args = _sweep_parser().parse_args(spec.plan)
    workers = [
        index
        for index, phases in enumerate(_write_plan(experiment, plan_args))
        if phases
    ]
    if not workers:
        print(f"[{experiment.name}] chain finished: every run is stored")
        return
    if chain.links_used(path) >= spec.links:
        print(
            f"[{experiment.name}] chain used all {spec.links} sweep job(s); the "
            "runs planned above stay unfinished, their checkpoints kept"
        )
        return
    chain.submit_link(path, workers)
    print(f"[{experiment.name}] resubmitted worker(s) {workers}")


def _sweep(experiment: Experiment, process: Process, argv: list[str]) -> None:
    """Run every outstanding run of an experiment, across a pool of workers.

    The plan is built once, by whichever process the user invoked, and each
    worker is handed its share. Workers recomputing it would each see a
    different set of stored results depending on when they started, and could
    then disagree about which of them owns a run.
    """
    args = _sweep_parser().parse_args(argv)

    if args.merge_only:
        _merge(experiment, args)
        return

    if args.plan is not None:
        if args.worker_index is None:
            raise SystemExit("--plan needs --worker-index")
        plan = pickle.loads(Path(args.plan).read_bytes())  # noqa: S301
        phases = plan[args.worker_index]
        part = args.part or str(args.worker_index)
        job_end = None
        if args.checkpoint:
            job_end = _JobEnd()
            signal.signal(signal.SIGUSR1, job_end)
        saved, ran = _run_phases(experiment, phases, process, part, job_end)
        if ran or not phases:
            print(
                f"[{experiment.name}] worker {part} stored "
                f"{saved} run(s) from {ran} shard(s)"
            )
        return

    if args.fresh:
        targets = _fresh_targets(experiment, "sweep", args)
        if not _start_fresh(experiment, targets, yes=args.yes):
            return
        checkpoints.clear(experiment, args.component)

    if args.write_plan is not None:
        _write_plan(experiment, args)
        return

    plan = _plan(experiment, args)
    if not plan:
        print(f"[{experiment.name}] nothing to run; every run is already stored")
        return

    runs = sum(len(shard) for shard in plan)
    workers = max(1, min(args.num_workers, len(plan)))
    print(
        f"[{experiment.name}] {runs} run(s) in {len(plan)} shard(s) "
        f"across {workers} worker(s)"
    )

    assignments = assign_slots(
        experiment, plan, workers, parallel_shards=args.parallel_shards
    )
    if workers == 1:
        _run_phases(experiment, assignments[0], process, "0")
    else:
        plan_path = _parts_dir(experiment) / "plan.pickle"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_bytes(pickle.dumps(assignments))
        try:
            _run_workers(plan_path, [str(index) for index in range(workers)])
        finally:
            plan_path.unlink(missing_ok=True)

    merged = merge_parts(experiment, args.component)
    print(f"[{experiment.name}] stored {merged} run(s)")


def _select(experiment: Experiment, names: list[str] | None) -> list[Component]:
    """The components a mode is to act on, in the order they are declared.

    Raises:
        SystemExit: If a name is not one the experiment defines.
    """
    if names is None:
        return list(experiment.components)
    try:
        return [experiment.component(name) for name in names]
    except KeyError as error:
        raise SystemExit(str(error)) from None


def _status(experiment: Experiment, cluster: _Cluster, argv: list[str]) -> None:
    """Report how much of an experiment is done and how much is left.

    Reads only the results directory, so it answers the same either side of a
    cluster run and needs no connection to one. With ``--slurm`` it also reports
    what a dispatch would request, read from the cluster config alone.
    """
    parser = argparse.ArgumentParser(prog="run.py status")
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--parallel-shards", type=_at_least_one, default=None)
    parser.add_argument("--component", nargs="+", default=None)
    _add_override_flag(parser)
    args = parser.parse_args(argv)

    overrides = parse_overrides(args.overrides)
    stored = completed(experiment)
    total_runs = total_done = total_shards = useful_workers = 0
    for component in _select(experiment, args.component):
        runs = component_runs(component, overrides)
        done = stored.get(component.name, set())
        pending = [run for run in runs if run.id not in done]
        size = (
            args.shard_size
            if args.shard_size is not None
            else component.shard_size
        )
        shards = pack_shards(component.name, pending, size)
        total_runs += len(runs)
        total_done += len(runs) - len(pending)
        total_shards += len(shards)
        parallel = (
            args.parallel_shards
            if args.parallel_shards is not None
            else component.parallel_shards
        )
        useful_workers += math.ceil(len(shards) / parallel)
        print(
            f"[{component.name}] {len(runs)} run(s): "
            f"{len(runs) - len(pending)} done, {len(pending)} pending "
            f"in {len(shards)} shard(s)"
        )

    summary = (
        f"{experiment.name}: {total_runs} run(s), {total_done} done, "
        f"{total_runs - total_done} pending"
    )
    if total_shards:
        summary += (
            f" in {total_shards} shard(s) -> up to --num-workers {useful_workers}"
        )
    print(summary)

    if cluster.enabled:
        slurm.report_resources(
            experiment, config_path=cluster.config, cluster=cluster.name
        )


@dataclasses.dataclass(frozen=True)
class _Cluster:
    """The ``--slurm`` options, taken out of a mode's own arguments."""

    enabled: bool = False
    dry_run: bool = False
    config: str | None = None
    wip: bool = False
    name: str | None = None
    chain: int = 1


# The cluster flags that take a value, each with what its error calls that value.
_CLUSTER_VALUES = {
    "--slurm-config": "a path",
    "--cluster": "a name",
    "--chk": "the most jobs a run may take",
}


def _split_cluster_flags(argv: list[str]) -> tuple[list[str], _Cluster]:
    """Split the cluster flags out of ``argv``, leaving the mode's own.

    Hand-rolled rather than argparse so a mode's options - which differ per mode -
    can never be consumed, reordered or prefix-abbreviated on their way through.

    Raises:
        SystemExit: If ``--slurm-config``, ``--cluster`` or ``--chk`` is given
            without a value, or ``--chk`` with one that is not a count of at
            least 1.
    """
    rest: list[str] = []
    enabled = dry_run = wip = False
    values: dict[str, str] = {}
    index = 0
    while index < len(argv):
        argument = argv[index]
        flag = argument.split("=", 1)[0]
        if argument == "--slurm":
            enabled = True
        elif argument == "--slurm-dry-run":
            enabled = dry_run = True  # implies --slurm; passing both is redundant
        elif argument == "--wip":
            wip = True
        elif argument in _CLUSTER_VALUES:
            index += 1
            if index >= len(argv):
                raise SystemExit(f"{argument} needs {_CLUSTER_VALUES[argument]}")
            values[argument] = argv[index]
        elif flag in _CLUSTER_VALUES:
            values[flag] = argument.split("=", 1)[1]
        else:
            rest.append(argument)
        index += 1
    return rest, _Cluster(
        enabled=enabled,
        dry_run=dry_run,
        config=values.get("--slurm-config"),
        wip=wip,
        name=values.get("--cluster"),
        chain=_chain(values.get("--chk", "1")),
    )


def _chain(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise SystemExit(f"--chk needs a count of at least 1; got {text!r}")
    return int(text)


def _require_wip_dispatch(
    experiment: Experiment, mode: str, cluster: _Cluster
) -> None:
    """Refuse ``--wip`` wherever it would have no effect."""
    if cluster.wip and not (cluster.enabled and mode in ("single", "sweep")):
        raise SystemExit(
            f"[{experiment.name}] --wip only applies to single or sweep with --slurm"
        )
    if cluster.chain > 1 and not (cluster.enabled and mode == "sweep"):
        raise SystemExit(
            f"[{experiment.name}] --chk only applies to sweep with --slurm"
        )


def _sync(experiment: Experiment, cluster: _Cluster, argv: list[str]) -> None:
    """Sync results with the cluster, or with ``--push`` send them there."""
    parser = argparse.ArgumentParser(prog="run.py sync")
    parser.add_argument(
        "--push",
        action="store_true",
        help="send the local databases to the cluster instead of fetching",
    )
    args = parser.parse_args(argv)

    if args.push:
        slurm.push(experiment, config_path=cluster.config, cluster=cluster.name)
        print(f"[{experiment.name}] pushed local results to the cluster")
        return

    slurm.fetch(experiment, config_path=cluster.config, cluster=cluster.name)
    print(f"[{experiment.name}] mirrored the cluster's results")


def _require_checkpointable(
    experiment: Experiment, args: argparse.Namespace
) -> None:
    """Refuse ``--chk`` for a sweep whose runs cannot each checkpoint alone."""
    label = experiment.name
    for component in _select(experiment, args.component):
        size = args.shard_size or component.shard_size
        if size != 1:
            raise SystemExit(
                f"[{label}] --chk needs shards of one run; component "
                f"{component.name!r} has shard_size={size}"
            )


def _dispatch(
    experiment: Experiment,
    process: Process,
    cluster: _Cluster,
    mode: str,
    argv: list[str],
) -> None:
    """Run ``single`` or ``sweep`` on the cluster.

    ``--fresh`` goes with the job, which clears the cluster's results. The local
    ones are cleared too, or a later sync would keep them over the new runs.
    """
    parser = _single_parser() if mode == "single" else _sweep_parser()
    args = parser.parse_args(argv)
    checkpoint = cluster.chain > 1
    if checkpoint:
        _require_checkpointable(experiment, args)
    if args.fresh and not args.yes:
        _start_fresh(experiment, _fresh_targets(experiment, mode, args), yes=False)
        return

    slurm.dispatch(
        experiment=experiment,
        run_py=Path(sys.argv[0]).resolve(),
        mode=mode,
        argv=argv,
        config_path=cluster.config,
        cluster=cluster.name,
        dry_run=cluster.dry_run,
        wip=cluster.wip,
        links=cluster.chain,
    )
    if args.fresh and not cluster.dry_run:
        _start_fresh(experiment, _fresh_targets(experiment, mode, args), yes=True)


def run(
    experiment: Experiment,
    process: Process,
    argv: list[str] | None = None,
) -> None:
    """Run the command line shared by every experiment's ``run.py``.

    Adding ``--slurm`` to ``single`` or ``sweep`` runs that same work on the
    cluster instead of here, so the workflow is one command and one flag either
    way; on ``status`` it adds what that work would request there. ``sync``,
    ``queue`` and ``logs`` only ever concern the cluster.

    Args:
        experiment: The experiment to act on.
        process: The project's shard function.
        argv: The arguments, defaulting to the process's own.

    Raises:
        SystemExit: If no mode is given, or the mode is not one this
            understands.
    """
    argv = sys.argv[1:] if argv is None else list(argv)
    argv, cluster = _split_cluster_flags(argv)
    if cluster.name is None:
        cluster = dataclasses.replace(cluster, name=experiment.cluster)
    if not argv or argv[0] not in MODES:
        given = argv[0] if argv else "<none>"
        raise SystemExit(
            f"[{experiment.name}] a mode is required as the first argument "
            f"(one of: {', '.join(MODES)}); got {given!r}"
        )

    mode, rest = argv[0], argv[1:]
    _require_wip_dispatch(experiment, mode, cluster)

    if mode in ("sync", "queue", "logs"):
        if mode == "sync":
            _sync(experiment, cluster, rest)
        elif mode == "queue":
            slurm.status(label=experiment.name, config_path=cluster.config)
        else:
            slurm.logs(
                label=experiment.name,
                config_path=cluster.config,
                task=rest[0] if rest else None,
            )
        return

    if cluster.enabled and mode != "status":
        if mode not in {"single", "sweep"}:
            raise SystemExit(
                f"[{experiment.name}] {mode} runs here, not on the cluster"
            )
        _dispatch(experiment, process, cluster, mode, rest)
        return

    if mode == "single":
        _single(experiment, process, rest)
    elif mode == "sweep":
        _sweep(experiment, process, rest)
    elif mode == "status":
        _status(experiment, cluster, rest)
    elif mode == "delete":
        _delete(experiment, cluster, rest)
