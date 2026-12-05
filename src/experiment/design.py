"""What an experiment is.

A research project has several experiments. An :class:`Experiment` is one
self-contained unit of work: a name, the directory its results live in, and one
or more :class:`Component` s. A component defines a set of runs - a base config,
a sweep over it, and the seeds to run each point at - and owns its own database
in the experiment's results, so components that vary in ways a sweep cannot
express are collected and analysed separately.

An experiment's name is stable and identifier-like, as is a component's name:
both become filenames and SQL identifiers.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

__all__ = ["Checkpointing", "Component", "Experiment", "SlurmResources"]


class SlurmResources(TypedDict, total=False):
    """Slurm resources: the ``[slurm]`` defaults, or an experiment's overrides."""

    time: str
    cpus_per_task: int
    mem: str
    mem_per_cpu: str
    gpus: int
    mps: bool
    account: str


@dataclasses.dataclass(frozen=True)
class Checkpointing:
    """Split every run of an experiment into chunks, one cluster job each.

    On a cluster, a sweep or single run becomes a chain of ``chunks`` jobs, each
    resuming the runs from the checkpoint the job before it left. Locally each
    run is computed in one go and keeps no checkpoint. Not part of any run's
    identity, so turning it on or off never changes a run id.

    Attributes:
        chunks: How many chunks each run is split into.
    """

    chunks: int

    def __post_init__(self) -> None:
        if self.chunks < 1:
            raise ValueError(f"checkpointing needs at least 1 chunk; got {self.chunks}")


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def _require_identifier(name: str, kind: str) -> None:
    """Raise unless ``name`` is usable as a filename and a SQL identifier.

    Args:
        name: The name to check.
        kind: What is being named, for the error message.

    Raises:
        ValueError: If the name is not identifier-like.
    """
    if not isinstance(name, str) or not _IDENTIFIER.match(name):
        raise ValueError(
            f"{kind} name {name!r} must be a letter or underscore followed by "
            "letters, digits or underscores"
        )


@dataclasses.dataclass(frozen=True)
class Component:
    """One named sub-experiment: a base config, a sweep over it, and seeds.

    The runs a component defines are every point of its ``sweep`` applied to
    ``config``, crossed with every seed. ``shard_size`` is how many of those runs
    are packed into one shard; ``None`` packs each group of runs that can be
    batched together into a single shard. ``parallel_shards`` is how many of the
    component's shards one worker runs at the same time, each in its own process.

    Attributes:
        name: Identifies the component, and names its table in the experiment's
            database.
        config: The base config every run starts from.
        sweep: Maps a dotted config path to the values to sweep it over. Each
            combination overrides ``config`` for one set of runs.
        seeds: The seeds every swept config is run at.
        shard_size: How many runs to pack into a shard, or ``None`` for as many
            as can be batched together.
        parallel_shards: How many shards a worker runs at once.
        record: Maps each metric the runs must store to how the project should
            record it. The harness reads only the names, and the mapping is not
            part of a run's identity, so changing it never changes a run id.
    """

    name: str
    config: Any
    sweep: dict[str, list] = dataclasses.field(default_factory=dict)
    seeds: Sequence[int] = ()
    shard_size: int | None = None
    parallel_shards: int = 1
    record: Mapping[str, object] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_identifier(self.name, "component")
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))
        object.__setattr__(self, "sweep", dict(self.sweep))
        object.__setattr__(self, "record", dict(self.record))
        invalid = sorted(
            repr(name) for name in self.record if not isinstance(name, str) or not name
        )
        if invalid:
            raise ValueError(
                f"component {self.name!r} records metric name(s) {invalid}; "
                "each must be a non-empty string"
            )
        if self.shard_size is not None and self.shard_size < 1:
            raise ValueError(
                f"component {self.name!r} has shard_size={self.shard_size}; "
                "it must be at least 1, or None"
            )
        if self.parallel_shards < 1:
            raise ValueError(
                f"component {self.name!r} has parallel_shards="
                f"{self.parallel_shards}; it must be at least 1"
            )


@dataclasses.dataclass(frozen=True)
class Experiment:
    """A named set of components and the directory their results live in.

    Attributes:
        name: Identifies the experiment, and names its database.
        components: The components making up the experiment, in the order they
            are run.
        results_dir: The directory holding the experiment's databases.
        slurm: The resources this experiment's jobs ask for on top of the
            cluster config's ``[slurm]`` defaults.
        cluster: The cluster to use when ``--cluster`` names none, in place of
            the cluster config's default.
        checkpointing: Splits every run into chunks that resume from
            checkpoints, or ``None`` to compute each run in one go.
    """

    name: str
    components: Sequence[Component]
    results_dir: Path
    slurm: SlurmResources = dataclasses.field(default_factory=SlurmResources)
    cluster: str | None = None
    checkpointing: Checkpointing | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.name, "experiment")
        object.__setattr__(self, "components", tuple(self.components))
        object.__setattr__(self, "results_dir", Path(self.results_dir))
        object.__setattr__(self, "slurm", SlurmResources(**self.slurm))
        if not self.components:
            raise ValueError(f"experiment {self.name!r} defines no components")
        names = [c.name for c in self.components]
        duplicated = sorted({n for n in names if names.count(n) > 1})
        if duplicated:
            raise ValueError(
                f"experiment {self.name!r} defines component(s) {duplicated} "
                "more than once; each component needs its own name"
            )
        known = SlurmResources.__optional_keys__
        unknown = sorted(self.slurm.keys() - known)
        if unknown:
            raise ValueError(
                f"experiment {self.name!r} sets unknown slurm key(s) {unknown}; "
                f"expected any of {sorted(known)}"
            )

    def component(self, name: str) -> Component:
        """Look up one of the experiment's components by name.

        Args:
            name: The component's name.

        Returns:
            The component.

        Raises:
            KeyError: If the experiment defines no such component.
        """
        for comp in self.components:
            if comp.name == name:
                return comp
        defined = sorted(c.name for c in self.components)
        raise KeyError(
            f"experiment {self.name!r} has no component {name!r}; "
            f"defined: {defined}"
        )
