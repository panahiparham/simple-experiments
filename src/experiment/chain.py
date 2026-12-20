"""Continue a checkpointed cluster sweep from its merge job.

Dispatch writes the jobs of a chain to ``chain.json`` in the run dir. Each
merge job submits the next sweep array and merge from it, on the cluster, and
appends their ids to ``jobs.txt`` next to it.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
from pathlib import Path

JOBS_LOG = "jobs.txt"


@dataclasses.dataclass(frozen=True)
class Job:
    """An sbatch job: its flags and the command it wraps."""

    flags: list[str]
    wrap: str


@dataclasses.dataclass(frozen=True)
class Chain:
    """The sweep jobs a merge job resubmits, at most ``links`` sweeps in all.
    Each link's sweep is named ``name`` and its link number, so the copies of
    one link's tasks never take another link's for their own.
    """

    links: int
    name: str
    plan: list[str]
    sweep: Job
    merge: Job


def dumps(chain: Chain) -> str:
    """The text of ``chain`` as ``chain.json`` stores it."""
    return json.dumps(dataclasses.asdict(chain))


def read(path: Path) -> Chain:
    data = json.loads(path.read_text())
    return Chain(
        links=data["links"],
        name=data["name"],
        plan=data["plan"],
        sweep=Job(**data["sweep"]),
        merge=Job(**data["merge"]),
    )


def logged_ids(log: str) -> list[str]:
    """The job ids in the text of a chain's ``jobs.txt``."""
    return [line.split()[1] for line in log.splitlines()]


def submitted(path: Path) -> list[str]:
    """The ids of the jobs merge jobs submitted, in submission order."""
    log = path.with_name(JOBS_LOG)
    return logged_ids(log.read_text()) if log.exists() else []


def links_used(path: Path) -> int:
    """How many links the chain has run, the dispatched one included. Each
    later link logged one merge job, however many arrays it submitted.
    """
    log = path.with_name(JOBS_LOG)
    lines = log.read_text().splitlines() if log.exists() else []
    return 1 + sum(line.startswith("merge ") for line in lines)


def sbatch_argv(job: Job, *extra: str) -> list[str]:
    """The sbatch command line submitting ``job`` with ``extra`` flags."""
    return ["sbatch", "--parsable", *job.flags, *extra, "--wrap", job.wrap]


def _submit(job: Job, *extra: str) -> str:
    argv = sbatch_argv(job, *extra)
    proc = subprocess.run(argv, capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def submit_link(path: Path, workers: list[int]) -> None:
    """Submit the next sweep array, for ``workers`` only, and its merge."""
    chain = read(path)
    array = _submit(
        chain.sweep,
        f"--job-name={chain.name}-{links_used(path) + 1}",
        f"--array={','.join(map(str, workers))}",
    )
    merge = _submit(chain.merge, f"--dependency=afterany:{array}")
    with path.with_name(JOBS_LOG).open("a") as log:
        log.write(f"sweep {array}\nmerge {merge}\n")
