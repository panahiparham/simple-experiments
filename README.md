# simple-experiments

Declarative sweeps, sharded runs, and a SQLite results store, with a shared
CLI and optional SLURM dispatch. The harness knows nothing about what a run
computes: you give it an `Experiment` and one function that computes a shard
of runs.

## Features

- Declarative sweeps over (possibly nested) frozen-dataclass configs
- Runs sharing static config fields are packed into shards and computed
  together in one call
- Content-addressed run and config ids: extending a sweep by hyperparameter
  or by seed computes only the delta, and an interrupted sweep resumes where
  it stopped
- One SQLite database per component, one row per run and one compressed row
  per metric, with per-worker part files merged safely after a concurrent
  sweep
- One CLI (`status`, `single`, `sweep`, `sync`, `queue`, `logs`) shared
  between local and SLURM execution
- Depends only on numpy and polars - no jax, no matplotlib, no plotting

## Installation

Install a release by its tag, so your project upgrades only when you change it:

```toml
# pyproject.toml
[tool.uv.sources]
simple-experiments = { git = "https://github.com/panahiparham/simple-experiments", tag = "v0.3.0" }
```

Before 1.0, a minor release may break the API. [CHANGELOG.md](CHANGELOG.md)
lists what each release changes.

## Example usage

### Define an experiment

```python
# config.py
from dataclasses import dataclass
from pathlib import Path

from experiment import Component, Experiment, traced


@dataclass(frozen=True)
class OptimizerCfg:
    LR: float = traced(0.1)


@dataclass(frozen=True)
class Cfg:
    OPTIMIZER: OptimizerCfg = OptimizerCfg()
    NUM_STEPS: int = 200


EXPERIMENT = Experiment(
    name="quadratic_descent",
    results_dir=Path(__file__).resolve().parent / "results",
    components=[
        Component(name="baseline", config=Cfg(), seeds=list(range(20)),
                  shard_size=5),
        Component(name="tuned", config=Cfg(),
                  sweep={"OPTIMIZER.LR": [0.01, 0.05, 0.2]},
                  seeds=list(range(20)), shard_size=5),
    ],
)
```

A config is any (possibly nested) frozen dataclass whose `dataclasses.asdict`
is JSON-serialisable. `traced` marks a field as a number a run reads as it
goes; runs that differ only in traced values are handed to the shard
function together, so it can compute them in one batched call. Everything
else is static and fixes shapes and objects - sweeping a static field is not
an error, it just puts those runs in separate shards.

`parallel_shards` sets how many of a component's shards one worker runs at
the same time, each in its own process. It defaults to 1, which runs a
worker's shards one after another. A worker finishes one component's shards
before it starts the next, so components with different resource needs never
run side by side.

`record` maps each metric a component's runs must store to a description of
how the project should record it, for example
`record={"final_x": "last", "loss": ("window", 100)}`. The harness passes it to
the shard function and reads only its names. It is not part of a run's id, so
asking for a new metric keeps every run id: a run counts as done only once it
stores every metric named in `record`, and a sweep recomputes just the runs
that lack one. A rerun replaces every metric the run stored, so a run's
metrics always come from one execution. Deleting a component's runs still
removes every stored run.

### Run the experiment

```python
# run.py
import numpy as np

from experiment import run


def process_shard(configs, seeds, record):
    results = []
    for config, seed in zip(configs, seeds):
        rng = np.random.default_rng(seed)
        x = rng.normal()
        for _ in range(config.NUM_STEPS):
            x -= config.OPTIMIZER.LR * 2 * x
        final_x = (np.array([config.NUM_STEPS]), np.array([x]))
        results.append({"final_x": final_x})
    return results


if __name__ == "__main__":
    run(EXPERIMENT, process_shard)
```

The shard function's only contract is `(configs, seeds, record) -> one result
per run`, in the order given, where `record` is the shard's component's
recording spec. A result maps metric names to a `(steps, values)` pair: a 1-d
integer array of the step each value was recorded at, and the values, one per
step. Each metric is stored and loaded on its own. The function can loop, vectorise, or
call out elsewhere - the harness does not care.

```bash
run.py status                        # runs done, runs pending, shards pending
run.py status --slurm                # and what a cluster sweep would request
run.py sweep --num-workers 6         # across 6 local worker processes
run.py sweep --num-workers 6 --slurm # the same work as a SLURM array
run.py sweep --parallel-shards 4     # each worker runs 4 shards at once
run.py single --component tuned --seed 0
run.py sync                          # mirror the cluster's results here
run.py sync --push                   # mirror the local results there
run.py queue | logs                  # cluster only
```

`--set PATH=VALUE` overrides a config field on `single`, `sweep` or `status`,
using the same dotted paths a sweep uses:

```bash
run.py sweep --set OPTIMIZER.LR=0.15
run.py single --component tuned --seed 0 --set NUM_STEPS=500
```

A value is read as the type of the field it replaces. Precedence is the base
config, then `--set`, then the sweep, so sweeping a path always wins over
setting it.

`--fresh` deletes stored results before running, so they are recomputed. Without
`--yes` it only lists what it would delete.

```bash
run.py single --component tuned --seed 0 --fresh --yes  # that run
run.py sweep --component tuned --fresh --yes            # every run of tuned
run.py sweep --fresh --yes                              # every stored result
```

With `--slurm`, the results are deleted both locally and on the cluster. A
fresh sweep on the cluster also deletes the checkpoints of the components it
starts over, so every run starts from the beginning.

### Checkpoint runs past a job's time limit

A cluster sweep can checkpoint runs that would not finish within the job's
time limit:

```bash
run.py sweep --num-workers 6 --slurm --chk 2
```

`--chk N` with N above 1 turns checkpointing on and lets the sweep run up to N
array jobs; the default of 1 leaves it off. It needs shards of one run, and a
dispatch with larger shards is refused before anything is submitted.

With `--chk`, the shard function is also given `resume=`. Without it, the
function is called with its usual three arguments, so one function can serve
both:

```python
from experiment import UNFINISHED


def process_shard(configs, seeds, record, resume=None):
    if resume is None:
        return results(run_to_the_end(configs, seeds))
    state = load(resume.directory) or start(configs, seeds)
    while not finished(state):
        state = advance(state)
        if resume.should_stop():
            save(state, resume.directory)
            return UNFINISHED
    return results(state)


if __name__ == "__main__":
    run(EXPERIMENT, process_shard)
```

`resume.directory` is the run's own checkpoint folder, empty when the run
starts. Slurm signals the job 15 minutes before its time limit, after which
`resume.should_stop()` returns `True`. The function then writes whatever it
needs to continue and returns `UNFINISHED`. A worker starts no new run once the
job is ending; those runs stay pending.

The merge job runs however the array ended. It stores the finished runs, then
submits a new array for the unfinished ones and a merge job after it, until N
arrays have run. Each run continues from its checkpoint. `run.py queue` lists
these later jobs too, and `run.py sweep --slurm` refuses to dispatch the same
components again while any of them is queued or running.

A run still unfinished after N arrays keeps its checkpoint, and a later `--chk`
sweep continues it, from any commit and with or without `--wip`. Like a stored
result, a checkpoint belongs to its run, not to the code that wrote it: after a
code change that matters, dispatch with `--fresh` to start the runs over. A
run's checkpoint is deleted once its result is stored.

### Sync with the cluster

`run.py sync` mirrors the cluster's results into `results/cluster/<name>/`,
and `run.py sync --push` mirrors the local databases into `local/` in the
cluster's results. Each side reads the other's mirror along with its own
results, so a run stored on either counts as done and loads the same way,
including runs of a sweep still in progress. Each sync sends only what
changed.

```bash
run.py delete --component tuned --seed 0 --yes  # that seed's runs
run.py delete --component tuned --yes           # every stored run of tuned
```

`run.py delete` also deletes the runs mirrored from each cluster on that
cluster. It syncs first, and refuses while the experiment's jobs are still
queued.

### Access results

```python
from experiment import load_metric, load_runs

df = load_runs(EXPERIMENT, "tuned")  # run_id, config_id, seed, OPTIMIZER.LR, ...
final_x = load_metric(EXPERIMENT, "tuned", "final_x", df["run_id"].to_list())
for lr, (steps, values) in zip(df["OPTIMIZER.LR"], final_x):
    print(lr, steps, values)
```

`load_runs` returns a polars DataFrame with one row per run, its config
flattened to dotted columns, but not what the runs produced. `load_metric`
loads one metric of the runs asked for, in their order, as a
`(steps, values)` pair with
int64 steps, and `None` for a run that did not produce it. It raises `KeyError` for a run id that is not stored.

### Upgrade results from 0.1.0

Each results database records its schema version. Any database that
simple-experiments 0.1.0 stored, including a mirror or an unmerged part, is
upgraded in place the first time it is read or written. Its per-episode
`undiscounted_return` and `episode_length` become `interaction.return` and
`interaction.episode_length`, as float32 values each stepped at the run step
its episode ended. For a run with several envs, that step counts the steps of
every env. A database storing any other metric raises an error and is left as
it is. A database from a newer simple-experiments raises an error until you
upgrade.

## Setting up on a cluster

`experiment.slurm` reads a `cluster.toml` from your project's repo root,
which is also how the harness locates that root:

```toml
[project]
name = "my-project"                  # the cluster's bare repo is <name>.git
src_dirs = ["src"]                   # prepended to a job's PYTHONPATH
post_sync = "scripts/setup_venv.sh"  # optional, run after a venv is synced

[clusters.my-cluster]
host = "my-cluster"                  # an ssh alias that works non-interactively
root = "$HOME/scratch/my-project"
account = ["my-slurm-account"]       # every account jobs may run under
checkpoints = "$SCRATCH/my-project"  # optional, defaults to <root>/checkpoints

[venvs]
cpu = []
gpu = ["cuda"]

[slurm]                              # defaults for every experiment's jobs
time = "01:00:00"
cpus_per_task = 1
mem_per_cpu = "4G"
gpus = 0
```

An experiment overrides any of those defaults for its own jobs:

```python
from experiment import SlurmResources

EXPERIMENT = Experiment(
    name="quadratic_descent",
    ...,
    slurm=SlurmResources(time="00:30:00", gpus=1, mps=True),
)
```

Both take the same keys: `time`, `cpus_per_task`, `mem`, `mem_per_cpu`,
`gpus`, `mps` and `account`. An unknown key in either, or an unknown table
in `cluster.toml`, is an error. An experiment's `account` list replaces the
cluster's.

With more than one account, a sweep submits a copy of its array under every
account, and a single job a copy of itself. The first copy of a task to start
runs it and cancels the copies still queued; a copy that starts later exits
without working and removes its log. Each link of a `--chk` chain is raced
the same way. `run.py queue` lists every copy, the cancelled ones included.

A sweep's plan and merge jobs run under the account with the most fair share,
as `sshare` reports it. When `sshare` gives no answer, the first account is
used; an account `sshare` does not list is an error.

```python
# setup_cluster.py
from experiment.slurm import setup

setup(config_path="cluster.toml")
```

`setup` creates a bare repo on the cluster as the push target, installs
`uv`, and builds one shared venv per entry in `[venvs]`. A dispatch snapshots
exactly one commit (`git archive`, no working checkout), so a queued job's
code can never change underneath it, and a shared venv is re-synced only
when `uv.lock` moves. A cluster sweep runs as three chained jobs: one
deciding the plan, an array working through it, and one merging what the
array wrote. The merge takes only the components the sweep covered.

Each component runs under one dispatch at a time. A dispatch is refused while
any of its components, those named with `--component` or else every component
the experiment declares, still has jobs queued or running from an earlier one.
To add a component to an experiment that is running, dispatch it alone with
`--component`. Jobs carry `<experiment>:<components>` as their Slurm comment,
which is how dispatch tells.

A dispatch requires a clean working tree. `--wip` dispatches the working
tree as it is instead, including uncommitted and untracked files but not
ignored ones. It creates a commit on top of HEAD without changing your
branches, index or files, and the run's id ends in `-wip`:

```bash
run.py sweep --num-workers 6 --slurm --wip
```

`--wip` only applies to `single` and `sweep` with `--slurm`.

A project that needs something `uv sync` cannot install can name a script of
its own with `[project] post_sync`, a path inside the repo. It runs from the
snapshot once a venv is synced, with `EXPERIMENT_VENV` set to the venv it
must install into and `EXPERIMENT_EXTRAS` to the extras that venv was built
with, so one script can serve several venvs. What the script contains counts
towards the venv's identity, so editing it rebuilds the venvs it applies to,
and a venv that is already up to date runs nothing.

`mps` starts a CUDA MPS server at the beginning of every job that
asks for a GPU. The shards a worker runs in parallel (`parallel_shards`) then
share the GPU through it and run their kernels at the same time, instead of
taking turns. Each job gets its own server, which stops when the job ends.

`checkpoints` is where `--chk` sweeps keep their runs' checkpoints between
jobs. They can be large, so it may name scratch space; like `root`, it may use
variables the cluster's shell expands.

`run.py status --slurm` also prints the venv, MPS use, accounts and sbatch
flags an experiment's jobs would get. It reads only `cluster.toml`, so it needs neither
a clean tree nor the cluster.

`EXPERIMENT_LOCAL_MODE=1` runs every "remote" command in a local shell,
which is how the cluster flow is exercised without a cluster.

### More than one cluster

Each `[clusters.<name>]` table describes one cluster. With more than one, a
top-level `default` names the cluster used when none is given. It must come
before the first table:

```toml
default = "vulcan"

[clusters.vulcan]
host = "vulcan"
root = "$HOME/scratch/my-project"
account = ["my-slurm-account"]

[clusters.fir]
host = "fir"
user = "alice"                       # optional, connects as alice@fir
root = "$HOME/scratch/my-project"
account = ["other-slurm-account"]

[clusters.fir.slurm]                 # optional, on top of [slurm]
time = "03:00:00"
```

`--cluster <name>` picks a cluster for `single`, `sweep`, `status` and
`sync`, and an experiment can name its own with `Experiment(cluster="fir")`.
The flag wins over the experiment, which wins over `default`. `queue` and
`logs` always reach the cluster of the experiment's last dispatch, and
`setup(cluster="fir")` provisions one cluster.

```bash
run.py sweep --num-workers 6 --slurm --cluster fir
run.py sync --cluster fir
```

An experiment's `slurm` resources apply on every cluster, so each `account`
listed there must exist on the cluster it is dispatched to.

## Scheduling a weekly benchmark

`experiment.weekly` is a stateless scheduler for a benchmark that should run
on a recurring cadence: check whether a run is due, dispatch it to a compute
backend, wait for it, then publish its results. It has no dependency on any
particular cluster, results store, or publishing tool - you supply those by
implementing its `Dispatcher`, `Reporter`, `Publisher`, `TransientStore` and
`HistoryStore` protocols.

`tick()` is the only entry point a caller needs: invoke it on an external
cadence (a cron entry, a systemd timer) and it does one unit of work before
returning - checking due-ness, dispatching, polling, or publishing. Runtime
scheduling state and durable completion history are read and persisted
separately, and are always saved before their paired action's side effect
runs, so a crash or a reboot between ticks is recoverable without risking a
duplicate dispatch or publish:

```python
# weekly.py
from datetime import UTC, datetime

from experiment.weekly import WeeklyBenchmarkConfig, tick

config = WeeklyBenchmarkConfig(
    label="bench_core",
    experiment=EXPERIMENT,
    remote_sha=my_remote_sha,
    next_scheduled_wake=lambda now: now + timedelta(days=7),
    poll_interval=lambda now: now + timedelta(minutes=20),
    dispatcher=MyDispatcher(),
    reporter=my_reporter,
    publisher=MyPublisher(),
    transient_store=MyTransientStore(),
    history_store=MyHistoryStore(),
    lock=MyLock(),
    out_dir=Path("plots"),
)

if __name__ == "__main__":
    tick(config, datetime.now(UTC))
```

A `Dispatcher.submit`/`Publisher.publish` implementation must itself be
idempotent, deduplicating on the commit sha it was called with - the
scheduler does not track job or publish identity beyond that.

## Modules

| Module | Holds |
|---|---|
| `experiment.design` | `Experiment` and `Component` |
| `experiment.hypers` | dotted paths, `traced`, the traced/static split |
| `experiment.identity` | `config_id` and `run_id` |
| `experiment.plan` | sweep expansion, shards, planning, worker assignment |
| `experiment.results` | the per-component store, parts, mirrors, the read API |
| `experiment.runner` | the loop that hands shards to the shard function |
| `experiment.checkpoints` | `Resume`, `UNFINISHED` and per-run checkpoint folders |
| `experiment.commands` | `run`, the CLI every `run.py` shares |
| `experiment.slurm` | cluster dispatch, fetch, queue, logs, and `setup` |
| `experiment.chain` | the jobs a `--chk` sweep's merge job resubmits |
| `experiment.weekly` | stateless scheduler for a recurring benchmark run |

## Tests

```bash
uv run pytest
```

`tests/` covers the harness with fake configs and a fake shard function:
`test_hypers.py` the traced/static split, `test_plan.py` enumeration and
planning, `test_results.py` the store, and `test_commands.py` the CLI end
to end. `experiment.slurm` is best covered
from the consuming project's own test suite, against a sandbox repo built
by its fixtures.
