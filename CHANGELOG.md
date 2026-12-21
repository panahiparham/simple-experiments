# Changelog

All notable changes to this project are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before
1.0, a minor release may break the API.

## [Unreleased]

## [0.6.2] - 2026-12-21

### Fixed

- A task running parallel slots writes its slots to a file of its own. Tasks
  with the same index in two dispatches started at once could share the file,
  so one ran the other's shards and its own were never run.

## [0.6.1] - 2026-12-21

### Fixed

- The first copy of a task to start cancels only the copies still queued. A
  copy cancelled just after starting kept a log that `logs --task` could show
  in place of the task's own.

## [0.6.0] - 2026-12-20

### Added

- With several accounts listed, a sweep submits a copy of its array, and a
  single job a copy of itself, under every account. The first copy of a task
  to start runs it and cancels the copies still queued; a copy that starts
  later exits without working. Every link of a `--chk` chain is raced the same
  way.
- A sweep's plan and merge jobs run under the listed account with the most
  fair share, as `sshare` reports it, or the first account when `sshare` gives
  no answer. An account `sshare` does not list is refused.
- `status --slurm` names every account a dispatch may run its jobs under.

### Changed

- **Breaking:** `account`, in `cluster.toml` and in an experiment's
  `SlurmResources`, is a list of account names, such as `["def-a"]`. A bare
  string, an empty list or a repeated name is an error.
- A sweep's merge job runs however its array ends, so the runs that finished
  are merged even when other tasks failed.

## [0.5.2] - 2026-12-20

### Changed

- A fresh sweep on the cluster also deletes the checkpoints of the components
  it starts over, so a `--chk` run cannot resume from a leftover checkpoint.
- **Breaking:** a checkpoint is resumed whatever commit wrote it, instead of
  being discarded by a dispatch from another commit or another `--wip`
  snapshot. After a code change that matters, dispatch with `--fresh` to start
  the runs over.

## [0.5.1] - 2026-12-20

### Fixed

- The message after a cluster dispatch names `run.py queue`, which reports the
  dispatched jobs, instead of `run.py status`, which reads only local results.

## [0.5.0] - 2026-12-20

### Added

- `run.py sweep --slurm --chk N` with N above 1 checkpoints runs that would
  outlast the job. Slurm signals the job 15 minutes before its time limit and
  `Resume.should_stop()` then returns `True`. The merge job stores the finished
  runs and resubmits the unfinished ones, which continue from their
  checkpoints, until N array jobs have run. `run.py queue` lists the
  resubmitted jobs. It needs shards of one run. The shard function is given
  `resume=` only in a `--chk` job, so the same function serves both.
- Checkpoints are kept per run, under
  `<checkpoints>/<experiment>/<component>/<run id>/`.

### Removed

- **Breaking:** `Checkpointing` and `Experiment.checkpointing`, with the chain of
  jobs dispatched up front for each chunk. Drop `checkpointing=` from the
  experiment and dispatch the sweep with `--chk` instead. `single` no longer
  checkpoints.
- **Breaking:** `Resume.chunks`. A shard function given `resume=` now runs
  until `Resume.should_stop()` returns `True` instead of computing one chunk per
  call.
- **Breaking:** `Resumable`, `ResumableShardFn` and `ShardFn`. Pass the shard
  function to `run` unwrapped, with a `resume=None` parameter if it checkpoints.
  `Process` names the shard function's type.

## [0.4.1] - 2026-12-06

### Fixed

- A finished shard's checkpoint cleanup also removes its component's and
  experiment's checkpoint folders once they are empty, instead of leaving them
  behind under the checkpoint root.

## [0.4.0] - 2026-12-04

### Added

- `Experiment.checkpointing` splits every run into chunks that resume from
  checkpoints. Its shard function is wrapped in `Resumable`, is handed a
  `Resume` with the shard's checkpoint folder, and returns `UNFINISHED` until
  its runs are complete (#32).
- A checkpointed sweep or single run is dispatched as a chain of jobs, one per
  chunk. Locally, checkpointed runs are computed in one go and keep no
  checkpoints (#32).
- `[clusters.<name>] checkpoints` sets where a cluster keeps checkpoints (#32).

### Changed

- A dispatch is refused while a component it covers still has jobs queued or
  running from an earlier dispatch; jobs carry `<experiment>:<components>` as
  their Slurm comment (#32).

### Fixed

- A merge takes only the components its single run or sweep covered, by
  default those the experiment declares, instead of every part on disk. A
  sweep dispatched for one component no longer loses runs when another
  sweep's merge runs while it is writing (#32).

## [0.3.0] - 2026-12-02

### Added

- `cluster.toml` can describe several clusters, each with its own host, root,
  account and optional `user` and `[slurm]` overrides (#31).
- `--cluster <name>` and `Experiment.cluster` pick the cluster a dispatch,
  sync or resource report uses (#31).

### Changed

- **Breaking:** `[cluster]` is replaced by `[clusters.<name>]` tables and a
  top-level `default` (#31).
- **Breaking:** Each cluster's results are mirrored into
  `results/<experiment>/cluster/<name>/`; mirrors in `cluster/` must be moved
  there (#31).
- **Breaking:** Dispatch records its cluster, and `queue` and `logs` reach
  that cluster; earlier dispatch state needs a `"cluster"` entry (#31).
- `run.py delete` deletes mirrored runs on every cluster holding them (#31).

## [0.2.1] - 2026-11-08

### Fixed

- A failed SLURM plan or array task cancels the sweep jobs waiting on it,
  instead of leaving them pending forever (#28).

## [0.2.0] - 2026-11-01

### Added

- Metrics carry the step each value was recorded at (#24).
- `Component.record` names the metrics a component's runs must store (#24).
- Results databases record their schema version (#25).
- Results stored by 0.1.0 are upgraded the first time they are read or
  written (#25).

### Changed

- **Breaking:** Shard functions take a third `record` argument and return each
  metric as a `(steps, values)` pair (#24).
- **Breaking:** `load_metric` returns a `(steps, values)` pair per run (#24).
- **Breaking:** Saving a stored run again replaces all of its metrics (#24).

## [0.1.0] - 2026-10-24

First release: declarative sweeps, sharded runs, one SQLite results database
per component, and a CLI shared between local and SLURM execution.

[Unreleased]: https://github.com/panahiparham/simple-experiments/compare/v0.6.2...HEAD
[0.6.2]: https://github.com/panahiparham/simple-experiments/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/panahiparham/simple-experiments/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/panahiparham/simple-experiments/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/panahiparham/simple-experiments/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/panahiparham/simple-experiments/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/panahiparham/simple-experiments/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/panahiparham/simple-experiments/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/panahiparham/simple-experiments/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/panahiparham/simple-experiments/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/panahiparham/simple-experiments/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/panahiparham/simple-experiments/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/panahiparham/simple-experiments/releases/tag/v0.1.0
