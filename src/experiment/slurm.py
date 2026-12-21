"""Run this repo's experiments on a Compute Canada (Alliance) SLURM cluster, driven
entirely from a laptop.

Nothing is maintained on the cluster by hand. A *bare* repo there is the push target;
each dispatch snapshots exactly one commit into its own run dir (``git archive``, so no
index and no working checkout), and a queued job's code can never be swapped underneath
it. A run maps to one sha: HEAD, or a snapshot commit of the working tree for a wip
dispatch.

Two shared venvs, ``cpu`` and ``gpu``, serve every commit. They are *deps-only*
(``uv sync --no-install-workspace``): installing the project - or this harness,
a workspace member of it - would pin a venv to whichever snapshot built it first,
so jobs instead run ``<venv>/bin/python`` with the snapshot's own source dirs
(``[project] src_dirs``) on ``PYTHONPATH`` and always execute their own source. Each
venv records the ``uv.lock`` hash it was built from, and a dispatch re-syncs it first
if the lock moved. That sync has to happen on the login node: compute nodes have no
internet, and a lock may name dependencies that come from a git URL.

Whatever ``uv sync`` cannot install is the project's own business: ``[project]
post_sync`` names a script in the snapshot, run after the sync with ``EXPERIMENT_VENV``
and ``EXPERIMENT_EXTRAS`` in its environment. Its contents are part of a venv's
identity, so changing it rebuilds the venvs it applies to.

An experiment's results accumulate in one shared directory on the cluster
(``results/<label>/``) that every snapshot of that experiment symlinks to. That is what
lets :func:`sync` pull an experiment down with a single rsync, and it lets the harness's
``run_id`` dedup resume across commits.

Layout under the configured root::

    <project>.git/                  bare repo (the push target)
    envs/{cpu,gpu}/.venv            + lock.sha256
    results/<label>/                shared across every commit
    runs/<runid>/                   snapshot, MANIFEST, logs/

``EXPERIMENT_LOCAL_MODE=1`` runs every "remote" command in a local shell and drops the
``host:``
prefix from rsync and git paths, so the whole flow can be exercised against a directory
on this machine. That is how ``tests/test_cluster.py`` works without a cluster.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiment import chain
from experiment.design import Experiment, SlurmResources
from experiment.results import _CLUSTER_MIRROR, _LOCAL_MIRROR

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "ClusterConfig",
    "delete_runs",
    "dispatch",
    "fetch",
    "is_queued",
    "load_config",
    "logs",
    "push",
    "repo_root",
    "report_resources",
    "resource_flags",
    "resources_for",
    "setup",
    "status",
    "venv_name",
    "wipe",
]

DEFAULT_CONFIG_PATH = "cluster.toml"
_TABLES = frozenset({"default", "project", "clusters", "venvs", "slurm"})

# A configured root may contain a literal $HOME for the cluster's shell to expand.
# Expanding it costs an ssh round trip, so cache per (target, root) for this process.
_ROOT_CACHE: dict[tuple[str, str], str] = {}


@dataclasses.dataclass(frozen=True)
class ClusterConfig:
    """One cluster of ``cluster.toml``, parsed."""

    name: str
    host: str
    user: str
    root: str
    account: list[str]
    checkpoints: str
    project: str
    src_dirs: list[str]
    post_sync: str
    venvs: dict[str, list[str]]
    slurm: dict[str, Any]
    path: Path

    @property
    def target(self) -> str:
        """Where ssh, rsync and git connect: ``user@host``, or ``host``."""
        return f"{self.user}@{self.host}" if self.user else self.host


def repo_root() -> Path:
    """The repo root, found by walking up from cwd to the directory holding
    cluster.toml.

    Walks up from the current working directory rather than this module's own
    file, since the harness is typically installed as a dependency and does
    not live inside the project whose root it needs to find.
    """
    here = Path.cwd().resolve()
    for path in [here, *here.parents]:
        if (path / DEFAULT_CONFIG_PATH).is_file():
            return path
    raise SystemExit(
        f"could not locate the repo root (no {DEFAULT_CONFIG_PATH} above {here})"
    )


def _reject_unknown(
    names: Iterable[str], known: frozenset[str], what: str, path: Path
) -> None:
    unknown = sorted(set(names) - known)
    if unknown:
        raise SystemExit(
            f"{path}: unknown {what} {unknown}; expected any of {sorted(known)}"
        )


def _cluster_name(data: dict[str, Any], name: str | None, path: Path) -> str:
    clusters = data.get("clusters", {})
    if name is None and len(clusters) == 1:
        return next(iter(clusters))
    name = name or data.get("default")
    if name is None:
        raise SystemExit(f"{path}: set default to one of {sorted(clusters)}")
    if name not in clusters:
        raise SystemExit(f"{path}: no cluster {name!r}; expected any of "
                         f"{sorted(clusters)}")
    return name


def load_config(
    path: str | Path | None = None, cluster: str | None = None
) -> ClusterConfig:
    """Read the cluster/slurm configuration.

    Args:
        path: The ``cluster.toml`` to read, defaulting to the repo root's.
        cluster: The ``[clusters.<name>]`` table to use, defaulting to
            ``default``, or to the only cluster when there is one. Its own
            ``[slurm]`` table overrides the shared one.

    Returns:
        The parsed configuration.

    Raises:
        SystemExit: If no config exists at ``path``, it has an unknown table
            or ``[slurm]`` key, or the cluster cannot be resolved.
    """
    path = repo_root() / DEFAULT_CONFIG_PATH if path is None else Path(path)
    if not path.is_file():
        raise SystemExit(
            f"no cluster config at {path} (see cluster.toml in the repo root)"
        )
    data = tomllib.loads(path.read_text())
    _reject_unknown(data, _TABLES, "table(s)", path)
    slurm = data.get("slurm", {})
    _reject_unknown(slurm, SlurmResources.__optional_keys__, "[slurm] key(s)", path)
    name = _cluster_name(data, cluster, path)
    table = data["clusters"][name]
    own_slurm = table.get("slurm", {})
    _reject_unknown(
        own_slurm, SlurmResources.__optional_keys__,
        f"[clusters.{name}.slurm] key(s)", path,
    )
    root = table.get("root", "")
    return ClusterConfig(
        name=name,
        host=table.get("host", ""),
        user=table.get("user", ""),
        root=root,
        account=(
            _checked_accounts(table["account"], f"[clusters.{name}] of {path}")
            if "account" in table else []
        ),
        checkpoints=table.get("checkpoints", ""),
        project=data.get("project", {}).get("name") or Path(root).name,
        src_dirs=data.get("project", {}).get("src_dirs", ["src"]),
        post_sync=data.get("project", {}).get("post_sync", ""),
        venvs=data.get("venvs", {}),
        slurm={**slurm, **own_slurm},
        path=path,
    )


def resources_for(cfg: ClusterConfig, experiment: Experiment) -> dict[str, Any]:
    """Merge an experiment's resource overrides onto the defaults.

    Args:
        cfg: The parsed cluster configuration.
        experiment: The experiment whose ``slurm`` overrides apply.

    Returns:
        The ``[slurm]`` defaults with that experiment's overrides on top.
    """
    return {**cfg.slurm, **experiment.slurm}


def venv_name(resources: dict) -> str:
    """Pick the shared venv a job runs in.

    Args:
        resources: The job's merged resource table.

    Returns:
        The venv name, which is what makes GPU and CPU jobs share environments.
    """
    return "gpu" if int(resources.get("gpus", 0)) > 0 else "cpu"


# --- transport ---------------------------------------------------------------------


def _local_mode() -> bool:
    return os.environ.get("EXPERIMENT_LOCAL_MODE") == "1"


def _run(
    argv: list[str], check: bool = False, **kwargs
) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, check=check, **kwargs)


def _check_auth(cfg: ClusterConfig, stderr: str) -> None:
    """Turn an ssh auth refusal into something actionable.

    Alliance clusters require MFA over keyboard-interactive, which a subprocess cannot
    answer. Left alone, an expired session surfaces as a failure of whichever remote
    command happened to run first, which reads as a bug in that command rather than as
    "log in again", so name the real problem. Raised regardless of ``check``: this is
    never a command legitimately returning non-zero.
    """
    if "keyboard-interactive" not in stderr and "Permission denied" not in stderr:
        return
    raise SystemExit(
        f"ssh to {cfg.target} was refused:\n"
        f"  {stderr.strip().splitlines()[-1]}\n"
        f"MFA needs a terminal, so open the connection once yourself:\n"
        f"    ssh {cfg.target} true\n"
        f"ControlMaster keeps it alive for the commands that follow. Then retry."
    )


def _ssh(cfg: ClusterConfig, command: str, *, check: bool = True) -> str:
    """Run a shell command on the login node and return its stdout."""
    argv = ["bash", "-c", command] if _local_mode() else ["ssh", cfg.target, command]
    proc = _run(argv)
    _check_auth(cfg, proc.stderr)
    if check and proc.returncode != 0:
        raise SystemExit(f"remote command failed: {command}\n{proc.stderr.strip()}")
    return proc.stdout


def _ssh_script(cfg: ClusterConfig, script: Path, *args: str) -> str:
    """Pipe one of the package's ``remote/*.sh`` to the login node and run it.

    The scripts are never stored on the cluster, so there is no second copy to keep in
    step with this repo. Their stderr is passed through for progress; only their
    ``KEY=value`` stdout is captured.
    """
    quoted = " ".join(shlex.quote(a) for a in args)
    body = script.read_text()
    argv = ["bash", "-s", "--", *args] if _local_mode() else [
        "ssh", cfg.target, f"bash -s -- {quoted}"
    ]
    proc = subprocess.run(
        argv, input=body, capture_output=True, text=True, check=False
    )
    _check_auth(cfg, proc.stderr)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"{script.name} failed on {cfg.host}")
    return proc.stdout


def _remote_path(cfg: ClusterConfig, path: str) -> str:
    """An rsync/git style location for something on the cluster."""
    return path if _local_mode() else f"{cfg.target}:{path}"


def _field(output: str, key: str) -> str:
    """The last ``KEY=value`` line of a remote script's stdout."""
    for line in reversed(output.splitlines()):
        if line.startswith(f"{key}="):
            return line.split("=", 1)[1].strip()
    return ""


def _expanded(cfg: ClusterConfig, path: str) -> str:
    key = (cfg.target, path)
    if key not in _ROOT_CACHE:
        _ROOT_CACHE[key] = _ssh(cfg, f'printf "%s" "{path}"').strip()
    return _ROOT_CACHE[key]


def _remote_root(cfg: ClusterConfig) -> str:
    return _expanded(cfg, cfg.root)


def _remote_checkpoints(cfg: ClusterConfig) -> str:
    """Where checkpointed jobs keep their checkpoints, ``<root>/checkpoints``
    unless the cluster names somewhere roomier.
    """
    return _expanded(cfg, cfg.checkpoints or f"{cfg.root}/checkpoints")


def _remote_dir() -> Path:
    """The package's own ``remote/*.sh``, piped to the login node on demand."""
    return Path(__file__).resolve().parent / "remote"


# --- git ---------------------------------------------------------------------------


def _require_clean_tree() -> str:
    """The HEAD sha, or exit if anything is uncommitted.

    A snapshot comes from a commit, so uncommitted work would silently not be part of
    the run. Failing is the only honest option.
    """
    proc = _run(["git", "status", "--porcelain"], cwd=repo_root())
    if proc.stdout.strip():
        raise SystemExit(
            "working tree is dirty - commit or stash before dispatching:\n"
            + proc.stdout.rstrip()
        )
    proc = _run(["git", "rev-parse", "HEAD"], cwd=repo_root(), check=True)
    return proc.stdout.strip()


def _snapshot_worktree() -> str:
    """A commit of the working tree as it stands, untracked files included.

    It is built in a scratch index, so the user's index, branches and files are left
    as they are. A tree with nothing to add snapshots as HEAD itself.
    """
    repo = repo_root()
    head = _run(["git", "rev-parse", "HEAD"], cwd=repo, check=True).stdout.strip()
    with tempfile.TemporaryDirectory() as scratch:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(scratch) / "index")}
        _run(["git", "add", "-A"], cwd=repo, env=env, check=True)
        tree = _run(["git", "write-tree"], cwd=repo, env=env, check=True)
    tree_sha = tree.stdout.strip()
    head_tree = _run(["git", "rev-parse", "HEAD^{tree}"], cwd=repo, check=True)
    if tree_sha == head_tree.stdout.strip():
        return head
    message = f"wip snapshot of {head[:7]}"
    commit = _run(["git", "commit-tree", tree_sha, "-p", head, "-m", message],
                  cwd=repo, check=True)
    return commit.stdout.strip()


def _remote_name(cfg: ClusterConfig) -> str:
    return f"cluster-{cfg.name}"


def _set_remote(cfg: ClusterConfig, bare: str) -> None:
    """Point the local git remote at the cluster's bare repo."""
    name, url = _remote_name(cfg), _remote_path(cfg, bare)
    exists = _run(["git", "remote", "get-url", name], cwd=repo_root()).returncode == 0
    _run(["git", "remote", "set-url" if exists else "add", name, url],
         cwd=repo_root(), check=True)


def _push(cfg: ClusterConfig, sha: str, ref: str) -> None:
    """Push a commit to the bare repo under its own ref.

    A per-run ref pins the commit, so a later force-push of a branch can never make an
    existing snapshot unreachable.
    """
    name = _remote_name(cfg)
    proc = _run(["git", "push", "--quiet", name, f"+{sha}:{ref}"], cwd=repo_root())
    _check_auth(cfg, proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(
            f"push to {name} failed - run setup_cluster.py if the bare repo is gone\n"
            + proc.stderr.strip()
        )


def _lock_hash(sha: str, extras: list[str], post_sync: str = "") -> str:
    """Identity of a venv: the locked dependency set, the extras selected for it,
    and the post-sync script that runs on top of them.

    Nothing else about the source, so a code-only commit reuses the venv
    untouched - but a changed post-sync script rebuilds it, since what that
    script installs is part of what the venv holds.
    """
    lock = _run(["git", "show", f"{sha}:uv.lock"], cwd=repo_root(), check=True)
    payload = lock.stdout.encode() + b"\0" + "\0".join(sorted(extras)).encode()
    if post_sync:
        hook = _run(["git", "show", f"{sha}:{post_sync}"], cwd=repo_root())
        if hook.returncode != 0:
            raise SystemExit(
                f"[project] post_sync is {post_sync!r}, which the commit being "
                "dispatched does not carry"
            )
        payload += b"\0" + hook.stdout.encode()
    return hashlib.sha256(payload).hexdigest()[:12]


# --- local state -------------------------------------------------------------------


def _state_path(label: str) -> Path:
    return repo_root() / ".cluster" / f"{label}.json"


def _read_state(label: str) -> dict:
    path = _state_path(label)
    return json.loads(path.read_text()) if path.is_file() else {}


def _write_state(label: str, state: dict) -> None:
    path = _state_path(label)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n")


def _require_state(label: str) -> dict:
    state = _read_state(label)
    if not state:
        raise SystemExit(f"[{label}] nothing dispatched yet (no {_state_path(label)})")
    return state


def _utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- sbatch ------------------------------------------------------------------------

# Written unquoted into the --wrap body so sbatch, not any shell along the way, expands
# it per array task.
_TASK_ID = "$SLURM_ARRAY_TASK_ID"

# Lets the processes a GPU job starts share its GPU through one MPS server, so
# their kernels overlap instead of taking turns. The directories are per job
# because jobs on one node may share /tmp. The server is never told to quit,
# since that waits for every client to exit; Slurm stops it with the job.
_START_MPS = (
    'export CUDA_MPS_PIPE_DIRECTORY="${SLURM_TMPDIR:-/tmp}/mps-$SLURM_JOB_ID" '
    'CUDA_MPS_LOG_DIRECTORY="${SLURM_TMPDIR:-/tmp}/mps-log-$SLURM_JOB_ID" && '
    "nvidia-cuda-mps-control -d && "
)


# How long before its time limit Slurm signals a checkpointed job: long enough for
# every run the job packs to write a checkpoint of several GB.
_CHECKPOINT_MARGIN_SECONDS = 15 * 60
_CHECKPOINT_SIGNAL = f"--signal=B:USR1@{_CHECKPOINT_MARGIN_SECONDS}"


def _claim(rundir: str, log: str) -> str:
    """The shell a job runs first, so that of its copies under other accounts
    only the first to start works on its task. A later copy exits cleanly, and
    removes its log so the task keeps one. mkdir is atomic on a shared
    filesystem, so two copies starting together cannot both win. The winner
    cancels the copies still queued, freeing their place in the queue. A copy
    already started is left to lose its claim, so it removes its own log.
    """
    claims = f"{shlex.quote(rundir)}/claims/\"$SLURM_JOB_NAME\""
    # squeue shows an array task as <array>_<task> and a plain job as its id.
    task = "${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
    me = f'"${{SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}{task}"'
    siblings = (
        'squeue -r -h -t PENDING -u "$USER" --name="$SLURM_JOB_NAME" -o %i'
        f' | grep -x "[0-9]*{task}" | grep -vx {me}'
    )
    return (
        f"mkdir -p {claims} && "
        f'{{ mkdir {claims}/"${{SLURM_ARRAY_TASK_ID:-0}}" 2>/dev/null || '
        f"{{ rm -f {shlex.quote(rundir)}/logs/{log}; exit 0; }}; }} && "
        f"{{ {siblings} | xargs -r scancel; true; }} && "
    )


def _uses_mps(resources: dict[str, Any]) -> bool:
    """Whether a job starts an MPS server, which only a GPU job can use."""
    return bool(resources.get("mps")) and int(resources.get("gpus", 0)) > 0


def _job_command(  # noqa: PLR0913
    rundir: str, run_py_rel: str, venv: str, mode: str, argv: list[str],
    *, src_dirs: list[str], env: dict[str, str] | None = None,
    replace_shell: bool = False,
) -> str:
    """The shell command one sbatch task runs.

    PYTHONPATH is what makes the snapshot's own source dirs win over the shared
    venv, which deliberately has no copy of the project installed. ``env`` adds
    variables of its own. ``replace_shell`` makes Python the batch process
    itself, the only process a ``--signal=B:`` signal reaches.
    """
    parts = [f"{shlex.quote(venv)}/bin/python", shlex.quote(run_py_rel), mode]
    parts += [a if a == _TASK_ID else shlex.quote(a) for a in argv]
    pythonpath = ":".join(f"{rundir}/{d}" for d in src_dirs)
    variables = {"PYTHONPATH": pythonpath, **(env or {})}
    assignments = " ".join(f"{k}={shlex.quote(v)}" for k, v in variables.items())
    launcher = "exec env " if replace_shell else ""
    return f"cd {shlex.quote(rundir)} && {launcher}{assignments} " + " ".join(parts)


def resource_flags(resources: dict) -> list[str]:
    """Build the sbatch flags a job actually gets.

    The resources report shows these rather than the merged table, which can
    mislead: an experiment overriding ``mem`` leaves the default ``mem_per_cpu``
    sitting in the table unused.

    Args:
        resources: The job's merged resource table.

    Returns:
        The sbatch flags, in command-line order.
    """
    flags = []
    if "time" in resources:
        flags.append(f"--time={resources['time']}")
    if "cpus_per_task" in resources:
        flags.append(f"--cpus-per-task={resources['cpus_per_task']}")
    # --mem and --mem-per-cpu are mutually exclusive, so an explicit --mem wins.
    if "mem" in resources:
        flags.append(f"--mem={resources['mem']}")
    elif "mem_per_cpu" in resources:
        flags.append(f"--mem-per-cpu={resources['mem_per_cpu']}")
    if int(resources.get("gpus", 0)) > 0:
        flags.append(f"--gpus-per-node={resources['gpus']}")
    return flags


def _checked_accounts(accounts: object, source: str) -> list[str]:
    """``accounts``, refused unless it is a list of distinct account names."""
    names = accounts if isinstance(accounts, list) else []
    if not names or len(set(names)) != len(names) or not all(
        isinstance(name, str) and name for name in names
    ):
        raise SystemExit(
            f"account in {source} must be a list of distinct account names, "
            f'like ["def-a"]; got {accounts!r}'
        )
    return [str(name) for name in names]


def _accounts(cfg: ClusterConfig, resources: dict[str, Any]) -> list[str]:
    """The accounts a job may run under: its own, else the cluster's."""
    if "account" in resources:
        return _checked_accounts(resources["account"], "the experiment's slurm")
    if not cfg.account:
        raise SystemExit(
            f"no Slurm account set in {cfg.path} - setup_cluster.py reports the "
            "candidates it finds on the cluster"
        )
    return cfg.account


_FAIR_SHARE_HEADER = "Account|FairShare"


def _home_account(cfg: ClusterConfig, accounts: list[str]) -> str:
    """The account Slurm gives the most fair share, which jobs that are not
    raced run under. The first account stands in when sshare has no answer.
    """
    if len(accounts) == 1:
        return accounts[0]
    out = _ssh(cfg, f"sshare -U -l -A {shlex.quote(','.join(accounts))} -P "
                    "-o Account,FairShare", check=False)
    lines = out.strip().splitlines()
    shares = {}
    for line in lines[1:]:
        account, _, share = line.strip().partition("|")
        shares[account] = share
    missing = [account for account in accounts if account not in shares]
    if lines[:1] == [_FAIR_SHARE_HEADER] and missing:
        raise SystemExit(
            f"sshare on {cfg.host} lists no fair share for account(s) {missing}; "
            "is each one an account you can submit under?"
        )
    try:
        return max(accounts, key=lambda account: float(shares[account]))
    except (KeyError, ValueError):
        print(f"sshare gave no fair shares on {cfg.host}; using the first "
              f"account, {accounts[0]}", file=sys.stderr)
        return accounts[0]


def _sbatch_flags(account: str, resources: dict[str, Any]) -> list[str]:
    """The account and resource flags a job is submitted with, and its tag."""
    tag = [f"--comment={resources['comment']}"] if "comment" in resources else []
    return [f"--account={account}", *resource_flags(resources), *tag]


def _sbatch_argv(
    account: str, resources: dict, *extra: str, wrap: str
) -> list[str]:
    """One sbatch command line. ``--parsable`` prints the job id and nothing else."""
    argv = ["sbatch", "--parsable", *_sbatch_flags(account, resources)]
    return [*argv, *extra, "--wrap", wrap]


def _submit(cfg: ClusterConfig, argv: list[str], *, dry_run: bool) -> str:
    """Submit (or on a dry run just show) one sbatch command; returns the job id."""
    command = shlex.join(argv)
    if dry_run:
        print(command)
        return ""
    job_id = _ssh(cfg, command).strip()
    if not job_id:
        raise SystemExit(f"sbatch returned no job id for: {command}")
    return job_id


def _write_chain(cfg: ClusterConfig, path: str, spec: chain.Chain) -> None:
    """Store a checkpointed sweep's chain on the cluster for its merge jobs."""
    _ssh(cfg, f"printf %s {shlex.quote(chain.dumps(spec))} > {shlex.quote(path)}")


def _num_workers(argv: list[str]) -> tuple[int, list[str]]:
    """Pull ``--num-workers N`` out of a sweep's argv, leaving the rest for the job."""
    rest: list[str] = []
    workers: int | None = None
    i = 0
    while i < len(argv):
        if argv[i] == "--num-workers" and i + 1 < len(argv):
            workers = int(argv[i + 1])
            i += 2
            continue
        if argv[i].startswith("--num-workers="):
            workers = int(argv[i].split("=", 1)[1])
            i += 1
            continue
        rest.append(argv[i])
        i += 1
    if workers is None:
        raise SystemExit(
            "sweep needs --num-workers N (run.py status reports the total)"
        )
    if workers < 1:
        raise SystemExit(f"--num-workers must be at least 1, got {workers}")
    return workers, rest


def _component_args(argv: list[str]) -> list[str]:
    """The ``--component`` filter in a sweep's argv, as it was given."""
    picked: list[str] = []
    taking = False
    for arg in argv:
        if arg.startswith("--component="):
            picked.append(arg)
            taking = False
        elif arg == "--component":
            picked.append(arg)
            taking = True
        elif taking and not arg.startswith("-"):
            picked.append(arg)
        else:
            taking = False
    return picked


def _component_names(experiment: Experiment, argv: list[str]) -> list[str]:
    """The components a dispatch covers: those named, or else all it declares."""
    names = [
        name
        for arg in _component_args(argv)
        for name in [arg.split("=", 1)[1] if arg.startswith("--component=") else arg]
        if name != "--component"
    ]
    return names or [component.name for component in experiment.components]


def _tag(label: str, components: list[str]) -> str:
    """What a job's Slurm comment says: its experiment and the components it covers."""
    return f"{label}:{','.join(components)}"


def _running_components(cfg: ClusterConfig, label: str) -> dict[str, list[str]]:
    """Each component of ``label`` that a queued or running job covers, with
    those jobs' ids, read from the tags dispatch gives every job.
    """
    out = _ssh(cfg, 'squeue -u "$USER" -h -o "%i %k" 2>/dev/null || true',
               check=False)
    running: dict[str, list[str]] = {}
    for line in out.splitlines():
        job, _, tag = line.strip().partition(" ")
        name, _, components = tag.partition(":")
        if name != label:
            continue
        for component in components.split(","):
            running.setdefault(component, []).append(job)
    return running


def _idle_components(
    cfg: ClusterConfig, experiment: Experiment, argv: list[str]
) -> list[str]:
    """The components a dispatch covers, none of which may still be running."""
    label = experiment.name
    components = _component_names(experiment, argv)
    running = _running_components(cfg, label)
    busy = sorted(set(components) & running.keys())
    if busy:
        jobs = sorted({job for name in busy for job in running[name]})
        raise SystemExit(
            f"[{label}] component(s) {busy} still have jobs queued or running "
            f"({', '.join(jobs)}); wait for them to finish, or dispatch other "
            "components with --component"
        )
    return components


def _job_ids(cfg: ClusterConfig, state: dict) -> str:
    """The dispatched jobs, and those a checkpointed chain's merges added."""
    jobs = [v for v in state.get("jobs", {}).values() if v]
    if state.get("links", 1) > 1:
        log = shlex.quote(f"{state['rundir']}/{chain.JOBS_LOG}")
        added = _ssh(cfg, f"cat {log} 2>/dev/null || true", check=False)
        jobs += chain.logged_ids(added)
    return ",".join(jobs)


# --- public API --------------------------------------------------------------------


def _submit_sweep(  # noqa: PLR0913
    cfg: ClusterConfig,
    account: str,
    resources: dict[str, Any],
    *,
    accounts: list[str],
    runid: str,
    rundir: str,
    run_py_rel: str,
    venv_path: str,
    argv: list[str],
    links: int,
    dry_run: bool,
) -> dict[str, str]:
    """Submit a sweep's plan, an array under each of ``accounts`` and a merge,
    with the plan and merge under ``account``; returns their ids.
    """
    start_mps = _START_MPS if _uses_mps(resources) else ""
    checkpoint = links > 1
    workers, rest = _num_workers(argv)
    plan_file = f"{rundir}/plan.pickle"
    checkpoint_root = _remote_checkpoints(cfg)
    chain_file = f"{rundir}/chain.json"
    # Deciding a plan and merging sqlite parts never touch a GPU, so neither
    # job may inherit the array's. Otherwise each queues for scarce hardware
    # it cannot use, with the array waiting behind the first of them.
    cheap = {**resources, "gpus": 0}
    # One job decides the plan, so every task works from the same one. Tasks
    # deciding it for themselves would each see whatever happened to be
    # stored when they started, and could disagree about who runs what.
    plan = _submit(cfg, _sbatch_argv(
        account, cheap,
        "--job-name=plan",
        f"--output={rundir}/logs/plan-%j.out",
        # A --fresh plan job also clears the components' checkpoints.
        wrap=_job_command(rundir, run_py_rel, venv_path, "sweep",
                          ["--write-plan", plan_file,
                           "--num-workers", str(workers), *rest],
                          src_dirs=cfg.src_dirs,
                          env={"EXPERIMENT_CHECKPOINTS": checkpoint_root}),
    ), dry_run=dry_run)
    env = {"EXPERIMENT_CHECKPOINTS": checkpoint_root} if checkpoint else None
    # The filters and overrides in `rest` are baked into the plan already, so
    # a task needs nothing beyond its own index.
    sweep_wrap = _claim(
        rundir, 'sweep-"${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}".out'
    ) + start_mps + _job_command(
        rundir, run_py_rel, venv_path, "sweep",
        [
            "--plan", plan_file, "--worker-index", _TASK_ID,
            *(["--checkpoint"] if checkpoint else []),
        ],
        src_dirs=cfg.src_dirs, env=env, replace_shell=checkpoint,
    )
    sweep_jobs = {
        sweep_account: chain.Job(
            flags=[
                *_sbatch_flags(sweep_account, resources),
                f"--output={rundir}/logs/sweep-%A_%a.out",
                *([_CHECKPOINT_SIGNAL] if checkpoint else []),
            ],
            wrap=sweep_wrap,
        )
        for sweep_account in accounts
    }
    merge_job = chain.Job(
        flags=[
            *_sbatch_flags(account, cheap),
            "--job-name=merge",
            f"--output={rundir}/logs/merge-%j.out",
        ],
        # Only the components this sweep planned, so it never merges
        # another sweep's parts while that sweep is still writing them.
        wrap=_job_command(
            rundir, run_py_rel, venv_path, "sweep",
            [
                "--merge-only", *_component_args(rest),
                *(["--chain", chain_file] if checkpoint else []),
            ],
            src_dirs=cfg.src_dirs,
        ),
    )
    if checkpoint:
        _write_chain(cfg, chain_file, chain.Chain(
            links=links,
            name=f"sweep-{runid}",
            plan=["--write-plan", plan_file, "--num-workers", str(workers), *rest],
            sweeps=list(sweep_jobs.values()),
            merge=merge_job,
        ))
    arrays = {
        f"array:{sweep_account}": _submit(cfg, chain.sbatch_argv(
            job,
            f"--job-name=sweep-{runid}",
            f"--dependency=afterok:{plan or '<plan-id>'}",
            # Slurm otherwise leaves a job whose dependency failed pending forever.
            "--kill-on-invalid-dep=yes",
            f"--array=0-{workers - 1}",
        ), dry_run=dry_run)
        for sweep_account, job in sweep_jobs.items()
    }
    merge = _submit(cfg, chain.sbatch_argv(
        merge_job,
        # Whatever the arrays finished is merged, however each ended.
        "--dependency=afterany:"
        + ":".join(array or "<array-id>" for array in arrays.values()),
    ), dry_run=dry_run)
    return {"plan": plan, **arrays, "merge": merge}


def _submit_single(  # noqa: PLR0913
    cfg: ClusterConfig,
    resources: dict[str, Any],
    *,
    accounts: list[str],
    runid: str,
    rundir: str,
    run_py_rel: str,
    venv_path: str,
    argv: list[str],
    dry_run: bool,
) -> dict[str, str]:
    """Submit a copy of a single job under each of ``accounts``; returns their
    ids.
    """
    start_mps = _START_MPS if _uses_mps(resources) else ""
    wrap = _claim(rundir, 'single-"$SLURM_JOB_ID".out') + start_mps + _job_command(
        rundir, run_py_rel, venv_path, "single", argv, src_dirs=cfg.src_dirs,
    )
    return {
        f"single:{account}": _submit(cfg, _sbatch_argv(
            account, resources,
            f"--job-name=single-{runid}",
            f"--output={rundir}/logs/single-%j.out",
            wrap=wrap,
        ), dry_run=dry_run)
        for account in accounts
    }


def dispatch(  # noqa: PLR0913
    *,
    experiment: Experiment,
    run_py: Path,
    mode: str,
    argv: list[str],
    config_path: str | Path | None = None,
    cluster: str | None = None,
    dry_run: bool = False,
    wip: bool = False,
    links: int = 1,
) -> None:
    """Run one of this experiment's modes on the cluster instead of here.

    ``sweep`` becomes three chained jobs - one deciding the plan, an array
    working through it, and one merging what the array wrote - and ``single``
    becomes a single job.

    Args:
        experiment: The experiment to dispatch.
        run_py: The experiment's ``run.py``.
        mode: Either ``sweep`` or ``single``.
        argv: Arguments passed through to the remote ``run.py``.
        config_path: The ``cluster.toml`` to read, defaulting to the repo root's.
        cluster: The cluster to use, defaulting to the config's default.
        dry_run: Build and report the jobs without submitting them.
        wip: Run the working tree as it stands, uncommitted and untracked files
            included, instead of requiring it to be clean.
        links: How many sweep arrays a sweep may run. Above 1, the workers
            checkpoint their runs when Slurm signals that the job's time is
            nearly up, and each merge job resubmits the unfinished runs until
            ``links`` arrays have run.

    Raises:
        SystemExit: If the working tree is dirty without ``wip``, ``sweep`` is
            missing ``--num-workers``, or a component it covers still has jobs
            queued or running from an earlier dispatch.
    """
    label = experiment.name
    cfg = load_config(config_path, cluster)
    if mode not in ("sweep", "single"):
        raise SystemExit(f"[{label}] mode {mode!r} cannot be dispatched to the cluster")

    # One chain at a time per component: two would plan the same runs and
    # merge each other's parts.
    components = _idle_components(cfg, experiment, argv)

    resources = {
        **resources_for(cfg, experiment), "comment": _tag(label, components)
    }
    accounts = _accounts(cfg, resources)
    account = _home_account(cfg, accounts)
    venv = venv_name(resources)
    sha = _snapshot_worktree() if wip else _require_clean_tree()
    runid = f"{label}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{sha[:7]}"
    if wip:
        runid += "-wip"
    repo = repo_root()
    run_py_rel = run_py.resolve().relative_to(repo).as_posix()
    exp_reldir = run_py.resolve().parent.relative_to(repo).as_posix()

    print(f"[{label}] {runid} (sha {sha[:7]}, {venv} venv, account {account})",
          file=sys.stderr)
    root = _remote_root(cfg)
    _push(cfg, sha, f"refs/gsp/runs/{runid}")

    rundir = _field(
        _ssh_script(
            cfg, _remote_dir() / "prepare.sh", root, runid, sha, label,
            exp_reldir, cfg.project
        ),
        "RUNDIR",
    )
    if not rundir:
        raise SystemExit("prepare.sh did not report a run dir")

    extras = cfg.venvs.get(venv, [])
    venv_path = _field(
        _ssh_script(
            cfg, _remote_dir() / "build_env.sh", root, venv,
            _lock_hash(sha, extras, cfg.post_sync), rundir, cfg.post_sync, *extras
        ),
        "VENV",
    )
    if not venv_path:
        raise SystemExit("build_env.sh did not report a venv")

    if mode == "sweep":
        jobs = _submit_sweep(
            cfg, account, resources, accounts=accounts, runid=runid, rundir=rundir,
            run_py_rel=run_py_rel, venv_path=venv_path, argv=argv, links=links,
            dry_run=dry_run,
        )
    else:
        jobs = _submit_single(
            cfg, resources, accounts=accounts, runid=runid, rundir=rundir,
            run_py_rel=run_py_rel, venv_path=venv_path, argv=argv,
            dry_run=dry_run,
        )

    if dry_run:
        _ssh(cfg, f"rm -rf {shlex.quote(rundir)}")
        print(f"dry run: nothing submitted, {rundir} removed "
              f"(the {venv} venv was kept)",
              file=sys.stderr)
        return

    _write_state(label, {
        "runid": runid, "sha": sha, "label": label, "cluster": cfg.name,
        "rundir": rundir,
        "venv": venv, "venv_path": venv_path, "jobs": jobs, "links": links,
        "submitted": _utc(),
    })
    listed = ", ".join(f"{k} {v}" for k, v in jobs.items())
    print(f"[{label}] submitted {listed}\n"
          f"  run.py queue    watch it\n"
          f"  run.py sync     bring the results home", file=sys.stderr)


def fetch(
    experiment, *, config_path: str | Path | None = None, cluster: str | None = None
) -> None:
    """Mirror an experiment's cluster results into ``results/cluster/<name>/``.

    The mirror is the cluster's copy, never written here, so each fetch makes
    it match the cluster again: rsync sends only what changed since the last
    one, and parts the cluster has since merged leave the mirror too. Reads
    union it with the local results, so there is nothing to merge. The copy a
    push left on the cluster is skipped, as it holds this machine's own runs.

    No run id is involved: every commit of an experiment writes into one shared
    results dir on the cluster, so this always covers the whole experiment.

    Args:
        experiment: The experiment to fetch.
        config_path: The ``cluster.toml`` to read, defaulting to the repo root's.
        cluster: The cluster to use, defaulting to the config's default.

    Raises:
        SystemExit: If nothing has been dispatched yet, or rsync fails.
    """
    cfg = load_config(config_path, cluster)
    remote = f"{_remote_root(cfg)}/results/{experiment.name}"
    if not _ssh(cfg, f"test -d {shlex.quote(remote)} && echo yes",
                check=False).strip():
        raise SystemExit(f"[{experiment.name}] nothing on the cluster at {remote}")

    # Parts still on the cluster mean a sweep is mid-flight, so its database is
    # missing runs. Worth saying, but whatever is complete is still safe to take.
    leftover = _ssh(
        cfg,
        f"ls -d {shlex.quote(remote)}/*.parts 2>/dev/null || true",
        check=False,
    )
    if leftover.strip():
        print(f"[{experiment.name}] warning: a sweep is still in flight, these "
              f"are incomplete:\n" + leftover.rstrip(), file=sys.stderr)

    mirror = experiment.results_dir / _CLUSTER_MIRROR / cfg.name
    mirror.mkdir(parents=True, exist_ok=True)
    proc = _run([
        "rsync", "-az", "--delete", f"--exclude=/{_LOCAL_MIRROR}/",
        _remote_path(cfg, remote + "/"), f"{mirror}/",
    ])
    _check_auth(cfg, proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"rsync from {remote} failed\n{proc.stderr.strip()}")
    if not any(mirror.rglob("*.db")):
        raise SystemExit(f"[{experiment.name}] no results at {remote} yet")


def push(
    experiment, *, config_path: str | Path | None = None, cluster: str | None = None
) -> None:
    """Mirror the local databases into ``local/`` in the cluster's results.

    Each push replaces that copy, so runs deleted here leave the cluster too,
    and rsync sends only what changed. Reads there union it with the cluster's
    own results, so a sweep dispatched afterwards skips every run it covers.

    Args:
        experiment: The experiment to push.
        config_path: The ``cluster.toml`` to read, defaulting to the repo root's.
        cluster: The cluster to use, defaulting to the config's default.

    Raises:
        SystemExit: If there is no local database yet, or rsync fails.
    """
    cfg = load_config(config_path, cluster)
    if not any(experiment.results_dir.glob("*.db")):
        raise SystemExit(
            f"[{experiment.name}] no local database in {experiment.results_dir}"
        )

    mirror = f"{_remote_root(cfg)}/results/{experiment.name}/{_LOCAL_MIRROR}"
    _ssh(cfg, f"mkdir -p {shlex.quote(mirror)}")
    proc = _run([
        "rsync", "-az", "--delete", "--include=*.db", "--exclude=*",
        f"{experiment.results_dir}/", _remote_path(cfg, mirror + "/"),
    ])
    _check_auth(cfg, proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"rsync to {mirror} failed\n{proc.stderr.strip()}")


def delete_runs(
    experiment: Experiment,
    component: str,
    run_ids: Sequence[str],
    *,
    config_path: str | Path | None = None,
    cluster: str | None = None,
) -> int:
    """Remove stored runs from every database in the cluster's results.

    That includes the copy a push left there, so the cluster stops counting
    them as done. Whatever a fetch mirrored here is the caller's to delete.

    Args:
        experiment: The experiment whose results to modify.
        component: The component whose table to delete from.
        run_ids: The run ids to remove.
        config_path: The ``cluster.toml`` to read, defaulting to the repo root's.
        cluster: The cluster to use, defaulting to the config's default.

    Returns:
        The number of distinct runs actually deleted.
    """
    if not run_ids:
        return 0
    cfg = load_config(config_path, cluster)
    remote = f"{_remote_root(cfg)}/results/{experiment.name}"
    out = _ssh_script(
        cfg, _remote_dir() / "delete_runs.sh", remote, component, *run_ids
    )
    return int(_field(out, "REMOVED") or 0)


def wipe(
    *, label: str, config_path: str | Path | None = None, cluster: str | None = None
) -> None:
    """Remove an experiment's shared results dir on the cluster.

    Every commit's snapshot symlinks its ``results/`` to this one shared
    directory, so deleting it clears every stored run - the next dispatch
    recomputes its seeds from scratch instead of the harness's usual
    dedup-by-``run_id`` skipping everything that already matches.

    Args:
        label: The experiment name.
        config_path: The ``cluster.toml`` to read, defaulting to the repo
            root's.
        cluster: The cluster to use, defaulting to the config's default.
    """
    cfg = load_config(config_path, cluster)
    remote_results = f"{_remote_root(cfg)}/results/{label}"
    if not _ssh(cfg, f"test -d {shlex.quote(remote_results)} && echo yes",
                check=False).strip():
        print(f"[{label}] nothing to wipe at {remote_results}", file=sys.stderr)
        return
    _ssh(cfg, f"rm -rf {shlex.quote(remote_results)}")
    print(f"[{label}] removed {remote_results}", file=sys.stderr)


def is_queued(*, label: str, config_path: str | Path | None = None) -> bool:
    """Whether any of a label's dispatched jobs are still queued or running.

    Meant for a best-effort caller (e.g. a cron job) that wants to know when
    a dispatch has finished without parsing job states: any
    ``SystemExit`` this raises (nothing dispatched yet, or Vulcan unreachable)
    means "can't tell yet", not a real error.

    Args:
        label: The experiment name.
        config_path: The ``cluster.toml`` to read, defaulting to the repo
            root's.

    Returns:
        ``True`` if any recorded job is still in ``squeue``, ``False`` once
        none are.

    Raises:
        SystemExit: If nothing has been dispatched, or the login node can't
            be reached.
    """
    state = _require_state(label)
    cfg = load_config(config_path, state["cluster"])
    ids = _job_ids(cfg, state)
    if not ids:
        raise SystemExit(f"[{label}] no job ids recorded")
    queued = _ssh(cfg, f"squeue -j {shlex.quote(ids)} -h 2>/dev/null || true",
                 check=False)
    return bool(queued.strip())


def report_resources(
    experiment: Experiment,
    *,
    config_path: str | Path | None = None,
    cluster: str | None = None,
) -> None:
    """Report what this experiment's jobs would request, without the cluster.

    Args:
        experiment: The experiment to report on.
        config_path: The ``cluster.toml`` to read, defaulting to the repo root's.
        cluster: The cluster to use, defaulting to the config's default.
    """
    cfg = load_config(config_path, cluster)
    resources = resources_for(cfg, experiment)
    mps = ", mps" if _uses_mps(resources) else ""
    accounts = " or ".join(_accounts(cfg, resources))
    flags = "".join(f" {flag}" for flag in resource_flags(resources))
    print(f"[{experiment.name}] {venv_name(resources)} venv{mps}, "
          f"account {accounts}:{flags}")


def status(*, label: str, config_path: str | Path | None = None) -> None:
    """Report where this experiment's jobs are.

    Args:
        label: The experiment name.
        config_path: The ``cluster.toml`` to read, defaulting to the repo root's.
    """
    state = _require_state(label)
    cfg = load_config(config_path, state["cluster"])
    ids = _job_ids(cfg, state)
    if not ids:
        raise SystemExit(f"[{label}] no job ids recorded")

    print(f"[{label}] {state['runid']} -> {ids}")
    queued = _ssh(cfg, f"squeue -j {shlex.quote(ids)} "
                       "-o '%.18i %.12j %.9T %.10M %R' 2>/dev/null || true",
                       check=False)
    if len(queued.strip().splitlines()) > 1:
        print("-- squeue --")
        print(queued.rstrip())
    else:
        print("-- squeue: nothing queued or running --")

    print("-- sacct --")
    done = _ssh(cfg, f"sacct -j {shlex.quote(ids)} -X "
                     "--format=JobID%-18,JobName%-14,State%-14,Elapsed,ExitCode "
                     "2>/dev/null || true", check=False)
    print(done.rstrip() if done.strip() else "(no accounting data yet)")


def logs(
    *,
    label: str,
    config_path: str | Path | None = None,
    task: str | None = None,
) -> None:
    """Pull this run's slurm output into ``.cluster/logs/<label>/``.

    Args:
        label: The experiment name.
        config_path: The ``cluster.toml`` to read, defaulting to the repo root's.
        task: An array task index. Given one, print that task's log rather than
            listing the fetched files.
    """
    state = _require_state(label)
    cfg = load_config(config_path, state["cluster"])
    dest = repo_root() / ".cluster" / "logs" / label
    dest.mkdir(parents=True, exist_ok=True)

    proc = _run(["rsync", "-az", _remote_path(cfg, state["rundir"] + "/logs/"),
                 str(dest) + "/"])
    _check_auth(cfg, proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"[{label}] could not fetch logs\n{proc.stderr.strip()}")

    if task is None:
        found = sorted(p.name for p in dest.iterdir() if p.is_file())
        print(f"[{label}] {dest}")
        print("\n".join(f"  {name}" for name in found) if found else "  (no logs yet)")
        return

    matches = sorted(dest.glob(f"*_{task}.out"))
    if not matches:
        raise SystemExit(f"[{label}] no log for task {task} in {dest}")
    print(matches[0].read_text(), end="")


def setup(
    *, config_path: str | Path | None = None, cluster: str | None = None
) -> None:
    """Provision the cluster: bare repo, uv, and both shared venvs.

    Safe to re-run, and worth re-running after a scratch purge. Building the
    venvs needs the matching pyproject.toml and uv.lock on the cluster, so HEAD
    is pushed and snapshotted into a scratch dir that is removed afterwards.

    Args:
        config_path: The ``cluster.toml`` to read, defaulting to the repo root's.
        cluster: The cluster to use, defaulting to the config's default.

    Raises:
        SystemExit: If the working tree is dirty.
    """
    cfg = load_config(config_path, cluster)
    sha = _require_clean_tree()
    print(f"setting up {cfg.host} at {cfg.root}", file=sys.stderr)

    # Expand $HOME on the cluster before anything creates directories with it.
    out = _ssh_script(cfg, _remote_dir() / "bootstrap.sh", _remote_root(cfg),
                      cfg.project)
    root, bare = _field(out, "ROOT"), _field(out, "BARE")
    if not root or not bare:
        raise SystemExit("bootstrap.sh did not report a root and bare repo")

    _set_remote(cfg, bare)
    _push(cfg, sha, "refs/gsp/setup")

    # A throwaway snapshot, only so uv has the pyproject.toml and uv.lock to sync from.
    snapshot = _field(
        _ssh_script(
            cfg, _remote_dir() / "prepare.sh", root, ".setup", sha, ".setup", ".",
            cfg.project
        ),
        "RUNDIR",
    )
    if not snapshot:
        raise SystemExit("prepare.sh did not report a snapshot for the venv build")
    try:
        built = {}
        for name in ("cpu", "gpu"):
            extras = cfg.venvs.get(name, [])
            built[name] = _field(
                _ssh_script(
                    cfg, _remote_dir() / "build_env.sh", root, name,
                    _lock_hash(sha, extras, cfg.post_sync), snapshot,
                    cfg.post_sync, *extras
                ),
                "VENV",
            )
    finally:
        _ssh(cfg, f"rm -rf {shlex.quote(snapshot)} "
                  f"{shlex.quote(root + '/results/.setup')}", check=False)

    print(f"\nready on {cfg.host}\n"
          f"  root       {root}\n"
          f"  bare repo  {bare}\n"
          f"  cpu venv   {built['cpu']}\n"
          f"  gpu venv   {built['gpu']}\n"
          f"  remote     {_remote_name(cfg)}", file=sys.stderr)
    if not cfg.account:
        found = _field(out, "ACCOUNTS") or "none found under ~/projects"
        print(f"\nset account in {cfg.path} before dispatching (candidates: {found})",
              file=sys.stderr)
