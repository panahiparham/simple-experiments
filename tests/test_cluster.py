from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiment import chain, slurm
from experiment.commands import run
from experiment.design import Component, Experiment, SlurmResources
from experiment.results import _connect_write, _ensure_table, _query_ro, completed


@pytest.fixture(autouse=True)
def _clear_root_cache():
    slurm._ROOT_CACHE.clear()
    yield
    slurm._ROOT_CACHE.clear()


def write_config(directory: Path, body: str) -> Path:
    path = directory / slurm.DEFAULT_CONFIG_PATH
    path.write_text(body)
    return path


def git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )


@pytest.fixture
def repo(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    write_config(root, '[clusters.cedar]\nhost = "cedar"\naccount = ["def-a"]\n')
    (root / "uv.lock").write_text("version = 1\n")
    git(root, "init", "-q")
    git(root, "config", "user.email", "test@example.com")
    git(root, "config", "user.name", "Test")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "initial")
    monkeypatch.chdir(root)
    return root


def commit_file(repo: Path, name: str, body: str) -> str:
    (repo / name).write_text(body)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", f"add {name}")
    return git(repo, "rev-parse", "HEAD").stdout.strip()


@pytest.fixture
def cluster(repo, monkeypatch):
    def build(*, gpus: int = 0, mps: bool = False) -> Path:
        root = repo.parent / "cluster"
        write_config(
            repo,
            f'[clusters.cedar]\nhost = "cedar"\nroot = "{root}"\naccount = ["def-a"]\n'
            '\n[project]\nname = "toy"\nsrc_dirs = ["src"]\n'
            f'\n[slurm]\ntime = "0:10:00"\ncpus_per_task = 2\ngpus = {gpus}\n'
            f"mps = {str(mps).lower()}\n"
            '\n[venvs]\ncpu = []\ngpu = []\n',
        )
        (repo / "src").mkdir()
        (repo / "src" / "toy.py").write_text("")
        (repo / "run.py").write_text("")
        sha = commit_file(repo, "pyproject.toml", '[project]\nname = "toy"\n')
        git(repo, "init", "--bare", "-q", str(root / "toy.git"))
        git(repo, "remote", "add", "cluster-cedar", str(root / "toy.git"))
        for name in ("cpu", "gpu"):
            binary = root / "envs" / name / ".venv" / "bin" / "python"
            binary.parent.mkdir(parents=True)
            binary.write_text("")
            binary.chmod(0o755)
            (root / "envs" / name / "lock.sha256").write_text(
                slurm._lock_hash(sha, [], "")
            )
        monkeypatch.setenv("EXPERIMENT_LOCAL_MODE", "1")
        return root

    return build


def dispatch_single(repo: Path) -> None:
    slurm.dispatch(
        experiment=experiment_at(repo / "results"),
        run_py=repo / "run.py",
        mode="single",
        argv=["--seed", "0"],
        dry_run=True,
    )


def dispatch_sweep(repo: Path, workers: int) -> None:
    slurm.dispatch(
        experiment=experiment_at(repo / "results"),
        run_py=repo / "run.py",
        mode="sweep",
        argv=["--num-workers", str(workers)],
        dry_run=True,
    )


def job_name(line: str) -> str:
    return line.split("--job-name=", 1)[1].split(" ", 1)[0].split("-", 1)[0]


def job_names(out: str) -> list[str]:
    return [job_name(line) for line in out.strip().splitlines()]


def jobs_asking_for_a_gpu(out: str) -> list[str]:
    return [
        job_name(line) for line in out.strip().splitlines()
        if "--gpus-per-node=" in line
    ]


def jobs_starting_mps(out: str) -> list[str]:
    return [
        job_name(line) for line in out.strip().splitlines()
        if "nvidia-cuda-mps-control -d" in line
    ]


def jobs_killed_on_invalid_dependency(out: str) -> list[str]:
    return [
        job_name(line) for line in out.strip().splitlines()
        if "--kill-on-invalid-dep=yes" in line
    ]


def experiment_at(
    results_dir: Path, slurm: SlurmResources | None = None
) -> Experiment:
    return Experiment(
        name="toy",
        components=[Component(name="a", config=None, seeds=[0])],
        results_dir=results_dir,
        slurm=slurm or SlurmResources(),
    )


def test_a_missing_config_is_refused_naming_the_path(tmp_path):
    missing = tmp_path / slurm.DEFAULT_CONFIG_PATH

    with pytest.raises(SystemExit, match=str(missing)):
        slurm.load_config(missing)


def test_the_project_name_falls_back_to_the_roots_basename(tmp_path):
    path = write_config(tmp_path, '[clusters.cedar]\nroot = "/scratch/alice/myproj"\n')

    assert slurm.load_config(path).project == "myproj"


def test_src_dirs_default_to_src(tmp_path):
    path = write_config(tmp_path, '[clusters.cedar]\nroot = "/scratch/alice/myproj"\n')

    assert slurm.load_config(path).src_dirs == ["src"]


TWO_CLUSTERS = (
    'default = "cedar"\n'
    '[clusters.cedar]\nhost = "cedar"\n'
    '[clusters.fir]\nhost = "fir"\n'
)


def test_the_only_cluster_is_used_without_a_default(tmp_path):
    path = write_config(tmp_path, '[clusters.cedar]\nhost = "cedar"\n')

    assert slurm.load_config(path).host == "cedar"


def test_the_default_cluster_is_used_when_none_is_named(tmp_path):
    path = write_config(tmp_path, TWO_CLUSTERS)

    assert slurm.load_config(path).name == "cedar"


def test_a_named_cluster_overrides_the_default(tmp_path):
    path = write_config(tmp_path, TWO_CLUSTERS)

    assert slurm.load_config(path, cluster="fir").host == "fir"


def test_an_unknown_cluster_is_refused_listing_the_known_ones(tmp_path):
    path = write_config(tmp_path, TWO_CLUSTERS)

    with pytest.raises(SystemExit, match=r"no cluster 'nibi'.*\['cedar', 'fir'\]"):
        slurm.load_config(path, cluster="nibi")


def test_several_clusters_without_a_default_are_refused(tmp_path):
    path = write_config(
        tmp_path, '[clusters.cedar]\nhost = "cedar"\n[clusters.fir]\nhost = "fir"\n'
    )

    with pytest.raises(SystemExit, match=r"set default to one of \['cedar', 'fir'\]"):
        slurm.load_config(path)


def test_an_unknown_slurm_key_is_rejected(tmp_path):
    path = write_config(tmp_path, '[slurm]\ntme = "0:10:00"\n')

    with pytest.raises(SystemExit, match=r"unknown \[slurm\] key\(s\) \['tme'\]"):
        slurm.load_config(path)


def test_a_leftover_experiments_table_is_rejected(tmp_path):
    path = write_config(tmp_path, '[experiments.toy]\ntime = "8:00:00"\n')

    with pytest.raises(SystemExit, match=r"unknown table\(s\) \['experiments'\]"):
        slurm.load_config(path)


def test_an_experiment_override_lands_on_top_of_the_defaults(tmp_path):
    path = write_config(
        tmp_path,
        '[clusters.cedar]\n[slurm]\ntime = "0:10:00"\ncpus_per_task = 2\n',
    )
    experiment = experiment_at(tmp_path, SlurmResources(time="8:00:00"))

    resources = slurm.resources_for(slurm.load_config(path), experiment)

    assert resources == {"time": "8:00:00", "cpus_per_task": 2}


def test_an_experiment_with_no_overrides_gets_the_defaults(tmp_path):
    path = write_config(tmp_path, '[clusters.cedar]\n[slurm]\ntime = "0:10:00"\n')

    resources = slurm.resources_for(slurm.load_config(path), experiment_at(tmp_path))

    assert resources == {"time": "0:10:00"}


def test_a_cluster_override_lands_between_the_defaults_and_the_experiment(
    tmp_path,
):
    path = write_config(
        tmp_path,
        '[clusters.fir.slurm]\ntime = "3:00:00"\nmem = "8G"\n'
        '[slurm]\ntime = "0:10:00"\nmem = "4G"\ncpus_per_task = 2\n',
    )
    experiment = experiment_at(tmp_path, SlurmResources(mem="16G"))

    resources = slurm.resources_for(slurm.load_config(path), experiment)

    assert resources == {"time": "3:00:00", "mem": "16G", "cpus_per_task": 2}


def test_an_unknown_cluster_slurm_key_is_rejected(tmp_path):
    path = write_config(tmp_path, '[clusters.fir.slurm]\ntme = "0:10:00"\n')

    with pytest.raises(
        SystemExit, match=r"unknown \[clusters.fir.slurm\] key\(s\) \['tme'\]"
    ):
        slurm.load_config(path)


def test_a_job_asking_for_a_gpu_runs_in_the_gpu_venv():
    assert slurm.venv_name({"gpus": 1}) == "gpu"


def test_a_job_asking_for_no_gpu_runs_in_the_cpu_venv():
    assert slurm.venv_name({"gpus": 0}) == "cpu"


def test_a_job_silent_about_gpus_runs_in_the_cpu_venv():
    assert slurm.venv_name({}) == "cpu"


def test_an_explicit_mem_wins_over_mem_per_cpu():
    assert slurm.resource_flags({"mem": "16G", "mem_per_cpu": "4G"}) == ["--mem=16G"]


def test_mem_per_cpu_applies_when_no_total_mem_is_set():
    assert slurm.resource_flags({"mem_per_cpu": "4G"}) == ["--mem-per-cpu=4G"]


def test_a_gpu_request_becomes_a_gpus_per_node_flag():
    assert slurm.resource_flags({"gpus": 2}) == ["--gpus-per-node=2"]


def test_a_zero_gpu_request_asks_for_no_gpu():
    assert slurm.resource_flags({"gpus": 0}) == []


def test_an_empty_resource_table_produces_no_flags():
    assert slurm.resource_flags({}) == []


def test_a_full_resource_table_produces_flags_in_command_line_order():
    flags = slurm.resource_flags(
        {"time": "1:00:00", "cpus_per_task": 4, "mem": "16G", "gpus": 1}
    )

    assert flags == [
        "--time=1:00:00",
        "--cpus-per-task=4",
        "--mem=16G",
        "--gpus-per-node=1",
    ]


def test_a_job_with_no_account_anywhere_is_refused(tmp_path):
    cfg = slurm.load_config(write_config(tmp_path, '[clusters.a]\nroot = "/scratch"\n'))

    with pytest.raises(SystemExit, match="no Slurm account set in"):
        slurm._accounts(cfg, {})


MALFORMED_ACCOUNTS = ['"def-a"', "[]", '["def-a", "def-a"]', '["def-a", 1]', '[""]']


@pytest.mark.parametrize("accounts", MALFORMED_ACCOUNTS)
def test_a_cluster_with_a_malformed_account_list_is_refused(tmp_path, accounts):
    config = write_config(tmp_path, f"[clusters.cedar]\naccount = {accounts}\n")

    with pytest.raises(SystemExit, match=r"account in \[clusters.cedar\]"):
        slurm.load_config(config)


@pytest.mark.parametrize("accounts", ["def-a", [], ["def-a", "def-a"]])
def test_an_experiment_with_a_malformed_account_list_is_refused(
    tmp_path, accounts
):
    cfg = slurm.load_config(
        write_config(tmp_path, '[clusters.cedar]\naccount = ["def-a"]\n')
    )

    with pytest.raises(SystemExit, match="account in the experiment's slurm"):
        slurm._accounts(cfg, {"account": accounts})


def test_a_resource_account_overrides_the_cluster_account(tmp_path):
    cfg = slurm.load_config(
        write_config(tmp_path, '[clusters.cedar]\naccount = ["def-default"]\n')
    )

    assert slurm._accounts(cfg, {"account": ["def-other"]}) == ["def-other"]


@pytest.fixture
def sshare(tmp_path, monkeypatch):
    def install(body: str) -> slurm.ClusterConfig:
        bin_dir = tmp_path / "sshare-bin"
        bin_dir.mkdir()
        fake = bin_dir / "sshare"
        fake.write_text(f"#!/bin/sh\n{body}\n")
        fake.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("EXPERIMENT_LOCAL_MODE", "1")
        return slurm.load_config(write_config(tmp_path, "[clusters.cedar]\n"))

    return install


def fair_shares(*rows: str) -> str:
    return "printf '" + "\\n".join(["Account|FairShare", *rows]) + "\\n'"


def test_the_account_with_the_most_fair_share_is_home(sshare):
    cfg = sshare(fair_shares("def-a|0.17", "def-b|0.24", "def-c|0.23"))

    assert slurm._home_account(cfg, ["def-a", "def-b", "def-c"]) == "def-b"


@pytest.mark.parametrize(
    "body", ["exit 1", fair_shares("def-a|0.17", "def-b|n/a")]
)
def test_without_usable_fair_shares_the_first_account_is_home(
    sshare, capsys, body
):
    cfg = sshare(body)

    home = slurm._home_account(cfg, ["def-a", "def-b"])

    assert home == "def-a"
    assert "using the first account, def-a" in capsys.readouterr().err


def test_an_account_sshare_does_not_list_is_refused(sshare):
    cfg = sshare(fair_shares("def-a|0.17"))

    with pytest.raises(SystemExit, match=r"no fair share for account\(s\) \['def-b'\]"):
        slurm._home_account(cfg, ["def-a", "def-b"])


def test_the_wrapped_command_comes_after_every_flag():
    argv = slurm._sbatch_argv(
        "def-default", {"time": "1:00:00"}, "--job-name=x", wrap="true"
    )

    assert argv == [
        "sbatch",
        "--parsable",
        "--account=def-default",
        "--time=1:00:00",
        "--job-name=x",
        "--wrap",
        "true",
    ]


def test_a_spaced_worker_count_is_taken_out_of_the_argv():
    workers, rest = slurm._num_workers(["--num-workers", "4", "--component", "a"])

    assert (workers, rest) == (4, ["--component", "a"])


def test_an_equals_worker_count_is_taken_out_of_the_argv():
    workers, rest = slurm._num_workers(["--component", "a", "--num-workers=4"])

    assert (workers, rest) == (4, ["--component", "a"])


def test_a_sweep_without_a_worker_count_is_refused():
    with pytest.raises(SystemExit, match="needs --num-workers"):
        slurm._num_workers(["--component", "a"])


def test_a_worker_count_below_one_is_refused():
    with pytest.raises(SystemExit, match="at least 1"):
        slurm._num_workers(["--num-workers", "0"])


def test_a_single_worker_is_allowed():
    assert slurm._num_workers(["--num-workers", "1"]) == (1, [])


def test_the_snapshots_source_dirs_go_on_pythonpath():
    command = slurm._job_command(
        "/runs/r1", "run.py", "/envs/cpu/.venv", "single", [],
        src_dirs=["src", "lib"],
    )

    assert "PYTHONPATH=/runs/r1/src:/runs/r1/lib " in command


def test_the_array_task_id_is_left_for_sbatch_to_expand():
    command = slurm._job_command(
        "/runs/r1",
        "run.py",
        "/envs/cpu/.venv",
        "sweep",
        ["--worker-index", "$SLURM_ARRAY_TASK_ID"],
        src_dirs=["src"],
    )

    assert command.endswith("--worker-index $SLURM_ARRAY_TASK_ID")


def test_an_ordinary_argument_is_quoted():
    command = slurm._job_command(
        "/runs/r1",
        "run.py",
        "/envs/cpu/.venv",
        "single",
        ["--overrides", "A=1 B=2"],
        src_dirs=["src"],
    )

    assert command.endswith("--overrides 'A=1 B=2'")


def test_an_mfa_refusal_says_to_open_the_connection_by_hand(tmp_path):
    cfg = slurm.load_config(write_config(tmp_path, '[clusters.a]\nhost = "cedar"\n'))

    with pytest.raises(SystemExit, match="ssh cedar true"):
        slurm._check_auth(cfg, "cedar: Permission denied (keyboard-interactive)")


def test_a_rejected_key_says_to_open_the_connection_by_hand(tmp_path):
    cfg = slurm.load_config(write_config(tmp_path, '[clusters.a]\nhost = "cedar"\n'))

    with pytest.raises(SystemExit, match="ssh cedar true"):
        slurm._check_auth(cfg, "cedar: Permission denied (publickey)")


def test_a_refusal_names_the_configured_user(tmp_path):
    cfg = slurm.load_config(
        write_config(tmp_path, '[clusters.a]\nhost = "cedar"\nuser = "alice"\n')
    )

    with pytest.raises(SystemExit, match="ssh alice@cedar true"):
        slurm._check_auth(cfg, "cedar: Permission denied (publickey)")


def test_an_error_that_is_not_an_ssh_refusal_is_left_alone(tmp_path):
    cfg = slurm.load_config(write_config(tmp_path, '[clusters.a]\nhost = "cedar"\n'))

    assert slurm._check_auth(cfg, "rsync: link_stat failed: No such file") is None


def test_a_reported_field_is_read_from_its_key():
    assert slurm._field("VENV=/envs/cpu/.venv\n", "VENV") == "/envs/cpu/.venv"


def test_the_last_report_of_a_field_wins():
    assert slurm._field("RUNDIR=/runs/a\nRUNDIR=/runs/b\n", "RUNDIR") == "/runs/b"


def test_a_field_the_script_did_not_report_reads_as_empty():
    assert slurm._field("VENV=/envs/cpu/.venv\n", "RUNDIR") == ""


def test_the_repo_root_is_the_directory_holding_the_cluster_config(repo, monkeypatch):
    nested = repo / "experiments" / "toy"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    assert slurm.repo_root() == repo


def test_a_tree_with_no_cluster_config_has_no_repo_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit, match="could not locate the repo root"):
        slurm.repo_root()


def test_a_clean_tree_dispatches_at_head(repo):
    head = git(repo, "rev-parse", "HEAD").stdout.strip()

    assert slurm._require_clean_tree() == head


def test_an_uncommitted_file_blocks_a_dispatch_naming_it(repo):
    (repo / "scratch.py").write_text("x = 1\n")

    with pytest.raises(SystemExit, match=r"scratch\.py"):
        slurm._require_clean_tree()


def test_different_extras_hash_differently(repo):
    head = git(repo, "rev-parse", "HEAD").stdout.strip()

    assert slurm._lock_hash(head, ["cuda"]) != slurm._lock_hash(head, [])


def test_a_code_only_commit_keeps_the_venv_identity(repo):
    before = slurm._lock_hash(commit_file(repo, "a.py", "x = 1\n"), [])

    after = slurm._lock_hash(commit_file(repo, "b.py", "y = 2\n"), [])

    assert after == before


def test_a_changed_post_sync_script_rebuilds_the_venv(repo):
    first = commit_file(repo, "hook.sh", "echo one\n")
    before = slurm._lock_hash(first, [], "hook.sh")

    after = slurm._lock_hash(commit_file(repo, "hook.sh", "echo two\n"), [], "hook.sh")

    assert after != before


def test_a_post_sync_missing_from_the_commit_is_refused(repo):
    head = git(repo, "rev-parse", "HEAD").stdout.strip()

    with pytest.raises(SystemExit, match="post_sync"):
        slurm._lock_hash(head, [], "missing.sh")


def test_a_dry_run_reports_the_sbatch_command_it_would_run(cluster, repo, capsys):
    cluster()

    dispatch_single(repo)

    assert "sbatch --parsable --account=def-a --time=0:10:00 --cpus-per-task=2" in (
        capsys.readouterr().out
    )


def test_a_dry_run_records_no_dispatch(cluster, repo):
    cluster()

    dispatch_single(repo)

    assert not (repo / ".cluster").exists()


def test_a_dry_run_leaves_no_run_directory_behind(cluster, repo):
    root = cluster()

    dispatch_single(repo)

    assert list((root / "runs").iterdir()) == []


def dispatch_wip(repo: Path) -> None:
    slurm.dispatch(
        experiment=experiment_at(repo / "results"),
        run_py=repo / "run.py",
        mode="single",
        argv=["--seed", "0"],
        dry_run=True,
        wip=True,
    )


def pushed_run(root: Path) -> str:
    refs = git(root / "toy.git", "for-each-ref", "--format=%(refname)", "refs/gsp/runs")
    [ref] = refs.stdout.split()
    return ref


def pushed_files(root: Path) -> set[str]:
    tree = git(root / "toy.git", "ls-tree", "-r", "--name-only", pushed_run(root))
    return set(tree.stdout.split())


def test_a_wip_dispatch_runs_an_uncommitted_edit(cluster, repo):
    root = cluster()
    (repo / "run.py").write_text("edited = True\n")

    dispatch_wip(repo)

    pushed = git(root / "toy.git", "show", f"{pushed_run(root)}:run.py")
    assert pushed.stdout == "edited = True\n"


def test_a_wip_dispatch_runs_an_untracked_file(cluster, repo):
    root = cluster()
    (repo / "scratch.py").write_text("x = 1\n")

    dispatch_wip(repo)

    assert "scratch.py" in pushed_files(root)


def test_a_wip_dispatch_leaves_out_an_ignored_file(cluster, repo):
    root = cluster()
    commit_file(repo, ".gitignore", "*.log\n")
    (repo / "debug.log").write_text("noise\n")

    dispatch_wip(repo)

    assert "debug.log" not in pushed_files(root)


def test_a_wip_dispatch_leaves_the_index_and_working_tree_alone(cluster, repo):
    cluster()
    (repo / "staged.py").write_text("a = 1\n")
    git(repo, "add", "staged.py")
    (repo / "run.py").write_text("edited = True\n")
    (repo / "scratch.py").write_text("x = 1\n")
    before = git(repo, "status", "--porcelain").stdout

    dispatch_wip(repo)

    assert git(repo, "status", "--porcelain").stdout == before


def test_a_wip_dispatch_of_a_clean_tree_runs_head(cluster, repo):
    root = cluster()
    head = git(repo, "rev-parse", "HEAD").stdout.strip()

    dispatch_wip(repo)

    assert git(root / "toy.git", "rev-parse", pushed_run(root)).stdout.strip() == head


def test_a_wip_run_is_marked_in_its_runid(cluster, repo):
    root = cluster()

    dispatch_wip(repo)

    assert pushed_run(root).endswith("-wip")


def test_a_dispatch_without_wip_refuses_a_dirty_tree(cluster, repo):
    cluster()
    (repo / "scratch.py").write_text("x = 1\n")

    with pytest.raises(SystemExit, match=r"scratch\.py"):
        dispatch_single(repo)


def test_a_sweep_chains_a_plan_an_array_and_a_merge(cluster, repo, capsys):
    cluster()

    dispatch_sweep(repo, 4)

    assert job_names(capsys.readouterr().out) == ["plan", "sweep", "merge"]


@pytest.mark.parametrize(
    ("dispatch", "kind"),
    [(lambda repo: dispatch_sweep(repo, 2), "sweep"), (dispatch_single, "single")],
)
def test_the_jobs_that_run_an_experiment_are_named_after_their_dispatch(
    cluster, repo, capsys, dispatch, kind
):
    """Copies of one dispatch's job find each other by that name."""
    cluster()

    dispatch(repo)

    out, err = capsys.readouterr()
    runid = err.split("[toy] ", 1)[1].split(" ", 1)[0]
    assert f"--job-name={kind}-{runid} " in out


def test_only_the_plan_job_of_a_fresh_sweep_clears_results(cluster, repo, capsys):
    cluster()

    slurm.dispatch(
        experiment=experiment_at(repo / "results"),
        run_py=repo / "run.py",
        mode="sweep",
        argv=["--num-workers", "2", "--fresh", "--yes"],
        dry_run=True,
    )

    fresh = [line for line in capsys.readouterr().out.splitlines() if "--fresh" in line]
    assert job_names("\n".join(fresh)) == ["plan"]


FRESH_RUN_PY = """\
import dataclasses
from pathlib import Path

from experiment.commands import run
from experiment.design import Component, Experiment


@dataclasses.dataclass(frozen=True)
class Cfg:
    LR: float = 1e-3


EXPERIMENT = Experiment(
    name="toy",
    results_dir=Path(__file__).parent / "results",
    components=[Component(name="a", config=Cfg(), seeds=[0, 1])],
)

if __name__ == "__main__":
    run(EXPERIMENT, lambda configs, seeds, record: [{} for _ in seeds])
"""


@pytest.fixture
def fake_sbatch(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sbatch = bin_dir / "sbatch"
    sbatch.write_text("#!/bin/sh\necho 1\n")
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def test_a_fresh_dispatch_clears_the_local_results(cluster, repo, fake_sbatch):
    cluster()
    (repo / ".gitignore").write_text("results/\n.cluster/\n")
    commit_file(repo, "run.py", FRESH_RUN_PY)
    run_py = [sys.executable, "run.py"]
    subprocess.run([*run_py, "sweep"], cwd=repo, check=True)

    subprocess.run(
        [*run_py, "sweep", "--slurm", "--fresh", "--yes", "--num-workers", "1"],
        cwd=repo, check=True, capture_output=True,
    )

    assert completed(experiment_at(repo / "results"))["a"] == set()


def test_a_sweep_sizes_its_array_to_the_worker_count(cluster, repo, capsys):
    cluster()

    dispatch_sweep(repo, 4)

    assert "--array=0-3" in capsys.readouterr().out


def test_each_sweep_job_waits_for_the_one_before_it(cluster, repo, capsys):
    cluster()

    dispatch_sweep(repo, 4)

    out = capsys.readouterr().out
    assert "afterok:<plan-id>" in out, "the array does not wait for the plan"
    assert "afterany:<array-id>" in out, "the merge does not wait for the array"


def test_a_failed_plan_cancels_the_array_waiting_on_it(cluster, repo, capsys):
    cluster()

    dispatch_sweep(repo, 4)

    assert jobs_killed_on_invalid_dependency(capsys.readouterr().out) == ["sweep"]


def test_only_the_array_job_asks_for_a_gpu(cluster, repo, capsys):
    cluster(gpus=1)

    dispatch_sweep(repo, 2)

    assert jobs_asking_for_a_gpu(capsys.readouterr().out) == ["sweep"]


def test_a_gpu_job_runs_the_gpu_venvs_python(cluster, repo, capsys):
    root = cluster(gpus=1)

    dispatch_single(repo)

    assert f"{root}/envs/gpu/.venv/bin/python" in capsys.readouterr().out


def test_an_mps_sweep_starts_the_server_only_in_its_array_job(
    cluster, repo, capsys
):
    cluster(gpus=1, mps=True)

    dispatch_sweep(repo, 2)

    assert jobs_starting_mps(capsys.readouterr().out) == ["sweep"]


def test_an_mps_single_job_starts_the_server(cluster, repo, capsys):
    cluster(gpus=1, mps=True)

    dispatch_single(repo)

    assert jobs_starting_mps(capsys.readouterr().out) == ["single"]


def test_each_mps_job_gets_its_own_server_directory(cluster, repo, capsys):
    cluster(gpus=1, mps=True)

    dispatch_single(repo)

    assert "mps-$SLURM_JOB_ID" in capsys.readouterr().out


def test_a_gpu_job_without_mps_starts_no_server(cluster, repo, capsys):
    cluster(gpus=1)

    dispatch_sweep(repo, 2)

    assert jobs_starting_mps(capsys.readouterr().out) == []


def test_mps_without_a_gpu_starts_no_server(cluster, repo, capsys):
    cluster(mps=True)

    dispatch_sweep(repo, 2)

    assert jobs_starting_mps(capsys.readouterr().out) == []


def test_fetch_mirrors_the_clusters_database(cluster, tmp_path):
    remote = cluster() / "results" / "toy"
    remote.mkdir(parents=True)
    (remote / "toy.db").write_text("merged")
    local = tmp_path / "local"

    slurm.fetch(experiment_at(local))

    assert (local / "cluster" / "cedar" / "toy.db").read_text() == "merged"


def test_fetch_mirrors_a_sweeps_leftover_parts(cluster, tmp_path):
    remote = cluster() / "results" / "toy" / "toy.parts"
    remote.mkdir(parents=True)
    (remote / "part-0.db").write_text("worker zero")
    local = tmp_path / "local"

    slurm.fetch(experiment_at(local))

    mirrored = local / "cluster" / "cedar" / "toy.parts" / "part-0.db"
    assert mirrored.read_text() == "worker zero"


def test_fetching_again_drops_parts_the_cluster_has_merged(cluster, tmp_path):
    remote = cluster() / "results" / "toy"
    (remote / "toy.parts").mkdir(parents=True)
    (remote / "toy.parts" / "part-0.db").write_text("worker zero")
    local = tmp_path / "local"
    slurm.fetch(experiment_at(local))

    (remote / "toy.parts" / "part-0.db").unlink()
    (remote / "toy.db").write_text("merged")
    slurm.fetch(experiment_at(local))

    mirrored = sorted(p.relative_to(local) for p in local.rglob("*.db"))
    assert mirrored == [Path("cluster/cedar/toy.db")]


def test_fetch_leaves_another_clusters_mirror_alone(cluster, tmp_path):
    remote = cluster() / "results" / "toy"
    remote.mkdir(parents=True)
    (remote / "toy.db").write_text("merged")
    local = tmp_path / "local"
    (local / "cluster" / "fir").mkdir(parents=True)
    (local / "cluster" / "fir" / "toy.db").write_text("from fir")

    slurm.fetch(experiment_at(local))

    assert (local / "cluster" / "fir" / "toy.db").read_text() == "from fir"


def test_fetch_leaves_the_local_results_alone(cluster, tmp_path):
    remote = cluster() / "results" / "toy"
    remote.mkdir(parents=True)
    (remote / "toy.db").write_text("merged")
    local = tmp_path / "local"
    local.mkdir()
    (local / "toy.db").write_text("local results")

    slurm.fetch(experiment_at(local))

    assert (local / "toy.db").read_text() == "local results"


def test_fetch_skips_the_clusters_copy_of_local_results(cluster, tmp_path):
    remote = cluster() / "results" / "toy"
    (remote / "local").mkdir(parents=True)
    (remote / "local" / "toy.db").write_text("pushed")
    (remote / "toy.db").write_text("merged")
    local = tmp_path / "local"

    slurm.fetch(experiment_at(local))

    assert not (local / "cluster" / "cedar" / "local").exists()


@pytest.fixture
def rsync_calls(monkeypatch) -> list[list[str]]:
    recorded: list[list[str]] = []
    real = slurm._run

    def record(argv, **kwargs):
        if argv[0] == "rsync":
            recorded.append(argv)
        return real(argv, **kwargs)

    monkeypatch.setattr(slurm, "_run", record)
    return recorded


def test_fetch_compresses_the_transfer(cluster, tmp_path, rsync_calls):
    remote = cluster() / "results" / "toy"
    remote.mkdir(parents=True)
    (remote / "toy.db").write_text("merged")

    slurm.fetch(experiment_at(tmp_path / "local"))

    [argv] = rsync_calls
    assert "z" in argv[1], f"rsync ran as {argv}"


def test_fetching_logs_compresses_the_transfer(cluster, repo, rsync_calls):
    rundir = cluster() / "runs" / "toy_x"
    (rundir / "logs").mkdir(parents=True)
    (rundir / "logs" / "toy_0.out").write_text("step 0")
    state = repo / ".cluster" / "toy.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(
        {"runid": "toy_x", "cluster": "cedar", "rundir": str(rundir)}
    ))

    slurm.logs(label="toy")

    [argv] = rsync_calls
    assert "z" in argv[1], f"rsync ran as {argv}"


def test_fetch_before_anything_was_dispatched_is_refused(cluster, tmp_path):
    cluster()

    with pytest.raises(SystemExit, match="nothing on the cluster"):
        slurm.fetch(experiment_at(tmp_path / "local"))


def test_fetch_from_an_empty_results_dir_is_refused(cluster, tmp_path):
    (cluster() / "results" / "toy").mkdir(parents=True)

    with pytest.raises(SystemExit, match="no results at"):
        slurm.fetch(experiment_at(tmp_path / "local"))


def test_push_mirrors_the_local_database(cluster, tmp_path):
    root = cluster()
    local = tmp_path / "local"
    local.mkdir()
    (local / "toy.db").write_text("local results")

    slurm.push(experiment_at(local))

    pushed = root / "results" / "toy" / "local" / "toy.db"
    assert pushed.read_text() == "local results"


def test_pushing_again_replaces_the_clusters_copy(cluster, tmp_path):
    root = cluster()
    local = tmp_path / "local"
    local.mkdir()
    (local / "toy.db").write_text("local results")
    slurm.push(experiment_at(local))

    (local / "toy.db").write_text("pruned")
    slurm.push(experiment_at(local))

    pushed = root / "results" / "toy" / "local" / "toy.db"
    assert pushed.read_text() == "pruned"


def test_pushing_drops_databases_removed_here_from_the_clusters_copy(
    cluster, tmp_path
):
    root = cluster()
    local = tmp_path / "local"
    local.mkdir()
    (local / "a.db").write_text("a results")
    (local / "b.db").write_text("b results")
    slurm.push(experiment_at(local))

    (local / "b.db").unlink()
    slurm.push(experiment_at(local))

    pushed = root / "results" / "toy" / "local"
    assert sorted(p.name for p in pushed.iterdir()) == ["a.db"]


def test_push_without_a_local_database_is_refused(cluster, tmp_path):
    cluster()

    with pytest.raises(SystemExit, match="no local database"):
        slurm.push(experiment_at(tmp_path / "local"))


def test_push_compresses_the_transfer(cluster, tmp_path, rsync_calls):
    cluster()
    local = tmp_path / "local"
    local.mkdir()
    (local / "toy.db").write_text("local results")

    slurm.push(experiment_at(local))

    [argv] = rsync_calls
    assert "z" in argv[1], f"rsync ran as {argv}"


def store(path: Path, *run_ids: str) -> None:
    conn = _connect_write(path)
    _ensure_table(conn)
    conn.executemany(
        "INSERT INTO runs VALUES (?, ?, ?, ?)",
        [(run_id, "cfg", 0, "{}") for run_id in run_ids],
    )
    conn.commit()
    conn.close()


@pytest.fixture
def remote_results(cluster) -> Path:
    return cluster() / "results" / "toy"


def test_deleting_on_the_cluster_reaches_its_database_and_parts(remote_results):
    store(remote_results / "a.db", "r0", "r1")
    store(remote_results / "toy.parts" / "a" / "part-0.db", "r2")

    removed = slurm.delete_runs(experiment_at(Path("unused")), "a", ["r0", "r2"])

    assert removed == 2
    assert completed(experiment_at(remote_results))["a"] == {"r1"}


def test_deleting_on_the_cluster_reaches_the_pushed_copy(remote_results):
    store(remote_results / "local" / "a.db", "r0")

    slurm.delete_runs(experiment_at(Path("unused")), "a", ["r0"])

    assert completed(experiment_at(remote_results))["a"] == set()


def test_a_run_stored_twice_on_the_cluster_is_deleted_once(remote_results):
    store(remote_results / "a.db", "r0")
    store(remote_results / "local" / "a.db", "r0")

    assert slurm.delete_runs(experiment_at(Path("unused")), "a", ["r0"]) == 1


def test_deleting_on_the_cluster_leaves_other_components_alone(remote_results):
    store(remote_results / "a.db", "r0")
    store(remote_results / "b.db", "r0")

    slurm.delete_runs(experiment_at(Path("unused")), "a", ["r0"])

    rows = _query_ro(remote_results / "b.db", "SELECT run_id FROM runs")
    assert rows == [("r0",)]


def test_deleting_unknown_runs_on_the_cluster_removes_nothing(remote_results):
    store(remote_results / "a.db", "r0")

    assert slurm.delete_runs(experiment_at(Path("unused")), "a", ["nosuchrun"]) == 0
    assert completed(experiment_at(remote_results))["a"] == {"r0"}


def test_deleting_no_runs_never_contacts_the_cluster(tmp_path):
    assert slurm.delete_runs(experiment_at(tmp_path), "a", []) == 0


@pytest.fixture
def squeue(tmp_path, repo, monkeypatch):
    def install(*, queued: bool) -> None:
        bin_dir = tmp_path / "squeue-bin"
        bin_dir.mkdir()
        fake = bin_dir / "squeue"
        fake.write_text("#!/bin/sh\n" + ("echo 1 RUNNING\n" if queued else ""))
        fake.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        state = repo / ".cluster" / "toy.json"
        state.parent.mkdir(exist_ok=True)
        state.write_text(
            '{"runid": "toy_x", "cluster": "cedar", "jobs": {"sweep": "1"}}'
        )

    return install


def delete(local: Path, *args: str) -> None:
    run(experiment_at(local), lambda configs, seeds, record: [], ["delete", *args])


def test_deleting_a_mirrored_run_deletes_it_on_the_cluster(
    remote_results, squeue, tmp_path
):
    store(remote_results / "a.db", "r0", "r1")
    local = tmp_path / "local"
    slurm.fetch(experiment_at(local))
    squeue(queued=False)

    delete(local, "--component", "a", "--run-id", "r0", "--yes")

    assert completed(experiment_at(remote_results))["a"] == {"r1"}
    assert completed(experiment_at(local))["a"] == {"r1"}


def test_deleting_a_mirrored_run_deletes_it_on_every_cluster_holding_it(
    remote_results, repo, squeue, tmp_path
):
    fir = tmp_path / "fir" / "results" / "toy"
    config = repo / slurm.DEFAULT_CONFIG_PATH
    config.write_text(
        f'default = "cedar"\n{config.read_text()}'
        f'[clusters.fir]\nroot = "{tmp_path / "fir"}"\n'
    )
    store(remote_results / "a.db", "r0", "r1")
    store(fir / "a.db", "r0", "r2")
    local = tmp_path / "local"
    slurm.fetch(experiment_at(local))
    slurm.fetch(experiment_at(local), cluster="fir")
    squeue(queued=False)

    delete(local, "--component", "a", "--run-id", "r0", "--yes")

    assert completed(experiment_at(remote_results))["a"] == {"r1"}
    assert completed(experiment_at(fir))["a"] == {"r2"}


def test_deleting_reaches_runs_finished_since_the_last_sync(
    remote_results, squeue, tmp_path
):
    store(remote_results / "a.db", "r0")
    local = tmp_path / "local"
    slurm.fetch(experiment_at(local))
    store(remote_results / "toy.parts" / "a" / "part-0.db", "r1")
    squeue(queued=False)

    delete(local, "--component", "a", "--yes")

    assert completed(experiment_at(remote_results))["a"] == set()


def test_deleting_while_jobs_are_queued_is_refused(remote_results, squeue, tmp_path):
    store(remote_results / "a.db", "r0")
    local = tmp_path / "local"
    slurm.fetch(experiment_at(local))
    squeue(queued=True)

    with pytest.raises(SystemExit, match="still queued"):
        delete(local, "--component", "a", "--run-id", "r0", "--yes")
    assert completed(experiment_at(remote_results))["a"] == {"r0"}


def test_previewing_a_delete_while_jobs_are_queued_is_allowed(
    remote_results, squeue, tmp_path, capsys
):
    store(remote_results / "a.db", "r0")
    local = tmp_path / "local"
    slurm.fetch(experiment_at(local))
    squeue(queued=True)

    delete(local, "--component", "a", "--run-id", "r0")

    assert "would delete r0" in capsys.readouterr().out


@pytest.mark.parametrize(
    "call",
    [slurm.status, slurm.logs, slurm.is_queued],
    ids=["status", "logs", "is_queued"],
)
def test_a_command_needing_a_dispatch_is_refused_before_one(cluster, call):
    cluster()

    with pytest.raises(SystemExit, match="nothing dispatched yet"):
        call(label="toy")


@pytest.mark.parametrize(
    "call",
    [slurm.status, slurm.logs, slurm.is_queued],
    ids=["status", "logs", "is_queued"],
)
def test_a_command_needing_a_dispatch_goes_to_the_dispatched_cluster(
    cluster, repo, call
):
    cluster()
    state = repo / ".cluster" / "toy.json"
    state.parent.mkdir()
    state.write_text('{"runid": "toy_x", "cluster": "gone", "jobs": {"a": "1"}}')

    with pytest.raises(SystemExit, match="no cluster 'gone'"):
        call(label="toy")


def test_a_dispatch_that_recorded_no_job_ids_is_refused(cluster, repo):
    cluster()
    state = repo / ".cluster" / "toy.json"
    state.parent.mkdir()
    state.write_text('{"runid": "toy_x", "cluster": "cedar", "jobs": {}}')

    with pytest.raises(SystemExit, match="no job ids recorded"):
        slurm.is_queued(label="toy")


def submitted(out: str) -> list[str]:
    return [line for line in out.strip().splitlines() if line.startswith("sbatch")]


# --- checkpointing ---------------------------------------------------------------


def dispatch_checkpointed(repo: Path) -> None:
    slurm.dispatch(
        experiment=experiment_at(repo / "results"),
        run_py=repo / "run.py",
        mode="sweep",
        argv=["--num-workers", "2"],
        dry_run=True,
        links=2,
    )


def test_a_checkpointed_array_is_signalled_before_its_time_limit(
    cluster, repo, capsys
):
    """Slurm warns the array's tasks with time left to write checkpoints, and
    Python is the batch process itself, the only one the warning reaches.
    """
    cluster()

    dispatch_checkpointed(repo)

    plan, array, merge = submitted(capsys.readouterr().out)
    assert "--signal=B:USR1@900" in array
    assert "exec env " in array
    assert "--checkpoint" in array
    assert not any("--signal" in job or "--checkpoint" in job for job in (plan, merge))


def test_a_checkpointed_array_keeps_checkpoints_under_the_clusters_root(
    cluster, repo, capsys
):
    root = cluster()

    dispatch_checkpointed(repo)

    array = submitted(capsys.readouterr().out)[1]
    assert f"EXPERIMENT_CHECKPOINTS={root}/checkpoints" in array


def test_every_plan_job_knows_where_checkpoints_are_kept(cluster, repo, capsys):
    """A --fresh plan job clears checkpoints whether or not the sweep uses
    --chk, so it needs the checkpoint root either way.
    """
    root = cluster()

    dispatch_sweep(repo, 2)

    plan = submitted(capsys.readouterr().out)[0]
    assert f"EXPERIMENT_CHECKPOINTS={root}/checkpoints" in plan


def test_a_cluster_can_keep_checkpoints_elsewhere(cluster, repo, capsys):
    """Checkpoints can be large, so a cluster may put them on scratch space."""
    cluster()
    config = repo / slurm.DEFAULT_CONFIG_PATH
    config.write_text(
        config.read_text().replace(
            'account = ["def-a"]\n',
            'account = ["def-a"]\ncheckpoints = "/scratch/c"\n',
            1,
        )
    )
    git(repo, "commit", "-qam", "scratch checkpoints")

    dispatch_checkpointed(repo)

    assert "EXPERIMENT_CHECKPOINTS=/scratch/c" in submitted(capsys.readouterr().out)[1]


def test_a_sweep_without_chk_does_not_checkpoint(cluster, repo, capsys):
    """Checkpointing is opt-in, so other sweeps get the same jobs as before."""
    cluster()

    dispatch_sweep(repo, 2)

    out = capsys.readouterr().out
    assert "--signal" not in out
    assert "--checkpoint" not in out


def test_a_merge_runs_however_its_array_ends(cluster, repo, capsys):
    """Tasks that failed, or were killed at their time limit, leave the runs
    other tasks finished to merge.
    """
    cluster()

    dispatch_sweep(repo, 2)

    merge = submitted(capsys.readouterr().out)[2]
    assert "--dependency=afterany:<array-id>" in merge


def test_only_a_checkpointed_merge_continues_a_chain(cluster, repo, capsys):
    cluster()
    dispatch_sweep(repo, 2)
    plain = submitted(capsys.readouterr().out)[2]

    dispatch_checkpointed(repo)

    checkpointed = submitted(capsys.readouterr().out)[2]
    assert "--chain" not in plain
    assert "/chain.json" in checkpointed.split("--chain", 1)[1]


def dispatched_chain(repo: Path, root: Path, links: int, *argv: str):
    slurm.dispatch(
        experiment=experiment_at(repo / "results"),
        run_py=repo / "run.py",
        mode="sweep",
        argv=["--num-workers", "2", *argv],
        links=links,
    )
    [rundir] = (root / "runs").iterdir()
    return rundir, chain.read(rundir / "chain.json")


def test_a_chain_resubmits_the_jobs_it_dispatched(cluster, repo, sbatch_calls):
    """Later links get the same flags and commands as the first."""
    root = cluster()

    _, spec = dispatched_chain(repo, root, 2)

    _, array, merge = sbatch_calls()
    assert ["sbatch", *array] == chain.sbatch_argv(
        spec.sweeps[0],
        f"--job-name={spec.name}",
        "--dependency=afterok:100", "--kill-on-invalid-dep=yes", "--array=0-1",
    )
    assert ["sbatch", *merge] == chain.sbatch_argv(
        spec.merge, "--dependency=afterany:101"
    )


def test_a_chain_replans_the_dispatched_sweep(cluster, repo, sbatch_calls):
    root = cluster()

    rundir, spec = dispatched_chain(repo, root, 2, "--component", "a")

    assert spec.plan == [
        "--write-plan", f"{rundir}/plan.pickle", "--num-workers", "2",
        "--component", "a",
    ]


def test_a_chain_runs_at_most_chk_sweep_jobs(cluster, repo, sbatch_calls):
    root = cluster()

    _, spec = dispatched_chain(repo, root, 3)

    assert spec.links == 3
    assert json.loads((repo / ".cluster" / "toy.json").read_text())["links"] == 3


@pytest.fixture
def chain_in_progress(cluster, repo, tmp_path, monkeypatch):
    """A chain whose dispatched jobs are done and whose second merge job, which
    a merge job submitted, is still running.
    """
    cluster()
    rundir = tmp_path / "rundir"
    rundir.mkdir()
    (rundir / chain.JOBS_LOG).write_text("sweep 201\nmerge 202\n")
    state = repo / ".cluster" / "toy.json"
    state.parent.mkdir()
    state.write_text(json.dumps({
        "runid": "toy_x", "cluster": "cedar", "rundir": str(rundir), "links": 2,
        "jobs": {"plan": "1", "array": "2", "merge": "3"},
    }))
    bin_dir = tmp_path / "squeue-bin"
    bin_dir.mkdir()
    fake = bin_dir / "squeue"
    fake.write_text('#!/bin/sh\ncase "$*" in *202*) echo "202 merge RUNNING";; esac\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def test_a_chain_is_queued_while_a_resubmitted_job_is(chain_in_progress):
    assert slurm.is_queued(label="toy")


def test_status_lists_the_jobs_a_chain_resubmitted(chain_in_progress, capsys):
    slurm.status(label="toy")

    assert "toy_x -> 1,2,3,201,202" in capsys.readouterr().out


CHECKPOINTED_RUN_PY = """\
from pathlib import Path

from experiment.commands import run
from experiment.design import Component, Experiment

EXPERIMENT = Experiment(
    name="toy",
    components=[Component(name="a", config=None, seeds=[0], shard_size=1)],
    results_dir=Path(__file__).parent / "results",
)

if __name__ == "__main__":
    run(EXPERIMENT, lambda configs, seeds, record, resume=None: [])
"""


def test_chk_on_the_command_line_checkpoints_the_dispatched_sweep(cluster, repo):
    """``run.py sweep --slurm --chk N`` reaches the array it submits."""
    cluster()
    commit_file(repo, "run.py", CHECKPOINTED_RUN_PY)
    package_root = Path(slurm.__file__).resolve().parents[1]

    done = subprocess.run(
        [
            sys.executable, "run.py", "sweep", "--slurm-dry-run", "--chk", "2",
            "--num-workers", "2",
        ],
        cwd=repo, capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": str(package_root)},
    )

    assert done.returncode == 0, done.stderr
    assert "--signal=B:USR1@900" in submitted(done.stdout)[1]


def test_chk_on_the_command_line_caps_the_chain(cluster, repo, sbatch_calls):
    """``--chk N`` lets the dispatched chain run N sweep jobs."""
    root = cluster()
    commit_file(repo, "run.py", CHECKPOINTED_RUN_PY)
    package_root = Path(slurm.__file__).resolve().parents[1]

    done = subprocess.run(
        [sys.executable, "run.py", "sweep", "--slurm", "--chk", "3",
         "--num-workers", "2"],
        cwd=repo, capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": str(package_root)},
    )

    assert done.returncode == 0, done.stderr
    [rundir] = (root / "runs").iterdir()
    assert chain.read(rundir / "chain.json").links == 3


def test_a_sweeps_merge_job_merges_only_the_components_it_planned(
    cluster, repo, capsys
):
    """Another chain may be writing other components' parts at the time."""
    cluster()

    slurm.dispatch(
        experiment=experiment_at(repo / "results"),
        run_py=repo / "run.py",
        mode="sweep",
        argv=["--num-workers", "2", "--component", "a", "--fresh", "--yes"],
        dry_run=True,
    )

    merge = submitted(capsys.readouterr().out)[-1]
    assert "--merge-only --component a" in merge
    assert "--fresh" not in merge


def test_an_unscoped_sweep_merges_the_components_its_code_declares(
    cluster, repo, capsys
):
    """Without --component the merge job names none, and so merges what the
    dispatched experiment declares rather than every part on disk.
    """
    cluster()

    dispatch_sweep(repo, 2)

    merge = submitted(capsys.readouterr().out)[-1]
    assert merge.rstrip("'\"").endswith("--merge-only")


# --- one chain per component --------------------------------------------------------


@pytest.fixture
def fake_squeue(tmp_path, monkeypatch):
    def install(*lines: str) -> None:
        bin_dir = tmp_path / "squeue-bin"
        bin_dir.mkdir(exist_ok=True)
        squeue = bin_dir / "squeue"
        body = "".join(f"echo '{line}'\n" for line in lines)
        squeue.write_text(f"#!/bin/sh\n{body}")
        squeue.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    return install


def two_components(repo: Path) -> Experiment:
    return Experiment(
        name="toy",
        components=[
            Component(name="a", config=None, seeds=[0]),
            Component(name="b", config=None, seeds=[0]),
        ],
        results_dir=repo / "results",
    )


def dispatch_components(repo: Path, *argv: str) -> None:
    slurm.dispatch(
        experiment=two_components(repo),
        run_py=repo / "run.py",
        mode="sweep",
        argv=["--num-workers", "1", *argv],
        dry_run=True,
    )


def test_every_job_is_tagged_with_the_components_it_covers(cluster, repo, capsys):
    """The tags are how a later dispatch tells which components are busy."""
    cluster()

    dispatch_components(repo, "--component", "b")

    jobs = submitted(capsys.readouterr().out)
    assert all("--comment=toy:b" in job for job in jobs)


def test_a_dispatch_without_components_covers_every_declared_one(
    cluster, repo, capsys
):
    cluster()

    dispatch_components(repo)

    assert "--comment=toy:a,b" in submitted(capsys.readouterr().out)[0]


def test_a_component_with_running_jobs_cannot_be_dispatched_again(
    cluster, repo, fake_squeue
):
    """A second chain would plan the same runs and merge the first's parts."""
    cluster()
    fake_squeue("11480_[0-1] toy:a", "11484 toy:a")

    with pytest.raises(SystemExit, match=r"\['a'\].*11480_\[0-1\], 11484"):
        dispatch_components(repo)


def test_another_component_can_be_dispatched_while_one_runs(
    cluster, repo, fake_squeue, capsys
):
    """New components can join an experiment whose other chains are running."""
    cluster()
    fake_squeue("11480 toy:a")

    dispatch_components(repo, "--component", "b")

    assert job_names(capsys.readouterr().out) == ["plan", "sweep", "merge"]


def test_another_experiments_running_jobs_do_not_block_a_dispatch(
    cluster, repo, fake_squeue, capsys
):
    """Component names repeat across experiments, so tags name the experiment."""
    cluster()
    fake_squeue("11480 other:a", "11481 (null)")

    dispatch_components(repo, "--component", "a")

    assert job_names(capsys.readouterr().out) == ["plan", "sweep", "merge"]


# --- copies of a task under several accounts -----------------------------------------


SWEEP_LOG = 'sweep-"${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}".out'


def start_copy(rundir: Path, array: str, task: str) -> str:
    (rundir / "logs").mkdir(parents=True, exist_ok=True)
    (rundir / "logs" / f"sweep-{array}_{task}.out").write_text("")
    env = {
        **os.environ, "SLURM_JOB_NAME": "sweep-toy_x",
        "SLURM_ARRAY_JOB_ID": array, "SLURM_ARRAY_TASK_ID": task,
    }
    script = slurm._claim(str(rundir), SWEEP_LOG) + "echo ran"
    return subprocess.run(
        ["sh", "-c", script], env=env, capture_output=True, text=True, check=True
    ).stdout


def test_the_first_copy_of_a_task_runs_it(tmp_path):
    assert start_copy(tmp_path, "100", "3") == "ran\n"


def test_a_later_copy_of_a_task_exits_without_its_log(tmp_path):
    start_copy(tmp_path, "100", "3")

    ran = start_copy(tmp_path, "101", "3")

    assert ran == ""
    assert sorted(p.name for p in (tmp_path / "logs").iterdir()) == [
        "sweep-100_3.out"
    ]


def test_a_copy_of_another_task_still_runs(tmp_path):
    start_copy(tmp_path, "100", "3")

    assert start_copy(tmp_path, "101", "4") == "ran\n"


@pytest.fixture
def queue(tmp_path, monkeypatch):
    def install(*queued: str, running: tuple[str, ...] = ()) -> Path:
        bin_dir = tmp_path / "queue-bin"
        bin_dir.mkdir()
        cancelled = tmp_path / "cancelled"
        pending, started = " ".join(queued), " ".join(running)
        (bin_dir / "squeue").write_text(
            "#!/bin/sh\n"
            f"printf '%s\\n' {pending}\n"
            f'case "$*" in *"-t PENDING"*) ;; *) printf "%s\\n" {started};; esac\n'
        )
        (bin_dir / "scancel").write_text(
            f'#!/bin/sh\nprintf "%s\\n" "$@" >> {cancelled}\n'
        )
        for fake in bin_dir.iterdir():
            fake.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        return cancelled

    return install


def test_the_first_copy_of_a_task_cancels_the_others(tmp_path, queue):
    cancelled = queue("100_3", "101_3", "102_3", "101_4")

    start_copy(tmp_path / "run", "100", "3")

    assert cancelled.read_text().split() == ["101_3", "102_3"]


def test_a_copy_already_started_is_left_to_lose_its_claim(tmp_path, queue):
    """Cancelled mid-start, it could not remove its log, which would then stand
    in for the task's.
    """
    cancelled = queue("102_3", running=("101_3",))

    start_copy(tmp_path / "run", "100", "3")

    assert cancelled.read_text().split() == ["102_3"]


def test_the_first_copy_of_a_single_job_cancels_the_others(tmp_path, queue):
    cancelled = queue("555", "556")
    env = {**os.environ, "SLURM_JOB_NAME": "single-toy_x", "SLURM_JOB_ID": "555"}
    script = slurm._claim(str(tmp_path), 'single-"$SLURM_JOB_ID".out') + "true"

    subprocess.run(["sh", "-c", script], env=env, check=True)

    assert cancelled.read_text().split() == ["556"]


def flag(call: list[str], name: str) -> str:
    return next(arg.split("=", 1)[1] for arg in call if arg.startswith(f"{name}="))


def dispatch_raced_sweep(repo: Path) -> None:
    slurm.dispatch(
        experiment=experiment_at(
            repo / "results", SlurmResources(account=["def-a", "def-b"])
        ),
        run_py=repo / "run.py",
        mode="sweep",
        argv=["--num-workers", "2"],
    )


def test_a_sweep_submits_its_array_under_every_account(cluster, repo, sbatch_calls):
    cluster()

    dispatch_raced_sweep(repo)

    _, first, second, _ = sbatch_calls()
    assert (flag(first, "--account"), flag(second, "--account")) == ("def-a", "def-b")
    assert flag(first, "--job-name") == flag(second, "--job-name")
    assert first[-1] == second[-1]


def test_a_raced_sweep_merges_once_every_array_ends(cluster, repo, sbatch_calls):
    cluster()

    dispatch_raced_sweep(repo)

    *_, merge = sbatch_calls()
    assert flag(merge, "--dependency") == "afterany:101:102"


def test_a_single_job_is_submitted_under_every_account(cluster, repo, sbatch_calls):
    cluster()

    slurm.dispatch(
        experiment=experiment_at(
            repo / "results", SlurmResources(account=["def-a", "def-b"])
        ),
        run_py=repo / "run.py",
        mode="single",
        argv=["--seed", "0"],
    )

    first, second = sbatch_calls()
    assert (flag(first, "--account"), flag(second, "--account")) == ("def-a", "def-b")
    assert flag(first, "--job-name") == flag(second, "--job-name")
    assert first[-1] == second[-1]
