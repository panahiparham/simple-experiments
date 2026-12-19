import json
import os
import sys

import pytest

FAKE_SBATCH = """\
#!{python}
import json, os, sys
log = os.environ["SBATCH_LOG"]
calls = open(log).read().splitlines() if os.path.exists(log) else []
open(log, "a").write(json.dumps(sys.argv[1:]) + "\\n")
print(100 + len(calls))
"""


@pytest.fixture
def sbatch_calls(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sbatch = bin_dir / "sbatch"
    sbatch.write_text(FAKE_SBATCH.format(python=sys.executable))
    sbatch.chmod(0o755)
    log = tmp_path / "sbatch.log"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SBATCH_LOG", str(log))

    def calls() -> list[list[str]]:
        lines = log.read_text().splitlines() if log.exists() else []
        return [json.loads(line) for line in lines]

    return calls
