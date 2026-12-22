"""Baseline checks for the design fixture and the task repository boundary."""

import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_gate_d_design_example():
    runpy.run_path(str(ROOT / "docs/examples/check_identifiability.py"), run_name="__main__")


@pytest.mark.skipif(
    not shutil.which("git") or not (ROOT / ".git").exists(), reason="requires a Git checkout"
)
@pytest.mark.parametrize("split", ["dev", "cert", "test"])
def test_private_task_data_excluded(split):
    prefix = f"tasks/{split}/eval_demo/"
    paths = [
        prefix + path for path in ("private/truth.yaml", "private/sub/a.json", "public/task.yaml")
    ]
    ignored = subprocess.check_output(
        ["git", "check-ignore", "--no-index", "--", *paths], cwd=ROOT, text=True
    ).splitlines()
    assert ignored == paths[:2]
