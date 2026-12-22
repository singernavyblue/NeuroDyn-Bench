"""Build a CPU-only worker from a local slim image and the locked Linux wheels."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

TAG = "neurodyn-f3-zh:worker-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="python:3.12.14-slim")
    base = parser.parse_args().base
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        parser.error("Build in the Linux uv environment using Python 3.12")
    meta = json.loads(subprocess.check_output(["docker", "image", "inspect", base]))[0]
    if meta["Config"].get("Volumes") or meta["Config"].get("OnBuild"):
        parser.error("Unexpected base image configuration")
    with tempfile.TemporaryDirectory() as temp:
        context = Path(temp)
        # Stage only the two installed wheel trees, never the project or its .venv.
        for name in ("numpy", "scipy"):
            dist = importlib.metadata.distribution(name)
            for folder in (name, name + ".libs", f"{name}-{dist.version}.dist-info"):
                shutil.copytree(dist.locate_file(folder), context / "lib" / folder,
                                ignore=shutil.ignore_patterns("__pycache__"))
        # A private host umask must not make the worker's libraries unreadable.
        for path in (context / "lib").rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o644)
        (context / "Dockerfile").write_text(
            f"FROM {base}\nCOPY lib /usr/local/lib/python3.12/site-packages/\n"
            "ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\n"
            "USER 65534:65534\n"
        )
        subprocess.run(["docker", "build", "--network=none", "--pull=false",
                        "-t", TAG, str(context)], check=True)
    subprocess.run(["docker", "image", "inspect", "--format={{.Id}}", TAG], check=True)


if __name__ == "__main__":
    main()
