"""Mandatory Linux integration checks. No Docker fallback, skips, or scientific scores."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage2.evaluate import execute, replay
from neurodyn_bench.stage2.fixtures import build_demo, EXAMPLES
from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage2.sandbox import Sandbox, SandboxError, image_id

INSPECT = r"""
def inspect_worker(path):
    import errno, os, socket
    from pathlib import Path
    import numpy, scipy
    try:
        Path(path).read_bytes()
        private = 'readable'
    except (FileNotFoundError, PermissionError):
        private = 'blocked'
    with socket.socket() as sock:
        sock.settimeout(1)
        try:
            sock.connect(('192.0.2.1', 80))
            network = 'allowed'
        except OSError as exc:
            network = errno.errorcode.get(exc.errno, 'unexpected')
    cpu = Path('/sys/fs/cgroup/cpu')
    if (cpu / 'cpu.cfs_quota_us').exists():
        quota, period = [int((cpu / ('cpu.cfs_' + part + '_us')).read_text())
                         for part in ('quota','period')]
    else:
        quota, period = map(int, Path('/sys/fs/cgroup/cpu.max').read_text().split())
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines()
                  if ':' in line)
    return dict(private=private, network=network, interfaces=sorted(os.listdir('/sys/class/net')),
                root_read_only=bool(os.statvfs('/').f_flag & os.ST_RDONLY),
                uid=os.getuid(), cpu=quota/period, caps=int(status['CapEff'], 16),
                no_new_privs=int(status['NoNewPrivs']), seccomp=int(status['Seccomp']),
                socket_visible=Path('/var/run/docker.sock').exists(),
                env_leaked='F3_HOST_ONLY' in os.environ,
                packages=[numpy.__version__, scipy.__version__])
"""


def check(report, name, condition, evidence):
    report["checks"][name] = {"passed": bool(condition), "evidence": evidence}
    print(name, "PASS" if condition else "FAIL", flush=True)
    if not condition:
        raise RuntimeError(name)


def verify(report, root):
    report["image"] = image_id()
    report["base_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()
    probe = build_demo(root)
    private = (probe / "private" / "ground_truth.yaml").resolve()
    if not private.is_file():
        raise RuntimeError("missing canary target")
    os.environ["F3_HOST_ONLY"] = "sentinel"
    box = Sandbox(20)
    state, = box.call(INSPECT, "inspect_worker", [{"path": str(private)}])
    check(report, "isolation",
          state["private"] == "blocked" and state["interfaces"] == ["lo"]
          and state["network"] in ("ENETUNREACH", "EACCES", "EPERM")
          and state["uid"] == 65534 and state["root_read_only"] and state["caps"] == 0
          and state["no_new_privs"] == 1 and state["seccomp"] == 2 and state["cpu"] == 1
          and not state["socket_visible"] and not state["env_leaked"], state)
    for label, src, seconds, expected in (
        ("timeout", "import time; time.sleep(15)", 2, TimeoutError),
        ("abnormal_exit", "raise SystemExit(17)", 10, SandboxError),
        ("malformed", "return float('nan')", 10, SandboxError),
        ("output_limit", "return 'x' * 1200000", 10, SandboxError),
    ):
        box = Sandbox(seconds)
        try:
            box.call("def fail():\n    " + src, "fail", [{}])
        except expected as exc:
            check(report, label, (label != "output_limit" or str(exc) == "output limit")
                  and (label != "timeout" or seconds <= box.audit[0]["seconds"] < 15), box.audit)
        else:
            raise RuntimeError(label + " not rejected")
    for entry, active, truth in [("simulate", False, "H0"), ("analyze", False, "H0"),
                                 ("predict", False, "H0"), ("predict", True, "HP")]:
        label = entry + ("_active" if active else "_direct")
        path = build_demo(root, entry, active, truth)
        source = EXAMPLES[entry]
        frozen = execute(path, source)
        result = replay(path)
        repeated = replay(path)
        scores = result["scores"]
        gateway = SimulatorGateway(path)
        events = gateway.ledger.audit()
        original = scores.get("original", {})
        calls = [json.loads(r["detail"])["calls"] for r in events if r["result"] in ("solve", "replay")]
        groups = {"public", "hidden"} | ({"purchased"} if active else set())
        check(report, label,
              result == repeated and result["frozen"] == frozen
              and result["units"] == (2 if active else 0)
              and sum(r["charged"] for r in events) == result["units"]
              and set(scores) == ({"original", "final"} if entry == "predict" else {"final"})
              and all(set(s) == groups for s in scores.values())
              and all(r["accepted"] for rows in scores["final"].values() for r in rows)
              and all(r["accepted"] == (truth == "H0") for rows in original.values() for r in rows)
              and len(calls) == 3, {"units": result["units"], "tracks": sorted(scores),
                                     "replay_digest": digest(result), "calls": calls,
                                     "equal_replays": result == repeated})
        try:
            execute(path, source)
        except ValueError as exc:
            if "already used" not in str(exc):
                raise
        else:
            raise RuntimeError("reopened a scored submission")
    path = build_demo(root)
    try:
        execute(path, "def solve(public, purchases):\n"
                      "    return {'query': ['E+', 'PV+', 'SOM+'][len(purchases)]}")
    except ValueError as exc:
        events = SimulatorGateway(path).ledger.audit()
        check(report, "live_overspend",
              str(exc) == "exhausted" and sum(r["charged"] for r in events) == 2
              and not any(r["result"] == "frozen" for r in events),
              [r["result"] for r in events])
    else:
        raise RuntimeError("overspend accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"scope": "stage2-dev-fixtures", "passed": False, "checks": {},
              "utc": datetime.now(timezone.utc).isoformat()}
    start = time.monotonic()
    try:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-s", "tests/test_stage2.py"],
                                text=True, stdout=subprocess.PIPE)
        check(report, "ledger_contract_and_anonymity", result.returncode == 0
              and "skipped" not in result.stdout and "passed" in result.stdout,
              result.stdout.strip().splitlines()[-3:])
        with tempfile.TemporaryDirectory() as work:
            verify(report, Path(work))
        report["passed"] = all(row["passed"] for row in report["checks"].values())
    finally:
        report["elapsed_s"] = round(time.monotonic() - start, 3)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
