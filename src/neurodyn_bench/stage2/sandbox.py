"""One fresh non-root Docker sandbox per invocation; no project mounts or secrets."""
import json
import os
import selectors
import subprocess
import tempfile
import time
from uuid import uuid4

from .bundle import LIMIT, encode

IMAGE = "neurodyn-f3-zh:worker-v1"
# This string is executed by Python INSIDE the container. Nothing from a
# submission is imported, evaluated or deserialized as Python on the host.
WORKER = """
import json, sys
job = json.load(sys.stdin)
scope = {"__name__": "submission"}
exec(compile(job["source"], "submission.py", "exec"), scope)
fn = scope[job["entry"]]
values = [fn(**args) for args in job["calls"]]
print(json.dumps(values, allow_nan=False, default=lambda v: v.tolist()))
"""


class SandboxError(RuntimeError):
    pass


def _collect(command, payload, deadline):
    # File-backed stdin avoids blocking on a full input pipe. Output stays bounded.
    with tempfile.TemporaryFile() as f, selectors.DefaultSelector() as sel:
        f.write(payload)
        f.seek(0)
        proc = subprocess.Popen(command, stdin=f, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            sel.register(proc.stdout, selectors.EVENT_READ)
            buf = bytearray()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not sel.select(remaining):
                    raise TimeoutError("wall limit")
                block = os.read(proc.stdout.fileno(), 65536)
                if not block:
                    break
                buf.extend(block)
                if len(buf) > LIMIT:
                    raise SandboxError("output limit")
            if proc.wait(timeout=max(0, deadline-time.monotonic())):
                raise SandboxError("worker failed")
            return buf
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()


def image_id(tag=IMAGE):
    result = subprocess.check_output(["docker", "image", "inspect", "--format={{.Id}}", tag],
                                     timeout=15, text=True).strip()
    if not result.startswith("sha256:"):
        raise SandboxError("missing image")
    return result


class Sandbox:
    """Use distinct instances for the solver clock and the evaluator clock."""
    def __init__(self, seconds, image=None):
        self.image = image or image_id()
        self.seconds = seconds
        self.start = None
        self.audit = []

    def call(self, source, entry, calls):
        payload = encode(dict(source=source, entry=entry, calls=calls)).encode()
        if len(payload) > 4 * LIMIT:
            raise SandboxError("input limit")
        t = time.monotonic()
        if self.start is None:
            self.start = t
        deadline = self.start + self.seconds
        if deadline <= t:
            raise TimeoutError("wall limit")
        name = "f3-check-" + uuid4().hex
        cmd = ["docker", "create", "--pull=never", "--name", name, "-i",
               "--user=65534:65534", "--network=none", "--read-only", "--cap-drop=ALL",
               "--security-opt=no-new-privileges:true", "--cpus=1", "--memory=512m",
               "--memory-swap=512m", "--pids-limit=48", "--log-driver=none",
               "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=32m", "--workdir=/tmp",
               "--ulimit=nofile=128:128", "--ulimit=core=0:0",
               self.image, "python", "-IB", "-c", WORKER]
        status = "failed"
        created = False
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=15)
            created = True
            raw = _collect(["docker", "start", "-ai", name], payload, deadline)
            state = json.loads(subprocess.check_output(
                ["docker", "inspect", "--format={{json .State}}", name], timeout=10))
            if state["ExitCode"] != 0 or state["OOMKilled"] or state["Running"]:
                raise SandboxError("worker failed")
            result = json.loads(raw)
            encode(result)  # reject non-finite floats, even in manually written JSON
            if not isinstance(result, list) or len(result) != len(calls):
                raise SandboxError("unexpected reply count")
            if time.monotonic() > deadline:
                raise TimeoutError("wall limit")
            status = "ok"
            return result
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            status = "timeout"
            raise TimeoutError("wall limit") from exc
        finally:
            self.audit.append({"entry": entry, "count": len(calls), "status": status,
                               "seconds": round(time.monotonic() - t, 4)})
            # A timed-out CLI client does not imply that the worker stopped.
            subprocess.run(["docker", "rm", "-f", name], timeout=15, check=created,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
