"""Trusted adapters. The worker receives code and callable arguments, never targets."""
import json

import numpy as np

from ..stage2.bundle import budget, digest, encode, pack
from ..stage2.evaluate import execute
from ..stage2.gateway import SimulatorGateway
from ..stage2.sandbox import Sandbox, SandboxError
from . import nd01, nd09

TEMPLATES = ("ND01", "ND09")
STRUCTURES = ("H0", "HP", "HE")


def public_source(task):
    return nd01.SOURCES["tier3"] if task == "ND01" else nd09.source()


def build_regions(rng):
    structure = str(rng.choice(STRUCTURES))
    scan = nd09.make_scan(rng, structure)
    expected, audit = nd09.certify(scan)
    if not audit["accepted"]:
        return None, {"structure": structure, "scan": scan, "audit": audit}
    files = {
        "task.yaml": encode({"entry": "analyze", "instructions": nd09.statement()}),
        "parameters.tsv": "name\tunit\nrate\tHz\ntime\tms\n",
        "conditions.tsv": "name\tvariable\nscan\tx\n",
        "observables.tsv": "name\tjson\nscan\t" + encode(scan) + "\n",
        "budget.yaml": encode(budget("analyze", False)),
        "simulator_config.yaml": encode({"precision": "float64", "noise": False}),
        "protocols.tsv": "id\tcost\n",
        "starter_model.py": "def analyze(scan):\n    raise NotImplementedError\n",
        "interface_contract.py": "# analyze(scan) -> dict[str, list[list[float]]]\n"
    }
    # Coordinates are public. Region labels and the independent check are not.
    trial = {"input": {"scan": scan}, "target": expected}
    return files, {"entry": "analyze", "structure": structure, "menu": {},
                   "public": [trial], "hidden": [trial], "audit": audit}


def generate(job):
    root, split, task, seed = job
    if task == "ND01":
        files, spec = nd01.build(seed)
    elif task == "ND09":
        files, spec = build_regions(np.random.default_rng(seed))
    else:
        raise ValueError("unknown template")
    if files is None:
        return None, spec
    return pack(root, split, files, spec), None


def grade(spec, outputs):
    if spec["entry"] == "simulate":
        return nd01.score(spec, outputs)
    return nd09.grade(outputs[0], spec["hidden"][0]["target"])


def trusted(spec, repeat):
    # Host-only controls are fixed project functions. No submitted program is
    # imported on the host. Tier 3 always runs through a separate locked image.
    if spec["entry"] == "simulate":
        return {name: grade(spec, nd01.run_trusted(name, spec))
                for name in nd01.SOURCES if name != "tier3"}
    audit = spec["audit"]
    if repeat:
        scan = spec["hidden"][0]["input"]["scan"]
        expected, audit = nd09.certify(scan)
        if not audit["accepted"] or expected != spec["hidden"][0]["target"]:
            raise ArithmeticError("independent region calculation changed on repeat")
    return {name: grade(spec, [audit["outputs"][name]]) for name in ("tier1", "tier2", "confused")}


def replay(path, expected_commit):
    gateway = SimulatorGateway(path)
    spec = gateway.spec
    frozen = gateway.ledger.frozen()
    if (digest(frozen) != expected_commit or frozen["purchased"]
            or digest(gateway.files["starter_model.py"]) != frozen["starter_hash"]):
        raise ValueError("unexpected source, queries or starter")
    trials = spec["hidden"]
    if spec["entry"] == "simulate":
        # Keep each pair of step sizes together. All conditions are graded
        # jointly, including positivity and convergence, outside the sandbox.
        trials = spec["public"] + trials
    box = Sandbox(gateway.budget["replay_s"], image=frozen["image"])
    try:
        values = box.call(frozen["source"], spec["entry"], [t["input"] for t in trials])
        result = grade(spec, values)
        fingerprint = digest(values)
    except (SandboxError, TimeoutError, ValueError, TypeError, OverflowError) as exc:
        values, fingerprint = None, None
        result = {"passed": False, "error": type(exc).__name__}
    with gateway.ledger.transaction() as conn:
        gateway.ledger.record(conn, "stage3_replay", detail=box.audit)
    return result, fingerprint, values


def evaluate(job):
    """Freeze one submission per system, use two fresh, independent workers."""
    path, task, image = job
    gateway = SimulatorGateway(path)
    spec = gateway.spec
    if gateway.budget != budget(spec["entry"], False):
        raise ValueError("wrong resource envelope")
    frozen = execute(path, public_source(task))
    if gateway.ledger.frozen()["image"] != image:
        raise ValueError("worker image changed")
    scores, fingerprints = [], []
    for i in range(2):
        controls = trusted(spec, i)
        actual, fp, values = replay(path, frozen)
        scores.append({**controls, "tier3": actual})
        fingerprints.append(fp)
        (path / "private" / f"outputs-{i}.json").write_text(encode(values))
    events = gateway.ledger.audit()
    calls = [json.loads(e["detail"]) for e in events if e["result"] == "stage3_replay"]
    row = {"structure": spec["structure"], "repeats": scores,
           "stable": fingerprints[0] is not None and fingerprints[0] == fingerprints[1],
           "ledger_ok": (not any(e["charged"] for e in events) and len(calls) == 2
                         and all(len(c) == 1 and c[0]["status"] == "ok"
                                 and c[0]["seconds"] <= gateway.budget["replay_s"] for c in calls)),
           "replay_seconds": [c[0]["seconds"] for c in calls if c]}
    if task == "ND09":
        row.update(methods=spec["audit"]["methods"], gap=spec["audit"]["max_gap"],
                   counts={k: len(v) for k, v in spec["hidden"][0]["target"].items()})
    else:
        row["verification"] = spec["verification"]
    (path / "private" / "metrics.json").write_text(encode(row))
    return row
