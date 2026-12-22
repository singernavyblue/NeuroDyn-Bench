"""Generate one underlying system per draw. Only the public export runs in Docker."""
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import json

import numpy as np

from . import measurement
from ..stage2.bundle import digest, encode, load, pack
from ..stage2.evaluate import execute
from ..stage2.gateway import SimulatorGateway
from ..stage2.sandbox import Sandbox
from ..stage3.pipeline import read, write
from ..stage4 import cases, inverse, pv_crossed
from . import controls, science

VIEWS = ("direct", "active")


def instance(root, system, active):
    with TemporaryDirectory() as tmp:
        files, spec = load(measurement.make_case(tmp, system, active))
    task = json.loads(files["task.yaml"])
    task["instructions"] += (
        " Scoring requires all available readings and all 20 joint values together. "
        "Block effects are diagnostic only. Exact connectivity and exact parameter "
        "recovery are not scored.")
    files["task.yaml"] = encode(task)
    return pack(root, "cert", files, spec)


def solve(root, system, active, image):
    path = instance(root, system, active)
    code = measurement.source()
    seal = execute(path, code)
    gateway = SimulatorGateway(path)
    f = gateway.ledger.frozen()
    if not (pv_crossed.eligible(gateway, f) and seal == digest(f) and
            f["image"] == image and f["source"] == code and f["starter_hash"] == digest(cases.STARTER)):
        raise ValueError("ineligible submission")
    box = Sandbox(gateway.budget["replay_s"], image=image)
    trials = (gateway.spec["public"] + [gateway.spec["menu"][p] for p in f["purchased"]]
              + gateway.spec["hidden"])
    tracks = {}
    for track, program in (("original", cases.STARTER), ("final", code)):
        calls = [dict(params=f["decision"][track], **t["input"]) for t in trials]
        tracks[track] = box.call(program, "predict", calls)
    trace = dict(purchased=f["purchased"], decision=f["decision"], tracks=tracks)
    write(path/"private"/"replay.json", dict(trace, seal=seal, audit=box.audit))
    return dict(case=path.name, seal=seal, replay=digest(trace))


def independent(system, keys):
    """Tier 1, alternate Newton/RK4. Both mistakes preserve all visible predictions."""
    rest, p = system["rest"], system["params"]
    data = {k: system["readings"][k] for k in keys}
    y = inverse.observations(rest, p, [cases.STEPS[k] for k in keys], n=64)
    joint = inverse.predict_targets(rest, p, cases.JOINT)
    wrong_units = joint.copy()
    wrong_units[:, 4] /= 1000
    wrong_pv = inverse.predict_targets(rest, p, np.array(cases.JOINT)*[1, -1, 1])
    trials = {"tier1": joint, "tau_seconds": wrong_units, "reversed_PV": wrong_pv}
    return {k: controls._score(rest, data, system["targets"], p, [*y, *v])
            for k, v in trials.items()}


def tier_record(system, keys, trace):
    return dict(checks=independent(system, keys), arms=controls.nd28(system, keys, trace=trace))


def process(job):
    root, i, seed, alt, image, fixed, stage = job
    folder = root/stage
    target = folder/f"{i:03}.json"
    h = cases.STRUCTURES[i % 3]
    system = measurement.fine_system(cases.generate(seed, h))
    if target.exists():
        if read(target)["identity"] != digest(system):
            raise ValueError("previous draw mismatch")
        return i
    record = dict(identity=digest(system))
    if stage == "audit":
        record["evidence"] = science.audit(system)
    elif stage == "solve":
        record["views"] = {v: [solve(root/"paired", system, v == "active", image)
                               for _ in range(2)] for v in VIEWS}
        record["system"] = system
    elif stage == "compare":
        raw = read(root/"solve"/target.name)
        if raw["system"] != system:
            raise ValueError("unmatched draw")
        record["views"] = {}
        for view, pair in raw["views"].items():
            runs = []
            for item in pair:
                t = read(root/"paired"/"cert"/item["case"]/"private"/"replay.json")
                keys = ["base", *(t["purchased"] if view == "active" else cases.DIRECT)]
                runs.append(tier_record(system, keys, t))
            record["views"][view] = runs
        if h == "H0":
            record["ND22"] = controls.nd22(root/"design", system, fixed, alt)
    else:
        raise ValueError(stage)
    write(target, record)
    return i


def run(root, streams, image, fixed, stage, workers):
    (root/stage).mkdir(exist_ok=True)
    jobs = [(root, i, s, streams["design"][i//3], image, fixed, stage)
            for i, s in enumerate(streams["paired"])]
    with ProcessPoolExecutor(workers) as pool:
        for i in pool.map(process, jobs):
            if (i+1) % 10 == 0 or i == 0:
                print(stage, i+1, "/", len(jobs), flush=True)
