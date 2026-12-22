"""Stage 4 development draws. Isolated solution and two independent contexts per view."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import subprocess
import time

from neurodyn_bench.stage2.bundle import digest, encode, no_observations
from neurodyn_bench.stage2.evaluate import execute
from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage2.sandbox import Sandbox, image_id
from neurodyn_bench.stage4 import cases, crossed, candidate, pv_crossed
from neurodyn_bench.stage4.cases import generate, STRUCTURES, STARTER


def isolated(root, system, active, image, contract=cases):
    path = contract.make_case(root, system, active)
    code = contract.source()
    seal = execute(path, code)
    g = SimulatorGateway(path)
    frozen = g.ledger.frozen()
    if contract is not cases and not contract.eligible(g, frozen):
        raise ValueError("incomplete crossed evidence")
    if (digest(frozen) != seal or frozen['image'] != image or frozen['source'] != code
            or frozen['starter_hash'] != digest(STARTER) or len(frozen['purchased']) != 2*active):
        raise ValueError("invalid submission, image or charges")
    # Stage 4 trusted reference only. Batch replay by track after freeze.
    # send inputs only, and never feed any outputs back to the solution worker.
    box = Sandbox(g.budget["replay_s"], image=image)
    trials = g.spec["public"] + [g.spec["menu"][p] for p in frozen["purchased"]] + g.spec["hidden"]
    tracks = {}
    for track, program in (("original", STARTER), ("final", code)):
        calls = [dict(params=frozen["decision"][track], **t["input"]) for t in trials]
        tracks[track] = box.call(program, "predict", calls)
    trace = {"purchased": frozen["purchased"], "decision": frozen["decision"], "tracks": tracks}
    (path/"private"/"replay.json").write_text(encode(dict(trace, seal=seal, audit=box.audit)))
    return {"case": path.name, "seal": seal, "replay": digest(trace),
            "metadata": digest(no_observations(g.files))}


def run(job):
    root, sid, seed, h, image, p07 = job
    system = generate(seed, h)
    contract = {None: cases, "crossed": crossed, "pv_crossed": pv_crossed}[p07]
    if p07:
        system = candidate.fine_system(system)
    record = {"id": sid, "system": system, "views": {}}
    for view, active in (("direct", False), ("active", True)):
        pair = [isolated(root, system, active, image, contract) for _ in range(2)]
        if pair[0]["replay"] != pair[1]["replay"] or pair[0]["case"] == pair[1]["case"]:
            raise ValueError("rerun or identity mismatch")
        record["views"][view] = pair
    (root/"raw"/f"{sid:03}.json").write_text(encode(record))
    return sid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=6, choices=range(1, 7))
    p.add_argument("--smoke", action="store_true")
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--p07-pv", dest="p07", action="store_const", const="pv_crossed",
                         help="R07 v4, one PV and one E or SOM probe")
    variant.add_argument("--p07", action="store_const", const="crossed", help="R07 v3, fine measurements across two channels")
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    (root/"raw").mkdir()
    n = 1 if args.smoke else 50
    image = image_id()
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    seeds = [secrets.randbits(128) for _ in range(3*n + (0 if args.p07 else 24))]
    if len(set(seeds)) != len(seeds):
        raise ValueError("draw collision")
    contract = {None: cases, "crossed": crossed, "pv_crossed": pv_crossed}[args.p07]
    plan = {"git": git, "image": image, "solver": digest(contract.source()), "starter": digest(STARTER),
            "stage": "dev", "n": n, "utc": datetime.now(timezone.utc).isoformat(),
            "seeds": seeds[:3*n], "calibration": seeds[3*n:]}
    if args.p07:
        plan["contract"] = args.p07
    (root/"plan.json").write_text(encode(plan))
    jobs = [(root, i, seed, STRUCTURES[i%3], image, args.p07) for i, seed in enumerate(plan["seeds"])]
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for i in pool.map(run, jobs):
            if i < 3 or (i+1) % 10 == 0:
                print(f"{i+1}/{len(jobs)} systems, {(i+1)*4} isolated runs, "
                      f"{time.monotonic()-start:.1f}s elapsed", flush=True)
    print("Complete", git, flush=True)


if __name__ == "__main__":
    main()
