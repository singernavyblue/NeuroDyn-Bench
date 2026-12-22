"""Disjoint P08 development verification. Never access certification outcomes for fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import secrets

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage3.pipeline import snapshot, stamp, write
from neurodyn_bench.stage4 import cases
from neurodyn_bench.stage5 import measurement, protocol, science

FAMILIES = ("H0","HP","HE")*50 + ("H0",)*100


def audit(job):
    root, i, seed = job
    h = FAMILIES[i]
    system = measurement.fine_system(cases.generate(seed,h))
    result = science.audit(system)
    write(root/f"{i:03}.json", dict(system=system, evidence=result))
    return [dict(h=h, valid=r["pass20"], original=r["verification"]["original20"],
                 reference=r["summary"]["reference_common20"], span=r["summary"]["max_span"],
                 missed=r["verification"]["strict_joint_conflict"]) for r in result.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("--workers", type=int, default=5, choices=range(1,7))
    args = parser.parse_args()
    evidence = args.evidence.resolve()
    prior, _ = protocol.history(evidence, include_validation=False)
    git = snapshot()["git"]
    root = evidence/protocol.P08_DEV
    root.mkdir(mode=0o700,parents=True)
    seeds = [secrets.randbits(128) for _ in FAMILIES]
    write(root/"seeds.json",seeds)
    if set(seeds).intersection(prior) or len(set(seeds)) != len(FAMILIES):
        raise ValueError("development collision")
    with ProcessPoolExecutor(args.workers) as pool:
        pairs = []
        jobs = [(root,i,seed) for i,seed in enumerate(seeds)]
        for i, rows in enumerate(pool.map(audit, jobs)):
            pairs.extend(rows)
            if (i+1)%50 == 0:
                print(i+1,"development systems", flush=True)
    tally = {}
    for h in cases.STRUCTURES:
        group = [p for p in pairs if p["h"] == h]
        tally[h] = dict(n=len(group), within_one=sum(p["span"] <= 1. for p in group),
                        max_span=max(p["span"] for p in group),
                        **{k:sum(r[k] for r in group) for k in ("valid","original","reference","missed")})
    valid = (len(pairs) == 2000 and all(r["valid"] and (r["h"] != "H0" or r["original"])
                                         for r in pairs))
    write(root/"summary.json", dict(tally=tally, systems=len(seeds), draw=digest(seeds),
          git=git, time=stamp(), passed=valid, solver=digest(measurement.source()),
          resolution_hz=measurement.RESOLUTION))
    print(tally, flush=True)
    if not valid:
        raise ValueError("hold for further development")


if __name__ == "__main__":
    main()
