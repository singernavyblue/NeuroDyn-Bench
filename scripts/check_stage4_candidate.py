"""Dev-only check of a new 0.001 Hz public contract. Does not modify v1 evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import secrets
import subprocess

import numpy as np

from neurodyn_bench.stage2 import evaluate
from neurodyn_bench.stage2.bundle import digest, no_observations
from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage2.sandbox import image_id
from neurodyn_bench.stage4 import candidate, cases, controls, inverse, refine, solver
from audit_stage4 import characterize, read, summarize_gate, write


def accept(value, target):
    a, y = np.asarray(value), np.asarray(target)
    tol = np.full_like(y, .05, dtype=float)
    if y.shape == (6,):
        tol[:] = .00051
    elif y.shape == (5,):
        tol[-1] = 1+.02*y[-1]
    elif y.shape == (2,):
        if np.any((np.abs(y)>1e-10) & (a*y <= 0)):
            return False
    else:
        raise ValueError("unrecognized output shape")
    return bool(a.shape == y.shape and np.isfinite(a).all() and (abs(a-y) <= tol).all())


def run(job):
    out, i, seed, image = job
    original = cases.generate(seed, cases.STRUCTURES[i%3])
    result = {}
    for view, active in (("direct", False), ("active", True)):
        path = candidate.make_case(out, original, active)
        seal = evaluate.execute(path, candidate.source())
        g = SimulatorGateway(path)
        f = g.ledger.frozen()
        replay = evaluate.replay(path, compare=accept)
        if not (digest(f) == seal == replay["frozen"] and f["image"] == image
                and replay["units"] == 2*active and f["source"] == candidate.source()):
            raise ValueError("seal mismatch")
        keys = sorted(["base", *(f["purchased"] if active else cases.DIRECT)])
        data = refine.precision_audit(original, keys)
        audit = data["fine"]
        audit["keys"] = keys
        reads = json.loads(g.files["observables.tsv"].splitlines()[1])["readings"]
        reads.update({k: g.spec["menu"][k]["reading"] for k in f["purchased"]})
        if [reads[k] for k in keys] != data["fine_readings"]:
            raise ValueError("readings do not match")
        h = solver.choose_family(audit["fits"])
        for track, family in (("original", "H0"), ("final", h)):
            if not np.allclose(inverse._vector(f["decision"][track]),
                               inverse._vector(audit["fits"][family]["params"]), atol=1e-6, rtol=0):
                raise ValueError("independent fit mismatch")
        row = {"gate": characterize(audit), "metadata": digest(no_observations(g.files)),
               "extend": replay["action"] == "extend_model"}
        for track, scores in replay["scores"].items():
            public = scores["public"]+scores.get("purchased", [])
            hidden = scores["hidden"]
            if len(public) != 3 or len(hidden) != 5:
                raise ValueError("missing replay")
            row[track] = all(s["accepted"] for s in public+hidden[:-1])
            if track == "final":
                row["public"] = all(s["accepted"] for s in public)
                row["block"] = hidden[-1]["accepted"]
                row["combined"] = row["final"] and row["block"]
        t = max(audit["prediction"]["targets"], key=lambda t: t["accepted_low"]-t["accepted_high"])
        ids = {t["low_id"], t["high_id"]}
        audit["recheck"] = {str(j): controls.independent(original, keys, audit["witnesses"][j],
                             readings=data["fine_readings"], cell=.0005) for j in ids}
        result[view] = row
        write(out/f"{i:02}-{view}.json", {"case": path.name, "report": row, "audit": audit})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("prec", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    seeds = [secrets.randbits(128) for _ in range(24)]
    plan = read(args.root/"plan.json")
    all_draws = seeds+plan["seeds"]+plan["calibration"]+read(args.prec/"analysis.json")["seeds"]
    if len(all_draws) != len(set(all_draws)):
        raise ValueError("overlap")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    info = {"git": git, "image": image_id(), "solver": digest(candidate.source()), "split": "dev",
            "n": len(seeds), "contexts": 2*len(seeds), "repeats": 1}
    write(out/"plan.json", dict(info, seeds=seeds))
    jobs = [(out, i, seed, info["image"]) for i, seed in enumerate(seeds)]
    rows = []
    with ProcessPoolExecutor(5) as pool:
        for r in pool.map(run, jobs):
            rows.append(r)
            if len(rows)%6 == 0:
                print(len(rows), "candidate pairs", flush=True)
    for view in ("direct", "active"):
        if len({r[view]["metadata"] for r in rows}) != 1:
            raise ValueError("unmatched metadata")
        for j, h in enumerate(cases.STRUCTURES):
            group = [r[view] for r in rows[j::3]]
            counts = {k: sum(row[k] for row in group) for k in
                      ("original", "extend", "public", "final", "block", "combined")}
            info[h+"_"+view] = dict(counts, gate=summarize_gate([r["gate"] for r in group]))
    (out/"release").mkdir()
    (out/"release/candidate.json").write_text(json.dumps(info, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print("candidate complete", digest(info))


if __name__ == "__main__":
    main()
