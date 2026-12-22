"""Paired design study on fixed, disposable H0 development systems. No cert input."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

import numpy as np

from neurodyn_bench.stage3.pipeline import write
from neurodyn_bench.stage4 import cases, envelope, inverse as inv, pv_crossed
from neurodyn_bench.stage5.p08_search import refine_original

DESIGNS = {"prior": (.04, 1000), "stronger_E": (.10, 1000), "fine": (.04, 4000)}
DEVELOPMENT = range(20400, 20500)


def compare(seed):
    s = cases.generate(seed, "H0")
    r = np.array(s["rest"])
    net = cases.Circuit("H0", cases.Weights(**s["params"]))
    out = {}
    for name, (amplitude, scale) in DESIGNS.items():
        steps = dict(cases.STEPS, base=[amplitude, 0., 0.])
        readings = {k:np.floor(cases.observation(net, r, step)*scale+.5)/scale
                    for k, step in steps.items()}
        out[name] = []
        for pair in pv_crossed.PAIRS:
            keys = sorted(["base", *pair])
            x, y = [np.array([data[k] for k in keys]) for data in (steps, readings)]
            fits, pool, meta = envelope.search(r,x,y,cell=.5/scale)
            # Only the prior design receives the extra optimization diagnostic.
            extra = refine_original(r,x,y,pool) if name == "prior" else np.empty((0,8))
            p = np.vstack((pool, extra, inv._vector(s["params"])))
            v = inv.predict_targets(r,p,cases.JOINT)
            _, lo, hi = inv._target_intersections(v)
            ok = ((v>=lo)&(v<=hi)).all(axis=(1,2))
            original = (p[:,6:] == 0.).all(axis=1)
            chosen = inv.predict_targets(r,fits["H0"]["params"],cases.JOINT)
            joint = bool(((chosen>=lo)&(chosen<=hi)).all() and
                         fits["H0"]["max_error_hz"] <= meta["limit_hz"])
            span = float((np.ptp(v,axis=0)/inv._radii(v).min(axis=0)).max())
            out[name].append(dict(pair=",".join(sorted(pair)), compatible=len(pool),
                before=bool((ok & original)[:len(pool)].any()),
                after=bool((ok & original)[:-1].any()), reference=joint, span=span,
                disjoint=bool((lo>hi).any()), hull_errors=meta["hull_errors"],
                h0_tau_max=float(v[:-1][original[:-1],0,4].max()) if original[:-1].any() else None,
                tau_lower=float(lo[0,4])))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1,7), default=4)
    opts = parser.parse_args()
    opts.destination.mkdir(parents=True, mode=0o700)
    with ProcessPoolExecutor(opts.workers) as pool:
        rows = []
        for i, item in enumerate(pool.map(compare, DEVELOPMENT)):
            rows.append(item)
            write(opts.destination/f"{i:03}.json", item)
            if (i+1)%20 == 0:
                print(i+1, "systems", flush=True)
    summary = {}
    for name in DESIGNS:
        a = [x for row in rows for x in row[name]]
        summary[name] = dict(systems=len(rows), pairs=len(a),
            **{k:sum(x[k] for x in a) for k in ("before","after","reference","disjoint","hull_errors")},
            within_one=sum(x["span"]<=1. for x in a), max_span=max(x["span"] for x in a),
            affected=sum(not all(d["after"] for d in row[name]) for row in rows))
    write(opts.destination/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
