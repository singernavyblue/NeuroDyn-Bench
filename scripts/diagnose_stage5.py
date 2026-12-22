"""Post-certification diagnostic only. Reconstruct the frozen blind pool, never refit to targets."""
import json
from pathlib import Path
import sys

import numpy as np

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage3.pipeline import read
from neurodyn_bench.stage4 import cases, envelope, inverse as inv
from neurodyn_bench.stage5 import science


def diagnose(root):
    receipt = read(root/"release/recount.json")
    summary = read(root/"release/summary.json")
    if not receipt["verified"] or digest(summary) != receipt["summary"]:
        raise ValueError("sealed recount required")
    cell = read(root/"release/manifest.json")["configuration"]["plan"].get("resolution_hz",.001)/2
    records, systems = [], set()
    for i in range(0, 150, 3):
        a = read(root/"private/audit"/f"{i:03}.json")["evidence"]
        raw = read(root/"private/solve"/f"{i:03}.json")
        system = raw["system"]
        for key, row in a.items():
            if row["verification"]["original20"]:
                continue
            systems.add(i)
            # Replay the identical blind search before consulting the acceptance intervals.
            keys, r = row["keys"], system["rest"]
            x = [cases.STEPS[k] for k in keys]
            y = [system["readings"][k] for k in keys]
            fits, points, meta = envelope.search(r, x, y, cell=cell)
            if (meta != row["search"] or fits != row["fits"] or len(points) != row["truth_id"]
                    or any(inv._dict(points[int(j)]) != p for j,p in row["witnesses"].items()
                           if int(j) < len(points))):
                raise ValueError("audit reconstruction changed")
            original = points[(points[:,6:] == 0.).all(axis=1)]
            total = np.vstack([points, inv._vector(system["params"])])
            v = inv.predict_targets(r, total, cases.JOINT)
            targets, lo, hi = inv._target_intersections(v)
            if targets != row["targets"]:
                raise ValueError("interval mismatch")
            predictions = inv.predict_targets(r, original, cases.JOINT)
            ok = ((predictions >= lo) & (predictions <= hi)).all(axis=(1,2))
            val = inv.predict_targets(r, fits["H0"]["params"], cases.JOINT)
            gap = np.maximum(lo-val,val-hi)
            fields = [{"field":t["field"],"distance":float(d)}
                      for t,d in zip(targets,gap.ravel()) if d > 0]
            common_id = row["common20_id"]
            bought = read(root/"private/paired/cert"/raw["views"]["active"][0]["case"]
                          /"private/replay.json")["purchased"]
            records.append(dict(pair=key, used_in_direct=key == science.DIRECT,
                used_in_active=key == ",".join(sorted(bought)), original_pool=len(original),
                original_common=int(ok.sum()), reference_excess=fields,
                full_pool_common_support=inv._support(points[common_id]) if common_id is not None else None,
                disjoint=sum(t["conflict"] for t in targets)))
    return dict(summary=digest(summary), affected_systems=len(systems), failed_pairs=len(records),
                scope="Post-cert replay of the unchanged candidate pool. No gate or score changes.",
                records=records)


if __name__ == "__main__":
    print(json.dumps(diagnose(Path(sys.argv[1]).resolve()), indent=2, allow_nan=False))
