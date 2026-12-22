"""Offline Stage 4 evidence, paired controls and precision sensitivity on new dev systems."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import secrets
import subprocess

from neurodyn_bench.stage2.bundle import digest, encode
from neurodyn_bench.stage4 import cases, controls, paired, design, refine


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as f:
        f.write(encode(value))


def dist(values):
    return dict(Counter(values))


def characterize(a):
    p = a["prediction"]
    fields = dist(t["field"] for t in p["targets"] if t["conflict"])
    result = {"mechanism": a["mechanism"]["status"], "parameters": a["parameters"]["status"],
              "prediction": p["status"], "common": p["common_id"] is not None,
              "ambiguous": any(t["band"] == "overlap" for t in p["targets"]),
              "compatible": a["search"]["compatible"],
              "bands": dist(t["band"] for t in p["targets"]), "fields": fields,
              "fits": a["mechanism"]["fitted_families"]}
    if "specificity" in a:
        result.update(block_conflict=a["specificity"]["conflict"],
                      common_all=a["specificity"]["common_all_22"] is not None)
    return result


def summarize_gate(rows):
    row = rows[0]
    result = {k: dist(x[k] for x in rows) for k in ("mechanism", "prediction", "parameters")}
    for k in ("common", "ambiguous", "common_all", "block_conflict"):
        if k in row:
            result[k] = sum(x[k] for x in rows)
    for k in ("bands", "fields"):
        result[k] = dict(sum((Counter(x[k]) for x in rows), Counter()))
    result["blind_feasible"] = dist(f for x in rows for f in x["fits"])
    result["n"] = len(rows)
    result["min_compatible"] = min(x["compatible"] for x in rows)
    return result


def precision(job):
    i, h, seed, out = job
    sys = cases.generate(seed, h)
    record = {"system": sys}
    report = {}
    for name, pair in (("EP", cases.DIRECT), ("ES", ("E+", "SOM+"))):
        keys = sorted(["base", *pair])
        data = refine.precision_audit(sys, keys)
        record[name] = data
        for mode in ("coarse", "fine"):
            a = data[mode]
            a["keys"] = keys
            t = max(a["prediction"]["targets"], key=lambda r: r["accepted_low"]-r["accepted_high"])
            ids = {t["low_id"], t["high_id"]}
            a["recheck"] = {str(j): controls.independent(
                sys, keys, a["witnesses"][j], readings=data["fine_readings"] if mode == "fine" else None,
                cell=.0005 if mode == "fine" else .005) for j in ids}
            report[name+"_"+mode] = characterize(a)
    write(out/f"{i:03}.json", record)
    return report


def full(job):
    root, out, i, plan, fixed, random_seed = job
    raw = read(root/"raw"/f"{i:03}.json")
    h = cases.STRUCTURES[i%3]
    sys = raw["system"]
    if (i != raw["id"] or sys != cases.generate(plan["seeds"][i], h)
            or len({r["case"] for items in raw["views"].values() for r in items}) != 4):
        raise ValueError("draw or context mismatch")
    result = {"controls": {}, "gate": {}, "metadata": {}, "protocols": {}}
    audits = {}
    def obtain(label, keys):
        key = ",".join(sorted(keys))
        if key not in audits:
            audits[key] = controls.gate(sys, keys)
        a = audits[key]
        result["gate"][label] = characterize(a)
        result["protocols"][label] = keys
        return a["fits"]

    if h == "H0":
        rows = paired.experiment(out/"paired", sys, fixed, random_seed)
        result["arms"] = rows
        for arm, row in rows.items():
            obtain(arm, ["base", *row["protocols"]])
    for view in ("direct", "active"):
        keys, trace = controls.checked_replay(root, raw, view, plan)
        result["metadata"][view] = raw["views"][view][0]["metadata"]
        result["controls"][view] = controls.compare(sys, keys, obtain(view, keys), trace)
    keys = ["base"]
    result["controls"]["free"] = controls.compare(sys, keys, obtain("free", keys))
    result["checked"] = sum(len(a["recheck"]) for a in audits.values())
    result["audits"] = len(audits)
    write(out/f"{i:03}.json", {"result": result, "audits": audits})
    return result


def report(rows, plan, fixed):
    cells = {}
    for h, group in zip(cases.STRUCTURES, (rows[j::3] for j in range(3))):
        for view in ("direct", "active", "free"):
            cells[h+"_"+view] = {
                "controls": controls.control_summary([x["controls"][view] for x in group]),
                "gate": summarize_gate([x["gate"][view] for x in group]),
                "protocols": dist(",".join(r["protocols"][view]) for r in group)}
    paired_rows = [x["arms"] for x in rows[::3]]
    nd22 = design.summarize(paired_rows) if len(paired_rows) > 1 else {}
    nd22.update(fixed=fixed, calibration_n=len(plan["calibration"]),
                gate={arm: summarize_gate([x["gate"][arm] for x in rows[::3]]) for arm in design.ARMS},
                public_pass={arm: sum(r[arm]["public_ok"] for r in paired_rows) for arm in design.ARMS})
    for view in ("direct", "active"):
        if len({r["metadata"][view] for r in rows}) != 1:
            raise ValueError("observable-free metadata differs across structures")
    return {"cells": cells, "nd22": nd22, "n_systems": len(rows), "contexts": 4*len(rows),
            "distinct_audits": sum(x["audits"] for x in rows),
            "independent_witness_checks": sum(x["checked"] for x in rows),
            "repeat_pairs_matched": 2*len(rows), "matching_metadata_per_view": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--precision", action="store_true")
    p.add_argument("--repeat-analysis", type=Path,
                   help="reuse all policy random streams after an interrupted audit")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = p.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    plan = read(root/"plan.json")
    if (plan["stage"] != "dev" or plan["solver"] != digest(cases.source())
            or plan["starter"] != digest(cases.STARTER)):
        raise ValueError("wrong source or study split")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    count = 72 if args.precision else 3*plan["n"]
    if args.repeat_analysis is not None:
        previous = read(args.repeat_analysis/"analysis.json")
        if args.precision or previous["plan"] != digest(plan) or len(previous["seeds"]) != count:
            raise ValueError("wrong analysis plan")
        seeds = previous["seeds"]
    else:
        seeds = [secrets.randbits(128) for _ in range(count)]
    all_seeds = seeds+plan["seeds"]+plan["calibration"]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("overlapping random draws")
    write(out/"analysis.json", {"git": git, "seeds": seeds, "plan": digest(plan)})
    with ProcessPoolExecutor(args.workers) as pool:
        if args.precision:
            jobs = [(i, cases.STRUCTURES[i%3], seed, out) for i, seed in enumerate(seeds)]
            rows = list(pool.map(precision, jobs))
            summary = {h+"_"+key: summarize_gate([r[key] for r in rows[j::3]])
                       for key in rows[0] for j, h in enumerate(cases.STRUCTURES)}
        else:
            if len(list((root/"raw").glob("*.json"))) != count:
                raise ValueError("incomplete study")
            errors = list(pool.map(paired.calibrate, plan["calibration"]))
            fixed = design.train_fixed(errors)
            write(out/"calibration.json", {"errors": errors, "fixed": fixed})
            jobs = [(root, out, i, plan, fixed, seed) for i, seed in enumerate(seeds)]
            rows = []
            for row in pool.map(full, jobs):
                rows.append(row)
                if len(rows) % 15 == 0:
                    print(f"{len(rows)}/{count} audited", flush=True)
            summary = report(rows, plan, fixed)
    summary.update(split="dev", git=git, run_git=plan["git"], image=plan["image"],
                   starter=plan["starter"], solver=plan["solver"], plan=digest(plan))
    (out/"release").mkdir()
    name = "precision" if args.precision else "summary"
    (out/"release"/(name+".json")).write_text(json.dumps(summary, indent=2, sort_keys=True,
                                                         allow_nan=False)+"\n")
    print(name, "complete", count, digest(summary), flush=True)


if __name__ == "__main__":
    main()
