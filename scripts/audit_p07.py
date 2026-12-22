"""P07 host-only challenge set. Evaluate all protocols without changing the frozen solver."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess

from neurodyn_bench.stage2.bundle import digest, encode
from neurodyn_bench.stage4 import cases, candidate, crossed, design, p07, pv_crossed
from audit_stage4 import read, write


def key(pair):
    return ",".join(sorted(pair))


def choose(system, pairs):
    """Reproduce the public controller up to query 2, passing only requested data."""
    # Only this repository's trusted public reference, never a submitted program.
    namespace = {}
    exec(candidate.source(), namespace)
    selected = []
    for _ in range(2):
        seen = sorted(["base", *selected])
        options = {k: cases.STEPS[k] for k in sorted(design.MENU)
                   if k not in seen and (not selected or any({selected[0], k} == set(p) for p in pairs))}
        selected.append(namespace["select"](system["rest"], [cases.STEPS[k] for k in seen],
                                            [system["readings"][k] for k in seen], options))
    return selected


def scan(job):
    out, i, seed, h = job
    system = candidate.fine_system(cases.generate(seed, h))
    selected = {"v2": choose(system, design.PAIRS), "v3": choose(system, crossed.PAIRS),
                "v4": choose(system, pv_crossed.PAIRS)}
    results = {key(pair): p07.audit(system, pair) for pair in design.PAIRS}
    record = {"system": system, "selected": selected, "audits": results}
    with gzip.open(out/f"{i}.json.gz", "xt", compresslevel=3) as f:
        f.write(encode(record))
    return {"selected": selected, "pairs": {k: d["summary"] for k, d in results.items()}}


def load_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def summarize(rows):
    valid = [key(p) for p in crossed.PAIRS]
    legacy = [key(p) for p in design.PAIRS if p not in crossed.PAIRS]
    result = {}
    pv = [key(p) for p in pv_crossed.PAIRS]
    for group, keys in (("crossed", valid), ("same_channel", legacy), ("pv_crossed", pv),
                        ("no_pv_crossed", [k for k in valid if k not in pv])):
        items = [row["pairs"][k] for row in rows for k in keys]
        result[group] = p07.aggregate(items)
        for field in ("status20", "status22"):
            result[group]["systems_flagged_"+field] = sum(
                any(r["pairs"][k][field] != "no_conflict_under_search" for k in keys) for r in rows)
    result["by_pair"] = {k: p07.aggregate(r["pairs"][k] for r in rows) for k in valid+legacy}
    result["changed_pairs"] = sum(r["selected"]["v2"] != r["selected"]["v3"] for r in rows)
    result["changed_v3_v4"] = sum(r["selected"]["v3"] != r["selected"]["v4"] for r in rows)
    cells = {}
    for j, h in enumerate(cases.STRUCTURES):
        group = rows[j::3]
        for role in ("direct", "v2", "v3", "v4"):
            chosen = [r["pairs"][key(cases.DIRECT if role == "direct" else r["selected"][role])]
                      for r in group]
            cells[h+"_"+role] = p07.aggregate(chosen)
    result["cells"] = cells
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path, help="R06 archives, or - for a standalone fresh-dev run")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    p.add_argument("--v3-root", type=Path, help="required for v4 to exclude prior development draws")
    args = p.parse_args()
    root, previous, out = args.root.resolve(), args.previous.resolve(), args.out.resolve()
    plan = read(root/"plan.json")
    if not (plan["stage"] == "dev" and plan["contract"] in ("crossed", "pv_crossed") and plan["n"] == 50
            and plan["solver"] == digest(crossed.source()) and len(plan["seeds"]) == 150):
        raise ValueError("incorrect dev plan")
    standalone = args.previous == Path("-")
    if standalone:
        seeds = plan["seeds"]
        if len(set(seeds)) != 150:
            raise ValueError("study overlap")
    else:
        old = previous/"candidate-05afde7"
        base = read(previous/"6fbdfeb/plan.json")
        seeds = (base["seeds"]+base["calibration"]+read(previous/"precision-ef6a4a3/analysis.json")["seeds"]
                 +read(old/"plan.json")["seeds"]+plan["seeds"])
        if plan["contract"] == "pv_crossed":
            if args.v3_root is None:
                raise ValueError("v3 draw list required")
            other = read(args.v3_root/"plan.json")
            if other["contract"] != "crossed" or len(other["seeds"]) != 150:
                raise ValueError("wrong v3 cohort")
            seeds.extend(other["seeds"])
        if len(set(seeds)) != len(seeds) or len(seeds) not in (420, 570):
            raise ValueError("study overlap")
        failures = [i for i in range(24) if read(old/f"{i:02}-active.json")["audit"]["prediction"]["n_conflicts"]]
        if len(failures) != 1:
            raise ValueError("unexpected historical record")
        prior = failures[0]
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    info = dict(git=git, run=plan["git"], split="dev", plan=digest(plan), solver=plan["solver"],
                disjoint_draws=len(seeds), contract=plan["contract"], n=150)
    if standalone:
        info["historical_comparison"] = False
    write(out/"audit.json", info)
    jobs = [] if standalone else [(out, "regression", read(old/"plan.json")["seeds"][prior], cases.STRUCTURES[prior%3])]
    jobs += [(out, f"{i:03}", seed, cases.STRUCTURES[i%3]) for i, seed in enumerate(plan["seeds"])]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(scan, jobs), start=int(standalone)):
            if i == 0:
                if row["selected"]["v2"] != ["E+", "E-"]:
                    raise ValueError("wrong regression protocol")
                info["regression"] = {k: {"pair": pair, "summary": row["pairs"][key(pair)]}
                                      for k, pair in row["selected"].items()}
                print("historical system:", [(k, v["pair"], v["summary"]["status20"])
                                              for k, v in info["regression"].items()], flush=True)
                continue
            rows.append(row)
            if i%15 == 0:
                counts = summarize(rows)[plan["contract"]]
                print(i, "systems;", counts["status20"], counts["status22"],
                      "max normalized span", round(counts["max_span"], 4), flush=True)
    info.update(summarize(rows))
    (out/"release").mkdir()
    (out/"release/coverage.json").write_text(json.dumps(info, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print("coverage complete", digest(info), flush=True)


if __name__ == "__main__":
    main()
