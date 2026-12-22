"""Recheck revised dev bundles, all 48 frozen predictions and disjoint witnesses."""
import argparse
import json
from pathlib import Path

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage4 import cases
from audit_stage4 import read, characterize, summarize_gate
from check_stage4_candidate import accept
from verify_stage4 import ledger, gap


def verify(root, precision, revised):
    if not __debug__:
        raise RuntimeError("assertions required")
    plan = read(root/"plan.json")
    new = read(revised/"plan.json")
    seeds = plan["seeds"]+plan["calibration"]+read(precision/"analysis.json")["seeds"]+new["seeds"]
    assert len(seeds) == len(set(seeds)) == 270
    summary = read(revised/"release/candidate.json")
    assert summary["solver"] == new["solver"]
    seen, groups, conflicts, units = set(), {}, [], 0
    for i, seed in enumerate(new["seeds"]):
        h = cases.STRUCTURES[i%3]
        sys = cases.generate(seed, h)
        for view in ("direct", "active"):
            data = read(revised/f"{i:02}-{view}.json")
            path = revised/"dev"/data["case"]
            f, spec = ledger(path)
            assert spec["params"] == sys["params"] and path not in seen
            seen.add(path)
            name, = (path/"private").glob("replay-*.json")
            replay = read(name)
            assert replay["frozen"] == digest(f) and digest(f["source"]) == new["solver"]
            assert digest(replay) == name.stem.removeprefix("replay-")
            assert len(f["purchased"]) == 2*(view == "active")
            units += len(f["purchased"])
            trials = spec["public"]+[spec["menu"][k] for k in f["purchased"]]+spec["hidden"]
            row = data["report"]
            for track, scores in replay["scores"].items():
                parts = scores["public"]+scores.get("purchased", [])+scores["hidden"]
                assert len(parts) == len(trials) == 8
                flags = [accept(p["output"], t["target"]) for p, t in zip(parts, trials)]
                assert flags == [p["accepted"] for p in parts] and all(flags[:-1]) == row[track]
                if track == "final":
                    assert row["combined"] == all(flags) and row["block"] == flags[-1]
                    assert row["public"] == all(flags[:3])
            a = data["audit"]
            assert row["gate"] == characterize(a)
            groups.setdefault(h+"_"+view, []).append(row)
            keys = sorted(["base", *(f["purchased"] if view == "active" else cases.DIRECT)])
            assert keys == a["keys"]
            reads = {k: t["target"] for k, t in zip(
                ["base", *(f["purchased"] if view == "active" else cases.DIRECT)], trials[:3])}
            g = gap(a, sys, [reads[k] for k in keys], .0005)
            if g:
                t = max(a["prediction"]["targets"], key=lambda t: t["accepted_low"]-t["accepted_high"])
                conflicts.append({"cell": h+"_"+view, "protocols": f["purchased"],
                                  "field": t["field"], "acceptance_gap": g, "span": t["span"]})
    assert len(seen) == 48 and units == 48
    for name, group in groups.items():
        for key in ("public", "original", "final", "extend", "block", "combined"):
            assert summary[name][key] == sum(row[key] for row in group)
        assert summary[name]["gate"] == summarize_gate([r["gate"] for r in group])
    return {"contexts": len(seen), "query_units": units, "nonoverlapping_system_draws": len(seeds),
            "candidate_sha256_canonical": digest(summary), "rechecked_conflicts": conflicts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "precision", "candidate"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root.resolve(), args.precision.resolve(), args.candidate.resolve()),
                     allow_nan=False, indent=2, sort_keys=True))
