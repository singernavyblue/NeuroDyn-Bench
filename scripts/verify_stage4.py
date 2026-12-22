"""Read-only counts from Stage 4 dev seals and retained witnesses. No solver invocation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

import numpy as np

from neurodyn_bench.stage2.bundle import digest, load
from neurodyn_bench.stage4 import cases, controls, design, paired
from audit_stage4 import read, report, summarize_gate, characterize


def ledger(path):
    with sqlite3.connect((path/"private"/"audit.sqlite").as_uri()+"?mode=ro", uri=True) as db:
        identity, payload = db.execute("SELECT identity,submission FROM fixed").fetchone()
        events = db.execute("SELECT result,charged,protocol,detail FROM events ORDER BY seq").fetchall()
    frozen = json.loads(payload)
    files, spec = load(path)
    assert identity == digest([path.name, files, spec])
    assert [json.loads(v) for s, _, _, v in events if s == "frozen"] == [digest(frozen)]
    assert [p for _, c, p, _ in events if c] == frozen["purchased"]
    assert sum(c for _, c, _, _ in events) == len(set(frozen["purchased"]))
    return frozen, spec


def gap(a, sys, readings=None, cell=.005):
    """Use the independent simulator to check every reported largest disjoint pair."""
    targets = a["prediction"]["targets"]
    t = max(targets, key=lambda r: r["accepted_low"]-r["accepted_high"])
    assert len(targets) == 20 and sum(r["conflict"] for r in targets) == a["prediction"]["n_conflicts"]
    if not t["conflict"]:
        return 0.
    field = ["E", "PV", "SOM", "gain", "tau"].index(t["field"])
    bounds = []
    for key, sign in (("left_id", -1), ("right_id", 1)):
        check = controls.independent(sys, a["keys"], a["witnesses"][t[key]], readings=readings, cell=cell)
        value = check["joint"][t["step"]][field]
        bounds.append(value+sign*(1+.02*value if field == 4 else .05))
    assert bounds[0] > bounds[1]
    assert abs(bounds[0]-bounds[1] - (t["accepted_low"]-t["accepted_high"])) < 1e-6
    return bounds[0]-bounds[1]


def verify(root, out, prec):
    if not __debug__:
        raise RuntimeError("assertions required")
    plan, summary = read(root/"plan.json"), read(out/"release/summary.json")
    fine = read(prec/"release/precision.json")
    analyses = [read(d/"analysis.json") for d in (out, prec)]
    assert summary["plan"] == fine["plan"] == digest(plan)
    assert all(a["plan"] == digest(plan) for a in analyses)
    seeds = plan["seeds"]+plan["calibration"]+analyses[0]["seeds"]+analyses[1]["seeds"]
    assert len(set(seeds)) == len(seeds) == 150+24+150+72
    calibration = read(out/"calibration.json")
    fixed = design.train_fixed(calibration["errors"])
    assert list(fixed) == calibration["fixed"]
    seen, rows, gaps, fine_gaps, oracle, errors = set(), [], [], [], [], []
    weak = Counter()
    recoveries = []
    counts = Counter()
    examples = {}
    for i in range(150):
        raw = read(root/"raw"/f"{i:03}.json")
        sys = raw["system"]
        detail = read(out/f"{i:03}.json")
        row = detail["result"]
        rows.append(row)
        for a in detail["audits"].values():
            gaps.append(gap(a, sys))
            recoveries.extend(r for w in a["recheck"].values() for r in w["recoveries"])
        for name, keys in row["protocols"].items():
            a = detail["audits"][",".join(sorted(keys))]
            assert row["gate"][name] == characterize(a)
            if a["search"]["compatible"] < 2:
                weak[sys["structure"]+"_"+name] += 1
            if name in ("direct", "active") and a["prediction"]["n_conflicts"]:
                for t in a["prediction"]["targets"]:
                    if t["conflict"]:
                        k = name+"_"+t["field"]
                        examples[k] = max(examples.get(k, 0), t["accepted_low"]-t["accepted_high"])
        for view, group in raw["views"].items():
            pair = []
            for item in group:
                assert item["case"] not in seen
                seen.add(item["case"])
                path = root/"dev"/item["case"]
                f, spec = ledger(path)
                trace = read(path/"private/replay.json")
                assert trace.pop("seal") == item["seal"] == digest(f)
                trace.pop("audit")
                assert digest(trace) == item["replay"] and trace["purchased"] == f["purchased"]
                assert trace["decision"] == f["decision"] and digest(f["source"]) == plan["solver"]
                assert len(f["purchased"]) == 2*(view == "active")
                counts["reference_units"] += len(f["purchased"])
                pair.append(trace)
                truth = [t["target"] for t in spec["public"]]+[spec["menu"][k]["target"] for k in f["purchased"]]
                for track, arm in (("original", "refit"), ("final", "unified")):
                    checked = controls.functional(sys, truth, trace["tracks"][track])
                    assert all(row["controls"][view][arm][k] == v for k, v in checked.items())
            assert len(pair) == 2 and pair[0] == pair[1]
        if i%3 == 0:
            # Post-hoc, deliberately privileged. Never used to train the policies.
            costs = paired.calibrate(plan["seeds"][i])
            for arm, res in row["arms"].items():
                assert res["case"] not in seen
                seen.add(res["case"])
                f, spec = ledger(out/"paired/dev"/res["case"])
                assert f["purchased"] == res["protocols"] and f["arm"] == arm
                counts["paired_units"] += len(f["purchased"])
                pred = np.array([controls.checked_state(cases.Circuit("H_both", cases.Weights(**f["params"])),
                                             np.array(sys["rest"]), step, recoveries) for step in cases.JOINT])
                target = np.array(sys["targets"])
                tol = np.full_like(target, .05)
                tol[:, 4] = 1+.02*target[:, 4]
                error = float(np.max(abs(pred-target)/tol))
                assert abs(error-res["error"]) < 1e-6
                if f["purchased"]:
                    ind = next(j for j, p in enumerate(design.PAIRS) if set(p) == set(f["purchased"]))
                    assert abs(costs[ind]-error) < 1e-6
            first = row["arms"]["one_shot"]["protocols"][0]
            oracle.append(min(v for k, v in zip(design.PAIRS, costs) if first in k))
            errors.append(row["arms"]["one_shot"]["error"])
    assert len(seen) == 950 and counts == {"reference_units": 600, "paired_units": 600}
    assert all(summary[k] == json.loads(json.dumps(v)) for k, v in report(rows, plan, fixed).items())
    fine_rows = []
    for i in range(72):
        data = read(prec/f"{i:03}.json")
        cell = {}
        for name in ("EP", "ES"):
            for mode in ("fine", "coarse"):
                a = data[name][mode]
                is_fine = mode == "fine"
                fine_gaps.append(gap(a, data["system"], data[name]["fine_readings"] if is_fine else None,
                                     .0005 if is_fine else .005))
                cell[name+"_"+mode] = characterize(a)
                if a["search"]["compatible"] < 2:
                    weak[data["system"]["structure"]+"_"+name+"_"+mode] += 1
        fine_rows.append(cell)
    for j, h in enumerate(cases.STRUCTURES):
        for key in fine_rows[0]:
            assert fine[h+"_"+key] == summarize_gate([row[key] for row in fine_rows[j::3]])
    return {"summary_sha256_canonical": digest(summary), "precision_sha256_canonical": digest(fine),
            "unique_contexts": len(seen), "unique_streams": len(seeds), "ledger_units": dict(counts),
            "distinct_transcripts_checked": len(gaps), "posthoc_same_first_oracle_mean": float(np.mean(oracle)),
            "posthoc_mean_headroom": float(np.mean(np.array(errors)-oracle)),
            "paired_arms_recomputed": 350, "max_disjoint_interval_gaps": examples,
            "independent_disjoint_pairs": sum(v > 0 for v in gaps),
            "precision_disjoint_pairs": sum(v > 0 for v in fine_gaps),
            "witness_root_recoveries": len(recoveries),
            "max_fallback_residual": max((r["residual"] for r in recoveries), default=0.),
            "max_fallback_transient_delta": max((r["transient_delta"] for r in recoveries), default=0.),
            "fewer_than_two_compatible_points": dict(weak)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "analysis", "precision"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root.resolve(), args.analysis.resolve(), args.precision.resolve()),
                     indent=2, sort_keys=True, allow_nan=False))
