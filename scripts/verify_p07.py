"""Read-only P07 recount of ledger seals, common submissions and disjoint witnesses."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from neurodyn_bench.stage2.bundle import digest, load, no_observations
from neurodyn_bench.stage4 import candidate, cases, controls, crossed, design, inverse as inv, p07, pv_crossed
from audit_stage4 import read
from audit_p07 import key, load_gz, summarize
from check_stage4_candidate import accept
from verify_stage4 import ledger


def witnesses(a, system):
    """Recompute every retained endpoint at twice the RK4 resolution."""
    r = np.array(system["rest"])
    steps = [cases.STEPS[k] for k in a["keys"]]
    readings = np.asarray([system["readings"][k] for k in a["keys"]])
    ids = list(a["witnesses"])
    ps = np.array([inv._vector(a["witnesses"][i]) for i in ids])
    assert len(a["targets"]) == 20 and len(a["effects"]) == 2
    low, high = inv.bounds("H_both")
    assert np.all((ps >= low) & (ps <= high))
    errors = abs(inv.observations(r, ps, steps, n=128)-readings).max(axis=(1, 2))
    assert np.isfinite(errors).all()
    v = inv.predict_targets(r, ps, cases.JOINT)
    b = p07.block_values(r, ps)
    t, effects, ok20, ok22 = p07.ranges(v, b)
    for i, (replayed, old) in enumerate(zip(t+effects, a["targets"]+a["effects"])):
        assert replayed["field"] == old["field"] and replayed["conflict"] == old["conflict"]
        for side in ("low", "high"):
            pos = ids.index(str(old[side+"_id"]))
            endpoint = v.reshape(len(ps), 20)[pos, i] if i < 20 else b[pos, i-20]
            assert abs(endpoint-old[side]) < 1e-8 and abs(replayed[side]-old[side]) < 1e-8
            assert abs(replayed["accepted_"+side]-old["accepted_"+side]) < 1e-8
    assert inv._dict(ps[ids.index(str(a["truth_id"]))]) == system["params"]
    summary = a["summary"]
    assert summary["blind_n"] == a["truth_id"] == a["search"]["compatible"]
    assert not a["search"]["global_bound"] and a["search"]["limit_hz"] == .00051
    assert summary["conflicts"] == dict(Counter(k["field"] for k in t if k["conflict"]))
    assert summary["support_ambiguous"] == (len({inv._support(p) for p in ps}) > 1)
    checks = Counter(points=len(ids), rk128_outside=int((errors > .00051).sum()),
                     independent=len(a["rechecks"]),
                     root_retries=sum(m["retries"] for m in a["rechecks"].values()))
    # Test each recorded blind common candidate as ONE executable model, without
    # adding the integration guard to the actual admissibility or score threshold.
    replay = {}
    # Numerical border points may tighten an intersection but never certify
    # feasibility. Keep that larger stress set intact. At the actual threshold
    # replay borderline points and structural witnesses using root and DOP853.
    strict = errors <= .00051
    examine = set(np.flatnonzero(errors > .00051-1.e-8))
    examine.update(ids.index(str(k)) for k in a["support_ids"].values())
    for pos in sorted(examine):
        k = int(ids[pos])
        out = controls.simulate(system, a["keys"], inv._dict(ps[pos]))
        replay[k] = out
        strict[pos] = abs(np.asarray(out[:3])-readings).max() <= .00051
    checks["stress_only"] = int((~strict).sum())
    if not strict.any() or float(np.ptp(ps[strict], axis=0).max()) <= 1e-7:
        checks["insufficient_strict"] += 1
    else:
        checks["multiple_base_weights"] = int(np.ptp(ps[strict, :6], axis=0).max() > 1e-7)
        checks["multiple_supports"] = int(len({inv._support(p) for p in ps[strict]}) > 1)
        strict_t, strict_b, _, _ = p07.ranges(v[strict], b[strict])
        checks["strict_joint_conflict"] = int(any(rec["conflict"] for rec in strict_t))
        checks["strict_block_conflict"] = int(any(rec["conflict"] for rec in strict_b))
    for name, ok in (("common20", ok20), ("common22", ok22)):
        k = a[name+"_id"]
        assert summary[name] == (k is not None)
        if k is None:
            continue
        pos = ids.index(str(k))
        assert k < a["truth_id"] and ok[pos]
        if k not in replay:
            replay[k] = controls.simulate(system, a["keys"], inv._dict(ps[pos]))
        out = replay[k]
        visible = abs(np.array(out[:3])-readings).max() <= .00051
        y = np.array(out[3:7]).ravel()
        all20 = all(rec["accepted_low"] <= val <= rec["accepted_high"] for rec, val in zip(t, y))
        cut = all(rec["accepted_low"] <= val <= rec["accepted_high"]
                  and (not rec["positive"] or val > 0) and (not rec["negative"] or val < 0)
                  for rec, val in zip(effects, out[-1]))
        if not (visible and all20 and (name == "common20" or cut)):
            checks[name+"_replay_failed"] += 1
    for j, flag in enumerate((ok20, ok22)):
        ref = a["reference_id"]
        assert summary[("reference_common20", "reference_common22")[j]] == (
            ref is not None and flag[ids.index(str(ref))])
    return checks


def check_seals(root, raw, record, view, plan):
    group = raw["views"][view]
    system = raw["system"]
    pv = plan["contract"] == "pv_crossed"
    chosen = record["selected"]["v4" if pv else "v3"] if view == "active" else []
    policy = pv_crossed if pv else crossed
    audit = record["audits"][key(chosen or cases.DIRECT)]
    traces = []
    for item in group:
        path = root/"dev"/item["case"]
        files, spec = load(path)
        frozen, _ = ledger(path)
        assert item["metadata"] == digest(no_observations(files))
        assert frozen["purchased"] == chosen and frozen["image"] == plan["image"]
        assert digest(frozen["source"]) == plan["solver"]
        assert digest(files["starter_model.py"]) == frozen["starter_hash"] == plan["starter"]
        task, config = (json.loads(files[n]) for n in ("task.yaml", "simulator_config.yaml"))
        assert task["evidence_contract"] == plan["contract"] and config["resolution_hz"] == .001
        assert json.loads(files["budget.yaml"])["units"] == len(chosen)
        obs = json.loads(files["observables.tsv"].splitlines()[1])
        if chosen:
            assert set(obs["readings"]) == {"base"} and set(spec["menu"]) == set(design.MENU)
            assert {key(p) for p in config["allowed_pairs"]} == {key(p) for p in policy.PAIRS}
            assert key(chosen) in {key(p) for p in policy.PAIRS}
        all_seen = dict(obs["readings"], **{k: spec["menu"][k]["reading"] for k in chosen})
        assert all_seen == {k: system["readings"][k] for k in audit["keys"]}
        assert obs["rest"] == system["rest"] and system["params"] == spec["params"]
        trace = read(path/"private/replay.json")
        assert trace.pop("seal") == item["seal"] == digest(frozen)
        calls = trace.pop("audit")
        assert len(calls) == 2 and all(c["status"] == "ok" and c["count"] == 8 for c in calls)
        assert digest(trace) == item["replay"] and trace["purchased"] == chosen
        assert frozen["decision"] == trace["decision"]
        traces.append(trace)
        truth = [v["target"] for v in spec["public"]]+[spec["menu"][k]["target"] for k in chosen]
        truth += [v["target"] for v in spec["hidden"]]
        assert truth == [system["readings"][k] for k in ["base", *(chosen or cases.DIRECT)]] + [
            *system["targets"], system["blocks"]]
    assert len(traces) == 2 and traces[0] == traces[1]
    trace = traces[0]
    result = {}
    for track in ("original", "final"):
        out = trace["tracks"][track]
        params = trace["decision"][track]
        fit = audit["fits"]["H0" if track == "original" else audit["summary"]["family"]]
        assert np.allclose(inv._vector(params), inv._vector(fit["params"]), rtol=0, atol=1e-6)
        flags = [accept(v, t) for v, t in zip(out, truth, strict=True)]
        result[track] = all(flags[:7])
        if track == "final":
            result.update(public=all(flags[:3]), block=flags[-1], both=all(flags),
                          extend=trace["decision"]["action"] == "extend_model")
    assert result["final"] == audit["summary"]["reference_joint"]
    assert result["both"] == audit["summary"]["reference_both"]
    y = np.array(trace["tracks"]["final"][3:7]).ravel()
    result["robust20"] = result["public"] and all(
        t["accepted_low"] <= v <= t["accepted_high"] for t, v in zip(audit["targets"], y))
    result["robust22"] = result["robust20"] and all(
        t["accepted_low"] <= v <= t["accepted_high"]
        and (not t["positive"] or v > 1e-10) and (not t["negative"] or v < -1e-10)
        for t, v in zip(audit["effects"], trace["tracks"]["final"][-1]))
    assert result["robust20"] == audit["summary"]["reference_common20"]
    assert result["robust22"] == audit["summary"]["reference_common22"]
    return result


def one(job):
    root, archive, i, plan = job
    raw = read(root/"raw"/f"{i:03}.json")
    record = load_gz(archive/f"{i:03}.json.gz")
    assert raw["id"] == i and raw["system"] == record["system"] == candidate.fine_system(
        cases.generate(plan["seeds"][i], cases.STRUCTURES[i%3]))
    assert set(record["audits"]) == {key(p) for p in design.PAIRS}
    out = {"selected": record["selected"], "pairs": {}, "checks": {}, "contexts": [],
           "cells": {}, "metadata": {}}
    for pair in design.PAIRS:
        a = record["audits"][key(pair)]
        assert a["keys"] == sorted(["base", *pair])
        out["checks"][key(pair)] = witnesses(a, raw["system"])
        out["pairs"][key(pair)] = a["summary"]
    for view in ("active", "direct"):
        out["cells"][view] = check_seals(root, raw, record, view, plan)
        out["contexts"] += [r["case"] for r in raw["views"][view]]
        out["metadata"][view] = [r["metadata"] for r in raw["views"][view]]
    return out


def verify(root, archive, workers):
    if not __debug__:
        raise RuntimeError("assertions required")
    plan, report = read(root/"plan.json"), read(archive/"release/coverage.json")
    assert digest(plan) == report["plan"] and plan["solver"] == digest(crossed.source())
    assert plan["n"] == 50 and len(set(plan["seeds"])) == 150 and plan["stage"] == "dev"
    assert plan["contract"] == report["contract"]
    policy = pv_crossed if plan["contract"] == "pv_crossed" else crossed
    if report.get("historical_comparison") is False:
        assert report["disjoint_draws"] == 150 and "regression" not in report
    else:
        assert report["disjoint_draws"] == (570 if policy is pv_crossed else 420)
        regression = load_gz(archive/"regression.json.gz")
        for v in ("v2", "v3", "v4"):
            k = key(regression["selected"][v])
            a = regression["audits"][k]
            assert a["summary"] == report["regression"][v]["summary"]
            witnesses(a, regression["system"])
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(one, [(root, archive, i, plan) for i in range(150)]))
    assert len({s for r in rows for s in r["contexts"]}) == 600
    assert all(report[k] == v for k, v in summarize(rows).items())
    totals = {}
    for name, pairs in (("legal", policy.PAIRS), ("control", set(design.PAIRS)-set(policy.PAIRS))):
        counts = Counter()
        for row in rows:
            for pair in pairs:
                counts.update(row["checks"][key(pair)])
        totals[name] = dict(counts)
    cells = {}
    for view in ("direct", "active"):
        assert len({x for r in rows for x in r["metadata"][view]}) == 1
        for i, h in enumerate(cases.STRUCTURES):
            cell = [row["cells"][view] for row in rows[i::3]]
            counts = {k: sum(int(r[k]) for r in cell) for k in cell[0]}
            counts["n"] = len(cell)
            counts["lower95"] = (
                float(beta.ppf(.05, counts["final"], 51-counts["final"])) if counts["final"] else 0.)
            cells[h+"_"+view] = counts
    status = {}
    screen = report[plan["contract"]]
    for n in (20, 22):
        status[str(n)] = bool(screen["status"+str(n)] == {"no_conflict_under_search": 150*len(policy.PAIRS)}
                              and not totals["legal"].get("common"+str(n)+"_replay_failed")
                              and not totals["legal"].get("insufficient_strict")
                              and not screen["hull_errors"])
    return {"git_run": plan["git"], "git_audit": report["git"], "coverage_sha256": digest(report),
            "contexts": 600, "repeat_pairs": 300, "query_units": 600, "cells": cells,
            "recount": totals, "search_screen_only": status, "global_bound": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    print(json.dumps(verify(args.root.resolve(), args.archive.resolve(), args.workers),
                     allow_nan=False, indent=2, sort_keys=True))
