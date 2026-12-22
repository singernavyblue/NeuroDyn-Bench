"""Aggregate frozen outputs by independent system. Reject any unbound scores."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import sqlite3

from . import measurement
from ..stage2.bundle import digest, load
from ..stage3.pipeline import metadata, read, write
from ..stage3.report import rate
from ..stage4 import cases
from . import controls, forward, paired, receipts, science


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def check_design(root, system, rows):
    require(set(rows) == set(controls.ARMS), "missing arm")
    for arm, row in rows.items():
        path = root/"design"/"cert"/row["case"]
        files, spec = load(path)
        allowed = receipts._check_inputs(files, spec, system, True)
        uri = (path/"private"/"audit.sqlite").as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            (identity, payload), = db.execute("SELECT identity,submission FROM fixed")
            events = db.execute("SELECT result,charged,protocol,detail FROM events ORDER BY seq").fetchall()
        f = json.loads(payload)
        bought = row["protocols"]
        expected = [("charged", 1, p, None) for p in bought] + [("frozen", 0, "", digest(f))]
        require(identity == digest([path.name, files, spec]) and digest(f) == row["seal"]
                and f["arm"] == arm and f["purchased"] == bought
                and [(r, c, p, json.loads(d)) for r, c, p, d in events] == expected
                and (not bought if arm == "none" else frozenset(bought) in allowed),
                "unverified design ledger")
        visible = {k: system["readings"][k] for k in ("base", *bought)}
        score = controls._score(system["rest"], visible, system["targets"], f["params"])
        require(all(row[k] == v for k, v in score.items()), "design score mismatch")


def verify_one(job):
    private, i, seed, image, recount = job
    raw, control, audit = [read(private/s/f"{i:03}.json") for s in ("solve","compare","audit")]
    h = cases.STRUCTURES[i % 3]
    system = raw["system"]
    require(system == measurement.fine_system(cases.generate(seed, h))
            and all(r["identity"] == digest(system) for r in (raw, control, audit)),
            "unmatched system")
    if h == "H0":
        check_design(private, system, control["ND22"])
    if recount:
        # Rebuild the blind candidate pools, extrema and independent replays.
        require(digest(science.audit(system)) == digest(audit["evidence"]), "blind audit mismatch")
    views = {}
    for view in paired.VIEWS:
        active = view == "active"
        pair = raw["views"][view]
        trials = control["views"][view]
        require(len(pair) == len(trials) == 2, "missing repeat")
        for item, trial in zip(pair, trials):
            path = private/"paired"/"cert"/item["case"]
            keys, t = receipts.verify(path, system, active, image)
            require(item["replay"] == digest(t) and
                    item["seal"] == read(path/"private"/"replay.json")["seal"], "trace mismatch")
            require(paired.independent(system, keys) == trial["checks"], "Tier 1 mismatch")
            if recount:
                require(paired.tier_record(system, keys, t) == trial, "control mismatch")
            for track, arm in (("original","refit"), ("final","unified")):
                data = {k:system["readings"][k] for k in keys}
                scores = controls._score(system["rest"], data, system["targets"],
                                         t["decision"][track], t["tracks"][track])
                require(all(trial["arms"][arm][k] == v for k, v in scores.items()), "wrong grade")
        physical = ",".join(sorted(keys[1:]))
        views[view] = dict(trials=trials, stable=trials[0] == trials[1] and
                           pair[0]["replay"] == pair[1]["replay"],
                           pair=physical, paths=[r["case"] for r in pair])
    # Only aggregate fields are needed after the independent replay.
    columns = ("summary","pass20","verification","mechanism","parameters_status","prediction_status")
    evidence = {k:{col:a[col] for col in columns} for k,a in audit["evidence"].items()}
    return dict(h=h, views=views, evidence=evidence, design=control.get("ND22"),
                system=digest(system), evidence_digest=digest([raw, control, audit]))


def cell(rows, view, arm):
    data = [r["views"][view] for r in rows]
    n = len(data)
    require(n == 50, "incomplete stratum")
    def tally(group, key, combine=all):
        return rate(sum(combine(t[group][key]["functional"] for t in d["trials"]) for d in data), n)
    tiers = {"tier1": tally("checks","tier1"), "tier2": tally("arms","oracle"),
             "tier3": tally("arms",arm)}
    errors = {k:tally("checks",k,any) for k in ("reversed_PV","tau_seconds")}
    probes = [r["evidence"][d["pair"]] for r,d in zip(rows,data)]
    return dict(tiers=tiers, wrong_accepts=errors,
                repeat_identical=rate(sum(d["stable"] for d in data), n),
                observed_pairs=dict(Counter(d["pair"] for d in data)),
                selected_common20=sum(p["summary"]["reference_common20"] for p in probes),
                common20=sum(p["pass20"] for p in probes),
                public=rate(sum(all(t["arms"][arm]["public"] for t in d["trials"]) for d in data), n),
                hidden=rate(sum(all(t["arms"][arm]["hidden"] for t in d["trials"]) for d in data), n))


def verdict(cells, meta, audit):
    return dict(A=all(m["passed"] for m in meta.values()),
                B=all(e["k"] == 0 for c in cells.values() for e in c["wrong_accepts"].values()),
                C=all(c["tiers"]["tier1"]["k"] >= 48 and c["tiers"]["tier3"]["k"] >= 45
                      and c["tiers"]["tier3"]["lower95"] > .8 for c in cells.values()),
                D=audit["passed"], E=all(c["repeat_identical"]["k"] == 50 for c in cells.values()))


def record(task, manifest, rows, meta):
    original = task == "ND22"
    groups = ("H0",) if original else cases.STRUCTURES
    scope = [dict(r, evidence={k:dict(v) for k,v in r["evidence"].items()})
             for r in rows if r["h"] in groups]
    by_h = {h:[r for r in scope if r["h"] == h] for h in groups}
    if original:
        for r in scope:
            for e in r["evidence"].values():
                if not e["verification"]["original20"]:
                    e["pass20"] = False
                    if e["prediction_status"] == science.OK:
                        e["prediction_status"] = science.UNKNOWN
    audit = science.summary([r["evidence"] for r in scope])
    a = audit["all_pairs"]
    def level(key):
        return science.CONFLICT if a[key].get(science.CONFLICT) else science.UNKNOWN
    audit.update(template=task, prediction=science.OK if audit["passed"] else level("prediction_status"),
                 mechanism=level("mechanism"), parameters=level("parameters_status"),
                 limits="Finite multistart and nonlinear recheck, not a global proof",
                 requirement="One blind executable fit covers all 20 intervals jointly in every legal pair",
                 evidence="docs/f3_p07.md + docs/f3_stage5.md, private witnesses retained by batch")
    arm = "refit" if original else "unified"
    cells, diagnostics = {}, {}
    for h, subset in by_h.items():
        for view in paired.VIEWS:
            name = f"{h}_{view}"
            cells[name] = cell(subset, view, arm)
            diagnostics[name] = controls.summarize28(
                [r["views"][view]["trials"][0]["arms"] for r in subset])
    gates = verdict(cells, meta, audit)
    passed = all(gates.values())
    comparisons = dict(metadata=meta, by_stratum=diagnostics, free_baseline="diagnostic only",
                       statistics="paired by system, 10000 bootstrap resamples, descriptive")
    if original:
        comparisons["design"] = controls.summarize22([r["design"] for r in scope])
        easy = comparisons["design"]["arms"]["fixed"]["functional"] >= 45
    else:
        easy = any(all(d[k]["functional"] >= 45 for d in diagnostics.values())
                   for k in ("refit","always_pv","both","sign"))
    cfg = manifest["configuration"]
    rec = dict(template=task, batch=manifest["batch"], stage=5, split="cert",
               git=cfg["git"], image=cfg["image"], manifest=digest(manifest), solver=cfg["tier3"][task],
               scope="20 joint predictions and all obtained readings", track=arm,
               n_independent=len(scope), shared="H0 also used by the other inverse template",
               sample="Independent matched systems in fixed order per docs/f3_stage5.md",
               repeats=2, success="both repeats per system, exact one-sided 95% binomial limits",
               severe="acceptance on either repeat", tiers="independent true simulator, hinted fit, blind export",
               strata=cells, gates=gates, passed=passed, excluded=cfg["plan"]["excluded"],
               difficulty=("D1" if easy else "D2") if passed else "ungraded",
               controls="control_experiments.json", audit="identifiability_audit.json",
               failure="retain private evidence, stop, revise on dev and recertify on fresh systems")
    return {"identifiability_audit.json":audit, "control_experiments.json":comparisons,
            "certification_record.yaml":rec}


def summarize(root, manifest, streams, workers, recount):
    private, out = root/"private", root/"release"
    results = forward.verify(root, streams)
    jobs = [(private,i,s,manifest["configuration"]["image"],recount)
            for i,s in enumerate(streams["paired"])]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(verify_one, jobs))
    require(len({r["system"] for r in rows}) == 150, "duplicate system")
    paths = private/"paired"/"cert"
    ids = {p for r in rows for v in paired.VIEWS for p in r["views"][v]["paths"]}
    designs = {a["case"] for r in rows if r["design"] for a in r["design"].values()}
    require(len(ids) == 600 and ids == {p.name for p in paths.iterdir()} and
            len(designs) == 350 and designs == {p.name for p in (private/"design"/"cert").iterdir()},
            "unexpected or missing runs")
    meta = {f"{v}_{i+1}":metadata([paths/r["views"][v]["paths"][i] for r in rows])
            for v in paired.VIEWS for i in range(2)}
    for task in ("ND22","ND28"):
        files = record(task, manifest, rows, meta)
        results[task] = dict(files["certification_record.yaml"],
                             records={name:digest(value) for name,value in files.items()})
        if not recount:
            (out/task).mkdir()
        for name, value in files.items():
            if recount:
                require(digest(read(out/task/name)) == digest(value), f"altered {task}/{name}")
            else:
                write(out/task/name, value)
    summary = dict(batch=manifest["batch"], manifest=digest(manifest), draw=digest(read(out/"draw.json")),
                   passed=all(r["passed"] for r in results.values()), independent_systems=250,
                   paired_private=digest([r["evidence_digest"] for r in rows]),
                   templates={k:{f:r[f] for f in ("gates","passed","difficulty","records")}
                              for k,r in results.items()})
    if recount:
        require(read(out/"summary.json") == summary, "altered summary")
    else:
        write(out/"summary.json", summary)
    return summary
