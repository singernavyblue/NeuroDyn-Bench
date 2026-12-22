"""Fresh Stage 5 certification of ND01 and ND09 using the locked Stage 3 judges."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import sqlite3

import numpy as np
from scipy.stats import binomtest

from ..stage2.bundle import digest, load
from ..stage2.sandbox import image_id
from ..stage3 import nd09, pipeline
from ..stage3.report import summary
from ..stage3.tasks import STRUCTURES, TEMPLATES, evaluate, grade, public_source, trusted


N = pipeline.PLAN["cert_n"]
CAPS = {"ND01": N, "ND09": N + 20}
TIERS = ("tier1", "tier2", "tier3")
WRONG = {"ND01": ("sign", "swap", "units", "euler"), "ND09": ("confused",)}
SCOPE = {"ND01": "transient accuracy and step convergence for the specified ODE",
         "ND09": "interval localization on the specified stationary branch"}


def _paired(pairs):
    """Bound P(left only) - P(right only) jointly, including zero discordances."""
    n = len(pairs)
    left = sum(bool(a and not b) for a, b in pairs)
    right = sum(bool(b and not a) for a, b in pairs)
    # Two 97.5% exact marginal intervals give at least 95% coverage per contrast.
    a, b = [binomtest(k, n).proportion_ci(.975, method="exact") for k in (left, right)]
    return {"n": n, "left_only": left, "right_only": right, "delta": (left-right)/n,
            "ci95": [float(a.low-b.high), float(a.high-b.low)]}


def _contrasts(task, rows):
    def both(row, method):
        return all(rep[method]["passed"] for rep in row["repeats"])

    comparisons = {
        "tier3_minus_" + method: _paired([(both(r, "tier3"), both(r, method)) for r in rows])
        for method in WRONG[task]
    }
    if task == "ND01":
        def swap(row, condition):
            return all(rep["swap"]["by_tau"][condition] for rep in row["repeats"])
        comparisons["swap_equal_minus_unequal"] = _paired(
            [(swap(r, "equal"), swap(r, "unequal")) for r in rows])
    else:
        for a, b in (("analytic", "continuation"), ("bisection", "grid")):
            comparisons[a + "_minus_" + b] = _paired(
                [(r["methods"][a]["passed"], r["methods"][b]["passed"]) for r in rows])
        comparisons["tier3_minus_bisection"] = _paired(
            [(both(r, "tier3"), r["methods"]["bisection"]["passed"]) for r in rows])
    return comparisons


def _report(task, rows, rejects, metadata, isolation):
    if len(rows) != N or len(rejects) + N > CAPS[task]:
        raise ValueError("unexpected forward sample size")
    expected = set(TIERS + WRONG[task])
    if any(set(rep) != expected for row in rows for rep in row["repeats"]):
        raise ValueError("incomplete forward controls")
    result = summary(task, rows, rejects, metadata, isolation)
    controls = result["controls"]
    controls["paired_differences"] = _contrasts(task, rows)
    controls["paired_rule"] = (
        "Both repeats must pass for each system, scan controls use the first audit. "
        "Per-contrast 95% Bonferroni bounds on two exact discordance probabilities.")
    controls["ledger_ok"] = sum(r["ledger_ok"] for r in rows)
    controls["same_image_preflight"] = isolation
    result["tiers"] = {k: controls["methods"][k]["both"] for k in TIERS}
    easy = task == "ND01" or any(
        controls["method_comparison"][m]["accepted"]["k"] >= pipeline.PLAN["minimum_tier3"]
        for m in ("bisection", "grid"))
    result["difficulty"] = ("D1" if easy else "D2") if result["passed"] else "ungraded"
    return result


def _archive(out, result, preflight, *, verify=False):
    task, controls = result["template"], result["controls"]
    audit = {
        "template": task, "scope": SCOPE[task],
        "prediction": "no_conflict_under_search" if result["gates"]["D"] else "insufficient_evidence",
        "mechanism": "insufficient_evidence", "parameters": "insufficient_evidence",
        "evidence": ("DOP853 vs scalar RK4" if task == "ND01" else
                     "Analytic vs continuation, conditional on reference agreement. "
                     "Narrow regions can remain undetected."),
        "max_disagreement_hz": controls["max_crosscheck_hz"],
        "quarantined": controls["rejections"], "gate_D": result["gates"]["D"],
    }
    record = {
        **{k: v for k, v in result.items() if k != "controls"},
        "stage": 5, "split": "cert", "status": "pilot",
        "version": preflight["base_commit"], "batch_manifest": "manifest.json",
        "image": preflight["image"], "solver": digest(public_source(task)),
        "sample": "Independent equiprobable H0/HP/HE, docs/f3_stage3.md sampling and exclusion rules",
        "attempted": controls["attempted"], "retained": N, "repeats": 2,
        "scored": [SCOPE[task]] if result["passed"] else [],
        "not_scored": ["inverse recovery", "specific method attribution", "LLM ability"],
        "statistical_unit": "one system, success on both repeats, wrong acceptance on either",
        "intervals": "one-sided exact binomial 95% limits",
        "repeat_identical": controls["tier3_repeat_identical"],
        "wrong_accepts": {m: controls["methods"][m]["either"] for m in WRONG[task]},
        "controls": "control_experiments.json", "audit": "identifiability_audit.json",
        "counterexamples": "Retain private draws and quarantine by version. Re-freeze and use fresh cert after revisions.",
    }
    files = {"identifiability_audit.json": audit, "control_experiments.json": controls,
             "certification_record.yaml": record}
    for name, data in files.items():
        if verify:
            if digest(pipeline.read(out / name)) != digest(data):
                raise ValueError(f"{task} record mismatch: {name}")
        else:
            pipeline.write(out / name, data)
    return {name: digest(data) for name, data in files.items()}


def _inputs(root, seeds):
    stream = [s for task in TEMPLATES for s in seeds[task]]
    if (any(len(seeds[k]) != CAPS[k] for k in TEMPLATES)
            or any(type(s) is not int or s < 0 for s in stream) or len(set(stream)) != len(stream)):
        raise ValueError("invalid forward seed streams")
    preflight = pipeline.read(root.parent / "preflight.json")
    if preflight["passed"] is not True or not preflight["base_commit"]:
        raise ValueError("same-image preflight required")
    return preflight


def run(root, seeds, workers):
    """Called once by the coordinator with B/cert and two precommitted seed streams."""
    preflight = _inputs(root, seeds)
    image = image_id()
    if preflight["image"] != image:
        raise ValueError("same-image preflight required")
    for task in TEMPLATES:
        (root / "private" / task).mkdir(mode=0o700, parents=True)
        (root / "release" / task).mkdir(parents=True)
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for task in TEMPLATES:
            paths, rejects = pipeline.draw(pool, root / "private" / task, "cert", task, seeds[task], N)
            metadata = pipeline.metadata(paths)
            print(f"{task} retained {len(paths)}/{len(paths)+len(rejects)}", flush=True)
            rows = []
            for row in pool.map(evaluate, [(path, task, image) for path in paths]):
                rows.append(row)
                if len(rows) % 10 == 0:
                    print(f"{task} scored twice {len(rows)}/{N}", flush=True)
            result = _report(task, rows, rejects, metadata, preflight["passed"])
            result["records"] = _archive(root / "release" / task, result, preflight)
            results[task] = result
            print(task, result["gates"], flush=True)
    return results


def _check_scan(seed, structure, scan):
    rng = np.random.default_rng(seed)
    if str(rng.choice(STRUCTURES)) != structure or nd09.make_scan(rng, structure) != scan:
        raise ValueError("scan does not match seed")


def _recount(path, task, seed, image):
    files, spec = load(path)
    if task == "ND01":
        if spec["seed"] != seed:
            raise ValueError("trajectory seed mismatch")
    else:
        _check_scan(seed, spec["structure"], spec["hidden"][0]["input"]["scan"])
    private = path / "private"
    uri = (private / "audit.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        (identity, submission), = db.execute("SELECT identity, submission FROM fixed")
        events = db.execute("SELECT result, charged, detail FROM events ORDER BY seq").fetchall()
    source = public_source(task)
    frozen = {"image": image, "source": source, "decision": None,
              "starter_hash": digest(files["starter_model.py"]), "purchased": []}
    if (identity != digest([path.name, files, spec]) or json.loads(submission) != frozen
            or [e[0] for e in events] != ["started", "frozen", "solve", "stage3_replay", "stage3_replay"]
            or any(e[1] for e in events)):
        raise ValueError("forward ledger mismatch")
    start, locked, solve, *replays = [json.loads(e[2]) for e in events]
    if start != digest(source) or locked != digest(frozen) or solve["image"] != image:
        raise ValueError("forward source or freeze mismatch")
    budget = json.loads(files["budget.yaml"])
    for i, calls in enumerate([solve["calls"], *replays]):
        call, = calls
        count = len(spec["public"]) if not i else len(spec["hidden"])
        if i and task == "ND01":
            count += len(spec["public"])
        if (call["entry"] != spec["entry"] or call["count"] != count or call["status"] != "ok"
                or not 0 <= call["seconds"] <= budget["replay_s" if i else "solve_s"]):
            raise ValueError("forward execution contract mismatch")
    outputs = [pipeline.read(private / f"outputs-{i}.json") for i in range(2)]
    row = {"structure": spec["structure"], "ledger_ok": True,
           "stable": digest(outputs[0]) == digest(outputs[1]),
           "replay_seconds": [c[0]["seconds"] for c in replays],
           "repeats": [{**trusted(spec, i), "tier3": grade(spec, values)}
                       for i, values in enumerate(outputs)]}
    if task == "ND01":
        row["verification"] = spec["verification"]
    else:
        row.update(methods=spec["audit"]["methods"], gap=spec["audit"]["max_gap"],
                   counts={k: len(v) for k, v in spec["hidden"][0]["target"].items()})
    if digest(row) != digest(pipeline.read(private / "metrics.json")):
        raise ValueError("forward regrade mismatch")
    return row


def verify(root, seeds):
    """Read-only recount of the committed draw prefix, ledger and both saved replays."""
    preflight = _inputs(root, seeds)
    results = {}
    for task in TEMPLATES:
        base = root / "private" / task
        draws = pipeline.read(base / "draws.json")
        cases = base / "tasks" / "cert"
        retained = [d for d in draws if d["case"] is not None]
        rejected = [i for i, d in enumerate(draws) if d["case"] is None]
        if ([d["seed"] for d in draws] != seeds[task][:len(draws)]
                or len(retained) != N or draws[-1]["case"] is None
                or {d["case"] for d in retained} != {p.name for p in cases.iterdir()}
                or {p.name for p in base.glob("quarantine-*.json")}
                != {f"quarantine-{i}.json" for i in rejected}):
            raise ValueError("forward draw log mismatch")
        rejects = []
        for i in rejected:
            record = pipeline.read(base / f"quarantine-{i}.json")
            _check_scan(draws[i]["seed"], record["structure"], record["scan"])
            if record["audit"]["accepted"] or not record["audit"]["reason"]:
                raise ValueError("unexpected quarantine")
            rejects.append(record["audit"]["reason"])
        paths = [cases / d["case"] for d in retained]
        rows = [_recount(p, task, d["seed"], preflight["image"]) for p, d in zip(paths, retained)]
        result = _report(task, rows, rejects, pipeline.metadata(paths), preflight["passed"])
        result["records"] = _archive(root / "release" / task, result, preflight, verify=True)
        results[task] = result
    return results
