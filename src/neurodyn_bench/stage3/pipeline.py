"""Run development and frozen first certification, with independent fresh PRNG streams."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import secrets
import subprocess

import numpy as np
import scipy

from ..stage2.bundle import load, digest, no_observations, swap, budget
from ..stage2.sandbox import image_id
from . import nd09
from .report import summary
from .tasks import TEMPLATES, evaluate, generate, public_source

PLAN = {"stage": 3, "dev_n": 8, "cert_n": 50, "repeats": 2,
        "minimum_tier3": 45, "minimum_tier1": 48, "wrong_accepts": 0,
        "sample": "Independent PCG64 streams, equal structure probabilities per card",
        "replacement": "ND09 reference disagreement only, before submission, at most 20 extras",
        "budget": [budget(k, False) for k in ("simulate", "analyze")],
        "alpha_one_sided": .05, "threads_per_worker": 1}


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")


def read(path):
    return json.loads(path.read_text())


def stamp():
    return datetime.now(timezone.utc).isoformat()


def snapshot():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("clean committed tree required")
    threads = {name: os.getenv(name) for name in
               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    if set(threads.values()) != {"1"}:
        raise ValueError("set all three thread counts to 1")
    return {"plan": PLAN, "git": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"),
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "image": image_id(), "threads": threads,
            "lock": digest(Path("uv.lock").read_text()),
            "tier3": {k: digest(public_source(k)) for k in TEMPLATES},
            "cards": {k: digest(Path(f"docs/task_cards/{k}.md").read_text()) for k in TEMPLATES}}


def metadata(paths):
    views = [load(p)[0] for p in paths]
    stripped = {digest(no_observations(f)) for f in views}
    distinct = {digest(v) for v in views}
    paired = sum(swap(x, y) == (y, x) and x != y for x, y in zip(views[::2], views[1::2]))
    return {"metadata_patterns": len(stripped), "distinct_inputs": len(distinct),
            "pair_exchanges": paired, "passed": (paired == len(paths)//2 and
             len(stripped) == 1 and len(distinct) == len(paths) == len(set(paths)))}


def stress():
    checks = {}
    for key, scan in nd09.stress_cases().items():
        expected, audit = nd09.certify(scan)
        if not audit["accepted"]:
            raise ArithmeticError(f"development example unresolved: {key}")
        labels = {k: len(v) for k, v in expected.items()}
        narrowest = min(b-a for intervals in expected.values() for a, b in intervals)
        if not {"no_crossing": labels["som_paradox"] == 0,
                "single": labels["unstable"] == 1 and expected["unstable"][0][1] == 10,
                "multiple": max(labels.values()) >= 2,
                "narrow": narrowest < .02}[key]:
            raise ValueError("stress case did not show registered phenomenon")
        checks[key] = {"counts": labels, "min_width_hz": narrowest,
                       "reference_gap_hz": audit["max_gap"], "methods": audit["methods"],
                       "confusion_rejected": not nd09.grade(audit["outputs"]["confused"], expected)["passed"],
                       "solver_passed": nd09.grade(audit["outputs"]["tier3"], expected)["passed"]}
        if not checks[key]["confusion_rejected"] or not checks[key]["solver_passed"]:
            raise ArithmeticError(f"development control failed: {key}")
    return checks


def draw(pool, directory, split, task, seeds, n):
    paths, log, rejected = [], [], []
    while len(paths) < n:
        pending = seeds[len(log):len(log)+n-len(paths)]
        if not pending:
            raise RuntimeError("draw cap reached: stop, do not resample")
        jobs = [(directory / "tasks", split, task, seed) for seed in pending]
        for seed, (path, excluded) in zip(pending, pool.map(generate, jobs)):
            if excluded is not None:
                reason = excluded["audit"]["reason"]
                rejected.append(reason)
                write(directory / f"quarantine-{len(log)}.json", excluded)
            else:
                paths.append(path)
            log.append({"seed": seed, "case": path.name if path else None})
    write(directory / "draws.json", log)
    return paths, rejected


def run_card(pool, root, split, task, seeds, n, manifest):
    directory = root / split / "private" / task
    directory.mkdir(mode=0o700)
    paths, rejects = draw(pool, directory, split, task, seeds, n)
    anonymity = metadata(paths)
    print(f"{task} {split}: retained {len(paths)}/{len(paths)+len(rejects)}", flush=True)
    rows = []
    jobs = [(path, task, manifest["image"]) for path in paths]
    for row in pool.map(evaluate, jobs):
        rows.append(row)
        if len(rows) % 10 == 0 or len(rows) == n:
            print(f"{task}: {len(rows)}/{n} systems scored twice", flush=True)
    result = summary(task, rows, rejects, anonymity, True)
    result["split"] = split
    result["configuration"] = digest(manifest)
    out = root / split / "release" / task
    out.mkdir()
    write(out / "control_experiments.json", result["controls"])
    write(out / "identifiability_audit.json", {
        "template": task, "scope": "forward calculation on specified inputs",
        "inverse_identification": "not claimed",
        "evidence": "numerical cross-checks on retained systems, not a global proof",
        "max_disagreement_hz": result["controls"]["max_crosscheck_hz"],
        "gate_D": result["gates"]["D"], "quarantined": len(rejects)})
    write(out / "certification_record.yaml", {
        **{k: v for k, v in result.items() if k != "controls"},
        "version": manifest["git"], "solver": manifest["tier3"][task],
        "stage": "Stage 3, first pilot" if split == "cert" else "development only",
        "not_scored": ["inverse recovery", "specific method attribution", "LLM ability"],
        "statistical_unit": "one independent matched system; both repeats must pass",
        "intervals": "one-sided exact binomial 95% limits",
        "sample": result["controls"]["attempted"], "retained": n,
        "methods": result["controls"]["methods"], "repeat_identical": result["controls"]["tier3_repeat_identical"],
        "controls": "control_experiments.json", "audit": "identifiability_audit.json"})
    print(task, result["gates"], flush=True)
    return result


def preflight(root, manifest):
    check = read(root / "preflight.json")
    required = {"ledger_contract_and_anonymity", "isolation", "timeout", "abnormal_exit",
                "malformed", "output_limit", "simulate_direct", "analyze_direct",
                "predict_direct", "predict_active", "live_overspend"}
    if not (check["passed"] and check["image"] == manifest["image"]
            and check["base_commit"] == manifest["git"] and set(check["checks"]) == required
            and all(x["passed"] for x in check["checks"].values())):
        raise ValueError("same-build isolation checks required")
    return digest(check)


def freeze(root):
    dev = read(root / "dev" / "release" / "summary.json")
    manifest = snapshot()
    if (not dev["passed"] or dev["manifest"] != manifest or dev["split"] != "dev"
            or preflight(root, manifest) != dev["preflight"]):
        raise ValueError("fresh development gate required")
    write(root / "freeze.json", {"timestamp": stamp(), "manifest": manifest,
                                 "dev": digest(dev), "preflight": dev["preflight"]})


def run(root, split, workers):
    if split not in {"dev", "cert"}:
        raise ValueError("no test generation in Stage 3")
    manifest = snapshot()
    verified = preflight(root, manifest)
    freeze_hash = None
    if split == "cert":
        frozen = read(root / "freeze.json")
        if (manifest != frozen["manifest"] or frozen["preflight"] != verified or
                frozen["dev"] != digest(read(root / "dev" / "release" / "summary.json"))):
            raise ValueError("frozen inputs changed")
        freeze_hash = digest(frozen)
    run_dir = root / split
    run_dir.mkdir(mode=0o700)  # Never overwrite a failed run or redraw in the same slot.
    (run_dir / "private").mkdir(mode=0o700)
    (run_dir / "release").mkdir()
    n = PLAN[f"{split}_n"]
    # Draw only after configuration and release conditions are checked. Raw
    # seeds are private; their hash binds the ordered streams to the report.
    master = 381902741 if split == "dev" else secrets.randbits(128)
    streams = {}
    for key, seq in zip(TEMPLATES, np.random.SeedSequence(master).spawn(2)):
        streams[key] = [int.from_bytes(s.generate_state(4).tobytes(), "little")
                        for s in seq.spawn(n + (20 if key == "ND09" else 0))]
    write(run_dir / "private" / "streams.json", streams)
    header = {"manifest": manifest, "split": split, "start": stamp(), "workers": workers,
              "streams_hash": digest(streams), "preflight": verified, "freeze_hash": freeze_hash}
    write(run_dir / "release" / "batch.json", header)
    if split == "dev":
        write(run_dir / "release" / "stress.json", stress())
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key in TEMPLATES:
            results[key] = run_card(pool, root, split, key, streams[key], n, manifest)
    if snapshot() != manifest:
        raise RuntimeError("environment changed during run")
    passed = all(row["passed"] for row in results.values())
    write(run_dir / "release" / "summary.json", {**header, "end": stamp(),
                                                "tasks": results, "passed": passed})
    return passed
