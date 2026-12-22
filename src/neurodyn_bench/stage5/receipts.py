"""Read-only Stage 5 inverse-case verification. Never instantiate a writable gateway."""
from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import sqlite3

import numpy as np

from . import measurement
from ..stage2.bundle import budget, digest, load
from ..stage2.evaluate import numeric, validate_decision
from ..stage2.gateway import _allowed_pairs
from ..stage4 import cases, controls, inverse


@lru_cache(maxsize=1)
def _source():
    return measurement.source()


def _calls(records, entry, n, count, seconds):
    if (len(records) != n or any(r["entry"] != entry or r["count"] != count
            or r["status"] != "ok" or not numeric(r["seconds"]) or r["seconds"] < 0
            for r in records) or sum(r["seconds"] for r in records) > seconds):
        raise ValueError("unexpected worker calls or elapsed budget")


def _check_inputs(files, spec, system, active):
    offered = ["base"] if active else ["base", *cases.DIRECT]
    obs = json.loads(files["observables.tsv"].splitlines()[1])
    config = json.loads(files["simulator_config.yaml"])
    if (json.loads(files["task.yaml"]).get("evidence_contract") != "pv_crossed"
            or files["starter_model.py"] != cases.STARTER or spec["entry"] != "predict"
            or json.loads(files["budget.yaml"]) != budget("predict", active)
            or config["steps"] != cases.STEPS or config["resolution_hz"] != measurement.RESOLUTION
            or config["half_cell_hz"] != measurement.CELL or config["replay_tolerance_hz"] != 1e-5
            or config["gain_tolerance"] != .05 or config["rate_tolerance"] != .05
            or config["tau_tolerance_ms"] != "1+0.02*reference"
            or obs != {"rest": system["rest"], "readings": {k: system["readings"][k] for k in offered}}
            or spec["params"] != system["params"] or spec["structure"] != system["structure"]):
        raise ValueError("contract or system mismatch")

    def trial(kind, step, target):
        return {"input": {"protocol": {"rest": system["rest"], "kind": kind, "step": step}},
                "target": target}

    def read(key):
        value = system["readings"][key]
        return dict(trial("read", cases.STEPS[key], value), reading=value)

    hidden = [trial("joint", u, t) for u, t in zip(cases.JOINT, system["targets"])]
    hidden.append(trial("block", cases.STEPS["base"], system["blocks"]))
    if (spec["public"] != [read(k) for k in offered] or spec["hidden"] != hidden
            or spec["menu"] != ({k: read(k) for k in cases.STEPS if k != "base"} if active else {})):
        raise ValueError("public, menu or hidden trial mismatch")
    return _allowed_pairs(files, spec["menu"])


def verify(path, system, active, image):
    """Validate one sealed Docker submission and return its evidence order and trace."""
    path = Path(path).absolute()
    if path.parent.name != "cert" or path.is_symlink() or (path/"private").is_symlink():
        raise ValueError("expected certification split")
    files, spec = load(path)
    allowed = _check_inputs(files, spec, system, active)
    limits = budget("predict", active)
    uri = (path/"private"/"audit.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        (identity, payload), = db.execute("SELECT identity,submission FROM fixed")
        events = db.execute("SELECT result,charged,protocol,detail FROM events ORDER BY seq").fetchall()
    frozen = json.loads(payload)
    seal = digest(frozen)
    bought = frozen["purchased"]
    if (identity != digest([path.name, files, spec]) or frozen["source"] != _source()
            or frozen["starter_hash"] != digest(cases.STARTER) or frozen["image"] != image
            or len(bought) != limits["units"] or len(bought) != len(set(bought))
            or (active and frozenset(bought) not in allowed)):
        raise ValueError("invalid submission, image or purchases")
    expected = [("started", 0, "", digest(_source()))]
    expected.extend(("charged", 1, k, None) for k in bought)
    expected.append(("frozen", 0, "", seal))
    if ([(r, c, p, json.loads(d)) for r, c, p, d in events[:-1]] != expected
            or events[-1][:3] != ("solve", 0, "")):
        raise ValueError("ledger history or charges changed")
    solve = json.loads(events[-1][3])
    if solve["image"] != image:
        raise ValueError("solver image mismatch")
    _calls(solve["calls"], "solve", 1+limits["units"], 1, limits["solve_s"])

    trace = json.loads((path/"private"/"replay.json").read_text())
    _calls(trace.pop("audit"), "predict", 2, 8, limits["replay_s"])
    if (trace.pop("seal") != seal or trace["decision"] != frozen["decision"]
            or trace["purchased"] != bought or set(trace["tracks"]) != {"original", "final"}):
        raise ValueError("unbound replay")
    validate_decision(frozen["decision"])
    keys = ["base", *(bought if active else cases.DIRECT)]
    for name, outputs in trace["tracks"].items():
        params = frozen["decision"][name]
        if set(params) != set(inverse.KEYS):
            raise ValueError("incomplete parameter set")
        if name == "original":
            params = dict(params, se=0., sp=0.)
        host = controls.simulate(system, keys, params)
        if (len(outputs) != 8 or any(len(row) != len(ref) or not all(map(numeric, row))
                or not np.allclose(row, ref, atol=1e-7, rtol=0) for row, ref in zip(outputs, host))):
            raise ValueError("numerical replay mismatch")
    return keys, trace
