"""Private, post-freeze scoring. Only Stage 2 workers see submitted Python."""
import json
import math
from pathlib import Path
import re

import numpy as np

from ..stage2.bundle import digest, encode
from ..stage2.evaluate import numeric, validate_decision
from ..stage2.gateway import SimulatorGateway
from ..stage2.sandbox import Sandbox, SandboxError, image_id
from ..stage3.tasks import grade
from ..stage4 import cases, inverse, pv_crossed, solver
from ..stage5 import controls, receipts


TRACKS = ("original", "final")
REPLAY_ATOL = 1e-7  # Same absolute agreement as the R09 independent replay.
REPLAY_ERRORS = (SandboxError, TimeoutError, ValueError, TypeError, ArithmeticError,
                 RecursionError, np.linalg.LinAlgError)


def _test_gateway(path):
    path = Path(path)
    if (path.parent.name != "test" or path.is_symlink() or (path/"private").is_symlink()
            or (path/"private"/"audit.sqlite").is_symlink()):
        raise ValueError("expected private test instance")
    return SimulatorGateway(path)


def _check_interview(gateway, identity):
    if (gateway.spec["entry"] != "predict" or gateway.spec.get("demo")
            or gateway.allowed_pairs != controls.LEGAL or gateway.budget["units"] != 2
            or type(identity) is not str or not re.fullmatch("[0-9a-f]{64}", identity)):
        raise ValueError("expected an active interview commitment")


def _check_freeze(gateway, frozen, image):
    """Bind the seal to the source, charged requests, successful solve and image."""
    spec, bought = gateway.spec, frozen["purchased"]
    if (spec.get("demo") or frozen["image"] != image
            or frozen["starter_hash"] != digest(gateway.files["starter_model.py"])
            or len(set(bought)) != len(bought) or len(bought) > gateway.budget["units"]
            or not set(bought) <= set(spec["menu"])):
        raise ValueError("invalid replay inputs")
    started = ("started", 0, "", digest(frozen["source"]))
    charges = [("charged", 1, p, None) for p in bought]
    if "interview" in frozen:
        identity = frozen["interview"]
        _check_interview(gateway, identity)
        if not pv_crossed.eligible(gateway, frozen):
            raise ValueError("incomplete interview")
        expected = [("interview", 0, "", identity), *charges, started]
        solves = 1
    else:
        expected = [started, *charges]
        solves = len(bought)+1
    expected.append(("frozen", 0, "", digest(frozen)))
    events = gateway.ledger.audit()
    if ([(e["result"], e["charged"], e["protocol"], json.loads(e["detail"]))
         for e in events[:-1]] != expected or events[-1]["result"] != "solve"
            or events[-1]["charged"]):
        raise ValueError("unexpected solve history")
    solve = json.loads(events[-1]["detail"])
    if solve["image"] != image or image_id(image) != image:
        raise ValueError("worker image changed")
    paired = spec["entry"] == "predict"
    receipts._calls(solve["calls"], "solve" if paired else spec["entry"],
                    solves, 1 if paired else len(spec["public"]), gateway.budget["solve_s"])
    return sum(c["seconds"] for c in solve["calls"])


def _valid_declaration(decision):
    try:
        validate_decision(decision)
    except (ValueError, OverflowError):
        return False
    lo, hi = inverse.bounds("H_both")
    for track in TRACKS:
        p = decision[track]
        if set(p) != set(inverse.KEYS) or any(
                not a <= p[k] <= b for k, a, b in zip(inverse.KEYS, lo, hi)):
            return False
        if (track == "original" or decision["action"] == "keep_original") and (p["se"] or p["sp"]):
            return False
    return True


def _call(box, source, entry, arguments):
    # Sandbox.call creates and removes one container. Never co-batch hidden
    # trials or tracks, even when the submitted code keeps global state.
    value, = box.call(source, entry, [arguments])
    return value


def _forward(box, spec, source, trace):
    trials = spec["hidden"]
    if spec["entry"] == "simulate":
        trials = spec["public"] + trials
    try:
        outputs = [_call(box, source, spec["entry"], trial["input"]) for trial in trials]
        row = dict(grade(spec, outputs), fingerprint=digest(outputs))
        trace["final"] = outputs
        return row
    except REPLAY_ERRORS as exc:
        return dict(passed=False, fingerprint=None, failure=type(exc).__name__)


def _failed_track(reason):
    return dict(public=False, hidden=False, functional=False, consistent=False,
                fingerprint=None, failure=reason)


def _track(box, source, params, trials, system, observations, outputs):
    """Score the prediction and check that the declared equations reproduce it."""
    try:
        for t in trials:
            value = _call(box, source, "predict", dict(params=params, **t["input"]))
            if (type(value) is not list or len(value) != len(t["target"])
                    or not all(map(numeric, value))):
                return _failed_track("invalid_output")
            outputs.append(value)
        with np.errstate(over="raise", invalid="raise"):
            result = controls._score(system["rest"], observations, system["targets"], params, outputs)
            # The only model evaluated on the host is the fixed reviewer function.
            # Protocols have already been matched to R09 and params are bounded.
            reference = [solver.predict(params, **t["input"]) for t in trials]
            consistent = all(math.isclose(x, y, rel_tol=0, abs_tol=REPLAY_ATOL)
                             for row, expected in zip(outputs, reference)
                             for x, y in zip(row, expected))
            check = controls._score(system["rest"], observations, system["targets"], params, reference)
        # Exact cross-platform agreement is a diagnostic. Apply the same
        # published functional tolerances to predictions and declared weights.
        result.update(consistent=consistent, fingerprint=digest(outputs),
                      declared_functional=check["functional"])
        result["functional"] &= check["functional"]
        return result
    except REPLAY_ERRORS as exc:
        return _failed_track(type(exc).__name__)


def _paired(box, gateway, frozen, system, trace):
    spec, bought = gateway.spec, frozen["purchased"]
    keys = ["base", *(bought if spec["menu"] else cases.DIRECT)]
    data = {k: system["readings"][k] for k in keys}
    trials = spec["public"] + [spec["menu"][k] for k in bought] + spec["hidden"][:4]
    programs = {"original": cases.STARTER, "final": frozen["source"]}
    decision = frozen["decision"]
    result = {k: _track(box, programs[k], decision[k], trials, system, data, trace[k])
              for k in TRACKS}
    # Run block probes last, outside the pass and stability decisions.
    for k in TRACKS:
        if not result[k]["fingerprint"]:
            continue
        args = dict(params=decision[k], **spec["hidden"][4]["input"])
        result[k]["block_recorded"] = False
        try:
            value = _call(box, programs[k], "predict", args)
            if type(value) is list and len(value) == 2 and all(map(numeric, value)):
                trace[k].append(value)
                result[k]["block_recorded"] = True
        except REPLAY_ERRORS:
            continue
    return result


def _stable(pair):
    return pair[0]["fingerprint"] is not None and pair[0]["fingerprint"] == pair[1]["fingerprint"]


def _summary(pair, eligible):
    same = _stable(pair)
    result = dict(stable=same)
    for k in ("public", "hidden", "consistent", "functional"):
        result[k] = all(r[k] for r in pair)
    for k in ("public_error", "error"):
        if all(k in r for r in pair):
            result[k] = max(r[k] for r in pair)
    result["functional"] &= eligible and same
    return result


def score(path: Path, system: dict | None, image: str) -> dict:
    """Score a Stage 2 test seal twice. The returned metrics are evaluator-only."""
    path = Path(path)
    g = _test_gateway(path)
    frozen = g.ledger.frozen()
    solve_seconds = _check_freeze(g, frozen, image)
    paired = g.spec["entry"] == "predict"
    decision = frozen["decision"]
    if paired != (system is not None) or (not paired and decision is not None):
        raise ValueError("wrong task or system")
    if paired:
        receipts._check_inputs(g.files, g.spec, system, bool(g.spec["menu"]))
    eligible = not paired or pv_crossed.eligible(g, frozen)
    valid = not paired or _valid_declaration(decision)
    result = dict(seal=digest(frozen), purchased=frozen["purchased"], units=len(frozen["purchased"]),
                  eligible=eligible, declaration_valid=valid,
                  action=decision["action"] if paired and valid else None,
                  solve_seconds=solve_seconds, replay_seconds=[], repeats=[], passed=False, stable=False)
    if "interview" in frozen:
        result["interview"] = frozen["interview"]
    if not valid:
        result["error"] = "invalid_declaration"
        for k in TRACKS:
            result[k] = dict(_failed_track(result["error"]), stable=False)
        return result
    for i in range(2):
        box = Sandbox(g.budget["replay_s"], image=image)
        trace = {k: [] for k in TRACKS} if paired else {}
        row = (_paired(box, g, frozen, system, trace) if paired
               else _forward(box, g.spec, frozen["source"], trace))
        result["repeats"].append(row)
        result["replay_seconds"].append(sum(c["seconds"] for c in box.audit))
        with (path/"private"/f"stage6-outputs-{i}.json").open("x") as stream:
            stream.write(encode(trace))
        detail = dict(image=image, calls=box.audit, seal=result["seal"],
                      grade=digest(row), outputs=digest(trace))
        with g.ledger.transaction() as conn:
            g.ledger.record(conn, "stage6_replay", detail=detail)
    if paired:
        for k in TRACKS:
            result[k] = _summary([r[k] for r in result["repeats"]], eligible)
        result["stable"] = all(result[k]["stable"] for k in TRACKS)
        result["passed"] = result["final"]["functional"]
    else:
        result["stable"] = _stable(result["repeats"])
        result["passed"] = result["stable"] and all(r["passed"] for r in result["repeats"])
    return result
