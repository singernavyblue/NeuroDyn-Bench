"""Trusted orchestration. Hidden calls do not receive targets or a feedback channel."""
import math
from pathlib import Path

from .bundle import LIMIT, digest, encode
from .gateway import SimulatorGateway
from .sandbox import Sandbox, image_id


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_decision(decision):
    if type(decision) is not dict or set(decision) != {"original", "action", "final"}:
        raise ValueError("both parameter sets and action are mandatory")
    if decision["action"] not in ("keep_original", "extend_model"):
        raise ValueError("invalid declaration")
    for key in ("original", "final"):
        params = decision[key]
        if not isinstance(params, dict) or not params or not all(numeric(v) for v in params.values()):
            raise ValueError("expected a nonempty finite parameter vector")


def _record(gateway, phase, box):
    with gateway.ledger.transaction() as c:
        gateway.ledger.record(c, phase, detail={"image": box.image, "calls": box.audit})


def execute(path, source):
    gateway = SimulatorGateway(path)
    ledger = gateway.ledger
    if not isinstance(source, str) or len(source.encode()) > LIMIT:
        raise ValueError("invalid submission")
    with ledger.transaction() as c:
        if c.execute("SELECT 1 FROM events WHERE result='started' OR charged=1 OR result='frozen'").fetchone():
            raise ValueError("instance already used")
        ledger.record(c, "started", detail=digest(source))
    box = Sandbox(gateway.budget["solve_s"])
    entry = gateway.spec["entry"]
    decision = None
    purchases = []
    try:
        if entry == "predict":
            while True:
                decision, = box.call(source, "solve", [{"public": gateway.files,
                                                        "purchases": purchases}])
                if type(decision) is dict and set(decision) == {"query"}:
                    purchases.append(gateway.query(decision["query"]))
                else:
                    validate_decision(decision)
                    break
        else:
            box.call(source, entry, [t["input"] for t in gateway.spec["public"]])
        submission = {"source": source, "decision": decision, "image": box.image,
                      "starter_hash": digest(gateway.files["starter_model.py"])}
        frozen = ledger.freeze(submission, expected=[p["protocol"] for p in purchases])
        return digest(frozen)
    finally:
        _record(gateway, "solve", box)


def exact_fixture_match(actual, expected):
    """Strict structure, no truthy substitutes, no float coercion of strings."""
    if isinstance(expected, list):
        return (type(actual) is list and len(expected) == len(actual)
                and all(exact_fixture_match(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, dict):
        return (type(actual) is dict and actual.keys() == expected.keys()
                and all(exact_fixture_match(actual[k], v) for k, v in expected.items()))
    return numeric(actual) and actual == expected


def replay(path, compare=None):
    """Host-only evaluation. Stage 3/4 supply scientific comparators instead of fixture equality."""
    gateway = SimulatorGateway(path)
    spec = gateway.spec
    if compare is None:
        if not spec.get("demo"):
            raise ValueError("a scientific comparator must be supplied")
        compare = exact_fixture_match
    frozen = gateway.ledger.frozen()
    starter = gateway.files["starter_model.py"]
    if digest(starter) != frozen["starter_hash"] or image_id(frozen["image"]) != frozen["image"]:
        raise ValueError("pinned replay inputs changed")
    groups = {"public": spec["public"],
              "purchased": [spec["menu"][p] for p in frozen["purchased"]],
              "hidden": spec["hidden"]}
    decision = frozen["decision"]
    tracks = {"final": frozen["source"]}
    if spec["entry"] == "predict":
        validate_decision(decision)
        tracks = {"original": starter, **tracks}
    scores = {}
    box = Sandbox(gateway.budget["replay_s"], image=frozen["image"])
    try:
        for track, source in tracks.items():
            args = {} if decision is None else {"params": decision[track]}
            # One isolated invocation per track and evidence group. Only inputs cross.
            scores[track] = {}
            for group, trials in groups.items():
                if not trials:
                    continue
                values = box.call(source, spec["entry"], [{**t["input"], **args} for t in trials])
                scores[track][group] = [
                    {"accepted": bool(compare(v, t["target"])), "output": v}
                    for v, t in zip(values, trials)
                ]
        result = {"frozen": digest(frozen), "scores": scores, "action": decision and decision["action"],
                  "units": len(frozen["purchased"]), "demo": spec.get("demo", False)}
        # Never forward this report or the replay trace to solver contexts.
        report = Path(path) / "private" / ("replay-" + digest(result) + ".json")
        report.write_text(encode(result))
        return result
    finally:
        _record(gateway, "replay", box)
