"""Ephemeral R09 fixtures. The worker double never imports a submission."""
from copy import deepcopy
import json

import pytest

from neurodyn_bench.stage2 import evaluate
from neurodyn_bench.stage2.bundle import digest, encode, load, pack
from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage3 import tasks
from neurodyn_bench.stage4 import cases, solver
from neurodyn_bench.stage5 import measurement
from neurodyn_bench.stage6 import scoring


SOURCE = "raise AssertionError('submission ran on the host')"
IMAGE = "sha256:" + "a"*64


@pytest.fixture
def worker(monkeypatch):
    class Stub:
        replays = []
        probes = ()

        def __init__(self, seconds, image=IMAGE):
            assert image == IMAGE
            self.image, self.audit = image, []
            self.solving = seconds == 600
            if not self.solving:
                self.replays.append([])
                self.calls = self.replays[-1]

        def call(self, source, entry, calls):
            self.audit.append(dict(entry=entry, count=len(calls), seconds=.25, status="ok"))
            if self.solving:
                assert source == SOURCE
                if entry != "solve":
                    return [None]*len(calls)
                n = len(calls[0]["purchases"])
                if n < len(self.probes):
                    return [{"query": self.probes[n]}]
                return [json.loads(encode(self.decision))]
            args, = calls
            self.calls.append((source, entry, args))
            if entry == "predict":
                assert set(args) == {"protocol", "params"}
                assert set(args["protocol"]) == {"rest", "step", "kind"}
                reply = solver.predict(**args)
            else:
                assert source == SOURCE
                reply = deepcopy(self.answers[digest(args)])
            return [Stub.alter(source, args, reply, len(self.replays))]

        @staticmethod
        def alter(source, args, reply, repeat):
            return reply

    monkeypatch.setattr(evaluate, "Sandbox", Stub)
    monkeypatch.setattr(scoring, "Sandbox", Stub)
    monkeypatch.setattr(scoring, "image_id", lambda image: IMAGE)
    return Stub


def _forward(root, worker, task):
    path, _ = tasks.generate((root, "test", task, 500))
    _, spec = load(path)
    worker.answers = {digest(t["input"]): t["target"] for t in spec["public"]+spec["hidden"]}
    evaluate.execute(path, SOURCE)
    return path


def _paired(root, worker, family="H0", probes=None):
    system = measurement.fine_system(cases.generate(4125, family))
    files, spec = load(measurement.make_case(root, system, active=probes is not None))
    path = pack(root, "test", files, spec)
    worker.probes = probes or ()
    worker.decision = dict(original=dict(system["params"], se=0., sp=0.),
                           final=system["params"].copy(),
                           action="keep_original" if family == "H0" else "extend_model")
    return path, system


@pytest.mark.parametrize("task,count", [("ND01", 16), ("ND09", 1)])
def test_forward_judge_and_private_receipts(tmp_path, worker, task, count):
    path = _forward(tmp_path, worker, task)
    result = scoring.score(path, None, IMAGE)
    assert result["stable"] and result["passed"] and result["units"] == 0
    assert result["solve_seconds"] == .25 and result["replay_seconds"] == [.25*count]*2
    assert list(map(len, worker.replays)) == [count]*2
    events = SimulatorGateway(path).ledger.audit()
    for i, event in enumerate(events[-2:]):
        assert event["result"] == "stage6_replay"
        receipt = json.loads(event["detail"])
        trace = json.loads((path/"private"/f"stage6-outputs-{i}.json").read_text())
        assert digest(trace) == receipt["outputs"] and len(trace["final"]) == count
        assert receipt["seal"] == result["seal"]
        assert receipt["grade"] == digest(result["repeats"][i])
    encode(result)


def test_forward_nondeterminism_fails_even_when_both_grades_pass(tmp_path, worker):
    path = _forward(tmp_path, worker, "ND01")

    def perturb(source, args, reply, repeat):
        reply[0][0] += repeat*1e-9
        return reply

    worker.alter = perturb
    result = scoring.score(path, None, IMAGE)
    assert all(r["passed"] for r in result["repeats"])
    assert not result["stable"] and not result["passed"]


def test_stable_wrong_intervals_fail(tmp_path, worker):
    path = _forward(tmp_path, worker, "ND09")
    worker.alter = lambda *_: {"unstable": []}
    result = scoring.score(path, None, IMAGE)
    assert result["stable"] and not result["passed"]
    assert all(not r["valid"] for r in result["repeats"])


@pytest.mark.parametrize("family", cases.STRUCTURES)
@pytest.mark.parametrize("probes", [None, ("PV-", "SOM+")])
def test_paired_tracks_are_frozen_and_separate(tmp_path, worker, family, probes):
    path, system = _paired(tmp_path, worker, family, probes)
    seal = evaluate.execute(path, SOURCE)
    result = scoring.score(path, system, IMAGE)
    assert result["seal"] == seal and result["eligible"] and result["declaration_valid"]
    assert result["purchased"] == list(probes or ()) and result["units"] == len(probes or ())
    assert result["original"]["functional"] is (family == "H0")
    assert result["final"]["functional"] and result["passed"] and result["stable"]
    assert result["action"] == worker.decision["action"]
    assert result["original"]["consistent"] and result["final"]["consistent"]
    for replay in worker.replays:
        for source in (cases.STARTER, SOURCE):
            calls = [args for code, _, args in replay if code == source]
            assert [c["protocol"]["kind"] for c in calls] == ["read"]*3 + ["joint"]*4 + ["block"]
            if source == cases.STARTER:
                assert all(c["params"]["se"] == c["params"]["sp"] == 0 for c in calls)
    encode(result)


@pytest.mark.parametrize("probes", [(), ("E+",)])
def test_incomplete_active_is_diagnostic_only(tmp_path, worker, probes):
    path, system = _paired(tmp_path, worker, probes=probes)
    evaluate.execute(path, SOURCE)
    result = scoring.score(path, system, IMAGE)
    assert result["stable"] and not result["eligible"] and not result["passed"]
    for track in scoring.TRACKS:
        assert result[track]["public"] and result[track]["hidden"] and not result[track]["functional"]


@pytest.mark.parametrize("track,key,value", [("original", "se", .01), ("final", "sp", .01),
                                             ("final", "ee", .825), ("original", "extra", 0.),
                                             ("final", "pe", None)])
def test_invalid_declaration_never_replayed(tmp_path, worker, track, key, value):
    path, system = _paired(tmp_path, worker)
    if value is None:
        del worker.decision[track][key]
    else:
        worker.decision[track][key] = value
    evaluate.execute(path, SOURCE)
    result = scoring.score(path, system, IMAGE)
    assert not result["passed"] and not result["declaration_valid"] and not worker.replays
    assert result["error"] == "invalid_declaration"


def test_predictions_must_be_reproducible_from_declaration(tmp_path, worker):
    path, system = _paired(tmp_path, worker)
    worker.decision["final"]["ee"] = .776
    evaluate.execute(path, SOURCE)

    def spoof(source, args, reply, repeat):
        return solver.predict(system["params"], args["protocol"])

    worker.alter = spoof
    result = scoring.score(path, system, IMAGE)
    assert result["original"]["functional"] and result["stable"]
    assert result["final"]["public"] and result["final"]["hidden"]
    assert not result["final"]["consistent"] and not result["final"]["functional"]


def test_optional_zero_pathways_and_numeric_diagnostics(tmp_path, worker):
    path, system = _paired(tmp_path, worker)
    worker.decision["action"] = "extend_model"
    evaluate.execute(path, SOURCE)

    def approximate(source, args, reply, repeat):
        if source == SOURCE:
            if args["protocol"]["kind"] == "block":
                raise TimeoutError
            reply[0] += 1e-6
        return reply

    worker.alter = approximate
    result = scoring.score(path, system, IMAGE)
    assert result["passed"] and result["action"] == "extend_model"
    assert not result["final"]["consistent"] and result["final"]["functional"]
    assert not any(r["final"]["block_recorded"] for r in result["repeats"])


@pytest.mark.parametrize("fault", [True, "1.5", 1e308, TimeoutError()])
def test_bad_output_does_not_corrupt_original_or_json(tmp_path, worker, fault):
    path, system = _paired(tmp_path, worker)
    evaluate.execute(path, SOURCE)

    def corrupt(source, args, reply, repeat):
        if source == SOURCE:
            if isinstance(fault, Exception):
                raise fault
            reply[0] = fault
        return reply

    worker.alter = corrupt
    result = scoring.score(path, system, IMAGE)
    assert result["original"]["functional"] and not result["final"]["functional"]
    encode(result)


def test_refuse_image_system_or_ledger_mismatch(tmp_path, worker):
    path, system = _paired(tmp_path, worker)
    evaluate.execute(path, SOURCE)
    with pytest.raises(ValueError):
        scoring.score(path, system, "changed")
    with pytest.raises(ValueError):
        scoring.score(path, dict(system, structure="HE"), IMAGE)
    g = SimulatorGateway(path)
    with g.ledger.transaction() as conn:
        conn.execute("DELETE FROM events WHERE result='started'")
    with pytest.raises(ValueError):
        scoring.score(path, system, IMAGE)
    assert not worker.replays
