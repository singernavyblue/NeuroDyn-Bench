"""Active interviews on temporary cases and the real Stage 2 budget ledger."""
import json

import pytest

from neurodyn_bench.stage2.bundle import digest, encode, load, pack
from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage4 import cases, solver
from neurodyn_bench.stage5 import measurement
from neurodyn_bench.stage6 import interactive, scoring


ID = digest("public run commitment")
SOURCE = "raise AssertionError('untrusted code imported on host')"
IMAGE = "sha256:" + "b"*64


@pytest.fixture
def active(tmp_path, monkeypatch):
    system = measurement.fine_system(cases.generate(4125, "HP"))
    path = pack(tmp_path, "test", *load(measurement.make_case(tmp_path, system, True)))

    class Worker:
        solves = []
        submission = dict(original=dict(system["params"], se=0., sp=0.), action="extend_model",
                          final=system["params"])

        def __init__(self, seconds, image):
            assert image == IMAGE
            self.image, self.audit = image, []

        def call(self, source, entry, calls):
            args, = calls
            self.audit.append(dict(entry=entry, count=1, seconds=.2, status="ok"))
            if entry == "solve":
                assert source == SOURCE
                self.solves.append(args)
                return [json.loads(encode(self.submission))]
            assert entry == "predict" and source in (cases.STARTER, SOURCE)
            return [solver.predict(**args)]

    for module in (interactive, scoring):
        monkeypatch.setattr(module, "Sandbox", Worker)
        monkeypatch.setattr(module, "image_id", lambda image: IMAGE)
    return path, system, Worker


@pytest.mark.parametrize("keys", [("PV+", "E-"), ("SOM+", "PV-")])
def test_two_gateway_charges_then_one_solve_and_score(active, keys):
    path, system, worker = active
    interactive.begin(path, ID)
    readings = [interactive.buy(path, k) for k in keys]
    expected = [{"protocol": k, "reading": system["readings"][k]} for k in keys]
    assert readings == expected
    readings[0]["reading"][0] = -500  # Client copies cannot influence replay.
    seal = interactive.execute(path, SOURCE, IMAGE)
    g = SimulatorGateway(path)
    assert worker.solves == [dict(public=g.files, purchases=expected)]
    assert g.ledger.frozen()["interview"] == ID
    assert g.ledger.frozen()["purchased"] == list(keys)
    events = g.ledger.audit()
    assert [e["result"] for e in events] == [
        "interview", "charged", "charged", "started", "frozen", "solve"]
    assert sum(e["charged"] for e in events) == 2
    assert json.loads(events[0]["detail"]) == ID
    assert json.loads(events[3]["detail"]) == digest(SOURCE)
    assert seal == digest(g.ledger.frozen()) == json.loads(events[4]["detail"])
    with pytest.raises(ValueError):
        interactive.execute(path, SOURCE, IMAGE)
    with pytest.raises(ValueError):
        interactive.buy(path, "E+")
    result = scoring.score(path, system, IMAGE)
    assert result["interview"] == ID and result["seal"] == seal
    assert result["passed"] and result["solve_seconds"] == .2 and result["units"] == 2
    assert len(worker.solves) == 1


def test_requires_unused_active_case_and_real_commitment(active, tmp_path):
    path, system, _ = active
    direct = pack(tmp_path, "test", *load(measurement.make_case(tmp_path, system, False)))
    with pytest.raises(ValueError):
        interactive.begin(direct, ID)
    with pytest.raises(ValueError):
        interactive.begin(path, "not a commitment")
    with pytest.raises(ValueError):
        interactive.buy(path, "E+")
    SimulatorGateway(path).query("E+")
    with pytest.raises(ValueError):
        interactive.begin(path, ID)


def test_no_rebinding_or_early_execution(active):
    path, _, worker = active
    interactive.begin(path, ID)
    with pytest.raises(ValueError):
        interactive.begin(path, digest("another"))
    interactive.buy(path, "E+")
    with pytest.raises(ValueError):
        interactive.execute(path, SOURCE, IMAGE)
    interactive.buy(path, "PV-")
    with pytest.raises(ValueError):
        interactive.buy(path, "SOM+")
    with pytest.raises(ValueError):
        interactive.execute(path, SOURCE, IMAGE+"changed")
    assert not worker.solves
    assert sum(e["charged"] for e in SimulatorGateway(path).ledger.audit()) == 2


@pytest.mark.parametrize("key", ["E+", "E-", "SOM-", "other"])
def test_rejected_probe_not_charged_or_retried(active, key):
    path, _, worker = active
    interactive.begin(path, ID)
    interactive.buy(path, "E+")
    with pytest.raises(ValueError):
        interactive.buy(path, key)
    with pytest.raises(ValueError):
        interactive.buy(path, "PV+")
    events = SimulatorGateway(path).ledger.audit()
    assert [e["protocol"] for e in events if e["charged"]] == ["E+"]
    assert not worker.solves


@pytest.mark.parametrize("fault", ["query", "bounds", "action"])
def test_no_third_query_or_second_submission(active, fault):
    path, _, worker = active
    interactive.begin(path, ID)
    for k in ("PV-", "E+"):
        interactive.buy(path, k)
    if fault == "query":
        worker.submission = {"query": "SOM-"}
    elif fault == "bounds":
        worker.submission["final"]["sp"] = .25
    else:
        worker.submission["action"] = "keep_original"
    with pytest.raises(ValueError, match="declaration"):
        interactive.execute(path, SOURCE, IMAGE)
    with pytest.raises(ValueError):
        interactive.execute(path, SOURCE, IMAGE)
    g = SimulatorGateway(path)
    assert len(worker.solves) == 1
    assert [e["result"] for e in g.ledger.audit()] == [
        "interview", "charged", "charged", "started", "solve"]
    with pytest.raises(ValueError):
        g.ledger.frozen()


def test_replay_requires_original_interview_identity(active):
    path, system, _ = active
    interactive.begin(path, ID)
    for k in ("PV+", "E-"):
        interactive.buy(path, k)
    interactive.execute(path, SOURCE, IMAGE)
    g = SimulatorGateway(path)
    with g.ledger.transaction() as conn:
        conn.execute("UPDATE events SET detail=? WHERE result='interview'", (encode(digest("other")),))
    with pytest.raises(ValueError, match="history"):
        scoring.score(path, system, IMAGE)
