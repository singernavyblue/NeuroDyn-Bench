"""Ordinary CPU checks. Docker release checks have their own mandatory entry point."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import json

import pytest

from neurodyn_bench.stage2.bundle import load, no_observations, swap
from neurodyn_bench.stage2.evaluate import validate_decision, exact_fixture_match
from neurodyn_bench.stage2.fixtures import build_demo
from neurodyn_bench.stage2.gateway import SimulatorGateway


@pytest.mark.parametrize("active", [False, True])
def test_anonymous_evidence_controls(tmp_path, active):
    paths = [build_demo(tmp_path, active=active, truth=k) for k in ("H0", "HP", "HE")]
    assert len({p.name for p in paths}) == 3
    views = [load(p)[0] for p in paths]
    assert all(no_observations(v) == no_observations(views[0]) for v in views)
    assert swap(views[0], views[1]) == (views[1], views[0])
    assert swap(views[1], views[2]) == (views[2], views[1])
    with pytest.raises(ValueError):
        swap(views[0], {**views[1], "task.yaml": "leak"})
    assert len({v["observables.tsv"] for v in views}) == 3


def test_bundle_tamper_and_splits(tmp_path):
    for split in ("../dev", "cert", "test"):
        with pytest.raises(ValueError):
            build_demo(tmp_path, split=split)
    p = build_demo(tmp_path)
    (p / "public" / "task.yaml").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        load(p)
    p = build_demo(tmp_path)
    (p / "public" / "extra").symlink_to(p / "private" / "ground_truth.yaml")
    with pytest.raises(ValueError):
        load(p)


def test_budget_atomic_and_persistent(tmp_path):
    p = build_demo(tmp_path)
    gate = SimulatorGateway(p)
    for bad in (None, {"id": "E+", "cost": 0}, "unknown", 0):
        with pytest.raises(ValueError, match="invalid"):
            gate.query(bad)
    ids = list(gate.spec["menu"]) * 4
    barrier = Barrier(len(ids))

    def request(protocol):
        g = SimulatorGateway(p)
        barrier.wait(timeout=15)
        try:
            return g.query(protocol)
        except ValueError as e:
            assert str(e) in {"duplicate", "exhausted"}
            return None
    with ThreadPoolExecutor(len(ids)) as pool:
        results = [r for r in pool.map(request, ids) if r is not None]
    assert len(results) == len({r["protocol"] for r in results}) == 2
    ledger = SimulatorGateway(p).ledger
    events = ledger.audit()
    assert len(events) == 4 + len(ids)
    assert sum(e["charged"] for e in events) == 2
    assert {e["result"] for e in events} == {"charged", "duplicate", "invalid", "exhausted"}
    assert all(set(r) == {"protocol", "reading"} for r in results)
    assert SimulatorGateway(p).ledger.units == 2
    print("24 concurrent requests: 2 charged, 22 denied; 4 additional invalid requests denied")


def test_freeze_and_zero_budget(tmp_path):
    for entry in ("simulate", "analyze", "predict"):
        g = SimulatorGateway(build_demo(tmp_path, entry, False))
        with pytest.raises(ValueError):
            g.query("E+")
        assert g.budget["units"] == 0
        assert g.budget["vcpu"] == 1 and g.budget["solve_s"] == 600
        assert g.budget["replay_s"] == (30 if entry == "simulate" else 60)
    g = SimulatorGateway(build_demo(tmp_path))
    g.query("PV+")
    with pytest.raises(ValueError, match="duplicate"):
        g.query("PV+")
    assert g.ledger.freeze({"source": "a"})["purchased"] == ["PV+"]
    with pytest.raises(ValueError, match="closed"):
        g.query("E+")
    with pytest.raises(ValueError, match="frozen"):
        g.ledger.freeze({"source": "b"})
    assert g.ledger.frozen()["source"] == "a"


def test_contract_rejects_invalid_values():
    valid = {"original": {"k": 1}, "action": "keep_original", "final": {"k": 2}}
    validate_decision(valid)
    for v in ({"action": "guess"}, {"original": {}}, {"final": {"k": float("nan")}},
              {"extra": True}, {"final": {"k": True}}):
        with pytest.raises(ValueError):
            validate_decision(dict(valid, **v))
    for x in (True, "1", float("inf"), {}, [1, 0]):
        assert not exact_fixture_match([x], [1])
    assert not exact_fixture_match({"a": []}, {"b": []})


def test_demo_runs_are_dev_only(tmp_path):
    p = build_demo(tmp_path)
    assert p.parent.name == "dev"
    assert json.loads((p / "private/ground_truth.yaml").read_text())["demo"] is True


def test_mismatched_observations_block_freeze_and_mutation_blocks_replay(tmp_path):
    g = SimulatorGateway(build_demo(tmp_path))
    g.query("PV-")
    with pytest.raises(ValueError, match="inconsistent"):
        g.ledger.freeze({"source": "v1"}, expected=[])
    g.ledger.freeze({"source": "v1"}, expected=["PV-"])
    with g.ledger.transaction() as c:
        c.execute("UPDATE fixed SET submission=?", (json.dumps({"source": "v2"}),))
    with pytest.raises(ValueError, match="mismatch"):
        g.ledger.frozen()
