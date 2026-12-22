"""Disposable numerical fixtures only. No certification seeds or data."""
from copy import deepcopy

import numpy as np
import pytest

from neurodyn_bench.stage5 import measurement

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage4 import cases, design, pv_crossed
from neurodyn_bench.stage4.controls import simulate
from neurodyn_bench.stage5 import controls as c


def test_calibration_and_freeze(tmp_path, monkeypatch):
    training = c.calibrate(101)
    assert len(training) == 8
    fixed = c.train_fixed([training])
    assert fixed == pv_crossed.PAIRS[np.argmin(training)]
    for values in ([], [[0]*15], [[np.nan]*8], [[-1]*8]):
        with pytest.raises(ValueError):
            c.train_fixed(values)
    system = measurement.fine_system(cases.generate(101, "H0"))  # parity fixture
    score = c._score

    def sealed(*args):
        paths = list((tmp_path / "cert").iterdir())
        assert len(paths) == 7
        assert all(SimulatorGateway(p).ledger.frozen() for p in paths)
        return score(*args)

    monkeypatch.setattr(c, "_score", sealed)
    row = c.nd22(tmp_path, system, fixed, 21)
    assert not (tmp_path / "dev").exists()
    assert row["fixed"]["error"] == min(training)
    assert set(row) == set(design.ARMS)
    for arm, values in row.items():
        gate = SimulatorGateway(tmp_path / "cert" / values["case"])
        f = gate.ledger.frozen()
        assert digest(f) == values["seal"]
        assert f["arm"] == arm and f["starts"] == 8
        assert f["purchased"] == values["protocols"]
        assert values["eligible"] == pv_crossed.eligible(gate, f) == (arm != "none")
        assert sum(e["charged"] for e in gate.ledger.audit()) == (0 if arm == "none" else 2)
        with pytest.raises(ValueError, match="closed"):
            gate.query("E+")
    for key in ("feedback", "e_first_feedback"):
        first = row[key]["protocols"][0]
        assert all(frozenset((first, k)) in c.LEGAL for k in row[key]["design"]["second_risk"])


def test_matched_bootstrap_and_target_blindness(tmp_path):
    system = measurement.fine_system(cases.generate(4, "H0"))
    with pytest.raises(ValueError):
        c.nd22(tmp_path, system, ("E+", "SOM+"), 9)
    row = c.nd22(tmp_path, system, c.PAIRS[0], 9)
    other = c.nd22(tmp_path, measurement.fine_system(cases.generate(1306, "H0")), c.PAIRS[0], 10)
    summary = c.summarize22([row, other])
    assert summary["descriptive_only"] and summary["bootstrap_replicates"] == 10000
    assert "supported" not in summary["primary"]
    assert summary["arms"]["none"]["eligible"] == 0
    system["targets"][0][0] += 20
    altered = c.nd22(tmp_path, system, c.PAIRS[0], 9)
    for arm in design.ARMS:
        assert row[arm]["seal"] == altered[arm]["seal"]
        assert row[arm]["error"] != altered[arm]["error"]
    altered["fixed"]["protocols"] = ["E+", "SOM+"]
    with pytest.raises(ValueError):
        c.summarize22([row, altered])


@pytest.mark.parametrize("family", cases.STRUCTURES)
def test_controls_by_view(family):
    system = measurement.fine_system(cases.generate(12719, family))
    direct = ["base", *cases.DIRECT]
    row = c.nd28(system, direct)
    active = c.nd28(system, ["base", "SOM-", "PV-"])
    assert row["zero"]['family'] == row["sign"]["family"]
    assert row["zero"]["error"] == active["zero"]["error"]
    for cell in (row, active):
        assert cell["oracle"]["family"] == family
        assert cell["wrong"]["family"] == ("HP" if family == "HE" else "HE")
        assert cell["always_pv"]["family"] == "HP"
        assert cell["both"]["family"] == "H_both"
        assert cell["refit"]["family"] == "H0"
        assert not cell["zero"]["eligible"]
        assert all(v["functional"] == (v["public_error"] <= measurement.LIMIT and v["error"] <= 1.)
                   for v in cell.values())
        counts = c.summarize28([cell])
        assert counts["oracle"]["functional"] == cell["oracle"]["functional"]
        assert counts["wrong"]["mean_error"] == cell["wrong"]["error"]
        assert counts["contrasts"]["wrong"]["mean_improvement"] == (
            cell["unified"]["functional"] - cell["wrong"]["functional"])


def test_frozen_track_binding_and_fine_replay(tmp_path):
    system = measurement.fine_system(cases.generate(7511, "HP"))
    keys = ["base", *cases.DIRECT]
    gateway = SimulatorGateway(measurement.make_case(tmp_path, system, active=False))
    worker = {}
    exec(measurement.source(), worker)
    decision = worker["solve"](gateway.files, [])
    trace = dict(decision=decision, tracks={k: simulate(system, keys, decision[k])
                                           for k in ("original", "final")})
    row = c.nd28(system, keys, trace=trace)
    assert row["unified"]["public"]
    assert not any("block" in k for arm in row.values() for k in arm)
    bad = deepcopy(trace)
    bad["tracks"]["final"][0][0] += .002
    with pytest.raises(ValueError, match="replay"):
        c.nd28(system, keys, trace=bad)
    with pytest.raises(ValueError, match="two PV-crossed"):
        c.nd28(system, ["base", "E+", "SOM+"])
