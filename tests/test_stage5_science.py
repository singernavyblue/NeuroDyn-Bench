"""Disposable development fixture only. No Stage 5 draw or sealed case is loaded."""
from copy import deepcopy
import json

import pytest

from neurodyn_bench.stage5 import measurement

from neurodyn_bench.stage4 import cases, controls, pv_crossed
from neurodyn_bench.stage5 import science


@pytest.fixture(scope="module")
def evidence():
    system = measurement.fine_system(cases.generate(76412, "HE"))
    return system, json.loads(json.dumps(science.audit(system), allow_nan=False))


def test_complete_coverage_and_diagnostics(evidence):
    _, rows = evidence
    assert set(rows) == {",".join(sorted(p)) for p in pv_crossed.PAIRS}
    assert len(rows) == 8
    for pair, row in rows.items():
        assert row["keys"] == sorted(["base", *pair.split(",")])
        assert row["pass20"] and row["verification"]["common20"]
        assert row["common20_id"] < row["truth_id"]
        assert row["mechanism"] == row["parameters_status"] == science.CONFLICT
        assert row["prediction_status"] == science.OK
    report = science.summary([rows])
    assert report["passed"] and report["n_systems"] == 1 and report["n_pairs"] == 8
    assert report["direct"]["n"] == 1
    assert report["all_pairs"]["reference_common22"] == 0


def test_one_failing_system_is_not_eight_systems(evidence):
    _, rows = evidence
    broken = deepcopy(rows)
    for key in ("E+,PV+", "E+,PV-"):
        broken[key]["pass20"] = False
    report = science.summary([broken])
    assert not report["passed"] and report["n_failed_systems"] == 1
    assert report["n_failed_pairs"] == 2 and report["direct"]["pass20"] == 0
    del broken["E+,PV+"]
    with pytest.raises(ValueError, match="missing v4"):
        science.summary([broken])


def test_reject_truth_or_altered_bounds(evidence):
    system, rows = evidence
    row = deepcopy(rows["E+,PV+"])
    row["common20_id"] = row["truth_id"]
    with pytest.raises(ValueError, match="blind"):
        science.verify(system, row)
    row = deepcopy(rows["E+,PV+"])
    row["targets"][3]["accepted_low"] -= .001
    with pytest.raises(ValueError, match="interval"):
        science.verify(system, row)


@pytest.mark.parametrize("part", ["readout", "target", "block"])
def test_strict_replay_with_no_guard_slack(evidence, monkeypatch, part):
    system, rows = evidence
    row = rows["E+,PV+"]
    predict = controls.simulate

    def change(system, keys, params):
        out = predict(system, keys, params)
        if params == row["witnesses"][str(row["common20_id"])]:
            if part == "readout":
                out[0][0] = system["readings"][keys[0]][0] + measurement.LIMIT + 1e-9
            elif part == "target":
                out[6][4] = row["targets"][-1]["accepted_high"] + .00001
            else:
                out[7][0] = 100.
        return out

    monkeypatch.setattr(controls, "simulate", change)
    checks = science.verify(system, row)
    assert checks["common20"] == (part == "block")
    if part == "readout":
        assert checks["stress_only"] > 0
