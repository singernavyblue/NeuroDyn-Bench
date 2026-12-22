"""R09 synthetic measurement design and historical v4 contract regression."""
import json

import numpy as np
import pytest

from neurodyn_bench.stage2.bundle import load
from neurodyn_bench.stage4 import candidate, cases, p07, pv_crossed
from neurodyn_bench.stage5 import measurement, science, controls


@pytest.mark.parametrize("active",[True,False])
def test_precision_propagation_and_unchanged_targets(tmp_path, active):
    system = cases.generate(20407,"H0")
    old, a = load(pv_crossed.make_case(tmp_path, system, active))
    new, b = load(measurement.make_case(tmp_path, system, active))
    assert a["hidden"] == b["hidden"]
    assert old["budget.yaml"] == new["budget.yaml"]
    assert old["protocols.tsv"] == new["protocols.tsv"]
    assert json.loads(old["simulator_config.yaml"])["resolution_hz"] == .001
    cfg = json.loads(new["simulator_config.yaml"])
    assert cfg["resolution_hz"] == .00025 and cfg["half_cell_hz"] == .000125
    assert "0.000125 Hz" in new["task.yaml"]
    assert measurement.LIMIT == controls.PUBLIC_LIMIT == science.LIMIT == .000135
    assert old["observables.tsv"] != new["observables.tsv"]
    worker = {}
    exec(measurement.source(), worker)
    assert worker["CELL"] == .000125
    for trial in b["public"] + list(b["menu"].values()):
        values = np.asarray(trial["reading"])*4000
        np.testing.assert_allclose(values, np.round(values), atol=1e-10,rtol=0)


def test_original_witness_repaired_on_development_fixture():
    s = cases.generate(20407,"H0")
    result = science.audit(measurement.fine_system(s))
    for pair in ("PV-,SOM+","PV-,SOM-"):
        old = p07.audit(candidate.fine_system(s), pair.split(","),original_track=True)
        assert old["summary"]["original_id"] is None
        a = result[pair]
        assert a["pass20"] and a["verification"]["original20"]
        index = a["summary"]["original_id"]
        p = a["witnesses"][str(index)]
        assert p["se"] == p["sp"] == 0 and index < a["truth_id"]
        assert a["verification"]["replay"][str(index)]["public_error"] <= .000135
