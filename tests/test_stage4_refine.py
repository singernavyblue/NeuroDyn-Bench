"""Check that precision is changed at the observation source, before fitting."""
import json

import numpy as np
import pytest

from neurodyn_bench.f3 import Circuit, Weights
from neurodyn_bench.stage4 import cases, inverse, refine


@pytest.mark.parametrize("family", cases.STRUCTURES)
def test_finer_observations_and_strict_witness_replay(family):
    system = cases.generate(75321, family)
    keys = ["base", "PV-", "SOM+"]
    x = [cases.STEPS[k] for k in keys]
    r = np.asarray(system["rest"])
    summary = refine.precision_audit(system, keys)
    json.dumps(summary, allow_nan=False)
    y = np.asarray(summary["fine_readings"])
    coarse = [system["readings"][k] for k in keys]
    assert np.any(y != coarse)
    assert summary["coarse"] == inverse.audit(r, x, coarse, cases.JOINT,
                                               planted=system["params"])
    assert inverse.HALF_CELL == .005
    fine = summary["fine"]
    assert not fine["search"]["global_bound"]
    assert fine["fits"][family]["feasible"]
    assert fine["fits"][family]["params"] != system["params"]
    assert set(fine["fits"]) == set(inverse.FAMILIES)
    for params in fine["witnesses"] + [fine["fits"][family]["params"], system["params"]]:
        net = Circuit("H_both", Weights(**params))
        readings = [cases.observation(net, r, step) for step in x]
        assert np.max(abs(y-readings)) <= .0005 + 1e-8
    pred = fine["prediction"]
    assert len(pred["targets"]) == 20
    if not pred["frozen"]:
        p = fine["witnesses"][pred["common_id"]]
        net = Circuit("H_both", Weights(**p))
        values = np.ravel([cases.state(net, r, step) for step in cases.JOINT])
        for v, target in zip(values, pred["targets"]):
            assert target["accepted_low"]-1e-8 <= v <= target["accepted_high"]+1e-8


def test_mismatched_evidence_fails_closed():
    system = cases.generate(75332, "HE")
    for bad in (["PV+"], ["base", "PV+", "PV+"]):
        with pytest.raises(ValueError, match="unique"):
            refine.precision_audit(system, bad)
    system["readings"]["base"][1] += .01
    with pytest.raises(ValueError, match="coarse replay"):
        refine.precision_audit(system, ["base", *cases.DIRECT])
