"""P07 scientific thresholds, multi-output intersection and cut regressions."""
import json

import numpy as np
import pytest

from neurodyn_bench.stage4 import candidate, cases, controls, inverse as inv, p07


def test_batched_cuts_match_original_drive_and_no_spurious_zero_change():
    s = cases.generate(72331, "HE")
    r = np.array(s["rest"])
    p = inv._vector(s["params"])
    ps = np.tile(p, (10, 1))
    ps[:, -1] = np.linspace(0, .24, len(ps))
    ps[1, -2] = 0
    ps[2, -2:] = 0
    vals = p07.block_values(r, ps)
    assert vals.shape == (len(ps), 2)
    assert vals[0, 0] == vals[1, 1] == vals[2, 0] == vals[2, 1] == 0
    for v, q in zip(vals, ps):
        net = cases.Circuit("H_both", cases.Weights(**inv._dict(q)))
        np.testing.assert_allclose(v, cases.block_effects(net, r), rtol=0, atol=1e-8)


def test_common_parameter_is_required_and_tau_acceptance_depends_on_reference():
    values = np.ones((2, 4, 5))
    values[:, 2, 4] = [10., 12.44]
    blocks = np.zeros((2, 2))
    t, _, ok20, _ = p07.ranges(values, blocks)
    assert not any(row["conflict"] for row in t)
    assert not ok20.any()   # interval overlap alone does not produce an executable candidate
    values[1, 2, 4] = 12.45
    t, _, _, _ = p07.ranges(values, blocks)
    assert t[14]["conflict"] and t[14]["field"] == "tau"
    values[:, 2, 4] = [10., 10.1]
    blocks[:, 0] = [0., .02]
    _, _, ok20, ok22 = p07.ranges(values, blocks)
    assert ok20.tolist() == [True, True] and ok22.tolist() == [False, True]
    blocks[0, 0] = 1e-13
    assert not p07.ranges(values, blocks)[3][0]
    blocks[0, 0] = -.02
    assert p07.ranges(values, blocks)[1][0]["conflict"]


@pytest.mark.parametrize("family", cases.STRUCTURES)
def test_all_retained_extrema_and_common_candidate(family):
    system = candidate.fine_system(cases.generate(613435, family))
    a = p07.audit(system, ("PV-", "SOM+"))
    json.dumps(a, allow_nan=False)
    assert a["summary"]["status22"] == "no_conflict_under_search"
    for entry in a["targets"]+a["effects"]:
        for bound in ("low", "high"):
            assert str(entry[bound+"_id"]) in a["witnesses"]
    assert a["common22_id"] != a["truth_id"]
    model = a["witnesses"][str(a["common22_id"])]
    values = controls.simulate(system, a["keys"], model)
    assert np.max(abs(np.array(values[:3])-[system["readings"][k] for k in a["keys"]])) <= .00051
    for y, target in zip(np.r_[np.ravel(values[3:7]), values[-1]], a["targets"]+a["effects"]):
        assert target["accepted_low"] <= y <= target["accepted_high"]


def test_truth_alone_is_not_a_certificate(monkeypatch):
    s = candidate.fine_system(cases.generate(5671, "HE"))
    def empty(rest, steps, data):
        return (candidate.fit_all(rest, steps, data), np.empty((0, 8)),
                {"lp_fallbacks": 0, "hull_errors": 0})
    monkeypatch.setattr(p07.envelope, "search", empty)
    audit = p07.audit(s, cases.DIRECT)
    assert audit["summary"]["status20"] == "insufficient_evidence"
    assert audit["summary"]["status22"] == "insufficient_evidence"
    assert audit["common20_id"] is None and audit["common22_id"] is None
