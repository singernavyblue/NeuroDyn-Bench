"""Numerical refit, evidence separation and replay of ambiguity witnesses."""
import inspect
import json

import numpy as np
import pytest

from neurodyn_bench.f3 import Circuit, Segment, Weights, analyze, integrate
from neurodyn_bench.stage4 import inverse as inv

REST = np.array([2.2, 4., 2.])
DIRECT = [[.04, 0., 0.], [.12, 0., 0.], [0., .12, 0.]]
ACTIVE = [[.04, 0., 0.], [0., -.12, 0.], [0., 0., .12]]
JOINT = [[0., a, b] for a in (.12, -.12) for b in (.12, -.12)]
HP = dict(ee=.8, ep=.5, pe=1., pp=.6, es=.3, ps=.8, se=0., sp=.2)
HE = dict(HP, se=.2, sp=0.)


def simulate(p, steps):
    net = Circuit("H_both", Weights(**p))
    drive = net.drive_for(REST)
    readings, predictions = [], []
    for step in steps:
        steady = net.fixed_point(drive+step, REST)
        transient = integrate(net, REST, [Segment(10, step)])[-1]
        readings.append(np.r_[steady, transient])
    for step in JOINT:
        steady = net.fixed_point(drive+step, REST)
        local = analyze(net, steady)
        predictions.append(np.r_[steady, local.gain, 1/local.margin])
    return np.array(readings), np.array(predictions)


def rounded(p, steps):
    return np.floor(100*simulate(p, steps)[0]+.5)/100


def test_batched_model_matches_independent_f3():
    params = [HP, HE, dict(HP, sp=0.), dict(HP, se=.18)]
    steps = DIRECT + ACTIVE[1:]
    batch = np.array([[p[k] for k in inv.KEYS] for p in params])
    observations = inv.observations(REST, batch, steps)
    predictions = inv.predict_targets(REST, batch, JOINT)
    for i, p in enumerate(params):
        y, target = simulate(p, steps)
        np.testing.assert_allclose(observations[i], y, atol=1e-7, rtol=0.)
        np.testing.assert_allclose(predictions[i], target, atol=1e-8, rtol=0.)


def test_public_fit_replicated_by_audit_without_truth_or_targets():
    readings = rounded(HP, DIRECT)
    source = inspect.getsource(inv).split("# HOST AUDIT")[0]
    scope = {}
    exec(source, scope)
    assert "audit" not in scope
    fits = scope["fit_all"](REST, DIRECT, readings, starts=8)
    assert inv.audit(REST, DIRECT, readings, JOINT, planted=HP)["fits"] == fits
    assert inv.audit(REST, DIRECT, readings, JOINT[:1])["fits"] == fits
    assert fits["HP"]["feasible"] and not fits["H0"]["feasible"]
    for h in inv.FAMILIES:
        lo, hi = inv.bounds(h)
        v = [fits[h]["params"][k] for k in inv.KEYS]
        assert np.all(lo <= v) and np.all(v <= hi)
        error = np.max(abs(simulate(fits[h]["params"], DIRECT)[0]-readings))
        assert fits[h]["max_error_hz"] == pytest.approx(error, abs=1e-7)
    assert inv.fit(REST, DIRECT, readings, "HP", starts=1)["feasible"]


@pytest.mark.parametrize("params,steps,conflict", [(HP, DIRECT, False), (HE, ACTIVE, True)])
def test_replay_all_extrema_and_common_accepted_model(params, steps, conflict):
    y = rounded(params, steps)
    report = inv.audit(REST, steps, y, JOINT, planted=params)
    json.dumps(report, allow_nan=False)
    assert report["search"]["global_bound"] is False
    assert report["mechanism"]["status"] == "counterexample_found"
    assert report["parameters"]["status"] == "counterexample_found"
    assert report["mechanism"]["fitted_families"] == [
        h for h in inv.FAMILIES if report["fits"][h]["feasible"]]
    predictions = []
    witnesses = report["witnesses"]
    for p in witnesses:
        obs, target = simulate(p, steps)
        assert np.max(abs(obs-y)) <= .005 + 1e-8
        predictions.append(target)
    for k, v in report["parameters"]["ranges"].items():
        assert witnesses[v["low_id"]][k] == min(p[k] for p in witnesses) == v["low"]
        assert witnesses[v["high_id"]][k] == max(p[k] for p in witnesses) == v["high"]
    pred = report["prediction"]
    assert pred["frozen"] == conflict
    assert (pred["common_id"] is None) == conflict
    assert (pred["n_conflicts"] > 0) == conflict
    assert len(pred["targets"]) == len(JOINT)*5
    for i, row in enumerate(pred["targets"]):
        values = np.array(predictions).reshape(len(witnesses), -1)[:, i]
        radii = 1+.02*values if row["field"] == "tau" else .05
        low, high = max(values-radii), min(values+radii)
        assert row["low"] == pytest.approx(min(values), abs=1e-8)
        assert row["high"] == pytest.approx(max(values), abs=1e-8)
        assert row["accepted_low"] == pytest.approx(low, abs=1e-8)
        assert row["accepted_high"] == pytest.approx(high, abs=1e-8)
        assert row["conflict"] == (low > high)
        if not conflict:
            assert low-1e-8 <= values[pred["common_id"]] <= high+1e-8


def test_relative_time_tolerance_uses_both_references():
    v = np.zeros((2, 2, 5))
    v[:, :, 4] = [[10., 10.], [12.42, 12.6]]
    targets, low, high = inv._target_intersections(v)
    assert targets[4]["band"] == "overlap" and low[0, 4] < high[0, 4]
    assert targets[9]["band"] == "disjoint" and low[1, 4] > high[1, 4]


def test_inconsistent_cells_are_unresolved_and_invalid_truth_rejected():
    y = rounded(HE, ACTIVE)
    y[1, 0] += 1.
    a = inv.audit(REST, ACTIVE, y, JOINT)
    assert not a["witnesses"] and a["prediction"]["frozen"]
    assert a["prediction"]["status"] == "insufficient_evidence"
    with pytest.raises(ValueError):
        inv.audit(REST, ACTIVE, y, JOINT, planted=HE)
    with pytest.raises(ValueError):
        inv.fit(REST, DIRECT, y[:, :3], "H0")
