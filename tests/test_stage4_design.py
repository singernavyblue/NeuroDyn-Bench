"""H0 development policy checks. No hidden-system fitting or server calls."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.stats import qmc

from neurodyn_bench.f3 import Circuit, Segment, Weights, analyze, integrate
from neurodyn_bench.stage4 import design as d

REST = np.array([2.1, 3.9, 2.])


def test_design_bank_on_independent_steady_and_transient_solver():
    draws = qmc.Sobol(6, scramble=True, seed=d.SOBOL_SEED).random_base2(6)
    rows, proxy = d._bank(REST, power=6)
    for index in (0, 15, 31):
        weights = (.97+.06*draws[index])*[.8, .5, 1., .6, .3, .8]
        net = Circuit("H0", Weights(*weights))
        for j, step in enumerate(([.04, 0, 0], [.12, 0, 0], [-.12, 0, 0],
                                  [0, .12, 0], [0, -.12, 0], [0, 0, .12], [0, 0, -.12])):
            steady = net.fixed_point(net.drive_for(REST)+step, REST)
            transient = integrate(net, REST, [Segment(10, step)])[-1]
            np.testing.assert_allclose(rows[index, j], np.r_[steady, transient], atol=1e-7, rtol=0)
            if j:
                projected = proxy[index].reshape(6, 5)[j-1]
                expected = np.r_[steady, analyze(net, steady).gain]/.05
                np.testing.assert_allclose(projected[:4], expected, rtol=1e-10)


def test_trained_fixed_policy_and_incomplete_calibration():
    losses = np.ones((3, 15))
    losses[:, 4] = (.1, .2, .3)
    losses[:, 2] = (0., 0., 1.)
    assert d.train_fixed(losses.tolist()) == d.PAIRS[4]
    losses[0, 4] = np.nan
    for bad in ([], [1.]*15, np.zeros((2, 14)), losses):
        with pytest.raises(ValueError):
            d.train_fixed(bad)


def one_system(index, baseline=None, seed=3):
    samples, _ = d._bank(REST)
    measurements = np.round(samples[index], 2)
    events = []
    if baseline is None:
        baseline = measurements[0]

    def probe(arm, key):
        assert (arm, key) not in events
        events.append((arm, key))
        return measurements[1+d.MENU.index(key)]

    def evaluate(purchased):
        assert len(events) == 12  # scoring cannot influence any choices
        assert list(purchased) == sorted(purchased, key=d.MENU.index)
        for key, reading in purchased.items():
            np.testing.assert_array_equal(reading, measurements[1+d.MENU.index(key)])
        return float(len(purchased))  # placeholder verifies that readouts reached fitting

    row = d.run_arms(REST, baseline, probe, evaluate, d.PAIRS[3], seed)
    assert set(row) == set(d.ARMS)
    for arm in d.ARMS:
        assert row[arm]["protocols"] == [key for label, key in events if label == arm]
        assert row[arm]["error"] == (0 if arm == "none" else 2)
    assert row["e_first_feedback"]["protocols"][0] == row["e_first_blind"]["protocols"][0] == "E+"
    assert row["feedback"]["protocols"][0] == row["one_shot"]["protocols"][0]
    return row


def test_design_does_not_peek_or_depend_on_hidden_error():
    bank, _ = d._bank(REST)
    baseline = np.round(bank[0, 0], 2)
    choices = [one_system(i, baseline) for i in range(5)]
    for arm in ("fixed", "random", "one_shot", "e_first_blind"):
        assert len({tuple(r[arm]["protocols"]) for r in choices}) == 1
    assert len({tuple(r["feedback"]["protocols"]) for r in choices}) >= 2
    assert choices[0] == one_system(0, baseline)
    for r in choices:
        for arm in ("feedback", "e_first_feedback"):
            branch = r[arm]["design"]["branching"]
            assert 0 < branch["coverage"] <= 1 + 1e-12
            assert 0 <= branch["estimated_proxy_improvement_covered"]
            assert len(branch["action_mass"]) == 5
            assert sum(branch["action_mass"].values()) == pytest.approx(branch["coverage"])


def test_inconsistent_measurements_and_invalid_payments_raise():
    samples, _ = d._bank(REST)
    baseline = np.round(samples[0, 0], 2)
    with pytest.raises(ValueError, match="unequal paired"):
        d.run_arms(REST, baseline, lambda a, k: baseline+.01*(a=="feedback"),
                   lambda x: 0., d.PAIRS[0], 1)
    with pytest.raises(ValueError, match="pair"):
        d.run_arms(REST, baseline, None, None, ("E+", "E+"), 1)


def test_paired_system_bootstrap_reproduces_resampling_and_threshold():
    rows = [one_system(i) for i in range(4)]
    seed = 141
    delta = np.array([.4, 0., -.3, .2])
    for r, value in zip(rows, delta):
        r["one_shot"]["error"] = 2.+value
    report = d.summarize(rows, seed)
    json.dumps(report, allow_nan=False)
    assert report["n"] == 4
    assert report["bootstrap_replicates"] == 10_000
    indices = np.random.default_rng(seed).integers(4, size=(10000, 4))
    expected = np.quantile(delta[indices].mean(axis=1), .05)
    assert report["primary"]["lower95"] == pytest.approx(expected)
    assert report["primary"]["mean_improvement"] == pytest.approx(delta.mean())
    assert not report["primary"]["supported"]
    assert report["primary"]["ties"] == 1
    assert report["primary"]["wins"] == 2
    assert report["primary"]["losses"] == 1
    assert report["fixed_first"]["mean_improvement"] == 0
    altered = deepcopy(rows)
    for r in altered:
        r["feedback"]["error"] = 0.
    assert d.summarize(altered, seed)["primary"]["supported"]
    altered[0]["one_shot"]["protocols"] = ["E+"]
    with pytest.raises(ValueError, match="budget"):
        d.summarize(altered, seed)
