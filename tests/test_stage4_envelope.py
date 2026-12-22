"""Development-only regression checks for candidate generation and replay."""
import json

import numpy as np
import pytest

from neurodyn_bench.f3 import Circuit, Weights
from neurodyn_bench.stage4 import candidate, cases, envelope, inverse as inv, refine


def _sample(h, probes):
    system = candidate.fine_system(cases.generate(746551, h))
    keys = ("base", *probes)
    return (np.asarray(system["rest"]), np.asarray([cases.STEPS[k] for k in keys]),
            np.asarray([system["readings"][k] for k in keys]))


@pytest.mark.parametrize("family,probes", [("H0", cases.DIRECT), ("HE", ("E+", "E-")),
                                           ("HP", ("PV+", "SOM+"))])
def test_compatible_set_contains_v2_starts_and_rays(family, probes):
    r, x, y = _sample(family, probes)
    fits, points, meta = envelope.search(r, x, y)
    json.dumps([fits, meta], allow_nan=False)
    assert fits == candidate.fit_all(r, x, y)
    assert meta["compatible"] == len(points) and not meta["global_bound"]
    assert meta["limit_hz"] == .00051 and meta["rk4_steps"] == 64
    assert meta["families"][family]["vertices"] > 0
    lo, hi = inv.bounds("H_both")
    assert points.shape[1] == 8 and np.all((lo <= points) & (points <= hi))
    unique = {tuple(p) for p in points}
    assert len(points) == len(unique)
    initial, residuals = refine._refit(r, x, y)
    for p in initial[np.max(abs(residuals), axis=(1, 2)) <= .00051]:
        assert tuple(p) in unique
    for h, fit in fits.items():
        if fit["feasible"]:
            older = np.array(refine._explore(r, x, y, h, inv._vector(fit["params"])))
            errors = np.max(abs(inv.observations(r, older, x, n=64)-y), axis=(1, 2))
            for p in older[errors <= .0005]:
                assert tuple(p) in unique
    error = np.max(abs(inv.observations(r, points, x, n=64)-y), axis=(1, 2))
    assert .0005 < error.max() <= .00051
    # Independently check the witness nearest the boundary against the F3 solver.
    net = Circuit("H_both", Weights(**inv._dict(points[error.argmax()])))
    assert np.max(abs(np.array([cases.observation(net, r, step) for step in x])-y)) <= .00051+1e-8


def test_block_objectives_match_finite_difference_at_fixed_drive():
    r = np.array([2.1, 3.9, 2.1])
    p = np.r_[inv.BASE, .11, .18]
    actual = envelope._block_gradients(r, p, np.eye(8))

    def blocks(q):
        net = Circuit("H_both", Weights(**inv._dict(q)))
        return np.array(cases.block_effects(net, r))

    step = 1e-6
    numeric = np.array([(blocks(p+u)-blocks(p-u))/(2*step) for u in step*np.eye(8)]).T
    np.testing.assert_allclose(actual, numeric, atol=1e-7, rtol=1e-6)


def test_repeatability_and_inconsistent_evidence():
    r, x, y = _sample("HP", ("PV-", "SOM+"))
    fits, p, meta = envelope.search(r, x, y)
    repeated, q, details = envelope.search(r, x, y)
    assert fits == repeated and meta == details
    np.testing.assert_array_equal(p, q)
    y[0, 2] += 1.
    _, empty, result = envelope.search(r, x, y)
    assert empty.shape == (0, 8) and result["compatible"] == 0
