"""P08 deterministic development examples, with no certification inputs."""
import numpy as np
import pytest

from neurodyn_bench.stage4 import candidate, cases, envelope, inverse as inv
from neurodyn_bench.stage5 import p08_search as search


def fixture(seed, probe="SOM+"):
    system = candidate.fine_system(cases.generate(seed, "H0"))
    keys = sorted(["base", "PV-", probe])
    r, x, y = inv._inputs(system["rest"], [cases.STEPS[k] for k in keys],
                          [system["readings"][k] for k in keys])
    return r, x, y, envelope.search(r, x, y)[1]


@pytest.mark.parametrize("probe", ["SOM+", "SOM-"])
def test_h0_plateau_does_not_produce_false_witness(probe):
    r, x, y, blind = fixture(20407, probe)
    v = inv.predict_targets(r, blind, cases.JOINT)
    _, lower, upper = inv._target_intersections(v)
    assert (lower <= upper).all()
    original = (blind[:, 6:] == 0).all(axis=1)
    assert v[original, 0, 4].max() == 10. < lower[0, 4]
    assert search.refine_original(r, x, y, blind).shape == (0, 8)


def test_search_recovers_missing_interior_candidate():
    r, x, y, blind = fixture(20408)
    v = inv.predict_targets(r, blind, cases.JOINT)
    _, lower, upper = inv._target_intersections(v)
    idx = np.flatnonzero((blind[:, 6:] == 0).all(axis=1))
    worst = idx[np.minimum(v[idx]-lower, upper-v[idx]).min(axis=(1, 2)).argmin()]
    # Simulate a blind sample missing the interior. Keep two extrema and a
    # known original candidate that fails one or more of their requirements.
    sparse = blind[np.unique([worst, v[:, 2, 4].argmin(), v[:, 2, 4].argmax()])]
    _, lo, hi = inv._target_intersections(inv.predict_targets(r, sparse, cases.JOINT))
    assert np.any((v[worst] < lo) | (v[worst] > hi))
    saved = sparse.copy()
    extra = search.refine_original(r, x, y, sparse)
    assert np.array_equal(saved, sparse)
    assert extra.shape == (1, 8) and (extra[:, 6:] == 0).all()
    assert abs(inv.observations(r, extra, x, n=128)-y).max() < .00051
    result = inv.predict_targets(r, extra, cases.JOINT)
    assert ((result > lo) & (result < hi)).all()


def test_no_search_for_good_original(monkeypatch):
    r, x, y, blind = fixture(20408)
    monkeypatch.setattr(search, "minimize", lambda *a, **kw: pytest.fail("unneeded"))
    assert search.refine_original(r, x, y, blind).shape == (0, 8)
