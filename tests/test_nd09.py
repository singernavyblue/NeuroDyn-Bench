"""Development-only independent scan checks, including a missed narrow region."""
from copy import deepcopy
import json

import numpy as np
import pytest

from neurodyn_bench.stage3 import nd09


def test_gate0_thresholds_and_full_intervals():
    result, audit = nd09.certify(nd09.gate0_scan())
    assert audit["accepted"] and audit["max_gap"] < .002
    assert audit["methods"]["analytic"]["static_residual"] < 1e-8
    for k, edge in dict(isn=1.56250, unstable=8.27319, pv_paradox=3.03802,
                        som_paradox=4.20776, joint_increase=3.33184).items():
        assert len(result[k]) == 1
        assert result[k][0][0] == pytest.approx(edge, abs=1e-5)
        assert result[k][0][1] == pytest.approx(10 if k == "unstable" else 8.27319, abs=1e-5)


@pytest.mark.parametrize("case", list(nd09.stress_cases()))
def test_extremes_and_wrong_criterion(case):
    scan = nd09.stress_cases()[case]
    out, audit = nd09.certify(scan)
    assert audit["accepted"]
    json.dumps(audit, allow_nan=False)
    for key in ("analytic", "continuation", "bisection", "grid"):
        row = audit["methods"][key]
        assert row["evaluations"] > 0 and row["seconds"] > 0
    controls = audit["outputs"]
    assert nd09.compare(controls["tier1"], out)
    assert nd09.compare(controls["tier2"], out)
    assert nd09.compare(controls["tier3"], out)
    assert not nd09.compare(controls["confused"], out)
    if case == "narrow":
        left, right = out["joint_increase"][0]
        assert 0 < right-left < 0.02
        assert not audit["methods"]["bisection"]["counts_ok"]
    elif case == "multiple":
        assert len(out["joint_increase"]) == 2
    elif case == "no_crossing":
        assert not out["som_paradox"]
    else:
        assert out["unstable"][0][1] == 10


def test_reject_wrong_interval_count_nonfinite_and_endpoint_error():
    truth, _ = nd09.certify(nd09.gate0_scan())
    for value in ([], [[float("nan"), 8]], [[2, 1]], [[1, 2], [1, 3]], [[True, 8]], None):
        assert not nd09.compare({**truth, "isn": value}, truth)
    assert not nd09.compare({**truth, "extra": []}, truth)
    assert not nd09.compare({}, truth)
    actual = deepcopy(truth)
    actual["isn"][0][0] += .009
    assert nd09.compare(actual, truth)
    actual["isn"][0][0] += .002
    bad = nd09.grade(actual, truth)
    assert bad["counts_ok"] and not bad["interior_ok"] and not bad["passed"]


@pytest.mark.parametrize("structure", ["H0", "HP", "HE"])
def test_randomized_card_and_solver_agree(structure):
    rng = np.random.default_rng(821)
    scan = nd09.make_scan(rng, structure)
    assert 0.5 <= scan["pv"] <= 6 and 1 <= scan["som"] <= 3
    truth, audit = nd09.certify(scan)
    assert audit["accepted"]
    assert nd09.compare(nd09.public.analyze(scan), truth)
    assert "neurodyn_bench" not in nd09.source()


def test_reference_disagreement_freezes_scoring(monkeypatch):
    original = nd09.difference_flags

    def shifted(scan, xs):
        flags = original(scan, xs)
        flags[:, 0] &= xs > 1.6
        return flags

    monkeypatch.setattr(nd09, "difference_flags", shifted)
    _, audit = nd09.certify(nd09.gate0_scan())
    assert not audit["accepted"] and audit["max_gap"] > .002
