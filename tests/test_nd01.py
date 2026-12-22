"""Numerical controls, public transport and independent hard failures for ND01."""
from copy import deepcopy

import numpy as np
import pytest

from neurodyn_bench.stage2.bundle import LIMIT, encode, load, no_observations, pack, swap
from neurodyn_bench.stage3 import nd01


@pytest.fixture(scope="module")
def reference():
    return nd01.build(2)


def test_metadata_exchange_and_wire_identity(tmp_path, reference):
    files, spec = reference
    assert nd01.build(2) == reference
    other, _ = nd01.build(7)
    assert files["observables.tsv"] != other["observables.tsv"]
    assert no_observations(files) == no_observations(other)
    assert swap(files, other) == (other, files)
    assert load(pack(tmp_path, "dev", files, spec)) == reference
    assert len(spec["public"]) == 4
    assert len(spec["hidden"]) == 12
    assert spec["menu"] == {}
    assert len(spec["verification"]["pairs"]) == 8
    assert spec["verification"]["max_abs_hz"] <= nd01.REFERENCE_MAX_HZ
    for trial in spec["public"] + spec["hidden"]:
        data = trial["input"]
        assert set(data) == {"circuit", "protocol", "dt_ms"}
        assert set(data["circuit"]) == {"rest", "W", "tau_ms"}
        assert set(swap(files, other)[0]) == set(files)
        assert np.shape(trial["target"]) == (
            1 + sum(p["duration_ms"] for p in data["protocol"]), 3)
    for left, right in zip(spec["hidden"][:6], spec["hidden"][6:]):
        assert left["input"]["protocol"] == right["input"]["protocol"]
        assert left["input"]["circuit"]["tau_ms"] == [10, 10, 10]
        assert right["input"]["circuit"]["tau_ms"] == [10, 6, 14]


@pytest.mark.parametrize(("seed", "structure"), [(0, "HE"), (2, "H0"), (7, "HP")])
def test_independent_correct_programs_and_faults(seed, structure):
    _, spec = nd01.build(seed)
    assert spec["structure"] == structure
    for name in nd01.SOURCES:
        out = nd01.run_trusted(name, spec)
        result = nd01.score(spec, out)
        assert len(encode(out)) < LIMIT
        assert len(result["details"]) == 24
        assert result["criteria"]["valid"]
        assert result["criteria"]["physical"]
        assert all(x["passed"] for x in result["details"] if x["protocol"] == "rest")
        assert result["passed"] == (name in ("tier1", "tier2", "tier3"))
        assert result["passed"] == (result["worst_ratio"] <= 1)
        if name == "swap":
            assert result["by_tau"] == {"equal": True, "unequal": False}
            correct = nd01.run_trusted("tier1", spec)
            for a, b, t in zip(out, correct, spec["public"] + spec["hidden"]):
                if t["tau"] == "equal":
                    assert a == b
        elif name in ("sign", "units", "euler"):
            assert result["by_tau"] == {"equal": False, "unequal": False}


def test_bundled_programs_are_standalone(reference):
    _, spec = reference
    # Only these versioned programs are trusted; never import a user submission here.
    for name, source in nd01.SOURCES.items():
        namespace = {"__name__": "submission"}
        exec(source, namespace)
        out = [namespace["simulate"](**t["input"]) for t in spec["public"] + spec["hidden"]]
        assert out == nd01.run_trusted(name, spec)


def test_known_pulse_response_at_jump_and_onset():
    circuit = {"W": np.zeros((3, 3)).tolist(), "tau_ms": [10, 6, 14], "rest": [1, 1, 1]}
    stages = [
        {"duration_ms": 2, "start": [0., 0., 0.]},
        {"duration_ms": 5, "start": [-4., 0., 0.]},
        {"duration_ms": 6, "start": [0., 0., 0.]},
    ]
    expected = np.ones((14, 3))
    expected[2:8, 0] = np.exp(-np.arange(6)/10)
    expected[7:, 0] = 1 - (1-np.exp(-.5))*np.exp(-np.arange(7)/10)
    for name in ("tier1", "tier2", "tier3"):
        for dt in nd01.DTS:
            y = nd01.PROGRAMS[name](circuit, stages, dt)
            np.testing.assert_allclose(y, expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize("value", [True, "2.0", None, np.inf, np.nan, [1.0], 10**400])
def test_invalid_output_is_not_silently_coerced(reference, value):
    _, spec = reference
    out = nd01.run_trusted("tier1", spec)
    out[-1][0][1] = value
    result = nd01.score(spec, out)
    assert not result["passed"] and not result["criteria"]["valid"]
    assert result["worst_ratio"] is None
    encode(result)


def test_count_shape_and_finiteness(reference):
    _, spec = reference
    out = nd01.run_trusted("tier3", spec)
    assert not nd01.score(spec, out[:-1])["passed"]
    assert not nd01.score(spec, out + out[:1])["passed"]
    out[5].pop()
    assert not nd01.score(spec, out)["criteria"]["valid"]


def test_convergence_is_an_independent_condition(reference):
    _, spec = reference
    out = [deepcopy(t["target"]) for t in spec["public"] + spec["hidden"]]
    x = out[-1][-1][0]
    for i, sign in [(-1, -1), (-2, 1)]:
        out[i][-1][0] += sign*.7*(nd01.ATOL + nd01.RTOL*abs(x))
    result = nd01.score(spec, out)
    assert not result["passed"]
    assert result["criteria"] == dict(valid=True, physical=True, coarse=True, fine=True,
                                       convergence=False)
    assert result["details"][-1]["convergence"]["by_population"]["E"]["worst_ms"] == 30


def test_physical_floor_separately_from_numerical_accuracy(reference):
    _, spec = deepcopy(reference)
    # An artificial zero-valued target isolates the physical floor from the tolerance.
    for t in spec["hidden"][-2:]:
        t["target"][-1][2] = 0
    out = [deepcopy(t["target"]) for t in spec["public"] + spec["hidden"]]
    out[-1][-1][2] = nd01.RATE_MIN
    assert nd01.score(spec, out)["passed"]
    out[-1][-1][2] = 2*nd01.RATE_MIN
    result = nd01.score(spec, out)
    assert result["criteria"] == dict(valid=True, physical=False, coarse=True, fine=True,
                                       convergence=True)
    assert not result["passed"]


def test_two_steps_must_each_match_reference(reference):
    _, spec = reference
    out = [deepcopy(t["target"]) for t in spec["public"] + spec["hidden"]]
    out[-1][5][2] += .2
    out[-2][5][2] += .2
    result = nd01.score(spec, out)
    assert not result["passed"]
    assert result["criteria"]["convergence"]
    assert not result["criteria"]["coarse"]
    assert not result["criteria"]["fine"]
