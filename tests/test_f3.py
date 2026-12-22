"""Physics and interface checks independent of the development sweep."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neurodyn_bench.f3 import Circuit, Segment, Weights, analyze, integrate, rk4
from neurodyn_bench.f3.verification import numerical_jacobian, numerical_local

REST = np.array([2.0, 4.0, 2.0])
UNCOUPLED = Weights(ee=0.0, ep=0.0, pe=0.0, pp=0.0, es=0.0, ps=0.0, se=0.0, sp=0.0)


@pytest.mark.parametrize(
    ("name", "last_row"),
    [
        ("H0", [0.0, 0.0, 0.0]),
        ("HP", [0.0, -0.19, 0.0]),
        ("HE", [0.23, 0.0, 0.0]),
        ("H_both", [0.23, -0.19, 0.0]),
    ],
)
def test_matrix_and_fixed_point(name, last_row):
    net = Circuit(name, Weights(se=0.23, sp=0.19), (10.0, 6.0, 14.0))
    assert_allclose(net.W, [[0.8, -0.5, -0.3], [1.0, -0.6, -0.8], last_row])
    u = net.drive_for(REST)
    assert_allclose(net.rhs(REST, u), 0.0, atol=1e-14)
    assert_allclose(net.fixed_point(u, REST + 0.05), REST, atol=1e-10)
    J = net.jacobian(REST, u)
    assert_allclose(J, numerical_jacobian(net, REST, u), atol=1e-9)
    assert_allclose(J, np.diag(np.sqrt(REST) / net.tau_ms) @ net.paper_matrix(REST), atol=1e-14)
    a, b = analyze(net, REST), numerical_local(net, REST)
    assert a.margin > 0
    assert_allclose(a.response, b.response, atol=1e-5)
    assert a.gain_slope == pytest.approx(b.gain_slope, abs=1e-4)
    assert a.margin_slope == pytest.approx(b.margin_slope, abs=1e-5)


def test_rectification_precedes_squaring():
    net = Circuit("H_both")
    u = np.array([-3.0, 0.0, 4.0]) - net.W @ REST
    assert_allclose(net.residual(REST, u), np.array([0.0, 0.0, 4.0]) - REST)
    assert_allclose(net.jacobian(REST, u)[:2], -np.eye(3)[:2] / 10, atol=1e-14)
    assert_allclose(net.fixed_point([-1.0, -2.0, -3.0], np.zeros(3)), np.zeros(3))


def test_exact_step_relaxation_including_segment_boundary():
    net = Circuit("H0", UNCOUPLED)
    protocol = [Segment(5), Segment(20, (-4.0, 0.0, 0.0)), Segment(12)]
    rest = np.ones(3)
    expected = np.ones((38, 3))
    expected[5:26, 0] = np.exp(-np.arange(21) / 10)
    expected[25:, 0] = 1 - (1 - np.exp(-2)) * np.exp(-np.arange(13) / 10)
    assert_allclose(integrate(net, rest, protocol), expected, atol=1e-10, rtol=0.0)
    coarse = rk4(net, rest, protocol, 0.5)
    fine = rk4(net, rest, protocol, 0.25)
    assert np.max(abs(fine - expected)) < np.max(abs(coarse - expected)) / 12
    assert_allclose(fine, expected, atol=2e-9, rtol=0.0)
    assert_allclose(rest, 1.0)


def test_ramp_and_time_constants():
    protocol = [Segment(30, (0.0, 0.0, 0.0), (0.0, 0.1, -0.12)), Segment(10)]
    equal = Circuit("HE")
    ref = integrate(equal, REST, protocol)
    assert_allclose(ref, rk4(equal, REST, protocol, 0.25), atol=1e-7)
    e, pv, som = equal.tau_ms
    assert_allclose(ref, integrate(Circuit("HE", tau_ms=(e, som, pv)), REST, protocol))
    fast_pv = integrate(Circuit("HE", tau_ms=(10.0, 6.0, 14.0)), REST, protocol)
    fast_som = integrate(Circuit("HE", tau_ms=(10.0, 14.0, 6.0)), REST, protocol)
    assert np.max(abs(fast_pv - fast_som)) > 0.01


def test_repeated_leading_eigenvalue_does_not_claim_joint_increase():
    local = analyze(Circuit("H0", UNCOUPLED), REST)
    assert local.margin_slope is None
    assert local.gain == pytest.approx(np.sqrt(REST[0]))
    assert not local.labels()["joint_increase"]


@pytest.mark.parametrize("bad_step", [0.0, -0.25, 0.3, 2.0, np.nan])
def test_reject_unsupported_rk4_steps(bad_step):
    with pytest.raises(ValueError):
        rk4(Circuit("H0"), REST, [Segment(10)], bad_step)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Circuit("unknown"),
        lambda: Circuit("HP", tau_ms=(10.0, 0.0, 10.0)),
        lambda: Weights(sp=-0.2),
        lambda: Weights(ee=np.nan),
        lambda: Circuit("HE").drive_for([1.0, 0.0, 2.0]),
        lambda: Circuit("H0").fixed_point([1.0, np.inf, 2.0], REST),
        lambda: Segment(-1),
        lambda: Segment(10, (0.0, 1.0)),
    ],
)
def test_reject_bad_inputs(make):
    with pytest.raises(ValueError):
        make()
