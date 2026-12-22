"""Predeclared development checks in docs/f3_gate0.md. Never reads cert/test."""

import platform
from itertools import combinations

import numpy as np
import scipy
from scipy.optimize import bisect

from .integration import Segment, integrate, rk4
from .model import STRUCTURES, Circuit, Weights, analyze, margin
from .verification import numerical_jacobian, numerical_local

SEED = 20261222
GROUPS = 32
HE_SCAN = Circuit("HE", Weights(es=0.8, ps=0.0))
BRACKETS = {
    "isn": (1.0, 2.0),
    "unstable": (8.0, 9.0),
    "pv_paradox": (2.8, 3.2),
    "som_paradox": (4.0, 5.0),
    "joint_increase": (3.2, 4.0),
}


def max_abs(a):
    if not np.isfinite(a).all():
        raise ArithmeticError("Non-finite measurement")
    return float(np.max(np.abs(a)))


def rate_ticks(rates):
    """Nonnegative observations at 0.01 Hz, with half-ticks rounded up."""
    return np.floor(np.asarray(rates) * 100 + 0.5).astype(np.int64)


def _spectrum(matrix):
    """Canonical JSON representation as [real, imaginary] pairs."""
    return [[float(v.real), float(v.imag)] for v in np.sort_complex(np.linalg.eigvals(matrix))]


def trajectory_errors(net, rest, protocol, ref):
    coarse = rk4(net, rest, protocol, 0.5)
    fine = rk4(net, rest, protocol, 0.25)
    if min(ref.min(), coarse.min(), fine.min()) < -1e-10:
        raise ArithmeticError("Negative rate")
    return {
        "coarse_vs_reference_hz": max_abs(coarse - ref),
        "fine_vs_reference_hz": max_abs(fine - ref),
        "halving_hz": max_abs(coarse - fine),
    }


def check_pathways():
    """Figure 1 opposing modulation at the published time constants."""
    rest = (5.0, 5.0, 2.5)
    protocol = (Segment(50), Segment(300, (0.0, 0.0, 1.0)))
    cases = {}
    for key, es, ps, sign in (("direct", 0.2, 0.0, -1), ("indirect", 0.0, 0.2, 1)):
        net = Circuit("H0", Weights(es=es, ps=ps))
        ref = integrate(net, rest, protocol)
        delta = float(ref[-1, 0] - rest[0])
        errors = trajectory_errors(net, rest, protocol, ref)
        cases[key] = {
            "delta_e_hz": delta,
            "errors": errors,
            "passed": sign * delta >= 1.0 and max(errors.values()) <= 1e-4,
        }
    return {"cases": cases, "passed": all(row["passed"] for row in cases.values())}


def _edge(key, method):
    """Locate a pre-bracketed entry. No claim about crossings outside this bracket."""

    def sign(x):
        state = method(HE_SCAN, (x, 1.0, 2.0))
        if key == "joint_increase" and state.margin_slope is None:
            raise ArithmeticError(f"Undefined slope in joint-increase bracket at {x} Hz")
        return 1 if state.labels()[key] else -1

    a, b = BRACKETS[key]
    if sign(a) != -1 or sign(b) != 1:
        raise ArithmeticError(f"{key}: no expected entry between {a} and {b}")
    return float(bisect(sign, a, b, xtol=1e-7))


def check_scan():
    edges = {}
    for key in BRACKETS:
        exact, numerical = _edge(key, analyze), _edge(key, numerical_local)
        edges[key] = {
            "analytic_hz": exact,
            "numerical_hz": numerical,
            "error_hz": abs(exact - numerical),
        }
    points = []
    for x in (1.0, 2.0, 3.2, 4.0, 5.0, 9.0):
        r = (x, 1.0, 2.0)
        u = HE_SCAN.drive_for(r)
        a, b = analyze(HE_SCAN, r), numerical_local(HE_SCAN, r)
        jac = HE_SCAN.jacobian(r, u)
        jac_fd = numerical_jacobian(HE_SCAN, r, u)
        err_j = max_abs(jac - jac_fd)
        ok = a.labels() == b.labels() and err_j <= 1e-7
        errors = {"jacobian_per_ms": err_j}
        if a.margin > 0 and b.margin > 0:
            if a.margin_slope is None or b.margin_slope is None:
                raise ArithmeticError(f"Undefined slope at stable scan anchor {x} Hz")
            errors.update(
                response=max_abs(a.response - b.response),
                gain_slope=abs(a.gain_slope - b.gain_slope),
                margin_slope=abs(a.margin_slope - b.margin_slope),
            )
            ok &= (
                errors["response"] <= 1e-5
                and errors["gain_slope"] <= 1e-4
                and errors["margin_slope"] <= 1e-5
            )
        if x == 5.0:
            ok &= a.labels()["joint_increase"]
        if x == 9.0:
            spectra = {
                "e_hz": x,
                "time_per_ms": _spectrum(jac),
                "numerical_per_ms": _spectrum(jac_fd),
                "paper": _spectrum(HE_SCAN.paper_matrix(r)),
            }
        points.append(
            {
                "e_hz": x,
                "labels": a.labels(),
                "errors": errors,
                "time_margin_per_ms": a.margin,
                "numerical_margin_per_ms": b.margin,
                "paper_margin": margin(HE_SCAN.paper_matrix(r)),
                "gain_slope": a.gain_slope,
                "margin_slope": a.margin_slope,
                "passed": ok,
            }
        )
    passed = all(e["error_hz"] <= 0.002 for e in edges.values()) and all(
        p["passed"] for p in points
    )
    return {"edges": edges, "points": points, "spectra": spectra, "passed": passed}


def matched_draws():
    """Draw once per group. No replacement of discarded or failed samples."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    for _ in range(GROUPS):
        rest = rng.uniform([1.9, 3.5, 1.8], [2.4, 4.5, 2.2])
        base = rng.uniform(0.97, 1.03, 6) * [0.8, 0.5, 1.0, 0.6, 0.3, 0.8]
        yield rest, Weights(*base, *rng.uniform(0.16, 0.24, 2))


def check_group(rest, weights):
    """Filter only by positivity and stability, never by discriminability."""
    probes = 0.12 * np.eye(3)
    solutions = {}
    min_margin, max_residual = np.inf, 0.0
    reasons = []
    for name in STRUCTURES:
        net = Circuit(name, weights)
        u0 = net.drive_for(rest)
        rates = []
        for label, change in zip(("rest", "E", "PV", "SOM"), (np.zeros(3), *probes)):
            u = u0 + change
            r = net.fixed_point(u, rest) if label != "rest" else rest
            residual = max_abs(net.residual(r, u))
            if residual > 1e-9:
                raise ArithmeticError(f"{name}/{label} residual {residual}")
            max_residual = max(max_residual, residual)
            m = margin(net.jacobian(r, u))
            min_margin = min(min_margin, m)
            if np.min(r) <= 0 or m < 0.01:
                reasons.append(f"{name}/{label}: min rate {float(r.min())}, margin {m}")
            if label != "rest":
                rates.append(r)
        solutions[name] = np.asarray(rates)
    record = {
        "retained": not reasons,
        "rejected_for": reasons,
        "min_margin_per_ms": min_margin,
        "max_residual_hz": max_residual,
    }
    if reasons:
        return record

    root_errors, trajectory = [], []
    for name, rates in solutions.items():
        net = Circuit(name, weights)
        for probe, equilibrium in zip(probes, rates):
            t = integrate(net, rest, (Segment(1000, tuple(probe)),))
            root_errors.append(max_abs(t[-1] - equilibrium))
            trajectory.append(trajectory_errors(net, rest, (Segment(40, tuple(probe)),), t[:41]))

    gaps = {}
    for a, b in combinations(("H0", "HP", "HE"), 2):
        delta = solutions[a] - solutions[b]
        i, j = np.unravel_index(np.argmax(np.abs(delta)), delta.shape)
        gap = max_abs(delta)
        rounded = not np.array_equal(rate_ticks(solutions[a]), rate_ticks(solutions[b]))
        gaps[f"{a}-{b}"] = {
            "gap_hz": gap,
            "probe": ("E", "PV", "SOM")[i],
            "readout": ("E", "PV", "SOM")[j],
            "separated_after_rounding": rounded,
            "passed": gap >= 0.02 and rounded,
        }
    maxima = {k: max(t[k] for t in trajectory) for k in trajectory[0]}
    passed = (
        max(root_errors) <= 1e-4
        and max(maxima.values()) <= 1e-4
        and all(g["passed"] for g in gaps.values())
    )
    return dict(
        **record,
        max_endpoint_error_hz=max(root_errors),
        max_trajectory=maxima,
        differences=gaps,
        passed=passed,
    )


def check_matched():
    rows = []
    for group, (rest, weights) in enumerate(matched_draws()):
        try:
            row = check_group(rest, weights)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            row = {"retained": False, "passed": False, "failure": str(exc)}
        rows.append(dict(group=group, **row))
    kept = [r for r in rows if r["retained"]]
    result = {
        "seed": SEED,
        "sampled": len(rows),
        "retained": len(kept),
        "groups": rows,
        "passed": (
            len(rows) == GROUPS
            and len(kept) >= 29
            and all(r["passed"] for r in kept)
            and all("failure" not in r for r in rows)
        ),
    }
    if kept:
        result.update(
            min_gap_hz=min(g["gap_hz"] for r in kept for g in r["differences"].values()),
            worst_endpoint_hz=max(r["max_endpoint_error_hz"] for r in kept),
            worst_trajectory_hz=max(max(r["max_trajectory"].values()) for r in kept),
            worst_residual_hz=max(r["max_residual_hz"] for r in kept),
        )
    return result


def run_gate0():
    report = {
        "stage": 1,
        "gate": "0",
        "split": "dev",
        "protocol": "docs/f3_gate0.md v1",
        "scope": "Matched-parameter response separation only. No inverse-identifiability claim.",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    for key, check in (
        ("pathways", check_pathways),
        ("scan", check_scan),
        ("matched", check_matched),
    ):
        try:
            report[key] = check()
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            report[key] = {"passed": False, "failure": str(exc)}
    report["passed"] = all(report[key]["passed"] for key in ("pathways", "scan", "matched"))
    return report
