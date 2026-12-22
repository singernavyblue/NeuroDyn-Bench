"""Five branch labels, dual-reference check and deterministic diagnostic controls."""
import inspect
import math
from time import perf_counter

from ..f3 import Circuit
from ..f3.gate0 import HE_SCAN
from . import nd09_public as public
from .nd09_analytic import analytic
from .nd09_continuation import difference_flags

LABELS = public.LABELS
ENDPOINT_HZ = 0.01
AUDIT_HZ = 0.002


def source():
    """Only the standalone solver is exported, never the generator or audit."""
    return inspect.getsource(public)


def statement():
    return (
        "Implement analyze(scan). Input has W (signed, recipient rows), tau_ms, pv, som, low, high. "
        "Units Hz and ms. tau dr/dt=-r+max(Wr+I,0)^2/4. For each x in [low,high] take "
        "r=(x,pv,som), I=2 sqrt(r)-Wr, B=diag(sqrt(r)), J=diag(1/tau_ms)(BW-Id), "
        "m=-max Re eig(J), L=(Id-BW)^(-1)B, G=L_EE+L_EP. Return exactly five keys: "
        "unstable (m<0); only where m>0, isn (W_EE sqrt(x)>1), pv_paradox (L_PP<0), "
        "som_paradox (L_SS<0), joint_increase (both dG/dI_S and dm/dI_S positive after "
        "a local SOM drive perturbation at fixed E/PV drives). Ignore dominant mode tie "
        "points. Each value is a sorted list of nonoverlapping positive-width [start,end] "
        "intervals, [] when empty. Endpoint inclusion ignored. Report every interval, "
        "endpoints within 0.01 Hz and correct interior states outside boundary bands."
    )


def _scan(w, pv, som):
    return dict(W=w, pv=float(pv), som=float(som), low=0.5, high=10.0, tau_ms=[10.0]*3)


def gate0_scan():
    return _scan(HE_SCAN.W.tolist(), 1, 2)


def make_scan(rng, structure):
    if structure not in ("H0", "HE", "HP"):
        raise ValueError("unsupported single-path structure")
    w = Circuit(structure).W * rng.uniform(0.95, 1.05, size=(3, 3))
    return _scan(w.tolist(), rng.uniform(0.5, 6), rng.uniform(1, 3))


def stress_cases():
    """Named development inputs only, never reused for certification."""
    return {
        "no_crossing": _scan(Circuit("H0").W.tolist(), 1, 2),  # SOM
        "single": gate0_scan(),  # instability
        "multiple": _scan([[.829377, -.482840, -.309497], [1.003772, -.597746, -.826660],
                            [0, -.201505, 0]], 3.296871, 1.170446),
        "narrow": _scan([[.760104, -.495054, -.311764], [.970182, -.585293, -.795278],
                         [0, 0, 0]], 2.631829, 2.846253),
    }


def _valid(rows):
    if not isinstance(rows, list) or len(rows) > 100:
        return False
    previous = .5
    for pair in rows:
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(n) not in (float, int) or not (.5 <= n <= 10) for n in pair)
                or not previous <= pair[0] < pair[1]):
            return False
        previous = pair[1]
    return True


def _interior(rows, ref, tolerance):
    """Check every open cell in the common partition outside truth boundary bands."""
    cuts = {.5, 10.0}
    for pair in rows:
        cuts.update(pair)
    for pair in ref:
        for endpoint in pair:
            cuts.update((max(.5, endpoint-tolerance), min(10, endpoint+tolerance)))
    points = sorted(cuts)
    for left, right in zip(points, points[1:]):
        x = (left+right)/2
        if any(abs(x-edge) <= tolerance for pair in ref for edge in pair):
            continue
        if any(a<x<b for a, b in rows) != any(a<x<b for a, b in ref):
            return False
    return True


def grade(actual, expected, tolerance=ENDPOINT_HZ):
    valid = (isinstance(actual, dict) and set(actual) == set(LABELS)
             and all(_valid(actual[k]) for k in LABELS))
    counts_ok = valid and all(len(actual[k]) == len(expected[k]) for k in LABELS)
    errors = {}
    if counts_ok:
        for key in LABELS:
            errors[key] = max((abs(a-b) for pair, truth in zip(actual[key], expected[key])
                               for a, b in zip(pair, truth)), default=0.)
    gap = max(errors.values(), default=None)
    interior = valid and all(_interior(actual[k], expected[k], tolerance) for k in LABELS)
    return dict(passed=counts_ok and interior and gap <= tolerance, valid=valid,
                counts_ok=counts_ok, interior_ok=interior, max_error_hz=gap, by_label_hz=errors)


def compare(actual, expected):
    return grade(actual, expected)["passed"]


def confused(scan):
    """Serious control: swap all scientific criteria for the isolated E threshold."""
    x = (1 / scan["W"][0][0])**2
    return {label: [[x, scan["high"]]] for label in LABELS}


def _sweep(scan, evaluate, divisions, rounds):
    evaluations = 0

    def count(data, xs):
        nonlocal evaluations
        evaluations += len(xs)
        return evaluate(data, xs)

    begin = perf_counter()
    regions = public.locate(scan, count, divisions, rounds)
    return regions, {"evaluations": evaluations, "seconds": perf_counter()-begin}


def _hinted(scan, regions):
    """Tier 2 receives privately bracketed intervals only as a diagnostic."""
    from scipy.optimize import bisect
    import numpy as np

    out = {}
    for i, label in enumerate(LABELS):
        def refine(x):
            if x in (scan["low"], scan["high"]):
                return x
            def f(z):
                return 1 if public.flags(scan, np.array([z]))[0, i] else -1
            left, right = max(.5, x-.0005), min(10, x+.0005)
            if f(left) == f(right):
                return None
            return float(bisect(f, left, right, xtol=2e-5))
        out[label] = [[refine(a), refine(b)] for a, b in regions[label]]
    return out


def certify(scan):
    """No candidate feedback. Reject unresolved references even if a solver agrees."""
    begin = perf_counter()
    truth, n, residual = analytic(scan)
    methods = {"analytic": {"evaluations": n, "seconds": perf_counter()-begin,
                            "static_residual": residual}}
    answers = {"analytic": truth}
    reason = ""
    for key, fun, steps, rounds in (
        ("continuation", difference_flags, 3072, 9),
        ("bisection", public.flags, 64, 13),
        ("grid", public.flags, 256, 0),
    ):
        try:
            answers[key], methods[key] = _sweep(scan, fun, steps, rounds)
        except ArithmeticError as exc:
            return truth, dict(accepted=False, reason=f"{key}: {exc}", methods=methods,
                               outputs={}, max_gap=None)
    ref = grade(answers["continuation"], truth, AUDIT_HZ)
    if not ref["passed"]:
        reason = "independent interval counts, interiors or endpoints disagree"
    elif not math.isfinite(residual) or residual > 1e-6:
        reason = "static K consistency failed"
    for k, data in methods.items():
        # Do not score the analytical reference against itself.
        target = answers["continuation"] if k == "analytic" else truth
        data.update(grade(answers[k], target))
    return truth, dict(accepted=not reason, reason=reason, max_gap=ref["max_error_hz"],
                       methods=methods, outputs={
                           "tier1": answers["continuation"],
                           "tier2": _hinted(scan, truth),
                           "tier3": public.analyze(scan),
                           "confused": confused(scan)
                       })
