"""An original local linear example, not a replication of Bos or ND28.

Use Python 3.9+ with no third-party packages. Coefficients and interval
intersections are exact rationals. A reading gives a closed interval with
half-width equal to half of its indicated resolution. The hidden output is
the change in SOM activity at steady state.

Serves as a self-contained regression example for NeuroDyn-Bench v2.2 Gate D:
demonstrating how mechanistic identifiability and predictive identifiability
can separate cleanly under finite reading resolution.
"""
from fractions import Fraction as F


def steady(h, c, u):
    """Steady changes in E, PV, SOM at unit time constants.

    e' = -e - p - s + uE
    p' =  e - p - s/2 + uP
    s' = -s + gE*e - gP*p + uS
    H0 has neither feedback. HP and HE have one each.
    """
    ue, up, us = map(F, u)
    gp = 4 * c / (2 + 3 * c) if h == "HP" else F(0)
    ge = 4 * c / (2 - c) if h == "HE" else F(0)
    # The largest eigenvalue of (J + J.T) / 2 is negative.
    assert (1 - ge) ** 2 + (F(1, 2) + gp) ** 2 < 4
    if h == 'HP':
        s = -c * (ue + up) + (1 + 3 * c / 2) * us
    elif h == 'HE':
        s = c * (ue - up) + (1 - c / 2) * us
    else:
        assert h == 'H0'
        s = us
    e = (ue - up) / 2 - s / 4
    p = (ue + up) / 2 - 3 * s / 4
    assert -e - p - s + ue == e - p - s / 2 + up == -s + ge * e - gp * p + us == 0
    return e, p, s


def feasible(h, public):
    """For each affine output impose the observation interval on c."""
    lo, hi = F("0.15"), F("0.30")
    for inputs, readings, resolutions in public:
        left = steady(h, lo, inputs)
        right = steady(h, hi, inputs)
        rows = list(zip(left, right, readings, resolutions))
        x0, x1 = lo, hi
        for y0, y1, y, res in rows:
            lower, upper = F(y) - F(res) / 2, F(y) + F(res) / 2
            if y0 == y1 or x0 == x1:
                if not lower <= y0 <= upper:
                    return None
                continue
            endpoints = [x0 + (v - y0) * (x1 - x0) / (y1 - y0) for v in (lower, upper)]
            lo, hi = max(lo, min(endpoints)), min(hi, max(endpoints))
            if lo > hi:
                return None
    return lo, hi


# Public measurements were rounded from HP at c = 2/9. They are passed
# explicitly so the feasibility check has no access to the true mechanism.
coarse = ("0.1",) * 3
a = (("0.2", 0, 0), ("0.1", "0.1", "0.0"), coarse)
b1 = ((0, 1, 0), ("-0.4", "0.7", "-0.2"), coarse)
b2 = ((1, 0, 0), ("0.6", "0.7", "-0.2"), coarse)
b2_precise = ((1, 0, 0), ("0.6", "0.7", "-0.22"), ("0.1", "0.1", "0.01"))
hidden = (0, 1, -1)
tolerance = F("0.05")


def audit(protocols):
    intervals = {}
    for h in ('H0', 'HP', 'HE'):
        bounds = feasible(h, protocols)
        if bounds is None:
            continue
        outputs = [steady(h, c, hidden)[-1] for c in bounds]
        intervals[h] = (min(outputs), max(outputs))
        print(f"  {h}  c={tuple(map(float, bounds))}   SOM={tuple(map(float, intervals[h]))}")
    assert intervals, "No feasible hypothesis"
    # The range may include gaps. Its diameter uses only the extremes.
    low = min(a for a, _ in intervals.values())
    high = max(b for _, b in intervals.values())
    width = high - low
    print(f"  diameter={float(width)}   common scalar prediction exists={width <= 2*tolerance}")
    return intervals, width


if __name__ == "__main__":
    for u, readings, steps in [a, b1, b2, b2_precise]:
        y = steady('HP', F(2, 9), u)
        assert all(abs(v - F(r)) < F(d) / 2 for v, r, d in zip(y, readings, steps))
    for label, obs, hypotheses, expected in [
        ("A+B1", [a, b1], {"HP", "HE"}, "0.525"),
        ("A+B1+B2", [a, b1, b2], {"HP"}, "0.125"),
        ("A+B1+B2 (finer SOM reading)", [a, b1, b2_precise], {"HP"}, "0.025"),
    ]:
        print(label)
        found, width = audit(obs)
        assert set(found) == hypotheses
        assert width == F(expected)
