"""Piecewise-linear external stimuli and two independently integrated trajectories."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .model import Circuit, triple


@dataclass(frozen=True)
class Segment:
    """Absolute drive increment relative to baseline. A missing end gives a step."""

    duration_ms: int
    start: tuple[float, float, float] = (0.0, 0.0, 0.0)
    end: tuple[float, float, float] | None = None

    def __post_init__(self):
        if type(self.duration_ms) is not int or self.duration_ms <= 0:
            raise ValueError("Duration must be a positive whole number of ms")
        for key in ("start", "end"):
            v = getattr(self, key)
            if v is not None:
                object.__setattr__(self, key, tuple(map(float, triple(v, key))))
        if self.start is None:
            raise ValueError("A segment requires an initial drive")


def integrate(net: Circuit, rest, protocol):
    """High-precision DOP853. Restart at jumps, return all integer-ms samples."""
    r = triple(rest, "rest")
    base = net.drive_for(r)
    samples = [r[None, :]]
    for seg in protocol:
        u0 = base + seg.start
        slope = (base + seg.end - u0) / seg.duration_ms if seg.end is not None else 0.0
        sol = solve_ivp(
            lambda t, y, start=u0, rate=slope: net.rhs(y, start + rate * t),
            (0.0, seg.duration_ms),
            r,
            t_eval=np.arange(1, seg.duration_ms + 1),
            method="DOP853",
            atol=1e-12,
            rtol=1e-11,
        )
        if not sol.success or sol.y.shape != (3, seg.duration_ms) or not np.isfinite(sol.y).all():
            raise ArithmeticError(sol.message)
        samples.append(sol.y.T)
        r = sol.y[:, -1]
    return np.concatenate(samples)


def scalar_field(net: Circuit):
    """Independent scalar equations for the RK4 and finite-difference checks."""
    w = net.weights
    se = w.se if net.structure in ("HE", "H_both") else 0.0
    sp = w.sp if net.structure in ("HP", "H_both") else 0.0
    t_e, t_p, t_s = net.tau_ms

    def field(y, u):
        e, p, s = y
        qe = max(0.0, u[0] + w.ee * e - w.ep * p - w.es * s)
        qp = max(0.0, u[1] + w.pe * e - w.pp * p - w.ps * s)
        qs = max(0.0, u[2] + se * e - sp * p)
        return np.array(
            [(0.25 * qe * qe - e) / t_e, (0.25 * qp * qp - p) / t_p, (0.25 * qs * qs - s) / t_s]
        )

    return field


def rk4(net: Circuit, rest, protocol, dt_ms):
    """Fixed-step reference, including the left limit at a segment's last step."""
    dt = float(dt_ms)
    if not np.isfinite(dt) or dt <= 0 or dt > 1 or abs(1 / dt - round(1 / dt)) > 1e-10:
        raise ValueError("Step must be a positive divisor of 1 ms")
    n = round(1 / dt)
    y = triple(rest, "rest").copy()
    base = net.drive_for(y)
    f = scalar_field(net)
    rows = [y.copy()]
    with np.errstate(over="raise", invalid="raise"):
        for seg in protocol:
            a = base + seg.start
            b = a if seg.end is None else base + seg.end
            count = seg.duration_ms * n
            delta = (b - a) / count
            for k in range(count):
                u = a + k * delta
                mid = u + 0.5 * delta
                k1 = f(y, u)
                k2 = f(y + 0.5 * dt * k1, mid)
                k3 = f(y + 0.5 * dt * k2, mid)
                k4 = f(y + dt * k3, u + delta)
                y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                if (k + 1) % n == 0:
                    rows.append(y.copy())
    return np.asarray(rows)
