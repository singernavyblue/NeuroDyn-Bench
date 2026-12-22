"""Independent trusted programs. Each receives only the public callable arguments."""
from inspect import getsource


def _scalar(circuit, protocol, dt_ms, euler=False):
    """Fixed-step scalar RK4, with the same forward Euler ablation on request."""
    from math import sqrt

    e0, p0, s0 = circuit["rest"]
    w, tau = circuit["W"], circuit["tau_ms"]
    drive = [2 * sqrt(x) for x in circuit["rest"]]
    # W*(r-r0)+2*sqrt(r0) preserves rest even in the sign-error control.
    def rate(y, i, stim):
        a, b, c = w[i]
        h = drive[i] + a*(y[0]-e0) + b*(y[1]-p0) + c*(y[2]-s0) + stim
        return (max(0., h)**2 / 4 - y[i]) / tau[i]

    def add(y, k, t):
        return [x + t*v for x, v in zip(y, k)]

    n = round(1 / dt_ms)
    if dt_ms <= 0 or n * dt_ms != 1:
        raise ValueError("step must divide 1 ms")
    y = [e0, p0, s0]
    out = [y]
    for seg in protocol:
        count = seg["duration_ms"] * n
        start = seg["start"]
        delta = [(v-u)/count for u,v in zip(start, seg.get("end", start))]
        def f(state, index):
            return [rate(state, i, start[i] + index*delta[i]) for i in range(3)]
        for j in range(count):
            a = f(y, j)
            if euler:
                y = add(y, a, dt_ms)
            else:
                b = f(add(y, a, dt_ms/2), j+0.5)
                c = f(add(y, b, dt_ms/2), j+0.5)
                d = f(add(y, c, dt_ms), j+1)
                y = [v + dt_ms*(k+2*l+2*m+o)/6 for v,k,l,m,o in zip(y,a,b,c,d)]
            if (j+1) % n == 0:
                out.append(y)
    return out


def _hinted(circuit, protocol, dt_ms):
    """Expert cue: restart an adaptive integrator on each side of input jumps."""
    import numpy as np
    from scipy.integrate import solve_ivp

    W = np.array(circuit["W"])
    tau = np.array(circuit["tau_ms"])
    r = np.array(circuit["rest"])
    base = 2*np.sqrt(r) - W @ r
    out = [r.tolist()]
    for seg in protocol:
        duration = seg["duration_ms"]
        lo = np.array(seg["start"])
        hi = np.array(seg.get("end", lo))
        def field(time, y):
            u = (1-time/duration)*lo + (time/duration)*hi
            return (np.maximum(W @ y + base + u, 0)**2/4 - y)/tau
        solution = solve_ivp(field, (0, duration), r, method="RK45",
                             max_step=dt_ms, t_eval=np.arange(1, duration+1),
                             rtol=1e-8, atol=1e-10)
        if not solution.success:
            raise ArithmeticError("integration failure")
        r = solution.y[:, -1]
        out.extend(solution.y.T.tolist())
    return out


def simulate(circuit, protocol, dt_ms):
    """Public vector implementation: fourth-order Runge-Kutta 3/8 rule."""
    import numpy as np

    W = np.asarray(circuit["W"], dtype=float)
    tau = np.asarray(circuit["tau_ms"], dtype=float)
    r = np.array(circuit["rest"], dtype=float)
    offset = 2*np.sqrt(r) - W @ r
    n = round(1/dt_ms)
    if dt_ms <= 0 or n * dt_ms != 1:
        raise ValueError("step must divide 1 ms")
    history = [r]
    for seg in protocol:
        duration = seg["duration_ms"]
        start = np.array(seg["start"])
        change = (np.asarray(seg.get("end", start)) - start)/duration
        def slope(y, t):
            x = np.maximum(0., W @ y + offset + start + t*change)
            return dt_ms * (x*x/4 - y)/tau
        for j in range(duration * n):
            a = slope(r, j*dt_ms)
            b = slope(r + a/3, (j + 1/3)*dt_ms)
            c = slope(r - a/3 + b, (j + 2/3)*dt_ms)
            d = slope(r + a - b + c, (j+1)*dt_ms)
            r = r + (a + 3*b + 3*c + d)/8
            if (j+1) % n == 0:
                history.append(r)
    return np.array(history).tolist()


def _correct(circuit, protocol, dt_ms):
    return _scalar(circuit, protocol, dt_ms)


def _sign(circuit, protocol, dt_ms):
    W = [list(row) for row in circuit["W"]]
    W[0][1] *= -1
    return _scalar(dict(circuit, W=W), protocol, dt_ms)


def _swap(circuit, protocol, dt_ms):
    e, pv, som = circuit["tau_ms"]
    return _scalar(dict(circuit, tau_ms=[e, som, pv]), protocol, dt_ms)


def _units(circuit, protocol, dt_ms):
    # Convert the time increment to seconds while retaining tau in milliseconds.
    tau = [1000*t for t in circuit["tau_ms"]]
    return _scalar(dict(circuit, tau_ms=tau), protocol, dt_ms)


def _euler(circuit, protocol, dt_ms):
    return _scalar(circuit, protocol, dt_ms, euler=True)


_SCALAR_PROGRAMS = {"tier1": _correct, "sign": _sign, "swap": _swap,
                    "units": _units, "euler": _euler}
PROGRAMS = {**_SCALAR_PROGRAMS, "tier2": _hinted, "tier3": simulate}
SOURCES = {
    name: (getsource(_scalar) + "\n" if name in _SCALAR_PROGRAMS else "")
    + getsource(fn).replace(f"def {fn.__name__}(", "def simulate(", 1)
    for name, fn in PROGRAMS.items()
}
