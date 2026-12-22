"""Single Stage 4 solver. Its export is restricted to public numerical code."""
from .inverse import fit_all, observations, FAMILIES
import numpy as np


def predict(params, protocol):
    """Frozen model. For pathway blocks retain the pre-block external drive."""
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.optimize import root

    r = np.array(protocol["rest"])
    ee, ep, pe, pp, es, ps, se, sp = (params[k] for k in
                                     ("ee", "ep", "pe", "pp", "es", "ps", "se", "sp"))
    W = np.array([[ee, -ep, -es], [pe, -pp, -ps], [se, -sp, 0.]])
    drive = 2*np.sqrt(r) - W@r + protocol["step"]

    def equilibrium(w):
        def residual(x):
            return (np.maximum(w@x+drive, 0.)/2)**2-x
        x = root(residual, r, tol=1e-11).x
        a = np.eye(3)-np.sqrt(np.maximum(x, 0))[:, None]*w
        m = np.linalg.eigvals(a).real.min()/10
        if min(x) < -1e-10 or max(abs(residual(x))) > 1e-8 or m <= 0:
            raise ArithmeticError("unstable or unresolved response")
        return x, a, m

    x, a, m = equilibrium(W)
    if protocol["kind"] == "read":
        def rhs(_, y):
            return ((np.maximum(W@y+drive, 0.)/2)**2-y)/10
        sol = solve_ivp(rhs, (0., 10.), r, method="DOP853", atol=1e-11, rtol=1e-10)
        if not sol.success:
            raise ArithmeticError("unresolved transient")
        return [*x.tolist(), *sol.y[:, -1].tolist()]
    if protocol["kind"] == "joint":
        gain = np.linalg.solve(a, np.sqrt(x)*[1, 1, 0])[0]
        return [*x.tolist(), float(gain), float(1/m)]
    changes = []
    for index in (1, 0):
        alt = W.copy()
        alt[2, index] = 0.
        changes.append(float(equilibrium(alt)[0][2]-x[2]))
    return changes


def select(rest, steps, values, choices):
    """Choose a public probe with high response dispersion after conditioning."""
    # Fixed quadrature particles across candidate circuits, unrelated to draw seeds.
    u = np.random.default_rng(257).uniform(size=(192, 8))
    p = np.empty_like(u)
    p[:, :6] = (.97+.06*u[:, :6])*[.8, .5, 1., .6, .3, .8]
    p[:, 6:] = 0.
    p[64:128, 6] = .16+.08*u[64:128, 6]
    p[128:, 7] = .16+.08*u[128:, 7]
    n = len(steps)
    obs = observations(rest, p, steps+list(choices.values()), n=12)
    error = (np.maximum(abs(obs[:, :n]-values)-.005, 0.)**2).sum(axis=(1, 2))
    weights = np.exp(-(error-error.min()) / max(.00002, np.partition(error, 15)[15]/4))
    weights /= weights.sum()
    spread = obs[:, n:] - np.average(obs[:, n:], weights=weights, axis=0)
    variances = np.average(spread**2, weights=weights, axis=0).sum(axis=1)
    return list(choices)[int(np.argmax(variances))]


def choose_family(fits):
    if fits["H0"]["feasible"]:
        return "H0"
    feasible = [h for h in ("HE", "HP") if fits[h]["feasible"]]
    if feasible:
        return min(feasible, key=lambda h: fits[h]["rms_error_hz"])
    if fits["H_both"]["feasible"]:
        return "H_both"
    return min(FAMILIES, key=lambda h: fits[h]["max_error_hz"])


def solve(public, purchases):
    import json
    doc = json.loads(public["observables.tsv"].splitlines()[1])
    menu = json.loads(public["simulator_config.yaml"])["steps"]
    data = {**doc["readings"], **{p["protocol"]: p["reading"] for p in purchases}}
    keys = [k for k in menu if k in data]
    steps = [menu[k] for k in keys]
    readings = [data[k] for k in keys]
    if len(purchases) < json.loads(public["budget.yaml"])["units"]:
        remaining = {k: v for k, v in menu.items() if k not in data}
        return {"query": select(doc["rest"], steps, readings, remaining)}
    fits = fit_all(doc["rest"], steps, readings, starts=8)
    h = choose_family(fits)
    return {"original": fits["H0"]["params"], "final": fits[h]["params"],
            "action": "keep_original" if h == "H0" else "extend_model"}
