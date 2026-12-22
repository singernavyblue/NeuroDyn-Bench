"""Host-only blinded check for a missing H0 witness. A miss is inconclusive."""
import numpy as np
from scipy.optimize import minimize

from ..stage4 import cases, envelope, inverse as inv


def refine_original(r, x, y, blind):
    """Return up to one additional six-weight witness against the blind pool.

    No planted point or observed joint output enters this search. The caller
    must append, never replace, and re-evaluate the entire enlarged pool.
    """
    r, x, y = inv._inputs(r, x, y)
    blind = np.asarray(blind, float)
    empty = np.empty((0, 8))
    if blind.ndim != 2 or blind.shape[1] != 8 or not np.isfinite(blind).all():
        raise ValueError("invalid blind candidate pool")
    original = (blind[:, 6:] == 0).all(axis=1)
    if not original.any():
        return empty

    values = inv.predict_targets(r, blind, cases.JOINT)
    radii = inv._radii(values)
    lower, upper = (values-radii).max(axis=0), (values+radii).min(axis=0)
    if (lower > upper).any():
        return empty
    unit = radii.min(axis=0)
    margin = np.minimum(values[original]-lower, upper-values[original])/unit
    gap = margin.min(axis=(1, 2))
    # Small positive guard triggers additional search only. Never relax a bound.
    if gap.max() >= 1e-5:
        return empty

    # Maximize the minimum dimensionless slack across all 38 constraints.
    lo, hi = inv.bounds("H0")
    span = hi[:6]-lo[:6]
    baselines = (blind[original, :6]-lo[:6])/span
    limit = envelope.LIMIT
    low = np.r_[(y-limit).ravel(), lower.ravel()]
    high = np.r_[(y+limit).ravel(), upper.ravel()]
    scale = np.r_[np.full(y.size, limit), unit.ravel()]

    def weights(u):
        return np.clip(lo + np.pad(u, ((0, 0), (0, 2)))*(hi-lo), lo, hi)

    slow = np.flatnonzero(lower[:, 4] > 10.)

    def slack(u):
        p = weights(u)
        visible = inv.observations(r, p, x, n=64).reshape(len(p), -1)
        joint = inv.predict_targets(r, p, cases.JOINT).reshape(len(p), -1)
        v = np.column_stack((visible, joint))
        left = (v-low)/scale
        if len(slow):
            # H0 has an exact 10 ms SOM mode. On this flat part of tau,
            # differentiate the equivalent condition on the E/PV block.
            # For q>0 the largest real part reaches q precisely when
            # tr(B)/2 >= q or det(B - q I) <= 0, B=diag(sqrt(y)) W_EP.
            q = 1.-10./lower[slow, 4]
            e, pv = np.sqrt(joint.reshape(len(p), 4, 5)[:, slow, :2]).transpose(2, 0, 1)
            ee, ep, pe, pp = p[:, :4].T[:, :, None]
            tr = ee*e-pp*pv
            det = (ep*pe-ee*pp)*e*pv
            left[:, y.size+5*slow+4] = np.maximum(.5*tr-q, q*tr-q*q-det)
        return np.hstack((left, (high-v)/scale))

    def jac(z):
        # Differentiate in normalized coordinates, staying inside the box.
        h = np.where(z[:6] > .5, -1e-6, 1e-6)
        batch = z[:6] + np.vstack((np.zeros(6), np.diag(h)))
        s = slack(batch)
        return np.column_stack(((s[1:]-s[0]).T/h, -np.ones(s.shape[1])))

    def constraints(z):
        return slack(z[None, :6])[0]-z[6]

    obj = np.r_[np.zeros(6), -1.]
    for start in (baselines[gap.argmax()], baselines.mean(axis=0), baselines[gap.argmin()]):
        res = minimize(lambda z: -z[6], np.r_[start, slack(start[None]).min()],
                       jac=lambda z: obj, method="SLSQP",
                       bounds=[(0., 1.)]*6+[(None, 1.)],
                       constraints={"type":"ineq", "fun":constraints, "jac":jac},
                       options={"ftol":1e-10, "maxiter":60})
        # Optimizer status is not a feasibility certificate. Re-evaluate with
        # two RK4 grids and keep only strict witnesses away from round-off.
        u = res.x[None, :6]
        if not np.isfinite(u).all() or slack(u).min() <= 1e-7:
            continue
        p = weights(u)
        joint = inv.predict_targets(r, p, cases.JOINT)
        if (np.all((joint > lower) & (joint < upper))
                and np.max(abs(inv.observations(r, p, x, n=128)-y)) < limit
                and not (blind == p).all(axis=1).any()):
            return p
    return empty
