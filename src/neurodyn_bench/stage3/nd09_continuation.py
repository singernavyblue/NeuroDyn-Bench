"""Independent finite-difference check along the specified positive branch."""
import numpy as np


def _flow_jac(w, q):
    """Symmetric rate differences of the ODE at fixed external drive (ms)."""
    step = 1e-4
    plus = np.maximum(q[:, :, None] + w*step, 0.0)**2 / 4
    minus = np.maximum(q[:, :, None] - w*step, 0.0)**2 / 4
    return ((plus-minus)/(2*step) - np.eye(3))/10


def _margin(jac):
    return -np.linalg.eigvals(jac).real.max(axis=-1)


def _continue(w, q, drive, start):
    """Newton continuation in total input shifts from the last nearby root.

    On the positive branch, relative to q=2 sqrt(r), for q' = q+y one has
    delta_r = (2 q+y)y/4. Centering avoids cancellation when the adaptive
    probe displacement near a fold is much smaller than the base rate.
    """
    y = start
    for _ in range(3):
        change = (2*q+y)*y/4
        residual = drive + change @ w.T - y
        jac = np.eye(3) - w*((q+y)/2)[:, None, :]
        y = y + np.linalg.solve(jac, residual[..., None])[..., 0]
    change = (2*q+y)*y/4
    residual = np.max(np.abs(drive + change @ w.T - y), axis=1)
    # Close to a fold, residual cancellation scales with the displacement,
    # not only with the much smaller drive used for the finite difference.
    roundoff = 32*np.finfo(float).eps*np.max(abs(y)+abs(change) @ abs(w.T), axis=1)
    if (not np.isfinite(change).all() or (q+y <= 0).any()
            or np.any(residual > roundoff + 1e-8*np.max(np.abs(drive), axis=1))):
        raise ArithmeticError("unresolved continuation root")
    return y, change


def difference_flags(scan, x):
    """Independent labels. Never receive a partition or analytical brackets."""
    w = np.asarray(scan["W"])
    q = 2*np.sqrt(np.column_stack((x, np.full_like(x, scan["pv"]), np.full_like(x, scan["som"]))))
    jac = _flow_jac(w, q)
    stable = _margin(jac) > 0
    result = np.zeros((len(x), 5), dtype=bool)
    result[:, 0] = stable & (jac[:, 0, 0] > 0)
    result[:, 1] = ~stable
    if not stable.any():
        return result
    q = q[stable]
    sigma = np.linalg.svd(10*jac[stable], compute_uv=False)[:, -1]
    h = np.minimum(5e-5, 0.0003*sigma**2)[:, None]
    zero = np.zeros_like(q)
    pp, ss, dg, dm = 0, 0, 0, 0
    for sign in (-1, 1):
        _, dp = _continue(w, q, sign*h*[0, 1, 0], zero)
        pp += sign*dp[:, 1]
        ds = sign*h*[0, 0, 1]
        y, dr = _continue(w, q, ds, zero)
        ss += sign*dr[:, 2]
        dm += sign*_margin(_flow_jac(w, q+y))
        # Continue the S-perturbed equilibrium along the joint E/PV direction.
        _, up = _continue(w, q, ds+h*[1, 1, 0], y)
        _, down = _continue(w, q, ds-h*[1, 1, 0], y)
        dg += sign*(up[:, 0]-down[:, 0])
    result[stable, 2] = pp < 0
    result[stable, 3] = ss < 0
    # A constant leading mode can otherwise appear positive from roundoff.
    result[stable, 4] = (dg > 0) & (dm > 1e-13)
    return result
