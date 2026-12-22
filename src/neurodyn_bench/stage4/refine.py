"""Host-only development sensitivity audit for 0.001 Hz observations.

Keep the public protocols and target tolerances fixed. Each resolution gets
fresh fits using only its own readings. This experiment cannot award a score.
"""
import numpy as np

from ..f3 import Circuit, Weights
from . import cases, inverse as inv

CELL = .0005
STARTS = 8
SEED = 731


def _refit(r, x, y, cell=CELL):
    """Warm start from the public fit *on fine data*, then tighten the cells.

    The damped Gauss-Newton iterations operate in normalized weight coordinates.
    First target cell centers, then penalize only residuals outside the cells.
    Preserve every start's best solution and replay at twice the RK4 resolution.
    """
    families = inv.FAMILIES
    p, _ = inv._batch_fit(r, x, y, families, STARTS, SEED)
    lo, hi = (np.repeat(a, STARTS, axis=0)
              for a in np.asarray([inv.bounds(h) for h in families]).transpose(1, 0, 2))
    span = hi-lo
    prior = q = (p-lo)/np.where(span > 0, span, 1.)
    best = np.full(len(q), np.inf)
    selected = p.copy()
    delta = 1.e-5
    changes = np.vstack([np.zeros(8), np.eye(8)*delta])
    for it in range(16):
        batch = lo[:, None] + span[:, None]*(q[:, None]+changes)
        z = (inv.observations(r, batch, x, n=20)-y).reshape(len(q), 9, -1)
        residual = z[:, 0]
        worst = np.max(abs(residual), axis=1)
        update = worst < best
        selected[update] = batch[update, 0]
        best[update] = worst[update]
        jac = ((z[:, 1:]-residual[:, None])/delta).swapaxes(1, 2)
        if it < 4:
            e = residual
            weight = 1.
            damping = (.8*cell)**2
            b = damping*(prior-q)
        else:
            e = residual - np.clip(residual, -.996*cell, .996*cell)
            weight = np.where(abs(e)>0, 1., .005)[..., None]
            damping = (.03*cell)**2
            b = 0.
        jt = jac.swapaxes(1, 2)
        a = jt @ (weight*jac) + damping*np.eye(8)
        q = inv._box_step(a, b-(jt @ e[..., None])[..., 0], q)
    error = inv.observations(r, selected, x, n=64)-y
    return selected, error


def _explore(r, x, y, h, center, cell=CELL):
    """Shrink the usual local rays to the tighter cells, then replay exactly."""
    ends = inv._rays(r, x, y, cases.JOINT, h, center)
    if not len(ends):
        return []
    a = inv.observations(r, center, x, n=64)-y
    change = inv.observations(r, ends, x, n=32)-(a+y)
    with np.errstate(divide="ignore", invalid="ignore"):
        limit = np.where(abs(change)>1e-15, (np.sign(change)*cell-a)/change, np.inf)
    scale = np.clip(limit.min(axis=(1, 2)), 0., 1.)
    return center + .96*scale[:, None]*(ends-center)


def _fine_audit(r, x, y, planted):
    ps, residuals = _refit(r, x, y)
    candidates, fits = [], {}
    for i, h in enumerate(inv.FAMILIES):
        sl = slice(i*STARTS, (i+1)*STARTS)
        points, diff = ps[sl], residuals[sl]
        worst = np.max(abs(diff), axis=(1, 2))
        rms = np.sqrt(np.mean(diff**2, axis=(1, 2)))
        ok = worst <= CELL
        j = int(np.argmin(worst))
        fits[h] = {"params": inv._dict(points[j]), "max_error_hz": float(worst[j]),
                   "rms_error_hz": float(rms[j]), "feasible": bool(ok[j]),
                   "feasible_starts": int(ok.sum()), "starts": STARTS}
        candidates.extend(points[ok])
        if ok[j]:
            candidates.extend(_explore(r, x, y, h, points[j]))
    # Only now may the planted model enter the compatible set. It never seeds a fit.
    p = inv._vector(planted)
    if np.max(abs(inv.observations(r, p, x, n=64)-y)) > CELL:
        raise ValueError("planted model failed fine readout replay")
    candidates.append(p)
    ps = np.unique(candidates, axis=0)
    errors = np.max(abs(inv.observations(r, ps, x, n=64)-y), axis=(1, 2))
    points = ps[errors <= CELL]
    values = inv.predict_targets(r, points, cases.JOINT)
    rows, low, high = inv._target_intersections(values)
    common, extra = inv._common_model(r, x, y, cases.JOINT, points, values, low, high)
    if extra is not None:
        # The shared midpoint search screens the original 0.005 Hz cells.
        # Enforce the tighter tolerance here before accepting its proposal.
        if np.max(abs(inv.observations(r, extra, x, n=64)-y)) <= CELL:
            points = np.vstack((points, extra))
            values = inv.predict_targets(r, points, cases.JOINT)
            rows, low, high = inv._target_intersections(values)
        else:
            common = None
    families = [h for h in inv.FAMILIES if fits[h]["feasible"]]
    if not families:
        common = None
    support_ids = {}
    for i, point in enumerate(points):
        support_ids.setdefault(inv._support(point), i)
    n = len(points)
    points, _, common, examples = inv._reduce(points, values, rows, common, support_ids)
    conflicts = sum(row["conflict"] for row in rows)

    def status(counterexample, resolved=True):
        if counterexample:
            return "counterexample_found"
        if not families or not resolved:
            return "insufficient_evidence"
        return "no_conflict_under_search"

    ranges = {}
    for k, col in zip(inv.KEYS, points.T):
        ranges[k] = {"low": float(col.min()), "high": float(col.max()),
                     "low_id": int(col.argmin()), "high_id": int(col.argmax()),
                     "span": float(np.ptp(col))}
    return {
        "fits": fits, "witnesses": [inv._dict(p) for p in points],
        "search": {"starts_per_family": STARTS, "seed": SEED, "planted_after_refit": True,
                   "half_cell_hz": CELL, "candidates": len(candidates), "compatible": n,
                   "procedure": "fine-only refit; contracted rays; nonlinear RK4/64 replay",
                   "global_bound": False},
        "parameters": {"status": status(any(ranges[k]["span"]>1e-7 for k in inv.KEYS[:6])),
                       "ranges": ranges},
        "mechanism": {"status": status(len(examples)>1), "examples": examples,
                      "supports": sorted(examples), "fitted_families": families,
                      "zero_threshold": 1e-10},
        "prediction": {"status": status(conflicts, common is not None), "targets": rows,
                       "n_conflicts": conflicts, "common_id": common, "frozen": common is None},
    }


def precision_audit(system, keys):
    """Compare identical development protocols at two measurement precisions."""
    if "base" not in keys or len(set(keys)) != len(keys):
        raise ValueError("expected unique protocol keys including base")
    r = np.asarray(system["rest"], float)
    x = np.asarray([cases.STEPS[k] for k in keys], float)
    planted = system["params"]
    net = Circuit(system["structure"], Weights(**planted))
    raw = np.array([cases.observation(net, r, step) for step in x])
    coarse = np.floor(raw*100+.5)/100
    if not np.array_equal(coarse, [system["readings"][k] for k in keys]):
        raise ValueError("coarse replay mismatch")
    fine = np.floor(raw*1000+.5)/1000
    return {"coarse": inv.audit(r, x, coarse, cases.JOINT, planted=planted),
            "fine": _fine_audit(r, x, fine, planted), "fine_readings": fine.tolist()}
