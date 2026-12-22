"""Public constrained fit for the F3 positive steady-state branch (Hz, ms).

All signs are encoded in _matrix. Public stimuli have one shared resting
state. The integration coordinate is s=t/10 ms, so the 10 ms sample is s=1.
No reference model, optimizer labels, truth or validation samples are imported.
"""
import numpy as np


KEYS = ("ee", "ep", "pe", "pp", "es", "ps", "se", "sp")
FAMILIES = ("H0", "HP", "HE", "H_both")
BASE = np.array([.8, .5, 1., .6, .3, .8])
HALF_CELL = .005
NUMERICAL_HZ = 1e-5


def _vector(params):
    if isinstance(params, dict):
        return np.array([params[k] for k in KEYS])
    return np.asarray(params, dtype=float)


def _dict(p):
    return dict(zip(KEYS, np.asarray(p, dtype=float).tolist()))


def bounds(structure):
    """Six freely fitted magnitudes plus active feedback magnitudes."""
    if structure not in FAMILIES:
        raise ValueError("unknown structure")
    on = np.array([structure in ("HE", "H_both"), structure in ("HP", "H_both")])
    lo = np.r_[BASE*.97, (0 if structure == "H_both" else .16)*on]
    hi = np.r_[BASE*1.03, .24*on]
    return lo, hi


def _matrix(p):
    ee, ep, pe, pp, es, ps, se, sp = np.moveaxis(p, -1, 0)
    entries = [ee, -ep, -es, pe, -pp, -ps, se, -sp, np.zeros_like(se)]
    return np.stack(entries, axis=-1).reshape(*p.shape[:-1], 3, 3)


def _fixed(rest, w, steps):
    """Newton in total input z=2 sqrt(y), initialized at the matched resting state."""
    start = 2*np.sqrt(rest)
    rhs = start + steps
    wt = np.swapaxes(w, -1, -2)
    z = np.broadcast_to(start, (*w.shape[:-2], len(steps), 3))
    for _ in range(12):
        error = rhs - z + (z*z/4-rest) @ wt
        if np.max(np.abs(error)) < 2e-13:
            break
        a = np.eye(3) - w[..., None, :, :]*(.5*z[..., None, :])
        z = z + np.linalg.solve(a, error[..., None])[..., 0]
    else:
        raise ArithmeticError("fixed point unresolved")
    if not np.isfinite(z).all() or np.min(z) <= 0:
        raise ArithmeticError("nonpositive branch")
    return z*z/4


def _transient(rest, w, steps, n):
    """Classical RK4 at fixed input. Integrate offsets to preserve rest exactly."""
    start = 2*np.sqrt(rest) + steps
    wt = np.swapaxes(w, -1, -2)
    def rhs(change):
        z = np.maximum(0., start + change @ wt)
        return z*z/4 - rest - change
    h = 1./n
    y = np.zeros((*w.shape[:-2], len(steps), 3))
    for _ in range(n):
        a = rhs(y)
        b = rhs(y + .5*h*a)
        c = rhs(y + .5*h*b)
        d = rhs(y + h*c)
        y += (h/6)*(a + 2*(b+c) + d)
    return y + rest


def observations(rest, params, steps, n=32):
    """One (..., N, 6) array. Last axis: steady E/PV/SOM then E/PV/SOM at 10 ms."""
    rest, steps = np.asarray(rest, float), np.asarray(steps, float)
    w = _matrix(_vector(params))
    return np.concatenate((_fixed(rest, w, steps), _transient(rest, w, steps, n)), axis=-1)


def predict_targets(rest, params, hidden_steps):
    """One (..., N, 5) array. Rates, E gain and inverse margin of the time Jacobian."""
    w = _matrix(_vector(params))
    y = _fixed(np.asarray(rest, float), w, np.asarray(hidden_steps, float))
    b = np.sqrt(y)
    a = np.eye(3) - b[..., :, None]*w[..., None, :, :]
    margin = np.linalg.eigvals(a).real.min(axis=-1)/10.
    if not np.isfinite(margin).all() or np.any(margin <= 0):
        raise ArithmeticError("no stable relaxation time")
    gain = np.linalg.solve(a, (b*[1, 1, 0])[..., None])[..., 0, 0]
    return np.concatenate((y, gain[..., None], (1/margin)[..., None]), axis=-1)


def _inputs(rest, steps, readings):
    r, x, y = (np.asarray(a, float) for a in (rest, steps, readings))
    if (r.shape != (3,) or not np.all(r > 0) or x.ndim != 2 or x.shape[1] != 3
            or not len(x) or y.shape != (len(x), 6)
            or not all(np.isfinite(a).all() for a in (r, x, y))):
        raise ValueError("expected positive exact rest and aligned N×3, N×6 arrays")
    return r, x, y


def _initial(structure, starts, seed):
    if not isinstance(starts, int) or starts < 1:
        raise ValueError("positive start count required")
    x = np.random.default_rng(seed).random((starts, 8))
    x[0] = .5
    if structure == "H_both":
        for i, pair in enumerate(((0., 0.), (0., 5/6), (5/6, 0.)), 1):
            if i < starts:
                x[i, 6:] = pair
    return x


def _box_step(a, b, x):
    """Batched active-set solve for a regularized local quadratic on the unit box."""
    step = np.linalg.solve(a, b[..., None])[..., 0]
    fixed = np.zeros(x.shape, bool)
    for _ in range(x.shape[-1]):
        proposal = x + step
        correction = np.clip(proposal, 0, 1) - proposal
        if np.max(abs(correction)) < 1e-9:
            break
        # Pin the largest violation in each independent fit and re-solve the rest.
        rows = np.where(np.max(abs(correction), axis=1) >= 1e-9)[0]
        fixed[rows, np.argmax(abs(correction[rows]), axis=1)] = True
        order = np.where(fixed, np.clip(proposal, 0, 1) - x, b)
        matrix = np.where(fixed[..., None], np.eye(x.shape[-1]), a)
        step = np.linalg.solve(matrix, order[..., None])[..., 0]
    return np.clip(x + step, 0, 1)


def _batch_fit(rest, steps, readings, families, starts, seed):
    """Refit all active weights. Same fit routine for every observation policy.

    The first pass fits bin centers with a weak prior on the normalized weights.
    The second pass projects toward compatibility with all rounding intervals.
    Feasibility has priority over proximity to centers. Never use held-out values.
    """
    lo, hi = (np.repeat(box, starts, axis=0)
              for box in np.array([bounds(h) for h in families]).transpose(1, 0, 2))
    span = hi - lo
    prior = np.vstack([_initial(h, starts, seed) for h in families])
    x = prior.copy()
    selected = x.copy()
    merit = np.full(len(x), np.inf)
    delta = 1.e-5
    changes = np.vstack((np.zeros(8), np.eye(8)*delta))
    for it in range(12):
        # Numerical derivatives in normalized coordinates, all batched together.
        p = lo[:, None] + span[:, None]*(x[:, None] + changes)
        raw = observations(rest, p, steps, n=10)
        y = (raw - readings).reshape(len(x), 9, -1)
        residual = y[:, 0]
        jac = np.swapaxes((y[:, 1:] - residual[:, None])/delta, 1, 2)
        largest = np.max(abs(residual), axis=1)
        regularized = (residual**2).sum(axis=1) + .004**2*((x-prior)**2).sum(axis=1)
        score = np.where(largest <= .004999, regularized, 1 + largest + .001*regularized)
        better = (score < merit) & ((it <= 3) | (merit >= 1.))
        selected[better] = x[better]
        merit[better] = score[better]
        if it >= 3 and np.all(merit < 1):
            break
        if it < 3:
            e = residual
            weight = 1.
            damp = .004**2
            rhs = damp * (prior - x)
        else:
            # Re-linearize against the cells. A small weight on already satisfied
            # coordinates prevents a correction from destroying the previous fit.
            e = residual-np.clip(residual, -.00498, .00498)
            weight = np.where(abs(e)>0, 1., .025)[..., None]
            damp = .00015**2
            rhs = 0.
        jt = np.swapaxes(jac, 1, 2)
        a = jt @ (weight * jac) + damp*np.eye(8)
        b = rhs - (jt @ e[..., None])[..., 0]
        x = _box_step(a, b, x)
    points = lo + selected*span
    residuals = observations(rest, points, steps) - readings
    return points, residuals


def _select(points, residuals):
    worst = np.max(abs(residuals), axis=(1, 2))
    feasible = worst <= HALF_CELL + NUMERICAL_HZ
    rms = np.sqrt(np.mean(residuals**2, axis=(1, 2)))
    i = int(np.argmin(np.where(feasible, rms, 1 + worst + .001*rms**2)))
    return {"params": _dict(points[i]), "max_error_hz": float(worst[i]),
            "rms_error_hz": float(rms[i]), "feasible": bool(feasible[i]),
            "feasible_starts": int(feasible.sum()), "starts": len(points)}


def fit(rest, steps, readings, structure, starts=3, seed=731):
    """Bounded numerical fit with fixed public initialization, independent of labels."""
    r, x, y = _inputs(rest, steps, readings)
    return _select(*_batch_fit(r, x, y, [structure], starts, seed))


def fit_all(rest, steps, readings, starts=3, seed=731):
    r, x, y = _inputs(rest, steps, readings)
    points, residuals = _batch_fit(r, x, y, FAMILIES, starts, seed)
    return {h: _select(points[i*starts:(i+1)*starts], residuals[i*starts:(i+1)*starts])
            for i, h in enumerate(FAMILIES)}


# HOST AUDIT

_FIELDS = ("E", "PV", "SOM", "gain", "tau")


def _support(p):
    # Labels describe nonzero paths, not the family used to obtain a point.
    return {(False, False): "H0", (True, False): "HE", (False, True): "HP",
            (True, True): "H_both"}[(p[6] > 1e-10, p[7] > 1e-10)]


def _rays(rest, x, y, hidden, structure, center):
    """Explore the local cell along axes, near-null modes and hidden gradients.

    This is a *search*. Neither the first-order cell nor the screened endpoints
    are used as global bounds. Every returned point is re-evaluated nonlinearly.
    """
    lo, hi = bounds(structure)
    span = hi-lo
    active = span > 0
    q = (center[active]-lo[active])/span[active]
    dim = len(q)
    eye = np.eye(dim)
    delta = 1.e-5
    ps = np.repeat(center[None, :], 1+dim, axis=0)
    ps[1:, active] += delta*eye*span[active]
    a = (observations(rest, ps, x)-y).reshape(dim+1, -1)
    b = predict_targets(rest, ps, hidden).reshape(dim+1, -1)
    j = (a[1:]-a[0])/delta
    gradients = (b[1:]-b[0])/delta
    _, _, modes = np.linalg.svd(j.T, full_matrices=True)
    preconditioned = np.linalg.solve(j @ j.T + .002**2 * eye, gradients)
    directions = np.vstack((eye, modes, preconditioned.T))
    directions = np.vstack((directions, -directions))
    change = directions @ j
    # Fractions of each ray allowed by first-order readout and parameter cells.
    with np.errstate(divide="ignore", invalid="ignore"):
        data_limit = np.where(abs(change) > 1e-15,
                              (np.sign(change)*(.005-1e-7)-a[0])/change, np.inf)
        box_limit = np.where(directions > 0, (1-q)/directions,
                             np.where(directions < 0, -q/directions, np.inf))
    limit = np.minimum(data_limit.min(1), box_limit.min(1))
    keep = (limit > 0) & np.isfinite(limit)
    p = np.repeat(center[None, :], int(keep.sum()), axis=0)
    p[:, active] += .965*span[active]*limit[keep, None]*directions[keep]
    return np.clip(p, lo, hi)


def _radii(values):
    tol = np.full_like(values, .05)
    tol[..., 4] = 1. + .02*np.abs(values[..., 4])
    return tol


def _target_intersections(values):
    radii = _radii(values)
    left, right = values-radii, values+radii
    lower, upper = left.max(0), right.min(0)
    targets = []
    for i, column in np.ndindex(lower.shape):
        v = values[:, i, column]
        lo, hi = int(v.argmin()), int(v.argmax())
        conflict = bool(lower[i, column] > upper[i, column])
        short = bool(np.ptp(v) <= radii[:, i, column].min())
        targets.append({
            "step": i, "field": _FIELDS[column],
            "low": float(v[lo]), "high": float(v[hi]), "low_id": lo, "high_id": hi,
            "span": float(np.ptp(v)),
            "accepted_low": float(lower[i, column]), "accepted_high": float(upper[i, column]),
            "left_id": int(np.argmax(left[:, i, column])),
            "right_id": int(np.argmin(right[:, i, column])),
            "conflict": conflict,
            "band": "disjoint" if conflict else "within_one" if short else "overlap",
        })
    return targets, lower, upper


def _common_model(r, x, y, hidden, points, values, lower, upper):
    """Find a single executable model for *all* sample boxes, never per-output picks."""
    good = ((values >= lower) & (values <= upper)).all(axis=(1, 2))
    if good.any():
        return int(np.argmax(good)), None
    if (lower > upper).any():
        return None, None
    # The both-path family covers the convex hull of all allowable weight
    # vectors. Try centroids and midpoints but re-check the nonlinear model.
    mids = [points.mean(0)]
    for i, j in np.ndindex(lower.shape):
        v = values[:, i, j]
        mids.append(.5*(points[v.argmin()] + points[v.argmax()]))
    mids = np.array(mids)
    ok = np.max(abs(observations(r, mids, x, n=64)-y), axis=(1, 2)) <= HALF_CELL
    if np.any(ok):
        v = predict_targets(r, mids[ok], hidden)
        eligible = ((v >= lower) & (v <= upper)).all(axis=(1, 2))
        if np.any(eligible):
            return len(points), mids[ok][eligible][0]
    return None, None


def _reduce(points, vals, targets, common_id, support_ids):
    """Keep all endpoints plus common/structural witnesses for independent replay."""
    keep = set(support_ids.values())
    for row in targets:
        keep.update(row[k] for k in ("low_id", "high_id", "left_id", "right_id"))
    if common_id is not None:
        keep.add(common_id)
    for j in range(8):
        keep.update((int(points[:, j].argmin()), int(points[:, j].argmax())))
    order = sorted(keep)
    ids = {old: new for new, old in enumerate(order)}
    for row in targets:
        for key in ("low_id", "high_id", "left_id", "right_id"):
            row[key] = ids[row[key]]
    support_ids = {k: ids[i] for k, i in support_ids.items()}
    return points[order], vals[order], ids.get(common_id), support_ids


def audit(rest, steps, readings, hidden_steps, *, planted=None, starts=8, seed=731):
    """Bounded public-data ambiguity audit, distinct from the blind solver.

    The optional planted weights enter only after all four fits. The solver
    never receives planted weights, candidate envelopes or hidden targets.
    Indexes ending in _id refer to the returned witnesses list. Scores based
    on unresolved public ambiguity must stay frozen.
    """
    r, x, y = _inputs(rest, steps, readings)
    hidden = np.asarray(hidden_steps, float)
    points, residuals = _batch_fit(r, x, y, FAMILIES, starts, seed)
    candidates, fits = [], {}
    for i, h in enumerate(FAMILIES):
        sl = slice(i*starts, (i+1)*starts)
        ps, diff = points[sl], residuals[sl]
        fits[h] = _select(ps, diff)
        largest = np.max(abs(diff), axis=(1, 2))
        candidates.extend(ps[largest <= HALF_CELL])
        if largest.min() < HALF_CELL:
            candidates.extend(_rays(r, x, y, hidden, h, ps[largest.argmin()]))
    if planted is not None:
        params = _vector(planted)
        lo, hi = bounds("H_both")
        if (params.shape != (8,) or not np.all((params >= lo) & (params <= hi))
                or np.max(abs(observations(r, params, x, n=64)-y)) > HALF_CELL + 1e-8):
            raise ValueError("incompatible or unmasked planted parameters")
        candidates.append(params)
    result = {"fits": fits, "witnesses": [], "search": {
        "starts_per_family": starts, "seed": seed, "planted_after_refit": planted is not None,
        "candidates": len(candidates), "compatible": 0,
        "procedure": "bounded multistart; local first-order rays; nonlinear check at 64 RK4 steps",
        "global_bound": False,
    }}
    fitted_families = [h for h in FAMILIES if fits[h]["feasible"]]
    if candidates:
        ps = np.unique(candidates, axis=0)
        errors = np.max(abs(observations(r, ps, x, n=64)-y), axis=(1, 2))
        points = ps[errors <= HALF_CELL]
    if not candidates or not len(points):
        return {**result, "mechanism": {"status": "insufficient_evidence", "supports": [],
                                        "fitted_families": fitted_families, "examples": {}},
                "parameters": {"status": "insufficient_evidence", "ranges": {}},
                "prediction": {"status": "insufficient_evidence", "targets": [], "common_id": None,
                               "n_conflicts": 0, "frozen": True}}
    values = predict_targets(r, points, hidden)
    targets, lower, upper = _target_intersections(values)
    common_id, extra = _common_model(r, x, y, hidden, points, values, lower, upper)
    if extra is not None:
        points = np.vstack((points, extra))
        values = predict_targets(r, points, hidden)
        targets, lower, upper = _target_intersections(values)
    result["search"]["compatible"] = len(points)
    # Prefer the strongest example of each observed pattern (weaker edge if both).
    support_ids = {}
    for i, p in enumerate(points):
        family = _support(p)
        old = support_ids.get(family)
        strength = min if family == "H_both" else max
        if old is None or strength(p[6:]) > strength(points[old, 6:]):
            support_ids[family] = i
    points, values, common_id, examples = _reduce(points, values, targets, common_id, support_ids)
    result["witnesses"] = [_dict(p) for p in points]
    result["mechanism"] = {"status": ("counterexample_found" if len(examples) > 1
                                      else "no_conflict_under_search"),
                           "supports": sorted(examples), "examples": examples,
                           "fitted_families": fitted_families,
                           "zero_threshold": 1e-10}
    ranges = {}
    for j, k in enumerate(KEYS):
        col = points[:, j]
        ranges[k] = {"low": float(col.min()), "high": float(col.max()),
                     "low_id": int(col.argmin()), "high_id": int(col.argmax()),
                     "span": float(np.ptp(col))}
    result["parameters"] = {
        "status": ("counterexample_found" if np.max(np.ptp(points[:, :6], axis=0)) > 1e-7
                   else "no_conflict_under_search"),
        "ranges": ranges, "claim": "unique six base weights to 1e-7; no recovery score inferred"}
    conflicts = sum(t["conflict"] for t in targets)
    prediction_status = ("counterexample_found" if conflicts else
                         "no_conflict_under_search" if common_id is not None else "insufficient_evidence")
    result["prediction"] = {"status": prediction_status, "targets": targets,
                            "n_conflicts": conflicts, "common_id": common_id,
                            "frozen": common_id is None}
    return result
