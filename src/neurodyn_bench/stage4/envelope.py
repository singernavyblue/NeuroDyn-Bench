"""Host-only, blind search for public-compatible counterexamples.

Local polytopes generate proposals only. Their extrema are neither certificates
nor accepted witnesses until checked against the nonlinear observations.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import qr
from scipy.spatial import HalfspaceIntersection, QhullError

from . import cases, inverse as inv, refine

LIMIT = refine.CELL + inv.NUMERICAL_HZ
RANDOM_SEED = 12439
RANDOM_DIRECTIONS = 16


def _block_gradients(r, p, directions):
    """Differentiate the change of SOM at fixed pre-block external drive."""
    w = inv._matrix(p)
    dw = inv._matrix(directions)
    step = cases.STEPS["base"]

    def gradient(column):
        alt, da = w.copy(), dw.copy()
        if column is not None:
            alt[2, column] = 0.
            da[:, 2, column] = 0.
        y = inv._fixed(r, alt, [step+(alt-w)@r])[0]
        a = np.diag(1/np.sqrt(y)) - alt
        return np.linalg.solve(a, (da@y - dw@r).T)[2]

    return np.stack((gradient(1), gradient(0))) - gradient(None)


def _lp_extrema(matrix, rhs, objectives):
    """Recover all directional extrema if vertex enumeration is degenerate.

    Solve in the identical scaled halfspaces. Never keep a partial set if a
    direction fails or the reported optimum violates a linear constraint.
    """
    solutions = []
    for direction in np.vstack((objectives, -objectives)):
        scale = np.max(abs(direction))
        objective = direction/scale if scale else direction
        for method in ("highs-ds", "highs-ipm"):
            result = linprog(objective, matrix, rhs, bounds=(None, None), method=method,
                             options={"primal_feasibility_tolerance": 1e-9,
                                      "dual_feasibility_tolerance": 1e-9})
            if (result.success and np.all(np.isfinite(result.x))
                    and np.max(matrix@result.x-rhs) <= 1e-8):
                solutions.append(result.x)
                break
        else:
            return None
    vertices = np.unique(solutions, axis=0)
    d = matrix.shape[1]
    faces = []
    for v in vertices:
        tight = np.flatnonzero(abs(matrix@v-rhs) <= 1e-8)
        if len(tight) >= d:
            # Choose an independent subset if several faces meet at a vertex.
            pivots = qr(matrix[tight].T, pivoting=True, mode="economic")[2]
            faces.append(tight[pivots[:d]])
        else:
            # A point on a flat face still supplies the endpoint and radial
            # proposal. A singular basis disables its Newton correction.
            faces.append(np.zeros(d, dtype=int))
    return vertices, np.array(faces)


def _local(r, x, y, h, anchor, rng, bound=LIMIT):
    """Find vertices of a linearization and target their exposed faces.

    Scale each free weight to its own unit interval. The center LP supplies
    a strictly interior point for Qhull, even when anchor weights hit a bound.
    """
    lo, hi = inv.bounds(h)
    active = hi > lo
    span = (hi-lo)[active]
    q = (anchor[active]-lo[active])/span
    d, n = len(q), y.size
    directions = np.eye(8)[active]*span[:, None]
    delta = 1.e-5
    batch = np.vstack((anchor, anchor+delta*directions))
    obs = (inv.observations(r, batch, x, n=32)-y).reshape(d+1, n)
    jac = (obs[1:]-obs[0]).T/delta
    a = np.vstack((jac, -jac, np.eye(d), -np.eye(d)))
    b = np.r_[bound-obs[0], bound+obs[0], 1-q, q]
    norm = np.linalg.norm(a, axis=1)
    rows = np.flatnonzero(norm > 1e-12)
    matrix = a[rows]/norm[rows, None]
    rhs = b[rows]/norm[rows]
    lp = linprog(np.r_[np.zeros(d), -1], np.c_[matrix, np.ones(len(rows))], rhs,
                 bounds=(None, None), method="highs")
    if not lp.success or lp.x[-1] <= 1e-10:
        return None, "no_interior"
    # Both ends of every target, parameter, sensitivity mode and random axis.
    targets = inv.predict_targets(r, batch, cases.JOINT).reshape(d+1, -1)
    modes = np.linalg.svd(jac, full_matrices=True)[2]
    objectives = np.vstack(((targets[1:]-targets[0]).T/delta,
                            _block_gradients(r, anchor, directions), np.eye(d), modes,
                            rng.normal(size=(RANDOM_DIRECTIONS, d))))
    reason = "ok"
    try:
        hull = HalfspaceIntersection(np.c_[matrix, -rhs], lp.x[:-1])
        vertices = hull.intersections
        if not len(vertices) or not np.all(np.isfinite(vertices)):
            raise QhullError("invalid intersections")
        projection = vertices @ objectives.T
        chosen = np.unique(np.r_[projection.argmin(0), projection.argmax(0)])
        v = vertices[chosen]
        faces = np.array([rows[hull.dual_facets[i][:d]] for i in chosen])
    except QhullError:
        endpoints = _lp_extrema(matrix, rhs, objectives)
        if endpoints is None:
            return None, "hull_error"
        v, active_rows = endpoints
        faces = rows[active_rows]
        vertices = v
        reason = "lp_fallback"
    p = np.repeat(anchor[None], len(v), axis=0)
    p[:, active] += v*span
    p = np.clip(p, lo, hi)
    # Newton correction on the active constraints, keeping active weight faces.
    # Degenerate vertices may have extra faces. Fall back to a radial step.
    diff = (inv.observations(r, p, x, n=20)-y).reshape(len(p), n)
    error = diff-obs[0]-v@jac.T
    correction = np.c_[-error, error, np.zeros((len(p), 2*d))]
    systems = a[faces]
    regular = np.linalg.cond(systems) < 1.e8
    fixed = p.copy()
    if regular.any():
        step = np.linalg.solve(systems[regular],
                               np.take_along_axis(correction, faces, axis=1)[regular, :, None])
        fixed[np.ix_(regular, active)] += step[..., 0]*span
    with np.errstate(invalid="ignore", divide="ignore"):
        change = diff-obs[0]
        limit = np.where(abs(change)>1e-15, (np.sign(change)*bound-obs[0])/change, np.inf)
    scale = np.clip(limit.min(axis=1), 0., 1.)
    radial = anchor + .993*scale[:, None]*(p-anchor)
    interior = anchor + lp.x[:-1]@directions
    proposals = np.vstack((interior, p, .999*fixed+.001*interior, radial))
    return (np.clip(proposals, lo, hi), len(vertices)), reason


def _anchors(points, worst, h, bound=LIMIT):
    """Minimax and farthest compatible start. Try one close miss as well."""
    best = int(worst.argmin())
    if worst[best] > 2*bound:
        return []
    anchors = [points[best]]
    near = points[worst <= bound]
    if len(near) > 1:
        lo, hi = inv.bounds(h)
        distances = np.linalg.norm((near-anchors[0])/np.where(hi > lo, hi-lo, 1.), axis=1)
        if distances.max() > 1e-6:
            anchors.append(near[distances.argmax()])
    return anchors


def search(rest, steps, readings, *, cell=refine.CELL):
    """Return frozen v2 fits, distinct feasible vectors (inv.KEYS order), diagnostics."""
    r, x, y = inv._inputs(rest, steps, readings)
    bound = cell + inv.NUMERICAL_HZ
    points, residuals = refine._refit(r, x, y, cell)
    starts = refine.STARTS
    rng = np.random.default_rng(RANDOM_SEED)
    fits, all_points, families = {}, [], {}
    for i, h in enumerate(inv.FAMILIES):
        sl = slice(i*starts, (i+1)*starts)
        ps, diff = points[sl], residuals[sl]
        worst = np.max(abs(diff), axis=(1, 2))
        rms = np.sqrt(np.mean(diff**2, axis=(1, 2)))
        j = int(worst.argmin())
        # Preserve v2's *strict* selection, independent of the expanded audit cell.
        fits[h] = {"params": inv._dict(ps[j]), "max_error_hz": float(worst[j]),
                   "rms_error_hz": float(rms[j]), "feasible": bool(worst[j] <= cell),
                   "feasible_starts": int((worst <= cell).sum()), "starts": starts}
        proposals = list(ps[worst <= bound])
        if fits[h]["feasible"]:
            proposals.extend(refine._explore(r, x, y, h, ps[j], cell))
        outcomes = []
        vertices = 0
        for anchor in _anchors(ps, worst, h, bound=LIMIT):
            result, reason = _local(r, x, y, h, anchor, rng, bound)
            outcomes.append(reason)
            if result is not None:
                local, count = result
                vertices += count
                proposals.extend(local)
        summary = {"min_fit_error_hz": float(worst[j]), "accepted_starts": int((worst <= bound).sum()),
                   "linearizations": outcomes, "vertices": vertices, "proposals": len(proposals),
                   "compatible": 0}
        families[h] = summary
        if not proposals:
            continue
        lo, hi = inv.bounds(h)
        unique = np.unique(proposals, axis=0)
        valid = np.all((unique >= lo) & (unique <= hi), axis=1)
        if not valid.any():
            continue
        errors = np.max(abs(inv.observations(r, unique[valid], x, n=64)-y), axis=(1, 2))
        accepted = unique[valid][errors <= bound]
        summary["compatible"] = len(accepted)
        if len(accepted):
            all_points.append(accepted)
    points = np.unique(np.vstack(all_points), axis=0) if all_points else np.empty((0, 8))
    meta = {"families": families, "compatible": len(points), "global_bound": False,
            "lp_fallbacks": sum(f["linearizations"].count("lp_fallback") for f in families.values()),
            "hull_errors": sum(f["linearizations"].count("hull_error") for f in families.values()),
            "limit_hz": bound, "rk4_steps": 64, "starts_per_family": starts, "seed": refine.SEED,
            "directions_per_anchor": RANDOM_DIRECTIONS, "direction_seed": RANDOM_SEED,
            "procedure": "v2 starts and rays, local vertex objectives, active-face and radial corrections"}
    return fits, points, meta
