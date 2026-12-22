"""Host-side empirical audit of all complete evidence pairs. No feedback to a solver."""
from collections import Counter

import numpy as np

from ..f3 import Circuit, Weights, Segment, integrate
from . import cases, controls, envelope, inverse as inv, solver


def block_values(rest, points):
    """Cut one edge without re-normalizing the drive, vectorized over candidates."""
    w = inv._matrix(points)
    r = np.asarray(rest)
    step = np.asarray(cases.STEPS["base"])
    y = inv._fixed(r, w, step[None, :])[:, 0, 2]
    changes = []
    for j in (1, 0):
        alt = w.copy()
        alt[:, 2, j] = 0.
        # _fixed matches rest by construction, so undo that drive adjustment.
        input_step = step+(alt-w)@r
        # Singleton outer dimension distinguishes the one stimulus from N models.
        z = inv._fixed(r, alt[None], input_step[None, :, None, :])[0]
        jac = np.eye(3)-np.sqrt(z[:, 0, :, None])*alt
        if np.min(np.linalg.eigvals(jac).real) <= 0:
            raise ArithmeticError("unstable cut")
        # A cut of an absent edge leaves the equation exactly unchanged.
        changes.append(np.where(w[:, 2, j] == 0., 0., z[:, 0, 2]-y))
    return np.stack(changes, axis=1)


def ranges(values, blocks):
    """Intersect all reference-dependent boxes; test common vectors, including signs."""
    targets, lo, hi = inv._target_intersections(values)
    common20 = ((values >= lo) & (values <= hi)).all(axis=(1, 2))
    common22 = common20.copy()
    effects = []
    for label, col in zip(("PV", "E"), blocks.T):
        low, high = float(col.min()), float(col.max())
        left, right = high-.05, low+.05
        positive, negative = high > 1e-10, low < -1e-10
        ok = (col >= left) & (col <= right)
        if positive:
            ok &= col > 1e-10
        if negative:
            ok &= col < -1e-10
        common22 &= ok
        conflict = left > right or (positive and right <= 0) or (negative and left >= 0) or (positive and negative)
        effects.append(dict(field=label, low=low, high=high, low_id=int(col.argmin()), high_id=int(col.argmax()),
                            accepted_low=left, accepted_high=right, positive=positive, negative=negative,
                            span=high-low, conflict=conflict))
    return targets, effects, common20, common22


def check_witness(rest, x, y, p, values, blocks, *, limit=envelope.LIMIT):
    """Separate rate-space root, paper response, time Jacobian and DOP853."""
    net = Circuit("H_both", Weights(**inv._dict(p)))
    recovered = []
    def state(step):
        return controls.checked_state(net, rest, step, recovered)
    reads = [state(u)[:3]+integrate(net, rest, [Segment(10, u)])[-1].tolist() for u in x]
    public = float(abs(np.asarray(reads)-y).max())
    delta = float(abs(np.asarray([state(u) for u in cases.JOINT])-values).max())
    base = cases.STEPS["base"]
    drive = net.drive_for(rest)+base
    y0 = state(base)[2]
    cut = []
    for name in ("sp", "se"):
        alt = Circuit("H_both", Weights(**{**inv._dict(p), name: 0.}))
        # Preserve the original external input even on an independently retried root.
        offset = drive-alt.drive_for(rest)
        cut.append(controls.checked_state(alt, rest, offset, recovered)[2]-y0)
    abs_block = float(abs(np.asarray(cut)-blocks).max())
    if public > limit+1e-8 or delta > 1e-6 or abs_block > 1e-7:
        raise ArithmeticError("independent witness mismatch")
    return dict(public=public, target_delta=delta, block_delta=abs_block, retries=len(recovered),
                retry_max_residual=max((a["residual"] for a in recovered), default=0.),
                retry_max_transient_delta=max((a["transient_delta"] for a in recovered), default=0.))


def _grade(values, blocks):
    """The last row is the generating reference. Use it only for descriptive grading."""
    relative = abs(values-values[-1])/inv._radii(values[-1])
    direction = (abs(blocks[-1]) <= 1e-10) | (blocks*blocks[-1] > 0)
    return (relative.max(axis=(1, 2)) <= 1.), ((abs(blocks-blocks[-1]) <= .05) & direction).all(axis=1)


def _status(conflict, enough, common):
    if conflict:
        return "counterexample_found"
    if enough and common:
        return "no_conflict_under_search"
    return "insufficient_evidence"


def audit(system, pair, *, recheck=True, original_track=False, cell=None):
    keys = sorted(["base", *pair])
    r, x, y = inv._inputs(system["rest"], [cases.STEPS[k] for k in keys],
                          [system["readings"][k] for k in keys])
    limit = envelope.LIMIT if cell is None else cell + inv.NUMERICAL_HZ
    kwargs = {} if cell is None else {"cell":cell}
    fits, blind, meta = envelope.search(r, x, y, **kwargs)
    h = solver.choose_family(fits)
    selected = inv._vector(fits[h]["params"])
    # Keep a blind feasible solution separate from the posterior audit witnesses.
    chosen = np.flatnonzero(np.all(blind == selected, axis=1))
    index = int(chosen[0]) if len(chosen) else None
    truth = inv._vector(system["params"])
    if float(abs(inv.observations(r, truth, x, n=64)-y).max()) > limit:
        raise ValueError("planted point does not match readouts")
    points = np.vstack((blind, truth))
    values = inv.predict_targets(r, points, cases.JOINT)
    blocks = block_values(r, points)
    if (abs(values[-1]-system["targets"]).max() > 1e-6
            or abs(blocks[-1]-system["blocks"]).max() > 1e-7):
        raise ValueError("inconsistent target or intervention")
    targets, effects, ok20, ok22 = ranges(values, blocks)
    active = {inv._support(p) for p in points}
    residual = abs(inv.observations(r, points, x, n=64)-y).max(axis=(1, 2))
    def first(mask):
        # Never accept the appended generating reference as the common solution.
        ids = np.flatnonzero(mask[:-1])
        return int(ids[residual[ids].argmin()]) if len(ids) else None
    c20, c22 = first(ok20), first(ok22)
    # Stage 5 also needs an executable original-track witness on H0.
    original = first(ok20 & (points[:, 6:] == 0.).all(axis=1)) if original_track else None
    disjoint = [t for t in targets if t["conflict"]]
    cut_disjoint = any(t["conflict"] for t in effects)
    enough = len(blind) >= 2 and float(np.ptp(blind, axis=0).max()) > 1e-7
    errors = _grade(values, blocks)
    def success(mask):
        return index is not None and bool(mask[index])
    status = _status(bool(disjoint), enough, c20 is not None)
    status22 = _status(bool(disjoint) or cut_disjoint, enough, c22 is not None)
    # Keep every endpoint, common models, generating point, and selected solution.
    keep = {i for i in (c20, c22, original, index, len(blind)) if i is not None}
    for t in targets+effects:
        keep.update([t["low_id"], t["high_id"]])
    modes = {}
    for j, p in enumerate(points):
        modes.setdefault(inv._support(p), j)
    keep.update(modes.values())
    params = {}
    for name, col in zip(inv.KEYS, points.T):
        lo, hi = int(col.argmin()), int(col.argmax())
        params[name] = {"low": float(col[lo]), "high": float(col[hi]), "low_id": lo, "high_id": hi}
        keep.update((lo, hi))
    ratios = abs(values.max(0)-values.min(0))/inv._radii(values).min(0)
    summary = dict(status20=status, status22=status22, block_conflict=bool(cut_disjoint),
                   conflicts=dict(Counter(t["field"] for t in disjoint)),
                   bands=dict(Counter(t["band"] for t in targets)),
                   max_span=float(ratios.max()), max_block_span=float(np.ptp(blocks, axis=0).max()),
                   blind_n=len(blind), enough=bool(enough), support_ambiguous=len(active) > 1,
                   reference_public=index is not None, reference_joint=success(errors[0]),
                   reference_both=success(errors[0] & errors[1]),
                   reference_common20=success(ok20), reference_common22=success(ok22),
                   common20=c20 is not None, common22=c22 is not None, family=h,
                   lp_fallbacks=meta["lp_fallbacks"], hull_errors=meta["hull_errors"])
    if original_track:
        summary["original_id"] = original
    checks = {}
    if recheck:
        most = max(targets, key=lambda t: t["accepted_low"]-t["accepted_high"])
        ids = {i for i in (index, c20, c22, original) if i is not None}
        for t in [most, *disjoint, *effects]:
            ids.update((t["low_id"], t["high_id"]))
        checks = {str(i): check_witness(r, x, y, points[i], values[i], blocks[i], limit=limit) for i in sorted(ids)}
    return {"keys": keys, "summary": summary, "search": meta, "fits": fits,
            "targets": targets, "effects": effects, "parameters": params, "support_ids": modes,
            "common20_id": c20, "common22_id": c22, "reference_id": index, "truth_id": len(blind),
            "witnesses": {str(i): inv._dict(points[i]) for i in sorted(keep)}, "rechecks": checks}


def aggregate(rows):
    rows = list(rows)
    result = {"n": len(rows), "min_blind": min(r["blind_n"] for r in rows)}
    for key in ("status20", "status22", "family"):
        result[key] = dict(Counter(r[key] for r in rows))
    for key in ("bands", "conflicts"):
        result[key] = dict(sum((Counter(r[key]) for r in rows), Counter()))
    for key in ("enough", "block_conflict", "support_ambiguous", "common20", "common22", "hull_errors", "lp_fallbacks",
                "reference_public", "reference_joint", "reference_both", "reference_common20", "reference_common22"):
        result[key] = sum(int(r[key]) for r in rows)
    for key in ("max_span", "max_block_span"):
        result[key] = max(r[key] for r in rows)
    return result
