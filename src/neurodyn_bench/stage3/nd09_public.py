"""Standalone public solver. No imports from the evaluator and no hidden labels."""
import numpy as np

LABELS = ("isn", "unstable", "pv_paradox", "som_paradox", "joint_increase")


def flags(scan, x):
    """Local derivatives from the implicit response and eigenvector sensitivity."""
    w = np.asarray(scan["W"])
    r = np.column_stack([x, np.full_like(x, scan["pv"]), np.full_like(x, scan["som"])])
    b = np.sqrt(r)
    inv_tau = 1.0 / np.asarray(scan["tau_ms"])
    jac = (b[:, :, None] * w - np.eye(3)) * inv_tau[:, None]
    eig, vec = np.linalg.eig(jac)
    lead = eig.real.argmax(axis=1)
    idx = np.arange(len(x))
    m = -eig.real[idx, lead]
    out = np.zeros((len(x), 5), dtype=bool)
    out[:, 0] = (m > 0) & (w[0, 0] * b[:, 0] > 1)
    out[:, 1] = m < 0
    stable = np.flatnonzero(m > 1e-12)
    if not len(stable):
        return out
    b = b[stable]
    response = np.linalg.inv(np.eye(3) / b[:, :, None] - w)
    out[stable, 2] = response[:, 1, 1] < 0
    out[stable, 3] = response[:, 2, 2] < 0
    dr = response[:, :, 2]
    dg = np.sum(response[:, 0, :] * dr / (2 * b**3) *
                (response[:, :, 0] + response[:, :, 1]), axis=1)
    v = vec[stable]
    good = np.abs(np.linalg.det(v)) > 1e-10
    if np.any(good):
        dj = (dr / (2*b) * inv_tau)[:, :, None] * w
        slopes = np.linalg.solve(v[good], dj[good] @ v[good])
        chosen = lead[stable[good]]
        dm = -slopes[np.arange(len(chosen)), chosen, chosen].real
        out[stable[good], 4] = (dg[good] > 0) & (dm > 1e-12)
    return out


def locate(scan, evaluate, divisions, rounds):
    """Count domain edges as limits. Bisect every observed change independently."""
    grid = np.linspace(scan["low"], scan["high"], divisions + 1)
    values = evaluate(scan, grid)
    rows, cols = np.nonzero(values[1:] != values[:-1])
    lo, hi = grid[rows], grid[rows + 1]
    if len(rows):
        for _ in range(rounds):
            mid = (lo + hi) * 0.5
            same = evaluate(scan, mid)[np.arange(len(rows)), cols] == values[rows, cols]
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
    boundaries = (lo + hi) * 0.5
    result = {}
    for k, key in enumerate(LABELS):
        ends = boundaries[cols == k].tolist()
        if values[0, k]:
            ends.insert(0, float(grid[0]))
        if values[-1, k]:
            ends.append(float(grid[-1]))
        result[key] = [[a, b] for a, b in zip(ends[::2], ends[1::2]) if b-a > 1e-7]
    return result


def analyze(scan):
    return locate(scan, flags, 4096, 15)
