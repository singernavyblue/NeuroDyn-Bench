"""Paired H0 development policies for the experimental design question (ND22).

Only public single-channel inputs enter the prospective loss. No evaluation
protocol, held-out readout or fitted system parameter enters the design.
The Bayesian linear update and smoothed quantization cells are selection
heuristics; neither replaces fitting/scoring nor proves identifiability.
"""
from itertools import combinations

import numpy as np
from scipy.stats import qmc


MENU = ("E+", "E-", "PV+", "PV-", "SOM+", "SOM-")
PAIRS = tuple(combinations(MENU, 2))
ARMS = ("none", "random", "fixed", "one_shot", "feedback", "e_first_blind", "e_first_feedback")
RESOLUTION = .01
N_BOOT = 10_000
THRESHOLD = .1
SOBOL_SEED = 784039


def train_fixed(calibration_errors):
    """Choose by mean error on disjoint training systems, one column per PAIRS."""
    errors = np.asarray(calibration_errors, dtype=float)
    if (errors.ndim != 2 or not len(errors) or errors.shape[1] != len(PAIRS)
            or not np.isfinite(errors).all() or (errors < 0).any()):
        raise ValueError("expected complete nonnegative training errors for all 15 pairs")
    return PAIRS[int(errors.mean(axis=0).argmin())]


def _bank(rest, power=10):
    """Sobol sample of the six public prior ranges, conditional on known rest.

    Simulate the baseline and legal interventions. Use a vectorized Newton
    solve and RK4 on the positive branch. Forecast local common-drive gains
    and relaxation times only at the six single-channel conditions.
    """
    rest = np.asarray(rest, dtype=float)
    if rest.shape != (3,) or np.min(rest) <= 0 or not np.isfinite(rest).all():
        raise ValueError("expected three finite positive resting rates")
    samples = qmc.Sobol(6, scramble=True, seed=SOBOL_SEED).random_base2(power)
    w = np.zeros((len(samples), 3, 3))
    p = (.97 + .06*samples) * [.8, .5, 1, .6, .3, .8]
    w[:, :2] = p[:, [0, 1, 4, 2, 3, 5]].reshape(-1, 2, 3) * [1, -1, -1]
    base = 2*np.sqrt(rest)
    probes = np.repeat(np.eye(3), 2, axis=0) * np.tile([.12, -.12], 3)[:, None]
    drive = base + np.vstack(([.04, 0., 0.], probes))
    wt = w.swapaxes(1, 2)

    def total(y):
        return np.maximum(y @ wt + drive, 0.)

    def residual(y):
        return total(y)**2 / 4 - rest - y

    # Use rates relative to rest so the unknown tonic drive cancels.
    y = np.zeros((len(w), len(drive), 3))
    for _ in range(6):
        mat = np.eye(3) - total(y)[..., None]*w[:, None]/2
        y += np.linalg.solve(mat, residual(y)[..., None])[..., 0]
    steady = rest+y
    if not np.max(np.abs(residual(y))) < 1e-9 or np.min(steady) <= 0:
        raise ArithmeticError("unresolved prior steady state")
    b = np.sqrt(steady[:, 1:])
    mat = np.eye(3) - b[..., None]*w[:, None]
    gain = np.linalg.solve(mat, (b*[1, 1, 0])[..., None])[..., 0, 0]
    margin = np.linalg.eigvals(mat).real.min(axis=-1)/10.
    if not np.min(margin) > 0:
        raise ArithmeticError("unstable prior proxy target")
    tau = 1/margin

    # 10 ms, tau=10 ms; dt=0.5 ms.
    d = .05
    y = np.zeros_like(y)
    for _ in range(20):
        a = residual(y)
        c = residual(y+d*a/2)
        e = residual(y+d*c/2)
        f = residual(y+d*e)
        y += d*(a+2*c+2*e+f)/6
    readouts = np.concatenate((steady, rest+y), axis=2)
    proxy = np.concatenate((steady[:, 1:] / .05,
                            gain[..., None] / .05,
                            (tau/(1+.02*tau.mean(axis=0)))[..., None]), axis=2)
    return readouts, proxy.reshape(len(proxy), -1)


def _reading(value):
    x = np.asarray(value, dtype=float)
    if x.shape != (6,) or not np.isfinite(x).all():
        raise ValueError("expected six finite rates, steady then 10 ms")
    return x


def _weights(predicted, observed):
    # Equal weight inside a resolution cell, smooth exterior so that
    # sparse simulation matches do not collapse to a single particle.
    gap = np.maximum(0., np.abs(predicted-observed)-RESOLUTION/2)
    d2 = np.sum(gap**2, axis=(1, 2))
    bandwidth2 = max(.001**2, np.partition(d2, 31)[31]/6.25)
    w = np.exp(-.5*(d2-d2.min())/bandwidth2)
    return w / w.sum()


def _risks(readings, proxy, w, actions):
    """Linear Bayes residual variance under a resolution^2/12 noise proxy."""
    x = readings[:, 1:].reshape(len(w), -1)
    x = x - w @ x
    y = proxy - w @ proxy
    var = w @ (y*y)
    cross = (y.T*w) @ x
    obs = (x.T*w) @ x + np.eye(x.shape[1]) * RESOLUTION**2/12
    risks = {}
    for action in actions:
        ix = np.array([MENU.index(k)*6 + j for k in action for j in range(6)])
        c = cross[:, ix]
        v = var - np.sum(c.T * np.linalg.solve(obs[np.ix_(ix, ix)], c.T), axis=0)
        # The held-out task uses a maximum across normalized target errors.
        risks[action] = float(np.sqrt(max(0., v.max())))
    return risks


def _prefer_second(readings, proxy, baseline, first, obs):
    i = 1+MENU.index(first)
    w = _weights(readings[:, [0, i]], np.stack((baseline, obs)))
    scores = _risks(readings, proxy, w, [(k,) for k in MENU if k != first])
    winner, = min(scores, key=scores.get)
    return winner, {k: value for (k,), value in scores.items()}, float(1/(w@w))


def _branches(readings, proxy, baseline, prior, first, blind):
    """Approximate information branching under the *pre-readout* particle law.

    Quantize synthetic first outcomes, take the 12 most probable cells and
    retain their actual mass (no renormalization of uncovered cells).
    """
    predicted = readings[:, 1+MENU.index(first)]
    ticks = np.floor(predicted/RESOLUTION+.5).astype(int)
    cells, indices = np.unique(ticks, axis=0, return_inverse=True)
    mass = np.bincount(indices.ravel(), weights=prior)
    by_action = {k: 0. for k in MENU if k != first}
    regret = 0.
    for idx in np.argsort(-mass, kind="stable")[:12]:
        if mass[idx] <= 0:
            break
        next_id, scores, _ = _prefer_second(readings, proxy, baseline, first, cells[idx]*RESOLUTION)
        by_action[next_id] += float(mass[idx])
        regret += float(mass[idx])*(scores[blind]-scores[next_id])
    return {"coverage": sum(by_action.values()), "action_mass": by_action,
            "two_actions_above_10pct": sum(p >= .1 for p in by_action.values()) >= 2,
            "estimated_proxy_improvement_covered": regret}


def run_arms(rest, baseline, probe, evaluate, fixed, seed):
    """Evaluate all policies on one H0 system under arm-private probe budgets.

    probe(arm, protocol) supplies that arm's paid observation. evaluate(readings)
    fits one canonical, menu-ordered map and returns the normalized hidden error.
    The evaluator is invoked only after all decisions on the system are frozen.
    """
    fixed = tuple(fixed)
    if fixed not in PAIRS:
        raise ValueError("fixed pair must be trained in PAIRS order")
    baseline = _reading(baseline)
    readings, proxy = _bank(rest)
    w = _weights(readings[:, :1], baseline)
    pair_scores = _risks(readings, proxy, w, PAIRS)
    single = _risks(readings, proxy, w, [(k,) for k in MENU])
    planned = sorted(min(pair_scores, key=pair_scores.get), key=lambda k: single[k,])
    e_plan = min((pair for pair in PAIRS if pair[0] == "E+"), key=pair_scores.get)
    random = PAIRS[int(np.random.default_rng(seed).integers(len(PAIRS)))]
    contexts = {"none": (), "random": random, "fixed": fixed, "one_shot": planned,
                "feedback": planned, "e_first_blind": e_plan, "e_first_feedback": e_plan}
    paid, diagnostics = {}, {}
    for arm, plan in contexts.items():
        obs = {}
        details = {}
        if plan:
            first, second = plan
            obs[first] = _reading(probe(arm, first)).copy()
            if arm in ("feedback", "e_first_feedback"):
                blind = second
                second, scores, ess = _prefer_second(readings, proxy, baseline, first, obs[first])
                details = {"blind_choice": blind, "changed": blind != second,
                           "posterior_ess": ess, "second_risk": scores,
                           "branching": _branches(readings, proxy, baseline, w, first, blind)}
            obs[second] = _reading(probe(arm, second)).copy()
        paid[arm] = obs
        diagnostics[arm] = details
    # Only a consistency check across policy contexts, after every purchase.
    for k in MENU:
        seen = [v[k] for v in paid.values() if k in v]
        if any(not np.array_equal(seen[0], value) for value in seen):
            raise ValueError("same system/protocol returned unequal paired readings")
    result = {}
    for arm, obs in paid.items():
        error = float(evaluate({k: obs[k].tolist() for k in MENU if k in obs}))
        if not np.isfinite(error) or error < 0:
            raise ValueError("all arm errors must be finite and nonnegative")
        result[arm] = {"protocols": list(obs), "error": error, "design": diagnostics[arm]}
    return result


def summarize(rows, seed=971149):
    """System-level paired percentile bootstrap. Supply exactly one row per independent H0 system."""
    rows = list(rows)
    n = len(rows)
    if n < 2:
        raise ValueError("at least two independent H0 systems required")
    for row in rows:
        for arm in ARMS:
            paid = row[arm]["protocols"]
            if not set(paid).issubset(MENU) or len(paid) != len(set(paid)) or len(paid) != (0 if arm == "none" else 2):
                raise ValueError("unpaired query budget")
        for a, b in (("one_shot", "feedback"), ("e_first_blind", "e_first_feedback")):
            if row[a]["protocols"][0] != row[b]["protocols"][0] or row["e_first_blind"]["protocols"][0] != "E+":
                raise ValueError("mismatched first protocol")
    errors = {a: np.asarray([r[a]["error"] for r in rows], dtype=float) for a in ARMS}
    if not all(np.isfinite(v).all() and (v >= 0).all() for v in errors.values()):
        raise ValueError("incomplete measurements")
    ix = np.random.default_rng(seed).integers(n, size=(N_BOOT, n))

    def contrast(a, b):
        delta = errors[a]-errors[b]
        boot = delta[ix].mean(axis=1)
        lower = float(np.quantile(boot, .05))
        return {"pre": a, "post": b, "mean_improvement": float(delta.mean()), "lower95": lower,
                "upper95": float(np.quantile(boot, .95)), "threshold": THRESHOLD,
                "supported": lower > THRESHOLD, "wins": int(np.sum(delta > 1e-10)),
                "losses": int(np.sum(delta < -1e-10)), "ties": int(np.sum(np.abs(delta) <= 1e-10))}

    def branches(arm):
        details = [r[arm]["design"] for r in rows]
        branch = [d["branching"] for d in details]
        return {"switched": sum(d["changed"] for d in details),
                "two_choices_each_mass_ge_10pct": sum(b["two_actions_above_10pct"] for b in branch),
                "mean_mass_covered": float(np.mean([b["coverage"] for b in branch])),
                "mean_posterior_ess": float(np.mean([d["posterior_ess"] for d in details])),
                "mean_proxy_gain_covered": float(np.mean([b["estimated_proxy_improvement_covered"] for b in branch]))}

    return {"n": n, "bootstrap_replicates": N_BOOT, "bootstrap_seed": int(seed),
            "primary": contrast("one_shot", "feedback"),
            "fixed_first": contrast("e_first_blind", "e_first_feedback"),
            "extra_data": contrast("none", "random"), "fixed_vs_random": contrast("random", "fixed"),
            "baseline_choice": contrast("fixed", "one_shot"),
            "arms": {a: {"mean_error": float(x.mean()), "median_error": float(np.median(x)),
                         "within_tolerance": int((x <= 1).sum())} for a, x in errors.items()},
            "branches": {a: branches(a) for a in ("feedback", "e_first_feedback")}}
