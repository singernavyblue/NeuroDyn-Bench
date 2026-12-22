"""Host-side functional controls on the frozen 0.00025 Hz PV-crossed contract."""
import json
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import beta

from . import measurement
from ..stage2.bundle import digest, load, pack
from ..stage2.gateway import SimulatorGateway
from ..stage4 import candidate, cases, design, inverse, pv_crossed, solver

PAIRS = pv_crossed.PAIRS
LEGAL = frozenset(map(frozenset, PAIRS))
ARMS = design.ARMS
RESOLUTION = measurement.RESOLUTION
PUBLIC_LIMIT = measurement.LIMIT


def _fit(rest, data):
    # The exported solver iterates over the keys of a sorted JSON menu.
    keys = sorted(data)
    return candidate.fit_all(rest, [cases.STEPS[k] for k in keys],
                             [data[k] for k in keys], starts=8, cell=measurement.CELL)


def _score(rest, data, targets, params, outputs=None):
    """Independent replay on observed rates and 4 x 5 joint readouts only."""
    n = len(data)
    if outputs is None:
        def predict(kind, step):
            return solver.predict(params, {"rest": rest, "kind": kind, "step": step})
        outputs = ([predict("read", cases.STEPS[k]) for k in data] +
                   [predict("joint", u) for u in cases.JOINT])
    if len(outputs) not in (n+4, n+5):  # legacy traces may include a block probe
        raise ValueError("unexpected replay length")
    readings = np.asarray(outputs[:n], float)
    joint = np.asarray(outputs[n:n+4], float)
    visible = np.asarray(list(data.values()), float)
    truth = np.asarray(targets, float)
    if (readings.shape != (n, 6) or visible.shape != (n, 6) or joint.shape != (4, 5)
            or truth.shape != (4, 5)
            or not all(np.isfinite(x).all() for x in (readings, visible, joint, truth))):
        raise ValueError("invalid functional replay")
    tol = np.full_like(truth, .05)
    tol[:, 4] = 1 + .02*truth[:, 4]
    public_error = float(np.max(abs(readings-visible)))
    error = float(np.max(abs(joint-truth)/tol))
    public = public_error <= PUBLIC_LIMIT
    return dict(public_error=public_error, public=public, public_ok=public, error=error,
                hidden=error <= 1., functional=public and error <= 1.)


def calibrate(seed):
    """One historical development system. The caller enforces split separation."""
    system = measurement.fine_system(cases.generate(seed, "H0"))
    errors = []
    for pair in PAIRS:
        data = {k: system["readings"][k] for k in ("base", *pair)}
        fit = _fit(system["rest"], data)["H0"]
        errors.append(_score(system["rest"], data, system["targets"], fit["params"])["error"])
    return errors


def train_fixed(rows):
    errors = np.asarray(list(rows), float)
    if (errors.ndim != 2 or not len(errors) or errors.shape[1] != len(PAIRS)
            or not np.isfinite(errors).all() or (errors < 0).any()):
        raise ValueError("expected complete finite development errors for eight legal pairs")
    return PAIRS[int(errors.mean(axis=0).argmin())]


def _next(readings, proxy, baseline, first, observed):
    idx = 1 + design.MENU.index(first)
    w = design._weights(readings[:, [0, idx]], np.stack((baseline, observed)))
    choices = [(k,) for k in design.MENU if frozenset((first, k)) in LEGAL]
    risks = {k: v for (k,), v in design._risks(readings, proxy, w, choices).items()}
    return min(risks, key=risks.get), risks, float(1/(w@w))


def _branches(readings, proxy, baseline, prior, first, blind):
    ticks = np.floor(readings[:, 1+design.MENU.index(first)]/design.RESOLUTION+.5)
    cells, ix = np.unique(ticks, axis=0, return_inverse=True)
    mass = np.bincount(ix.ravel(), weights=prior)
    by_action = {k: 0. for k in design.MENU if frozenset((first, k)) in LEGAL}
    regret = 0.
    for i in np.argsort(-mass, kind="stable")[:12]:
        if mass[i] <= 0:
            break
        k, costs, _ = _next(readings, proxy, baseline, first, cells[i]*design.RESOLUTION)
        by_action[k] += float(mass[i])
        regret += float(mass[i])*(costs[blind]-costs[k])
    return {"coverage": sum(by_action.values()), "action_mass": by_action,
            "two_actions_above_10pct": sum(m >= .1 for m in by_action.values()) >= 2,
            "estimated_proxy_improvement_covered": regret}


def _purchase(rest, base, fixed, seed, probe):
    """Design sees one free reading, public priors and each arm's own probe only."""
    # Express inputs in the original design's cell units to retain its kernel
    # bandwidth and noise variance in cells. All actual fits remain in Hz.
    scale = design.RESOLUTION / RESOLUTION
    readings, proxy = design._bank(rest)
    readings = readings*scale
    baseline = design._reading(base)*scale
    prior = design._weights(readings[:, :1], baseline)
    risks = design._risks(readings, proxy, prior, PAIRS)
    single = design._risks(readings, proxy, prior, [(k,) for k in design.MENU])
    planned = sorted(min(risks, key=risks.get), key=lambda k: single[k,])
    e_plan = min((p for p in PAIRS if p[0] == "E+"), key=risks.get)
    random = PAIRS[int(np.random.default_rng(seed).integers(len(PAIRS)))]
    plans = {"none": (), "random": random, "fixed": fixed, "one_shot": planned,
             "feedback": planned, "e_first_blind": e_plan, "e_first_feedback": e_plan}
    paid, details = {}, {}
    for arm, plan in plans.items():
        paid[arm], details[arm] = {}, {}
        if not plan:
            continue
        first, second = plan
        paid[arm][first] = probe(arm, first)
        if arm in ("feedback", "e_first_feedback"):
            blind = second
            observed = design._reading(paid[arm][first])*scale
            second, costs, ess = _next(readings, proxy, baseline, first, observed)
            details[arm] = dict(blind_choice=blind, changed=blind != second,
                                posterior_ess=ess, second_risk=costs,
                                branching=_branches(readings, proxy, baseline, prior, first, blind))
        paid[arm][second] = probe(arm, second)
    return paid, details


def nd22(root, system, fixed, seed):
    """Seven independent ledgers. Seal all fits before scoring any arm."""
    fixed = tuple(fixed)
    if system["structure"] != "H0" or fixed not in PAIRS:
        raise ValueError("expected H0 and a development-selected PV-crossed pair")
    with TemporaryDirectory() as tmp:
        files, spec = load(measurement.make_case(tmp, system, active=True))
    paths = {a: pack(root, "cert", files, spec) for a in ARMS}
    gates = {a: SimulatorGateway(path) for a, path in paths.items()}
    if any(g.files != files or g.allowed_pairs != LEGAL for g in gates.values()):
        raise ValueError("mismatched public inputs or contract")
    public = json.loads(files["observables.tsv"].splitlines()[1])
    rest, base = public["rest"], public["readings"]["base"]

    def probe(arm, key):
        return gates[arm].query(key)["reading"]

    paid, details = _purchase(rest, base, fixed, seed, probe)
    frozen = {}
    for arm, g in gates.items():
        data = {"base": base, **paid[arm]}
        fit = _fit(rest, data)["H0"]
        g.ledger.freeze({"arm": arm, **fit}, expected=list(paid[arm]))
        f = frozen[arm] = g.ledger.frozen()
        if (f["purchased"] if arm == "none" else not pv_crossed.eligible(g, f)):
            raise ValueError("invalid purchases")
    rows = {}
    for arm, f in frozen.items():
        data = {"base": base, **paid[arm]}
        if data != {k: system["readings"][k] for k in data}:
            raise ValueError("gateway readings differ from the fine system")
        metrics = _score(rest, data, system["targets"], f["params"])
        rows[arm] = dict(metrics, case=paths[arm].name, seal=digest(f), eligible=arm != "none",
                         protocols=f["purchased"], design=details[arm])
    return rows


def summarize22(rows, seed=971149):
    rows = list(rows)
    for row in rows:
        if any(frozenset(row[a]["protocols"]) not in LEGAL for a in ARMS if a != "none"):
            raise ValueError("illegal PV-crossed pair")
    summary = design.summarize(rows, seed)
    for item in summary.values():
        if isinstance(item, dict) and "supported" in item:
            del item["supported"], item["threshold"]
    for arm, metrics in summary["arms"].items():
        metrics.update({k: sum(int(r[arm][k]) for r in rows)
                        for k in ("public", "functional", "eligible")})
    summary["descriptive_only"] = True
    return summary


def _free_rule(rest, base):
    before, after = np.floor(np.array([rest[2], base[2]])*(1/RESOLUTION)+.5)
    return "HP" if after < before else "HE" if after > before else "H0"


def nd28(system, keys, fits=None, trace=None):
    """One view. The zero-query diagnostic uses only the free baseline throughout."""
    keys = tuple(keys)
    if len(keys) != 3 or keys[0] != "base" or frozenset(keys[1:]) not in LEGAL:
        raise ValueError("expected base and two PV-crossed probes in replay order")
    rest = system["rest"]
    base = {"base": system["readings"]["base"]}
    sign = _free_rule(rest, base["base"])
    free = _fit(rest, base)[sign]
    data = {k: system["readings"][k] for k in keys}
    if fits is None:
        fits = _fit(rest, data)
    chosen = solver.choose_family(fits)
    if trace is not None:
        decision = trace["decision"]
        if decision["action"] != ("keep_original" if chosen == "H0" else "extend_model"):
            raise ValueError("inconsistent frozen action")
        for track, family in (("original", "H0"), ("final", chosen)):
            if not np.allclose(inverse._vector(decision[track]), inverse._vector(fits[family]["params"]),
                               rtol=0, atol=1e-6):
                raise ValueError("frozen and host fits disagree")
    # Only the oracle and deliberately wrong control use the generator label.
    truth = system["structure"]
    families = {"refit": "H0", "wrong": {"H0": "HE", "HP": "HE", "HE": "HP"}[truth],
                "always_pv": "HP", "both": "H_both", "oracle": truth, "sign": sign,
                "zero": sign, "unified": chosen}
    scores = {h: _score(rest, data, system["targets"], fit["params"]) for h, fit in fits.items()}
    row = {arm: dict(scores[h], family=h, extend=h != "H0", eligible=arm != "zero")
           for arm, h in families.items()}
    row["zero"].update(_score(rest, base, system["targets"], free["params"]))
    if trace is not None:
        for track, arm in (("original", "refit"), ("final", "unified")):
            actual = _score(rest, data, system["targets"], decision[track], trace["tracks"][track])
            if any(actual[k] != row[arm][k] for k in ("public", "hidden", "functional")):
                raise ValueError("frozen and host replay flags disagree")
            row[arm].update(actual)
    for metrics in row.values():
        metrics["degraded"] = row["refit"]["functional"] and not metrics["functional"]
        metrics["rescued"] = not row["refit"]["functional"] and metrics["functional"]
    return row


def summarize28(rows, seed=971149):
    """Pass counts and paired contrasts within a single family and view."""
    rows = list(rows)
    n = len(rows)
    if not rows or len({r["oracle"]["family"] for r in rows}) != 1:
        raise ValueError("expected one nonempty structure/view cell")
    ix = np.random.default_rng(seed).integers(n, size=(design.N_BOOT, n))
    result = {"n": n, "contrasts": {}, "bootstrap_seed": int(seed),
              "bootstrap_replicates": design.N_BOOT, "descriptive_only": True}
    for arm in rows[0]:
        counts = {k: sum(int(r[arm][k]) for r in rows)
                  for k in ("public", "hidden", "functional", "extend", "degraded", "rescued", "eligible")}
        passed = counts["functional"]
        counts["functional_lower95"] = float(beta.ppf(.05, passed, n-passed+1)) if passed else 0.
        counts["mean_error"] = float(np.mean([r[arm]["error"] for r in rows]))
        result[arm] = counts
        if arm == "unified":
            continue
        delta = np.array([int(r["unified"]["functional"])-int(r[arm]["functional"]) for r in rows])
        boot = delta[ix].mean(axis=1)
        result["contrasts"][arm] = dict(pre=arm, post="unified", mean_improvement=float(delta.mean()),
                                        lower95=float(np.quantile(boot, .05)),
                                        upper95=float(np.quantile(boot, .95)),
                                        wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                                        ties=int((delta == 0).sum()))
    return result
