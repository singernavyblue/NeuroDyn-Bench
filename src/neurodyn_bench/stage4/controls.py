"""Host-only scientific comparisons. Never imported by the submitted program."""
import json

import numpy as np
from scipy.stats import beta

from ..f3 import Circuit, Weights
from ..stage2.bundle import digest, no_observations
from ..stage2.gateway import SimulatorGateway
from . import cases, inverse, solver


def free_rule(rest, base):
    # Half-up on both terms; the rest supplied to the fitter remains exact.
    before, after = np.floor(np.array([rest[2], base[2]])*100+.5)
    return "HP" if after < before else "HE" if after > before else "H0"


def functional(system, visible, outputs):
    truth = np.asarray(system["targets"])
    tol = np.full_like(truth, .05)
    tol[:, 4] = 1+.02*truth[:, 4]
    readings, joint, block = map(np.asarray, (outputs[:-5], outputs[-5:-1], outputs[-1]))
    ref = np.asarray(system["blocks"])
    if (readings.shape != np.shape(visible) or joint.shape != (4, 5) or block.shape != (2,)
            or not all(np.isfinite(a).all() for a in (readings, joint, block))):
        raise ValueError("invalid output")
    public_error = float(abs(readings-visible).max())
    error = float((abs(joint-truth)/tol).max())
    block_ok = (abs(block-ref) <= .05) & ((abs(ref) <= 1e-10) | (ref*block > 0))
    passed = public_error <= .00501 and error <= 1.
    return {"public_error": public_error, "error": error, "block_error": abs(block-ref).tolist(),
            "public": public_error <= .00501, "hidden": error <= 1., "functional": passed,
            "pv_block": bool(block_ok[0]), "e_block": bool(block_ok[1]),
            "specific": bool(block_ok.all()), "joint_pass": bool(passed and block_ok.all())}


def checked_replay(root, record, view, plan):
    """Read both ledger seals, traces and case-to-system bindings before scoring."""
    system = record["system"]
    traces = []
    for item in record["views"][view]:
        path = root/"dev"/item["case"]
        g = SimulatorGateway(path)
        f = g.ledger.frozen()
        t = json.loads((path/"private"/"replay.json").read_text())
        seal, audit = t.pop("seal"), t.pop("audit")
        keys = ["base"] + (list(cases.DIRECT) if view == "direct" else f["purchased"])
        obs = json.loads(g.files["observables.tsv"].splitlines()[1])
        readings = {**obs["readings"], **{k: g.spec["menu"][k]["reading"] for k in f["purchased"]}}
        if not (len(keys) == 3 and len(set(keys)) == 3 and len(f["purchased"]) == 2*(view == "active")
                and readings == {k: system["readings"][k] for k in keys}
                and obs["rest"] == system["rest"] and g.spec["params"] == system["params"]
                and [v["target"] for v in g.spec["hidden"]] == [*system["targets"], system["blocks"]]
                and f["decision"] == t["decision"] and f["purchased"] == t["purchased"]
                and f["image"] == plan["image"] and digest(f["source"]) == plan["solver"]
                and f["starter_hash"] == plan["starter"] and digest(f) == seal == item["seal"]
                and digest(no_observations(g.files)) == item["metadata"] and digest(t) == item["replay"]
                and len(audit) == 2 and all(a["status"] == "ok" and a["count"] == 8 for a in audit)):
            raise ValueError("ledger, input or replay mismatch")
        traces.append(t)
    if len(traces) != 2 or traces[0] != traces[1]:
        raise ValueError("repeats differ")
    return keys, traces[0]


def simulate(system, keys, params):
    rest = system["rest"]
    def call(kind, step):
        return solver.predict(params, {"rest": rest, "kind": kind, "step": step})
    return ([call("read", cases.STEPS[k]) for k in keys]
            + [call("joint", u) for u in cases.JOINT] + [call("block", cases.STEPS["base"])])


def compare(system, keys, fits, trace=None):
    """One transcript, all blind fits already fixed. Oracle/wrong use labels only here."""
    truth = system["structure"]
    free = free_rule(system["rest"], system["readings"]["base"])
    visible = [system["readings"][k] for k in keys]
    families = {"refit": "H0", "wrong": {"H0": "HE", "HP": "HE", "HE": "HP"}[truth],
                "always_pv": "HP", "both": "H_both", "oracle": truth, "sign": free}
    by_family = {h: functional(system, visible, simulate(system, keys, f["params"]))
                 for h, f in fits.items()}
    controls = {k: dict(by_family[h], family=h, extend=h != "H0") for k, h in families.items()}
    if trace is not None:
        h = solver.choose_family(fits)
        dec = trace["decision"]
        for track, name in (("original", "H0"), ("final", h)):
            if not np.allclose(inverse._vector(dec[track]), inverse._vector(fits[name]["params"]),
                               rtol=0, atol=1e-6):
                raise ValueError("public and host fit differ")
            actual = functional(system, visible, trace["tracks"][track])
            if any(actual[k] != v for k, v in by_family[name].items() if isinstance(v, bool)):
                raise ValueError("replayed and host flags disagree")
            if track == "final":
                controls["unified"] = dict(actual, family=name, extend=dec["action"] == "extend_model")
    original = controls["refit"]["functional"]
    for c in controls.values():
        c["label_correct"] = c["family"] == truth
        c["degraded"] = original and not c["functional"]
        c["rescued"] = not original and c["functional"]
    return controls


def checked_state(net, rest, step, recoveries):
    """Recheck witnesses only. Never substitute a different model or a new draw."""
    try:
        return cases.state(net, rest, step)
    except ArithmeticError as failure:
        if "Fixed point solver failed:" not in str(failure):
            raise
        from scipy.integrate import solve_ivp
        from scipy.optimize import least_squares
        drive = net.drive_for(rest)+step
        r = least_squares(lambda y: net.residual(y, drive), rest, bounds=(0., np.inf),
                          xtol=1e-14, ftol=1e-14, gtol=1e-14)
        transient = solve_ivp(lambda _, y: net.rhs(y, drive), (0, 1500), rest,
                              method="DOP853", atol=1e-12, rtol=1e-11)
        delta = float(np.max(abs(transient.y[:, -1]-r.x)))
        resid = float(np.max(abs(r.fun)))
        m = cases.margin(net.jacobian(r.x, drive))
        if not (r.success and transient.success and delta <= 1e-7 and resid <= 1e-9
                and np.min(r.x) > 0 and m > 0):
            raise
        gain = np.linalg.solve(-net.paper_matrix(r.x), [1., 1., 0.])[0]
        recoveries.append({"step": step, "reason": str(failure), "residual": resid,
                           "transient_delta": delta})
        return [*r.x.tolist(), float(gain), float(1/m)]


def independent(system, keys, witness, *, readings=None, cell=.005):
    """Independent root + DOP853 and paper susceptibility matrix, no solver fit calls."""
    net = Circuit("H_both", Weights(**witness))
    rest = np.asarray(system["rest"])
    seen = np.array([cases.observation(net, rest, cases.STEPS[k]) for k in keys])
    if readings is None:
        readings = [system["readings"][k] for k in keys]
    worst = float(abs(seen-readings).max())
    recoveries = []
    reference = np.asarray([checked_state(net, rest, u, recoveries) for u in cases.JOINT])
    delta = float(abs(reference-inverse.predict_targets(rest, witness, cases.JOINT)).max())
    effects = np.asarray(cases.block_effects(net, rest))
    check = solver.predict(witness, {"rest": rest, "kind": "block", "step": cases.STEPS["base"]})
    if worst > cell+1e-8 or delta > 1e-6 or np.max(abs(effects-check)) > 1e-7:
        raise ValueError("independent witness check failed")
    return {"public_max": worst, "target_max_delta": delta, "joint": reference.tolist(),
            "effects": effects.tolist(), "recoveries": recoveries}


def gate(system, keys):
    """Witness search and simultaneous check on retained joint and block exemplars."""
    keys = sorted(keys)
    a = inverse.audit(system["rest"], [cases.STEPS[k] for k in keys],
                      [system["readings"][k] for k in keys], cases.JOINT,
                      planted=system["params"], starts=8)
    a["keys"] = keys
    witnesses = a["witnesses"]
    params = np.array([inverse._vector(p) for p in witnesses])
    p = a["prediction"]
    values = inverse.predict_targets(system["rest"], params, cases.JOINT)
    lo = np.array([r["accepted_low"] for r in p["targets"]]).reshape(4, 5)
    hi = np.array([r["accepted_high"] for r in p["targets"]]).reshape(4, 5)
    ok = ((values >= lo) & (values <= hi)).all(axis=(1, 2))
    prot = {"rest": system["rest"], "kind": "block", "step": cases.STEPS["base"]}
    blocks = np.array([solver.predict(w, prot) for w in witnesses])
    bounds = []
    for name, col in zip(("PV", "E"), blocks.T):
        low, high = float(col.min()), float(col.max())
        left, right = high-.05, low+.05
        ok &= (col >= left) & (col <= right)
        if high > 1e-10:
            ok &= col > 0
        if low < -1e-10:
            ok &= col < 0
        bounds.append({"field": name, "low": low, "high": high, "low_id": int(col.argmin()),
                       "high_id": int(col.argmax()), "accepted_low": left, "accepted_high": right,
                       "conflict": left > right or (low < -1e-10 and high > 1e-10)})
    a["specificity"] = {"targets": bounds, "scope": "retained witnesses",
                        "common_all_22": int(ok.argmax()) if ok.any() else None,
                        "conflict": any(t["conflict"] for t in bounds)}
    # Independently check the widest gap (or one common model), plus mechanism examples.
    ids = set(a["mechanism"]["examples"].values())
    for targets in (p["targets"], bounds):
        t = max(targets, key=lambda r: r["accepted_low"]-r["accepted_high"])
        ids.update((t["low_id"], t["high_id"]))
    if p["common_id"] is not None:
        ids.add(p["common_id"])
    a["recheck"] = {str(i): independent(system, keys, witnesses[i]) for i in sorted(ids)}
    return a


def control_summary(rows):
    def single(arm):
        values = [row[arm] for row in rows]
        counts = {key: sum(int(v[key]) for v in values)
                  for key in ("public", "hidden", "functional", "pv_block", "e_block", "specific",
                              "joint_pass", "extend", "degraded", "rescued", "label_correct")}
        for k in ("functional", "joint_pass"):
            n = counts[k]
            counts[k+"_lower95"] = float(beta.ppf(.05, n, len(rows)-n+1)) if n else 0.
        return counts
    return {arm: single(arm) for arm in rows[0]}
