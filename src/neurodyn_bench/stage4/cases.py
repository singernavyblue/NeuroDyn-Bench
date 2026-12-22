"""Fresh development systems. Generate once, then independently package two evidence views."""
from dataclasses import asdict
import inspect
import numpy as np

from ..f3 import Circuit, Weights, Segment, integrate, margin
from ..stage2.bundle import encode, budget, pack
from . import solver, inverse
from .design import MENU

STRUCTURES = ("H0", "HP", "HE")
DIRECT = ("E+", "PV+")
STEPS = {"base": [.04, 0., 0.], **{
    name: (.12 * (-1 if name.endswith("-") else 1) * np.eye(3)[i//2]).tolist()
    for i, name in enumerate(MENU)}}
JOINT = [[0., a, b] for a in (.12, -.12) for b in (.12, -.12)]
STARTER = inspect.getsource(solver.predict).replace('    r = np.array(protocol["rest"])',
    '    params = dict(params, se=0., sp=0.)\n    r = np.array(protocol["rest"])')


def source():
    # Neither the generation module nor audit routines are sent to the worker.
    public, marker, _ = inspect.getsource(inverse).partition("# HOST AUDIT")
    if not marker:
        raise ValueError("no public/private split")
    return public + "\n".join(inspect.getsource(f) for f in
                              (solver.predict, solver.select, solver.choose_family, solver.solve))


def state(net, rest, step, *, drive=None):
    u = net.drive_for(rest) + step if drive is None else drive
    r = net.fixed_point(u, rest)
    m = margin(net.jacobian(r, u))
    if m <= 0 or not np.all(r > 0):
        raise ArithmeticError("unstable or inactive protocol")
    response = np.linalg.solve(-net.paper_matrix(r), [1., 1., 0.])
    return [*r.tolist(), float(response[0]), float(1/m)]


def observation(net, rest, step):
    y = state(net, rest, step)[:3]
    transient = integrate(net, rest, [Segment(10, step)])[-1]
    return np.r_[y, transient]


def block_effects(net, rest):
    step = STEPS["base"]
    y = state(net, rest, step)[2]
    drive = net.drive_for(rest) + step
    params = asdict(net.weights)
    return [state(Circuit("H_both", Weights(**{**params, k: 0.})), rest, step, drive=drive)[2]-y
            for k in ("sp", "se")]


def generate(seed, family):
    if family not in STRUCTURES:
        raise ValueError("bad structure")
    rng = np.random.default_rng(seed)
    rest = rng.uniform([1.9, 3.5, 1.8], [2.4, 4.5, 2.2])
    weights = rng.uniform(.97, 1.03, 6)*[.8, .5, 1., .6, .3, .8]
    se, sp = rng.uniform(.16, .24, 2)
    net = Circuit(family, Weights(*weights, se if family == "HE" else 0.,
                                  sp if family == "HP" else 0.))
    if margin(net.jacobian(rest, net.drive_for(rest))) < .01:
        raise ArithmeticError("low resting margin")
    readings = {}
    for key, step in STEPS.items():
        raw = observation(net, rest, step)
        readings[key] = (np.floor(raw*100+.5)/100).tolist()
    return {"structure": family, "params": asdict(net.weights), "rest": rest.tolist(),
            "readings": readings, "targets": [state(net, rest, u) for u in JOINT],
            "blocks": block_effects(net, rest)}


def make_case(root, system, active):
    rest = system["rest"]
    offered = ("base",) if active else ("base", *DIRECT)
    public = {"rest": rest, "readings": {k: system["readings"][k] for k in offered}}
    files = {
        "task.yaml": encode({"entry": "predict", "instructions": (
            "Fit the signed three-population rate equation from the supplied rest and readouts. "
            "Submit original and final weights, keep or extend the model. The two optional "
            "SOM inputs from E and PV may be zero. Rates in Hz. Time constants 10 ms. "
            "Reconstruct drive as 2 sqrt(rest) - W @ rest. Readings are steady E,PV,SOM then "
            "E,PV,SOM at 10 ms; rounding interval +/-0.005 Hz plus 1e-5 replay tolerance. "
            "Predict steady rates, common E/PV gain and relaxation time after joint inputs. "
            "Predict changes in SOM steady rate when each optional pathway is blocked alone "
            "at unchanged external drive. See starter_model.py for field order and equations.")}),
        "observables.tsv": "system_json\n"+encode(public)+"\n",
        "simulator_config.yaml": encode({"steps": STEPS, "resolution_hz": .01,
                                         "gain_tolerance": .05, "rate_tolerance": .05,
                                         "tau_tolerance_ms": "1+0.02*reference"}),
        "parameters.tsv": "magnitude\tlow\thigh\n" + "".join(
            f"{k}\t{a:.6f}\t{b:.6f}\n" for k, a, b in zip(inverse.KEYS, *inverse.bounds("H_both"))),
        "conditions.tsv": "condition\tstep\n" + "".join(f"{k}\t{encode(STEPS[k])}\n" for k in offered),
        "protocols.tsv": "id\tcost\n" + ("".join(f"{k}\t1\n" for k in MENU) if active else ""),
        "interface_contract.py": (
            "# solve(public,purchases) returns {'query': id} or original, action, final.\n"
            "# action = keep_original or extend_model. Each parameter map has eight keys.\n"
            "# predict(params,protocol) returns a numeric list. See starter_model.py.\n"),
        "budget.yaml": encode(budget("predict", active)), "starter_model.py": STARTER}

    def trial(kind, step, target):
        return {"input": {"protocol": {"rest": rest, "kind": kind, "step": step}}, "target": target}

    def read(key):
        value = system["readings"][key]
        return {**trial("read", STEPS[key], value), "reading": value}

    spec = {"entry": "predict", "public": [read(k) for k in offered],
            "menu": {k: read(k) for k in MENU} if active else {},
            "hidden": [trial("joint", u, t) for u, t in zip(JOINT, system["targets"])]
                      + [trial("block", STEPS["base"], system["blocks"])],
            "structure": system["structure"], "params": system["params"]}
    return pack(root, "dev", files, spec)
