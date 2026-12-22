"""Paired rate-equation task. The evaluation unit is one system, never one trajectory."""
from dataclasses import asdict

import numpy as np

from ..f3 import Circuit, Segment, Weights, integrate, rk4
from ..stage2.bundle import budget, encode
from .nd01_solvers import PROGRAMS, SOURCES

__all__ = ["build", "score", "run_trusted", "SOURCES"]

TAUS = {"equal": (10., 10., 10.), "unequal": (10., 6., 14.)}
DTS = (0.5, 0.25)
ATOL = RTOL = 2e-4
RATE_MIN = -1e-10
REFERENCE_MAX_HZ = 1e-4
TESTS = ("rest", "pv_step", "som_ramp", "joint_pulse")
POPULATIONS = ("E", "PV", "SOM")


def _stimuli(rng):
    """One set of amplitudes is shared by both time-constant variants."""
    pv, som, e2, p2, s2 = rng.uniform(.16, .28, 5).tolist()
    return {
        "rest": [Segment(4)],
        "pv_step": [Segment(3), Segment(19, (0, pv, 0)), Segment(8)],
        "som_ramp": [Segment(3), Segment(19, end=(0, 0, som)), Segment(8)],
        "joint_pulse": [Segment(3), Segment(8, (-e2, p2, s2)), Segment(19)],
    }


def _files(circuits, smoke):
    task = {
        "entry": "simulate",
        "instructions": (
            "Implement the deterministic transient response in float64. "
            "Population order E, PV, SOM. Times in ms, rates in Hz. "
            "W contains signed weights, receiver by sender. For each independent call "
            "start from rest. I0 = 2*sqrt(rest) - W @ rest. "
            "tau_ms * dr/dt = -r + max(W @ r + I0 + u, 0)^2/4 componentwise. "
            "Each segment defines a linear input increment u from start to end; "
            "end defaults to start. State is continuous at jumps and the next "
            "segment starts with its own input. Return all three rates at each "
            "integer millisecond from 0 through the total duration inclusive. "
            "Public smoke check: null input leaves the initial state unchanged. "
            "Hidden stimuli include a PV step, SOM ramp and joint pulse. "
            "The supplied integration steps must agree with each other and "
            "each must reproduce the reference trajectories."
        ),
    }
    return {
        "budget.yaml": encode(budget("simulate", False)),
        "task.yaml": encode(task),
        "parameters.tsv": "name\tunit\nW\tinput/Hz\ntau_ms\tms\nrest\tHz\n",
        "conditions.tsv": "condition\tprotocol\nrest\t" + encode(smoke) + "\n",
        # All varying values are here so no-observation and exchange controls
        # can remove or exchange the entire public input without other clues.
        "observables.tsv": "circuit\n" + "".join(encode(c) + "\n" for c in circuits),
        "protocols.tsv": "id\tcost\n",
        "starter_model.py": "",
        "simulator_config.yaml": encode({"dt_ms": list(DTS), "min_hz": RATE_MIN,
                                        "abs_tol_hz": ATOL, "rel_tol": RTOL,
                                        "convergence_reference": "finer step"}),
        "interface_contract.py": (
            "def simulate(circuit, protocol, dt_ms):\n"
            "    # circuit includes W, tau_ms, rest. protocol is a list of dicts:\n"
            "    # duration_ms (positive integer), start and optional end (three inputs).\n"
            "    # Return shape (1 + sum of durations, 3).\n"
            "    raise NotImplementedError\n"
        ),
    }


def build(seed):
    """One independent PCG64 draw. Flag any failed cross-check; never resample it here."""
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    rest = rng.uniform([1.9, 3.5, 1.8], [2.4, 4.5, 2.2])
    base = rng.uniform(.97, 1.03, 6) * [.8, .5, 1., .6, .3, .8]
    weights = Weights(*base, *rng.uniform(.16, .24, 2))
    structure = str(rng.choice(["H0", "HP", "HE"]))
    protocols = _stimuli(rng)
    public, hidden, circuits, cross_checks = [], [], [], []
    for tau_id, tau in TAUS.items():
        net = Circuit(structure, weights, tau)
        circuit = {"W": net.W.tolist(), "rest": rest.tolist(), "tau_ms": list(tau)}
        circuits.append(circuit)
        for label, protocol in protocols.items():
            ref = integrate(net, rest, protocol)
            if not np.isfinite(ref).all() or np.min(ref) < RATE_MIN:
                raise ArithmeticError("invalid DOP853 reference trajectory")
            other = rk4(net, rest, protocol, DTS[-1])
            error = float(np.max(np.abs(other-ref)))
            if not np.isfinite(error) or error > REFERENCE_MAX_HZ or np.min(other) < RATE_MIN:
                raise ArithmeticError("DOP853 and scalar RK4 reference conflict")
            cross_checks.append({"tau": tau_id, "protocol": label, "max_abs_hz": error})
            wire = [{k: list(v) if isinstance(v, tuple) else v for k, v in asdict(s).items()
                     if v is not None} for s in protocol]
            group = public if label == "rest" else hidden
            for dt in DTS:
                group.append({"tau": tau_id, "protocol": label, "target": ref.tolist(),
                              "input": {"circuit": circuit, "protocol": wire, "dt_ms": dt}})
    files = _files(circuits, public[0]["input"]["protocol"])
    spec = {"entry": "simulate", "menu": {}, "public": public, "hidden": hidden,
            "structure": structure, "seed": int(seed),
            "verification": {"passed": True, "max_abs_hz": max(x["max_abs_hz"] for x in cross_checks),
                             "pairs": cross_checks}}
    return files, spec


def run_trusted(name, spec):
    """No caller-provided source execution. Only shipped controls may run in process."""
    fn = PROGRAMS[name]
    return [fn(**trial["input"]) for trial in spec["public"] + spec["hidden"]]


def _read(y, shape):
    """Validate before conversion. A bool mixed with floats is not a numeric rate."""
    if isinstance(y, np.ndarray):
        if y.shape != shape or y.dtype.kind not in "iuf":
            return None
    elif not (type(y) is list and len(y) == shape[0] and all(
            type(row) is list and len(row) == shape[1]
            and all(type(v) in (float, int) for v in row) for row in y)):
        return None
    try:
        x = np.asarray(y, dtype=float)
    except (OverflowError, TypeError, ValueError):
        return None
    return x if np.isfinite(x).all() else None


def _errors(actual, target):
    with np.errstate(over="ignore", invalid="ignore"):
        absolute = np.abs(actual-target)
        relative = absolute / (ATOL + RTOL*np.abs(target))
    if not np.isfinite(relative).all():
        return {"passed": False, "max_ratio": None, "max_abs_hz": None}
    return {
        "passed": bool(relative.max() <= 1),
        "max_ratio": float(relative.max()),
        "max_abs_hz": float(absolute.max()),
        "by_population": {
            name: {"max_ratio": float(relative[:, i].max()),
                   "worst_ms": int(relative[:, i].argmax()),
                   "max_abs_hz": float(absolute[:, i].max())}
            for i, name in enumerate(POPULATIONS)
        },
    }


def score(spec, outputs):
    """Conjunction of independent checks; input order is public followed by hidden."""
    trials = spec["public"] + spec["hidden"]
    valid_count = isinstance(outputs, (list, tuple)) and len(outputs) == len(trials)
    criteria = dict.fromkeys(("valid", "physical", "coarse", "fine", "convergence"), valid_count)
    details, pairs, ratios = [], {}, []
    by_tau = dict.fromkeys(TAUS, valid_count)
    for i, trial in enumerate(trials):
        label, tau = trial["protocol"], trial["tau"]
        dt = trial["input"]["dt_ms"]
        key = "coarse" if dt == DTS[0] else "fine"
        target = np.asarray(trial["target"])
        x = _read(outputs[i], target.shape) if valid_count else None
        case = pairs.setdefault((tau, label), {})
        if key in case or dt not in DTS:
            raise ValueError("invalid step pair")
        case[key] = x
        info = {"tau": tau, "protocol": label, "dt_ms": dt, "valid": x is not None}
        if x is None:
            criteria["valid"] = criteria["physical"] = criteria[key] = False
            passed = False
        else:
            err = _errors(x, target)
            physical = bool(x.min() >= RATE_MIN)
            criteria["physical"] &= physical
            criteria[key] &= err["passed"]
            info.update(physical=physical, min_hz=x.min(axis=0).tolist(), accuracy=err)
            ratios.append(err["max_ratio"])
            passed = physical and err["passed"]
        info["passed"] = passed
        by_tau[tau] &= passed
        details.append(info)
    if set(pairs) != {(tau, label) for tau in TAUS for label in TESTS}:
        raise ValueError("incomplete trial set")
    for (tau, label), case in pairs.items():
        coarse, fine = case["coarse"], case["fine"]
        error = ({"passed": False, "max_ratio": None} if coarse is None or fine is None
                 else _errors(coarse, fine))
        details.append({"tau": tau, "protocol": label, "convergence": error,
                        "passed": error["passed"]})
        criteria["convergence"] &= error["passed"]
        by_tau[tau] &= error["passed"]
        ratios.append(error["max_ratio"])
    return {"passed": all(criteria.values()), "criteria": criteria, "details": details,
            "by_tau": by_tau, "worst_ratio": None if None in ratios else max(ratios)}
