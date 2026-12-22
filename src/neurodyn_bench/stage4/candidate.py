"""Quantized observations and solver export. Historical 0.001 Hz contract by default."""
import inspect
import json
from tempfile import TemporaryDirectory

import numpy as np

from ..f3 import Circuit, Weights
from ..stage2.bundle import encode, load, pack
from . import cases, inverse as inv, refine, solver

CELL, STARTS, SEED = refine.CELL, refine.STARTS, refine.SEED


def fine_system(system, *, cell=CELL):
    """Quantize fresh trusted measurements, including all paid probes."""
    rest = np.asarray(system["rest"], float)
    net = Circuit(system["structure"], Weights(**system["params"]))
    raw = np.asarray([cases.observation(net, rest, step) for step in cases.STEPS.values()])
    scale = .5/cell
    readings = np.floor(raw*scale+.5)/scale
    return dict(system, readings=dict(zip(cases.STEPS, readings.tolist())))


def make_case(root, system, active, *, cell=CELL):
    """Reuse the exact public layout and seal the revised files in a new bundle."""
    with TemporaryDirectory() as staging:
        files, spec = load(cases.make_case(staging, fine_system(system, cell=cell), active))
    task = json.loads(files["task.yaml"])
    original = "rounding interval +/-0.005 Hz"
    if task["instructions"].count(original) != 1:
        raise ValueError("unexpected starter instructions")
    task["instructions"] = task["instructions"].replace(original, f"rounding interval +/-{cell} Hz")
    config = json.loads(files["simulator_config.yaml"])
    config.update(resolution_hz=2*cell, half_cell_hz=cell, replay_tolerance_hz=inv.NUMERICAL_HZ)
    files.update({"task.yaml": encode(task), "simulator_config.yaml": encode(config)})
    return pack(root, "dev", files, spec)


def fit_all(rest, steps, readings, starts=8, *, cell=CELL):
    """Blind per-family minimax selection on the tightened observation cells."""
    if starts != STARTS:
        raise ValueError("fixed number of starts required")
    points, residuals = refine._refit(*inv._inputs(rest, steps, readings), cell=cell)
    fits = {}
    for i, h in enumerate(inv.FAMILIES):
        sl = slice(i*STARTS, (i+1)*STARTS)
        diff = residuals[sl]
        worst = np.max(abs(diff), axis=(1, 2))
        rms = np.sqrt(np.mean(diff**2, axis=(1, 2)))
        j = int(np.argmin(worst))
        fits[h] = {"params": inv._dict(points[sl][j]), "max_error_hz": float(worst[j]),
                   "rms_error_hz": float(rms[j]), "feasible": bool(worst[j] <= cell),
                   "feasible_starts": int((worst <= cell).sum()), "starts": STARTS}
    return fits


def source(*, cell=CELL):
    """Export only explicitly enumerated public functions to the isolated worker."""
    constants = (f"import numpy as np\nKEYS = {inv.KEYS!r}\nFAMILIES = {inv.FAMILIES!r}\n"
                 f"BASE = np.array({inv.BASE.tolist()!r})\nCELL = {cell!r}\n"
                 f"STARTS = {STARTS!r}\nSEED = {SEED!r}\n")
    core = (inv._vector, inv._dict, inv.bounds, inv._matrix, inv._fixed, inv._transient,
            inv.observations, inv._inputs, inv._initial, inv._box_step, inv._batch_fit)
    refit = inspect.getsource(refine._refit).replace("inv.", "")
    select_fit = inspect.getsource(fit_all).replace("inv.", "").replace("refine.", "")
    select_probe = inspect.getsource(solver.select).replace("-values)-.005", "-values)-CELL")
    return "\n".join([constants, *map(inspect.getsource, core), refit, select_fit,
                      select_probe, *map(inspect.getsource, (solver.predict, solver.choose_family,
                                                           solver.solve))])
