"""Host-side ND22 development contrasts. Each policy has its own Stage 2 ledger."""
import json

import numpy as np

from ..stage2.gateway import SimulatorGateway
from . import cases, design, inverse


def _fit(rest, readings):
    keys = sorted(readings)
    steps = [cases.STEPS[k] for k in keys]
    values = [readings[k] for k in keys]
    return inverse.fit(rest, steps, values, "H0", starts=8)


def _error(rest, params, targets):
    truth = np.asarray(targets, dtype=float)
    tolerances = np.full_like(truth, .05)
    tolerances[:, 4] = 1 + .02*truth[:, 4]
    predictions = inverse.predict_targets(rest, params, cases.JOINT)
    return float(np.max(abs(predictions - truth)/tolerances))


def calibrate(seed):
    """One training row in PAIRS order. The caller reserves disjoint evaluation seeds."""
    system = cases.generate(seed, "H0")
    rest = system["rest"]
    errors = []
    for pair in design.PAIRS:
        fit = _fit(rest, {k: system["readings"][k] for k in ("base", *pair)})
        errors.append(_error(rest, fit["params"], system["targets"]))
    return errors


def experiment(root, system, fixed, seed):
    """Run the seven H0 arms, freezing every fit before consulting any target."""
    if system["structure"] != "H0":
        raise ValueError("paired design is restricted to H0")
    paths = {a: cases.make_case(root, system, active=True) for a in design.ARMS}
    gateways = {a: SimulatorGateway(p) for a, p in paths.items()}
    public = gateways["none"].files["observables.tsv"]
    if any(g.files["observables.tsv"] != public for g in gateways.values()):
        raise ValueError("unmatched public observations")
    data = json.loads(public.splitlines()[1])
    rest, baseline = data["rest"], data["readings"]["base"]
    paid = {a: {} for a in design.ARMS}
    frozen = {}

    def probe(arm, key):
        value = gateways[arm].query(key)["reading"]
        paid[arm][key] = value
        return value

    def freeze_all():
        for arm, gateway in gateways.items():
            if len(paid[arm]) != (0 if arm == "none" else 2):
                raise ValueError("incomplete policy purchases")
            fit = _fit(rest, {"base": baseline, **paid[arm]})
            gateway.ledger.freeze({"arm": arm, **fit}, expected=list(paid[arm]))
            frozen[arm] = gateway.ledger.frozen()

    order = iter(design.ARMS)

    def evaluate(readings):
        if not frozen:
            freeze_all()
        arm = next(order)
        if readings != paid[arm]:
            raise ValueError("arm observations do not match query history")
        return _error(rest, frozen[arm]["params"], system["targets"])

    rows = design.run_arms(rest, baseline, probe, evaluate, fixed, seed)
    for arm, row in rows.items():
        if row["protocols"] != frozen[arm]["purchased"]:
            raise ValueError("policy order does not match frozen ledger")
        row.update(case=paths[arm].name, public_ok=frozen[arm]["feasible"])
    return rows
