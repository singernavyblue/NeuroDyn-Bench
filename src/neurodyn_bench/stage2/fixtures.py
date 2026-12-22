"""Deliberately simple development fixtures for exercising the transport, not F3 scores."""
from .bundle import budget, encode, pack

MODEL = """def predict(params, protocol):
    return params['slope'] * protocol['x']
"""
EXAMPLE = MODEL + """
def solve(public, purchases):
    import json
    budget = json.loads(public['budget.yaml'])
    if len(purchases) < budget['units']:
        return {'query': ['E+', 'PV-'][len(purchases)]}
    slope = float(public['observables.tsv'].splitlines()[1].split()[1])
    return {'original': {'slope': 1.0},
            'action': 'keep_original' if slope == 1 else 'extend_model',
            'final': {'slope': slope}}
"""
LABELS = ("isn", "unstable", "pv_paradox", "som_paradox", "joint_increase")
EXAMPLES = {
    "predict": EXAMPLE,
    "simulate": """def simulate(circuit, protocol, dt_ms):
    import numpy as np
    return np.tile(circuit['rest'], (protocol['ms']+1, 1))
""",
    "analyze": """def analyze(scan):
    return {name: [[scan['low'], scan['high']]] if name=='isn' else []
            for name in scan['labels']}
""",
}


def build_demo(root, entry="predict", active=True, truth="H0", split="dev"):
    limits = budget(entry, active)
    slope = {"H0": 1, "HP": 2, "HE": 3}[truth]
    menu = {}
    files = {
        "budget.yaml": encode(limits),
        "task.yaml": encode({"entry": entry, "instructions": "Deterministic interface check"}),
        "starter_model.py": "",
        "simulator_config.yaml": encode({"precision": "float64"}),
        "parameters.tsv": "name\tunit\n",
        "conditions.tsv": "name\tvalue\n",
        "observables.tsv": "input\toutput\n",
        "protocols.tsv": "id\tcost\tx\n",
    }
    if entry == "predict":
        def trial(x):
            return {"input": {"protocol": {"x": x}}, "target": slope*x, "reading": slope*x}
        files["starter_model.py"] = MODEL
        files["parameters.tsv"] += "slope\t1\n"
        files["observables.tsv"] += f"1\t{slope}\n"
        files["conditions.tsv"] += "initial\t1\n"
        public, hidden = [trial(1)], [trial(-3), trial(7)]
        probes = {"E+": 2, "E-": -2, "PV+": 4, "PV-": -4, "SOM+": 6, "SOM-": -6}
        if active:
            menu = {key: trial(x) for key, x in probes.items()}
            files["protocols.tsv"] += "".join(f"{k}\t1\t{x}\n" for k, x in probes.items())
        else:
            for x in (2, 4):
                files["observables.tsv"] += f"{x}\t{slope*x}\n"
                public.append(trial(x))
        files["interface_contract.py"] = (
            "# solve(public, purchases) -> {'query': id} or "
            "{'original': params, 'action': 'keep_original' or 'extend_model', 'final': params}\n"
            "# predict(params, protocol) -> numeric prediction\n")
    elif entry == "simulate":
        rest = [2, 1, 3]
        def trajectory(ms, dt):
            return {"input": {"circuit": {"rest": rest}, "protocol": {"ms": ms}, "dt_ms": dt},
                    "target": [rest]*(ms+1)}
        public = [trajectory(1, 0.5)]
        hidden = [trajectory(4, dt) for dt in (0.5, 0.25)]
        files["interface_contract.py"] = "# simulate(circuit, protocol, dt_ms) -> array\n"
    else:
        def region(high):
            return {"input": {"scan": {"low": 0, "high": high, "labels": list(LABELS)}},
                    "target": {k: [[0, high]] if k == "isn" else [] for k in LABELS}}
        public, hidden = [region(1)], [region(3)]
        files["interface_contract.py"] = "# analyze(scan) -> mapping of interval lists\n"
    if entry != "predict":
        files["conditions.tsv"] += "example\t" + encode(public[0]["input"]) + "\n"
    return pack(root, split, files, {"demo": True, "truth": truth, "entry": entry,
                                    "public": public, "hidden": hidden, "menu": menu})
