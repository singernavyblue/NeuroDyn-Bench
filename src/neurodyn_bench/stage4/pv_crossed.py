"""Development v4. Require one PV probe and one E or SOM probe in either order."""
import json
from tempfile import TemporaryDirectory

from ..stage2.bundle import encode, load, pack
from . import candidate, crossed

PAIRS = tuple(p for p in crossed.PAIRS if "PV+" in p or "PV-" in p)


def make_case(root, system, active, *, cell=candidate.CELL):
    """Seal a new public policy while preserving every v3 stimulus and target."""
    with TemporaryDirectory() as staging:
        files, spec = load(crossed.make_case(staging, system, active, cell=cell))
    task = json.loads(files["task.yaml"])
    task["evidence_contract"] = "pv_crossed"
    if active:
        config = json.loads(files["simulator_config.yaml"])
        config.update(paid_pair_policy="pv_distinct", allowed_pairs=PAIRS)
        files["simulator_config.yaml"] = encode(config)
        task["instructions"] += (
            " A complete pair must contain one PV probe and one E or SOM probe."
            " Either sign is allowed for each.")
    files["task.yaml"] = encode(task)
    return pack(root, "dev", files, spec)


def eligible(gateway, frozen):
    """Check the sealed evidence against the v4 scoring contract."""
    task = json.loads(gateway.files["task.yaml"])
    if task.get("evidence_contract") != "pv_crossed":
        return False
    try:
        if frozen != gateway.ledger.frozen():
            return False
    except ValueError:
        return False
    readings = json.loads(gateway.files["observables.tsv"].splitlines()[1])["readings"]
    bought = frozen["purchased"]
    if not gateway.budget["units"]:
        return not bought and set(readings) == {"base", "E+", "PV+"}
    return (set(readings) == {"base"} and len(bought) == 2
            and frozenset(bought) in gateway.allowed_pairs)


def source(*, cell=candidate.CELL):
    return crossed.source(cell=cell)
