"""Development v3. Retain the fine fit and allow two distinct paid channels."""
import inspect
import json
from tempfile import TemporaryDirectory

from ..stage2.bundle import encode, load, pack
from . import candidate, design

PAIRS = tuple((a, b) for a, b in design.PAIRS if a[:-1] != b[:-1])


def make_case(root, system, active, *, cell=candidate.CELL):
    """Build an independent case without changing v2 inputs, targets or precision."""
    with TemporaryDirectory() as staging:
        files, spec = load(candidate.make_case(staging, system, active, cell=cell))
    task = json.loads(files["task.yaml"])
    task["evidence_contract"] = "crossed"
    if active:
        config = json.loads(files["simulator_config.yaml"])
        config.update(paid_pair_policy="distinct_channels", allowed_pairs=PAIRS)
        files["simulator_config.yaml"] = encode(config)
        task["instructions"] += (
            " Two purchased probes must use different channels (E, PV, SOM), in either order."
            " See allowed_pairs in simulator_config.yaml. The free reading does not count."
            " Submissions with zero or one purchase are diagnostic only and unscored.")
    else:
        task["instructions"] += " The base, E+ and PV+ readings are supplied. No purchases are needed."
    files["task.yaml"] = encode(task)
    return pack(root, "dev", files, spec)


def eligible(gateway, frozen):
    """Only sealed, complete v3 evidence qualifies for scientific scoring."""
    task = json.loads(gateway.files["task.yaml"])
    if task.get("evidence_contract") != "crossed":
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


def _allowed(public, purchases, remaining):
    import json
    if not purchases:
        return remaining
    first = purchases[0]["protocol"]
    pairs = json.loads(public["simulator_config.yaml"])["allowed_pairs"]
    choices = {k for pair in pairs if first in pair for k in pair if k != first}
    return {k: v for k, v in remaining.items() if k in choices}


def source(*, cell=candidate.CELL):
    """Restrict the public choices immediately before the existing selection rule."""
    code = candidate.source(cell=cell)
    call = 'select(doc["rest"], steps, readings, remaining)'
    if code.count(call) != 1:
        raise ValueError("unexpected v2 selection call")
    restricted = 'select(doc["rest"], steps, readings, _allowed(public, purchases, remaining))'
    return inspect.getsource(_allowed) + "\n" + code.replace(call, restricted)
