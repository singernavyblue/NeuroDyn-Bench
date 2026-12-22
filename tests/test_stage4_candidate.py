"""Replay only our own exported reference code in a fresh local namespace."""
import json

import numpy as np
import pytest

from neurodyn_bench.stage2.bundle import load
from neurodyn_bench.stage2.evaluate import validate_decision
from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage4 import candidate, cases, refine


def test_bundle_versions_are_independent(tmp_path):
    system = cases.generate(11537, "HP")
    old, original = load(cases.make_case(tmp_path, system, True))
    fine = candidate.fine_system(system)
    assert system["readings"] != fine["readings"]
    revised, new = load(candidate.make_case(tmp_path, fine, True))
    expected = {"observables.tsv", "task.yaml", "simulator_config.yaml"}
    assert {k for k in old if old[k] != revised[k]} == expected
    assert "0.0005 Hz plus 1e-5" in revised["task.yaml"]
    assert original["hidden"] == new["hidden"]
    for k in new["menu"]:
        assert new["menu"][k]["reading"] == new["menu"][k]["target"] == fine["readings"][k]
        assert original["menu"][k]["reading"] == system["readings"][k]


@pytest.mark.parametrize("family", cases.STRUCTURES)
@pytest.mark.parametrize("active", [False, True])
def test_export_and_gateway_agree_with_blind_fine_refit(tmp_path, family, active):
    source = candidate.source()
    for forbidden in ("neurodyn_bench", "refine.", "inv.", "planted", "audit", "ground_truth"):
        assert forbidden not in source
    scope = {}
    exec(source, scope)
    system = cases.generate(12719, family)
    g = SimulatorGateway(candidate.make_case(tmp_path, system, active))
    cfg = json.loads(g.files["simulator_config.yaml"])
    assert cfg["resolution_hz"] == .001 and cfg["half_cell_hz"] == .0005
    assert cfg["replay_tolerance_hz"] == 1e-5
    visible = json.loads(g.files["observables.tsv"].splitlines()[1])["readings"]
    paid = []
    for _ in range(2*active):
        choice = scope["solve"](g.files, paid)
        paid.append(g.query(choice["query"]))
    decision = scope["solve"](g.files, paid)
    validate_decision(decision)
    visible.update({p["protocol"]: p["reading"] for p in paid})
    keys = sorted(visible)
    x = [cfg["steps"][k] for k in keys]
    y = [visible[k] for k in keys]
    frozen = g.ledger.freeze({"decision": decision}, expected=[p["protocol"] for p in paid])
    assert g.ledger.frozen() == frozen and len(frozen["purchased"]) == 2*active
    audit = refine.precision_audit(system, keys)
    assert audit["fine_readings"] == y
    fits = scope["fit_all"](system["rest"], x, y)
    assert fits == audit["fine"]["fits"]
    assert decision["original"] == fits["H0"]["params"]
    assert decision["final"] == fits[scope["choose_family"](fits)]["params"]
    for step, reading in zip(x, y):
        protocol = {"rest": system["rest"], "step": step, "kind": "read"}
        result = scope["predict"](decision["final"], protocol)
        assert max(abs(np.array(result)-reading)) <= .00051
