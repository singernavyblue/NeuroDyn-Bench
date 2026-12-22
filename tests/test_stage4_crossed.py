"""Opt-in crossed evidence contract, including independent gateway sessions."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier

import pytest

from neurodyn_bench.stage2.bundle import encode, load, pack
from neurodyn_bench.stage2.evaluate import validate_decision
from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage4 import candidate, cases, crossed, design


@pytest.mark.parametrize("active", [False, True])
def test_crossed_export_and_full_evidence(tmp_path, active):
    system = cases.generate(86241, "HE")
    old, reference = load(candidate.make_case(tmp_path, system, active))
    g = SimulatorGateway(crossed.make_case(tmp_path, system, active))
    assert g.spec == reference
    assert g.files["observables.tsv"] == old["observables.tsv"]
    config = json.loads(g.files["simulator_config.yaml"])
    assert config["resolution_hz"] == .001
    visible = json.loads(g.files["observables.tsv"].splitlines()[1])["readings"]
    src = crossed.source()
    for term in ("neurodyn_bench", "planted", "ground_truth", "audit", "refine.", "inv."):
        assert term not in src
    scope = {}
    exec(src, scope)
    paid = []
    if active:
        assert "diagnostic only" in g.files["task.yaml"]
        assert len(crossed.PAIRS) == len(g.allowed_pairs) == 12
        assert set(g.spec["menu"]) == set(design.MENU)
        assert all(frozenset(p) in g.allowed_pairs for p in crossed.PAIRS)
        # All six possible first choices, including negative pulses, leave four legal choices.
        for first in design.MENU:
            options = scope["_allowed"](g.files, [{"protocol": first}], config["steps"])
            assert set(options) == {k for k in design.MENU if k[:-1] != first[:-1]}
        for _ in range(2):
            paid.append(g.query(scope["solve"](g.files, paid)["query"]))
        visible.update({p["protocol"]: p["reading"] for p in paid})
    decision = scope["solve"](g.files, paid)
    validate_decision(decision)
    keys = sorted(visible)
    fits = candidate.fit_all(system["rest"], [config["steps"][k] for k in keys],
                             [visible[k] for k in keys])
    assert decision["final"] == fits[scope["choose_family"](fits)]["params"]
    frozen = g.ledger.freeze({"decision": decision}, expected=[p["protocol"] for p in paid])
    assert crossed.eligible(g, frozen)
    assert not crossed.eligible(g, dict(frozen, purchased=["E+", "E-"]))


@pytest.mark.parametrize("count", [0, 1])
def test_partial_paid_evidence_is_diagnostic_only(tmp_path, count):
    g = SimulatorGateway(crossed.make_case(tmp_path, cases.generate(201, "HP"), True))
    if count:
        g.query("SOM-")
    frozen = g.ledger.freeze({"source": "early stop"})
    assert not crossed.eligible(g, frozen)
    with pytest.raises(ValueError, match="closed"):
        g.query("PV+")


def test_concurrent_same_channel_is_denied_without_charge(tmp_path):
    path = crossed.make_case(tmp_path, cases.generate(4112, "H0"), True)
    gates = [SimulatorGateway(path), SimulatorGateway(path)]
    barrier = Barrier(2)

    def query(i):
        barrier.wait(timeout=10)
        try:
            return gates[i].query(("PV-", "PV+")[i])["protocol"]
        except ValueError as e:
            assert str(e) == "same_channel"
            return None

    with ThreadPoolExecutor(2) as pool:
        accepted = [p for p in pool.map(query, range(2)) if p]
    assert len(accepted) == 1
    g = SimulatorGateway(path)
    assert [(r["result"], r["charged"]) for r in g.ledger.audit()] == [
        ("charged", 1), ("same_channel", 0)]
    g.query("E-")
    with pytest.raises(ValueError, match="exhausted"):
        g.query("SOM-")
    assert crossed.eligible(g, g.ledger.freeze({}, expected=[*accepted, "E-"]))


def test_invalid_policy_cannot_fall_back_to_unrestricted_menu(tmp_path):
    files, spec = load(crossed.make_case(tmp_path, cases.generate(161, "HE"), True))
    cfg = json.loads(files["simulator_config.yaml"])
    pairs = cfg["allowed_pairs"]
    for change in ({"paid_pair_policy": "other"}, {"allowed_pairs": None},
                   {"allowed_pairs": pairs[1:]}, {"allowed_pairs": [pairs[1]]+pairs[1:]},
                   {"allowed_pairs": [["E+", "E-"]]+pairs[1:]},
                   {"allowed_pairs": [[{}, "SOM+"]]+pairs[1:]},
                   {"steps": {**cfg["steps"], "E+": cfg["steps"]["PV+"]}}):
        invalid = dict(files, **{"simulator_config.yaml": encode({**cfg, **change})})
        with pytest.raises(ValueError, match="policy"):
            SimulatorGateway(pack(tmp_path, "dev", invalid, spec))
    with pytest.raises(ValueError, match="policy"):
        SimulatorGateway(pack(tmp_path, "dev", {**files, "simulator_config.yaml": "{}"}, spec))


@pytest.mark.parametrize("version", [cases, candidate])
def test_legacy_same_channel_still_allowed(tmp_path, version):
    g = SimulatorGateway(version.make_case(tmp_path, cases.generate(4151, "H0"), True))
    g.query("E+")
    g.query("E-")
    frozen = g.ledger.freeze({}, expected=["E+", "E-"])
    assert not crossed.eligible(g, frozen)
