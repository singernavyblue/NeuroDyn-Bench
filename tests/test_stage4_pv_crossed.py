"""Regression checks for the optional v4 PV requirement."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier

import pytest

from neurodyn_bench.stage2.bundle import encode, load, pack
from neurodyn_bench.stage2.evaluate import validate_decision
from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage4 import cases, crossed, design, pv_crossed


@pytest.mark.parametrize("active", [False, True])
def test_pv_contract_preserves_numerics(tmp_path, active):
    system = cases.generate(7511, "HP")
    v3 = SimulatorGateway(crossed.make_case(tmp_path, system, active))
    g = SimulatorGateway(pv_crossed.make_case(tmp_path, system, active))
    assert g.spec == v3.spec
    assert g.files["observables.tsv"] == v3.files["observables.tsv"]
    assert json.loads(g.files["task.yaml"])["evidence_contract"] == "pv_crossed"
    assert pv_crossed.source() == crossed.source()
    scope = {}
    exec(pv_crossed.source(), scope)
    purchases = []
    if active:
        assert "diagnostic only" in g.files["task.yaml"]
        cfg = json.loads(g.files["simulator_config.yaml"])
        assert cfg["paid_pair_policy"] == "pv_distinct"
        assert len(pv_crossed.PAIRS) == len(g.allowed_pairs) == 8
        assert g.allowed_pairs == {frozenset(p) for p in pv_crossed.PAIRS}
        for first in design.MENU:
            options = scope["_allowed"](g.files, [{"protocol": first}], cfg["steps"])
            expected = {k for k in design.MENU if (k[:-1] == "PV") != (first[:-1] == "PV")}
            assert set(options) == expected
        for _ in range(2):
            purchases.append(g.query(scope["solve"](g.files, purchases)["query"]))
        v3.query("E-")
        v3.query("SOM+")
    decision = scope["solve"](g.files, purchases)
    validate_decision(decision)
    frozen = g.ledger.freeze({"decision": decision}, expected=[p["protocol"] for p in purchases])
    assert pv_crossed.eligible(g, frozen)
    assert not crossed.eligible(g, frozen)
    assert not pv_crossed.eligible(g, dict(frozen, purchased=["E-", "SOM+"]))
    previous = v3.ledger.freeze({})
    assert crossed.eligible(v3, previous)
    assert not pv_crossed.eligible(v3, previous)


def test_non_pv_pair_denied_atomically(tmp_path):
    path = pv_crossed.make_case(tmp_path, cases.generate(2540, "HE"), True)
    gates = [SimulatorGateway(path), SimulatorGateway(path)]
    barrier = Barrier(2)

    def query(i):
        barrier.wait(timeout=10)
        try:
            return gates[i].query(("E-", "SOM-")[i])["protocol"]
        except ValueError as error:
            assert str(error) == "pv_required"
            return None

    with ThreadPoolExecutor(2) as pool:
        accepted = [r for r in pool.map(query, range(2)) if r]
    assert len(accepted) == 1
    g = SimulatorGateway(path)
    assert [(r["result"], r["charged"]) for r in g.ledger.audit()] == [
        ("charged", 1), ("pv_required", 0)]
    g.query("PV+")
    assert pv_crossed.eligible(g, g.ledger.freeze({}, expected=[*accepted, "PV+"]))


def test_pv_first_and_incomplete_evidence(tmp_path):
    files, spec = load(pv_crossed.make_case(tmp_path, cases.generate(1306, "H0"), True))
    for count in (0, 1, 2):
        g = SimulatorGateway(pack(tmp_path, "dev", files, spec))
        if count:
            g.query("PV-")
            with pytest.raises(ValueError, match="same_channel"):
                g.query("PV+")
        if count == 2:
            g.query("SOM+")
        assert pv_crossed.eligible(g, g.ledger.freeze({})) == (count == 2)


def test_pv_policy_does_not_accept_v3_or_incomplete_menu(tmp_path):
    files, spec = load(pv_crossed.make_case(tmp_path, cases.generate(956, "H0"), True))
    config = json.loads(files["simulator_config.yaml"])
    for update in ({"allowed_pairs": crossed.PAIRS}, {"paid_pair_policy": "distinct_channels"},
                   {"allowed_pairs": [("E-", "SOM-"), *pv_crossed.PAIRS[1:]]},
                   {"allowed_pairs": pv_crossed.PAIRS[:-1]}):
        bad = {**files, "simulator_config.yaml": encode({**config, **update})}
        with pytest.raises(ValueError, match="policy"):
            SimulatorGateway(pack(tmp_path, "dev", bad, spec))
