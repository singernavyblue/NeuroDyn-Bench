"""Integration fixtures are ephemeral. No live certification seeds are used."""
import pytest

from neurodyn_bench.stage5 import measurement

from neurodyn_bench.stage2 import evaluate
from neurodyn_bench.stage3.pipeline import read
from neurodyn_bench.stage3.report import rate
from neurodyn_bench.stage4 import cases
from neurodyn_bench.stage5 import protocol, paired, report, receipts, controls


def test_no_repeated_streams():
    streams = {}
    for i, (key, size) in enumerate(protocol.CAPS.items()):
        streams[key] = list(range(1000*i, 1000*i+size))
    protocol.validate(streams, set())
    with pytest.raises(ValueError):
        protocol.validate(streams, {1005})
    streams["design"][20] = streams["paired"][0]
    with pytest.raises(ValueError):
        protocol.validate(streams, set())


def test_frozen_cutoffs():
    def check(k=45, j=48, bad=0, audit=True):
        cell = dict(tiers=dict(tier1=rate(j,50), tier3=rate(k,50)),
                    wrong_accepts={"units":rate(bad,50)}, repeat_identical=rate(50,50))
        return report.verdict({"view":cell},{"anon":{"passed":True}},{"passed":audit})
    assert all(check().values())
    assert not check(44)["C"] and not check(j=47)["C"]
    assert not check(bad=1)["B"] and not check(audit=False)["D"]


@pytest.mark.parametrize("family", cases.STRUCTURES)
def test_two_wrong_physics_keep_public(family):
    s = measurement.fine_system(cases.generate(4125, family))
    r = paired.independent(s, ["base",*cases.DIRECT])
    assert r["tier1"]["functional"]
    for k in ("reversed_PV", "tau_seconds"):
        assert r[k]["public"] and not r[k]["hidden"]


def test_paired_private_recount(tmp_path, monkeypatch):
    class Stub:
        def __init__(self, seconds, image="fixture"):
            self.image = image
            self.audit = []

        def call(self, source, entry, calls):
            ns = {}
            exec(source, ns)
            self.audit.append(dict(entry=entry, count=len(calls), seconds=.1, status="ok"))
            return [ns[entry](**args) for args in calls]

    monkeypatch.setattr(paired, "Sandbox", Stub)
    monkeypatch.setattr(evaluate, "Sandbox", Stub)
    for stage in ("solve","compare","audit"):
        (tmp_path/stage).mkdir()
        paired.process((tmp_path, 0, 88150, 9902, "fixture", controls.PAIRS[0], stage))
    row = report.verify_one((tmp_path, 0, 88150, "fixture", True))
    meta = {"test":{"passed":True}}
    m = dict(batch="fixture", configuration=dict(git="dev", image="fixture",
             tier3=dict(ND22="x",ND28="x"),plan=protocol.PLAN))
    record = report.record("ND22", m, [row]*50, meta)
    assert record["certification_record.yaml"]["passed"]
    data = read(tmp_path/"solve"/"000.json")
    path = tmp_path/"paired"/"cert"/data["views"]["active"][0]["case"]
    trace = path/"private"/"replay.json"
    trace.write_text(trace.read_text().replace('"status": "ok"', '"status": "failed"'))
    with pytest.raises(ValueError):
        receipts.verify(path, data["system"], True, "fixture")
