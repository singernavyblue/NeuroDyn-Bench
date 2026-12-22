"""Statistical-unit, packaging and release boundaries for the pilot."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from neurodyn_bench.stage2.bundle import load
from neurodyn_bench.stage3 import pipeline
from neurodyn_bench.stage3.report import rate, summary
from neurodyn_bench.stage3.tasks import grade, trusted


def test_exact_limits_and_gate():
    assert rate(44, 50)["lower95"] < .8 < rate(45, 50)["lower95"]
    assert rate(0, 50)["upper95"] == pytest.approx(.058155, abs=.000001)
    assert rate(50, 50)["lower95"] == pytest.approx(.941845, abs=.000001)
    with pytest.raises(ValueError):
        rate(0, 0)


@pytest.mark.parametrize("task", ("ND01", "ND09"))
def test_generated_inputs_and_private_labels(task, tmp_path):
    with ThreadPoolExecutor(2) as pool:
        paths, _ = pipeline.draw(pool, tmp_path, "dev", task, list(range(500, 510)), 4)
    assert pipeline.metadata(paths)["passed"]
    assert not pipeline.metadata([paths[0], paths[0]])["passed"]
    files, spec = load(paths[0])
    assert "target" not in files["observables.tsv"]
    controls = trusted(spec, 1)
    assert controls["tier1"]["passed"]
    assert controls["tier2"]["passed"]
    assert not any(r["passed"] for k, r in controls.items() if k not in ("tier1", "tier2"))
    if task == "ND09":
        assert grade(spec, [spec["audit"]["outputs"]["tier3"]])["passed"]


def test_no_averaging_repeats_or_hiding_wrong_accepts():
    ok = {"passed": True, "worst_ratio": .2}
    wrong = {"passed": False, "by_tau": {"equal": True, "unequal": False}}
    trial = {"tier1": ok, "tier2": ok, "tier3": ok, "swap": wrong}
    row = {"structure": "HP", "ledger_ok": True, "stable": True, "replay_seconds": [1, 2],
           "repeats": [deepcopy(trial), deepcopy(trial)],
           "verification": {"passed": True, "max_abs_hz": 1e-9}}
    rows = [deepcopy(row) for _ in range(50)]
    for r in rows[:5]:
        r["repeats"][0]["tier3"] = {"passed": False}
    def report():
        return summary("ND01", rows, [], {"passed": True}, True)
    assert report()["controls"]["methods"]["tier3"]["both"]["k"] == 45
    assert report()["gates"]["C"]
    rows[5]["repeats"][1]["tier3"] = {"passed": False}
    rows[2]["repeats"][0]["swap"]["passed"] = True
    assert not report()["gates"]["C"]
    assert not report()["gates"]["B"]


def test_never_overwrite_or_draw_test(tmp_path):
    target = tmp_path / "frozen.json"
    pipeline.write(target, {"batch": "first"})
    with pytest.raises(FileExistsError):
        pipeline.write(target, {})
    assert pipeline.read(target) == {"batch": "first"}
    with pytest.raises(ValueError, match="test generation"):
        pipeline.run(tmp_path, "test", 1)
