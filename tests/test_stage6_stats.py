"""Synthetic aggregate checks. No draw, model API or private inputs."""
import pytest

from neurodyn_bench.stage2.bundle import encode
from neurodyn_bench.stage6 import stats


def _rows(n=1):
    rows = []
    for i in range(n):
        for cell in stats.CELLS:
            task, h, view = (("paired", *cell.split("_")[1:]) if cell.startswith("ND28")
                             else (cell, "H0", "direct"))
            token = f"secret-{cell}-{i}"
            key = f"secret-system-{task}-{h}-{i}"
            probes = ["PV+", "E-"] if view == "active" else []
            for model in "ABC":
                for repeat in range(2):
                    metrics = dict(passed=True, stable=True, solve_seconds=.25,
                                   replay_seconds=[.5, .5], seal="secret")
                    if task == "paired":
                        metrics.update(action="extend_model", original=dict(functional=False),
                                       final=dict(functional=True, error=.75, public_error=.0001))
                    else:
                        field = "worst_ratio" if task == "ND01" else "max_error_hz"
                        metrics.update(repeats=[{field: .002}, {field: .005}])
                    rows.append(dict(token=token, system_key=key, repeat=repeat, model=model,
                                     task=task, structure=h, view=view, metrics=metrics,
                                     calls=1+len(probes), input_tokens=20, output_tokens=10,
                                     units=len(probes), protocols=probes, seconds=.5, failure=""))
    return rows


def test_denominators_and_public_aggregate():
    data = _rows(5)
    result = stats.summarize(data)
    assert result == stats.summarize(reversed(data))
    assert "secret" not in encode(result)
    assert result["independent_systems"] == 25 and result["attempts"] == 240
    for model in result["models"].values():
        assert len(model["cells"]) == 8
        assert model["attempts"] == model["graded_attempts"] == model["passed_attempts"] == 80
        assert "ci95" not in model and "pass_rate" not in model
        for cell in model["cells"].values():
            assert cell["both"] == cell["first"] == cell["second"] == cell["n"] == 5
            assert cell["discordant"] == 0
            assert cell["ci95"] == pytest.approx([.025**.2, 1.])
            assert cell["lower95"] == pytest.approx(.05**.2)
        for cell in model["ND22"].values():
            assert cell["both"] == cell["lower95"] == 0
            assert cell["ci95"] == pytest.approx([0., 1.-.025**.2])
        assert model["usage"]["calls"] == 140 and model["usage"]["units"] == 60
        assert model["usage"]["input_tokens"] == 1600 and model["usage"]["output_tokens"] == 800
        assert model["usage"]["seconds"] == 40 and model["usage"]["replay_seconds"] == 80
        assert model["usage"]["solve_seconds"] == 20
        assert model["actions"]["extend_model"] == model["actions"]["rescued"] == 60
        assert model["buying"]["two"] == model["buying"]["pairs"]["E-,PV+"] == 30
        assert model["cells"]["ND01"]["errors"]["worst_ratio"]["n"] == 10
        assert model["cells"]["ND09"]["errors"]["max_error_hz"]["median"] == .005


def test_separate_tracks_and_matched_views():
    data = _rows(3)
    for r in data:
        if r["task"] != "paired" or r["structure"] != "H0" or r["model"] != "A":
            continue
        i = int(r["system_key"][-1])
        active = r["view"] == "active"
        r["metrics"]["original"]["functional"] = active
        r["metrics"]["final"]["functional"] = i == int(active) or i == 2 and r["repeat"] == 1
    a = stats.summarize(data, n=3)["models"]["A"]
    for v in ("direct", "active"):
        cell = a["cells"]["ND28_H0_"+v]
        assert (cell["both"], cell["first"], cell["second"], cell["discordant"]) == (1, 1, 2, 1)
        assert cell["errors"]["error"]["median"] == .75
    diff = a["view_differences"]
    assert diff["ND22"]["delta"] == 1 and diff["ND22"]["active_only"] == 3
    assert diff["ND28_H0"]["active_only"] == diff["ND28_H0"]["direct_only"] == 1
    assert diff["ND28_H0"]["delta"] == 0 and diff["ND28_H0"]["n"] == 3
    assert a["cells"]["ND28_H0_active"]["actions"]["regressed"] == 3


def test_failed_attempts_keep_their_cost_and_denominator():
    data = _rows()
    a = [r for r in data if r["model"] == "A"]
    for r, failure in zip(a, stats.FAILURES):
        r.update(failure=failure, metrics={})
        if r["view"] == "active":
            r.update(protocols=["PV+"], units=1)
    result = stats.summarize(data, n=1)
    model = result["models"]["A"]
    assert model["graded_attempts"] == 9 and model["attempts"] == 16
    assert model["failures"] == dict.fromkeys(stats.FAILURES, 1)
    assert model["usage"]["units"] == 11 and model["usage"]["calls"] == 28
    assert model["buying"]["one"] == 1 and model["buying"]["probes"]["PV+"] == 6
    assert model["cells"]["ND01"]["errors"]["worst_ratio"] == dict(n=0, median=None, max=None)
    cell = model["cells"]["ND28_H0_active"]
    assert cell["n"] == 1 and cell["both"] == 0 and cell["discordant"] == 1
    assert result["models"]["B"]["passed_attempts"] == 16
    encode(result)


def test_reject_missing_duplicate_and_unmatched_attempts():
    data = _rows()
    for rows in (data[1:], data[:-1] + [data[0]], [r for r in data if r["model"] != "B"]):
        with pytest.raises(ValueError):
            stats.summarize(rows, n=1)
    for field, value in (("model", "secret"), ("token", "swapped"), ("repeat", True),
                         ("protocols", ["secret", "PV+"]), ("failure", "secret"),
                         ("system_key", "swapped"), ("seconds", float("nan"))):
        with pytest.raises(ValueError):
            stats.summarize(data[:-1]+[{**data[-1], field: value}], n=1)


def test_extreme_finite_solver_errors_and_shared_system_tokens():
    data = _rows()
    for r in data:
        r["token"] = r.pop("system_key")
        if r["task"] == "ND01":
            r["metrics"]["passed"] = False
            r["metrics"]["repeats"][1]["worst_ratio"] = 1e308
    result = stats.summarize(data, n=1)
    assert result["models"]["A"]["cells"]["ND01"]["errors"]["worst_ratio"]["median"] == 1e308
    encode(result)
