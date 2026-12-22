"""Gate 0 should reject numerical failures even when enough other systems work."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neurodyn_bench.f3 import Weights, analyze, gate0

ROOT = Path(__file__).resolve().parents[1]


def test_gate0_cli_on_development_draws(tmp_path):
    output = tmp_path / "run/gate0.json"
    proc = subprocess.run(
        [sys.executable, "scripts/run_gate0.py", "--output", str(output)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(output.read_text())
    assert json.loads(proc.stdout)["passed"] and report["passed"]
    assert report["split"] == "dev"
    cases = report["pathways"]["cases"]
    assert cases["direct"]["delta_e_hz"] < -1
    assert cases["indirect"]["delta_e_hz"] > 1
    edges = report["scan"]["edges"]
    assert edges["isn"]["analytic_hz"] == pytest.approx(1 / 0.8**2, abs=1e-6)
    assert edges["unstable"]["analytic_hz"] == pytest.approx(8.2732, abs=0.0001)
    assert all(v["error_hz"] <= 0.002 for v in edges.values())
    spectra = report["scan"]["spectra"]
    assert max(x[0] for x in spectra["paper"]) < 0
    assert max(x[0] for x in spectra["time_per_ms"]) > 0
    np.testing.assert_allclose(spectra["time_per_ms"], spectra["numerical_per_ms"], atol=1e-7)
    audit = report["matched"]
    assert len(audit["groups"]) == audit["sampled"] == 32
    assert audit["retained"] >= 29
    assert audit["min_gap_hz"] >= 0.02
    assert audit["worst_endpoint_hz"] <= 1e-4
    assert audit["worst_trajectory_hz"] <= 1e-4
    assert audit["worst_residual_hz"] <= 1e-9


def test_local_criteria_are_distinct_and_masked_after_instability():
    def at(x):
        return analyze(gate0.HE_SCAN, [x, 1.0, 2.0])

    assert at(2).labels()["isn"] and not at(2).labels()["pv_paradox"]
    assert at(3.2).labels()["pv_paradox"] and not at(3.2).labels()["joint_increase"]
    assert at(4).labels()["joint_increase"] and not at(4).labels()["som_paradox"]
    assert at(5).labels()["som_paradox"]
    assert at(9).response is None
    assert [k for k, v in at(9).labels().items() if v] == ["unstable"]


def test_bad_structure_separation_must_not_be_filtered_out():
    group = gate0.check_group(np.array([2.0, 4.0, 2.0]), Weights(sp=0.0, se=0.0))
    assert group["retained"] and not group["passed"]
    assert all(d["gap_hz"] == 0 for d in group["differences"].values())


def test_unstable_group_has_explicit_exclusion():
    group = gate0.check_group(
        np.array([4.0, 1.0, 2.0]), Weights(ee=1.0, ep=0.0, es=0.0, pe=0.0, ps=0.0)
    )
    assert not group["retained"]
    assert "H0/rest" in group["rejected_for"][0]


@pytest.mark.parametrize(
    ("excluded", "failure", "allowed"), [(3, False, True), (4, False, False), (1, True, False)]
)
def test_sample_accounting(monkeypatch, excluded, failure, allowed):
    draws = iter(range(gate0.GROUPS))

    def simulate_group(rest, weights):
        if next(draws) < excluded:
            if failure:
                raise ArithmeticError("solver failure")
            return {"retained": False, "rejected_for": ["low margin"]}
        return {
            "retained": True,
            "passed": True,
            "differences": {"H0-HP": {"gap_hz": 0.1}},
            "max_trajectory": {"halving_hz": 0.0},
            "max_endpoint_error_hz": 0.0,
            "max_residual_hz": 0.0,
        }

    monkeypatch.setattr(gate0, "check_group", simulate_group)
    report = gate0.check_matched()
    assert report["retained"] == 32 - excluded
    assert report["passed"] is allowed
    if failure:
        assert report["groups"][0]["failure"] == "solver failure"


def test_invalid_measurement_fails_gate_and_preserves_reason(monkeypatch):
    def invalid():
        gate0.max_abs(np.array([np.nan]))

    monkeypatch.setattr(gate0, "check_pathways", invalid)
    monkeypatch.setattr(gate0, "check_scan", lambda: {"passed": True})
    monkeypatch.setattr(gate0, "check_matched", lambda: {"passed": True})
    result = gate0.run_gate0()
    assert not result["passed"]
    assert "Non-finite" in result["pathways"]["failure"]
