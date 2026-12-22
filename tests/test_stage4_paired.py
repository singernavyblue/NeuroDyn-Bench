import numpy as np
import pytest

from neurodyn_bench.stage2.gateway import SimulatorGateway
from neurodyn_bench.stage4 import cases, design, paired


def test_paired_ledgers_and_calibration(tmp_path, monkeypatch):
    training = paired.calibrate(101)
    assert len(training) == 15 and np.isfinite(training).all()
    fixed = design.train_fixed([training])
    system = cases.generate(101, "H0")  # Same fixture only to check calibration/scoring parity.
    score = paired._error

    def check_freeze(*args):
        paths = list((tmp_path / "dev").iterdir())
        assert len(paths) == len(design.ARMS)
        assert all(SimulatorGateway(p).ledger.frozen() for p in paths)
        return score(*args)

    monkeypatch.setattr(paired, "_error", check_freeze)
    rows = paired.experiment(tmp_path, system, fixed, 15)
    assert rows["fixed"]["error"] == min(training)
    assert len({r["case"] for r in rows.values()}) == len(design.ARMS)
    for arm, row in rows.items():
        gateway = SimulatorGateway(tmp_path / "dev" / row["case"])
        submission = gateway.ledger.frozen()
        assert submission["arm"] == arm and submission["starts"] == 8
        assert submission["purchased"] == row["protocols"]
        assert submission["feasible"] == row["public_ok"]
        assert sum(e["charged"] for e in gateway.ledger.audit()) == (0 if arm == "none" else 2)
        with pytest.raises(ValueError, match="closed"):
            gateway.query("E+")


def test_hidden_changes_leave_decisions_and_fits_unchanged(tmp_path):
    system = cases.generate(4, "H0")
    fixed = design.PAIRS[0]
    original = paired.experiment(tmp_path, system, fixed, 9)
    system["targets"][0][0] += 20
    altered = paired.experiment(tmp_path, system, fixed, 9)
    for arm in design.ARMS:
        a, b = original[arm], altered[arm]
        assert a["error"] != b["error"]
        assert a["protocols"] == b["protocols"]
        records = [SimulatorGateway(tmp_path / "dev" / r["case"]).ledger.frozen() for r in (a, b)]
        assert records[0] == records[1]
    with pytest.raises(ValueError, match="H0"):
        paired.experiment(tmp_path, {"structure": "HE"}, fixed, 9)
