"""Local, synthetic records only. No real draws, containers or prior batches."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json

import pytest

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage2.gateway import BudgetLedger
from neurodyn_bench.stage5 import forward


def _row(task):
    votes = {k: {"passed": True} for k in forward.TIERS}
    votes.update({m: {"passed": False} for m in forward.WRONG[task]})
    row = {"structure": "H0", "ledger_ok": True, "stable": True, "replay_seconds": [1, 2]}
    if task == "ND01":
        votes["swap"]["by_tau"] = {"equal": True, "unequal": False}
        row["verification"] = {"passed": True, "max_abs_hz": 1e-9}
    else:
        row.update(gap=.001, counts={"unstable": 1}, methods={
            key: {"passed": key != "grid", "seconds": .1, "evaluations": 10}
            for key in ("analytic", "continuation", "bisection", "grid")})
    row["repeats"] = [votes, deepcopy(votes)]
    return row


def test_forward_unit_repeats_and_simple_control():
    rows = [_row("ND09") for _ in range(50)]

    def report():
        return forward._report("ND09", rows, [], {"passed": True}, True)

    for r in rows[:5]:
        r["methods"]["bisection"]["passed"] = False
        r["repeats"][1]["tier3"]["passed"] = False
    result = report()
    assert result["difficulty"] == "D1"
    assert result["tiers"]["tier3"]["k"] == 45
    assert result["tiers"]["tier3"]["lower95"] > .8
    assert result["controls"]["methods"]["tier3"]["agreement"]["k"] == 45
    rows[5]["methods"]["bisection"]["passed"] = False
    assert report()["difficulty"] == "D2"
    rows[5]["repeats"][0]["tier3"]["passed"] = False
    rows[6]["repeats"][0]["confused"]["passed"] = True
    rows[7]["ledger_ok"] = False
    result = report()
    assert result["difficulty"] == "ungraded"
    assert result["gates"] == {"A": True, "B": False, "C": False, "D": False, "E": False}
    del rows[0]["repeats"][0]["confused"]
    with pytest.raises(ValueError, match="controls"):
        report()


def test_forward_streams_quarantine_and_records(tmp_path, monkeypatch):
    root = tmp_path / "cert"
    root.mkdir()
    seeds = {"ND01": list(range(50)), "ND09": list(range(50, 120))}

    def generate(job):
        directory, split, task, seed = job
        assert split == "cert" and directory == root / "private" / task / "tasks"
        if seed == 51:
            return None, {"audit": {"reason": "reference conflict", "accepted": False},
                          "structure": "H0", "scan": {}}
        path = directory / split / f"fixture_{seed}"
        path.mkdir(parents=True)
        return path, None

    monkeypatch.setattr(forward, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(forward, "image_id", lambda: "fixture")
    monkeypatch.setattr(forward.pipeline, "generate", generate)
    monkeypatch.setattr(forward.pipeline, "metadata", lambda paths: {"passed": len(set(paths)) == 50})
    monkeypatch.setattr(forward, "evaluate", lambda job: _row(job[1]))
    preflight = tmp_path / "preflight.json"
    preflight.write_text(json.dumps({"image": "other", "passed": True, "base_commit": "abc"}))
    with pytest.raises(ValueError, match="preflight"):
        forward.run(root, seeds, 2)
    preflight.write_text(json.dumps({"image": "fixture", "passed": True, "base_commit": "abc"}))
    with pytest.raises(ValueError, match="streams"):
        forward.run(root, {**seeds, "ND01": [0]*50}, 2)
    results = forward.run(root, seeds, 2)
    assert "fixture_" not in json.dumps(results, allow_nan=False)
    assert results["ND09"]["controls"]["attempted"] == 51
    private = root / "private" / "ND09"
    assert (private / "quarantine-1.json").is_file()
    assert [d["seed"] for d in forward.pipeline.read(private / "draws.json")] == list(range(50, 101))
    interval = results["ND01"]["controls"]["paired_differences"]["swap_equal_minus_unequal"]
    assert interval["delta"] == 1 and 0 < interval["ci95"][0] < 1 == interval["ci95"][1]
    for task, result in results.items():
        assert result["passed"] and len(result["records"]) == 3
        for file, expected in result["records"].items():
            assert digest(forward.pipeline.read(root / "release" / task / file)) == expected
    with pytest.raises(FileExistsError):
        forward.run(root, seeds, 2)
    monkeypatch.setattr(forward, "_recount", lambda path, task, seed, image: _row(task))
    monkeypatch.setattr(forward, "_check_scan", lambda *args: None)
    assert forward.verify(root, seeds) == results
    (root / "release" / "ND09" / "control_experiments.json").write_text("{}")
    with pytest.raises(ValueError, match="record mismatch"):
        forward.verify(root, seeds)


def test_read_only_ledger_recount(tmp_path, monkeypatch):
    private = tmp_path / "private"
    private.mkdir()
    row = _row("ND01")
    spec = {"entry": "simulate", "structure": "H0", "seed": 2, "public": [{}], "hidden": [{}],
            "verification": row["verification"]}
    files = {"starter_model.py": "", "budget.yaml": '{"solve_s":600,"replay_s":30}'}
    monkeypatch.setattr(forward, "load", lambda path: (files, spec))
    monkeypatch.setattr(forward, "trusted", lambda s, i: row["repeats"][i])
    monkeypatch.setattr(forward, "grade", lambda s, v: {"passed": v == [1]})
    db = private / "audit.sqlite"
    ledger = BudgetLedger(db, 0, digest([tmp_path.name, files, spec]))
    source = forward.public_source("ND01")
    with ledger.transaction() as conn:
        ledger.record(conn, "started", detail=digest(source))
    ledger.freeze({"image": "fixture", "source": source, "decision": None, "starter_hash": digest("")})
    call = {"entry": "simulate", "count": 1, "seconds": 1, "status": "ok"}
    with ledger.transaction() as conn:
        ledger.record(conn, "solve", detail={"image": "fixture", "calls": [call]})
        for i in range(2):
            ledger.record(conn, "stage3_replay", detail=[dict(call, count=2, seconds=i+1)])
            forward.pipeline.write(private / f"outputs-{i}.json", [1])
    forward.pipeline.write(private / "metrics.json", row)
    before = db.read_bytes()
    assert forward._recount(tmp_path, "ND01", 2, "fixture") == row
    assert db.read_bytes() == before
    with pytest.raises(ValueError, match="ledger mismatch"):
        forward._recount(tmp_path, "ND01", 2, "wrong-image")
    (private / "outputs-1.json").write_text("[2]")
    with pytest.raises(ValueError, match="regrade mismatch"):
        forward._recount(tmp_path, "ND01", 2, "fixture")
