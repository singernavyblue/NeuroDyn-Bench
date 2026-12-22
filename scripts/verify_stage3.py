"""Recount a closed Stage 3 archive without creating new systems or changing scores."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import sqlite3

import numpy as np

from neurodyn_bench.stage2.bundle import digest, load
from neurodyn_bench.stage3.nd09 import analytic, difference_flags, public
from neurodyn_bench.stage3.tasks import grade
from neurodyn_bench.stage3.report import rate


def read(path):
    return json.loads(path.read_text())


def diagnostic(root):
    """Descriptive follow-up only. No re-admission or change of endpoints."""
    base = root / "cert/private"
    quarantined = []
    for f in sorted((base / "ND09").glob("quarantine-*.json")):
        scan = read(f)["scan"]
        regions, _, _ = analytic(scan)
        for lo, hi in regions["joint_increase"]:
            points = np.linspace(lo, hi, 101)[1:-1]
            quarantined.append({
                "analytic_joint_width_hz": hi-lo,
                "continuation_pitch_hz": 9.5/3072, "solver_pitch_hz": 9.5/4096,
                "local_interior_checks": len(points),
                "continuation_positive": int(difference_flags(scan, points)[:, 4].sum()),
                "public_positive": int(public.flags(scan, points)[:, 4].sum())})
    scores = {k: [read(p) for p in (base / k / "tasks/cert").glob("*/private/metrics.json")]
              for k in ("ND01", "ND09")}
    rest = {name: sum(all(d["passed"] for rep in r["repeats"] for d in rep[name]["details"]
                          if d["protocol"] == "rest") for r in scores["ND01"])
            for name in ("sign", "swap", "units", "euler")}
    grid = [r["methods"]["grid"] for r in scores["ND09"]]
    return {"excluded_joint_regions": quarantined, "unperturbed_controls_passed": rest,
            "grid_count_failures": sum(not m["counts_ok"] for m in grid),
            "grid_endpoint_failures": sum((m["max_error_hz"] or 0) > .01 for m in grid),
            "max_tier3_endpoint_error_hz": max(t["tier3"]["max_error_hz"]
                for r in scores["ND09"] for t in r["repeats"] if t["tier3"].get("counts_ok"))}


def verify(root):
    if not __debug__:
        raise RuntimeError("do not run audit with assertions disabled")
    freeze = read(root / "freeze.json")
    dev = read(root / "dev/release/summary.json")
    cert = read(root / "cert/release/summary.json")
    assert digest(dev) == freeze["dev"] and digest(freeze) == cert["freeze_hash"]
    assert digest(read(root / "preflight.json")) == cert["preflight"] == freeze["preflight"]
    assert dev["manifest"] == freeze["manifest"] == cert["manifest"]
    assert datetime.fromisoformat(dev["end"]) < datetime.fromisoformat(freeze["timestamp"]) < datetime.fromisoformat(cert["start"])
    all_seeds, seen = set(), set()
    counts = {}
    for split, batch in (("dev", dev), ("cert", cert)):
        private = root / split / "private"
        streams = read(private / "streams.json")
        assert digest(streams) == batch["streams_hash"]
        for task, data in batch["tasks"].items():
            base = private / task
            draws = read(base / "draws.json")
            assert [d["seed"] for d in draws] == streams[task][:len(draws)]
            assert not all_seeds.intersection(streams[task])
            assert len(set(streams[task])) == len(streams[task])
            all_seeds.update(streams[task])
            c = data["controls"]
            assert len(draws) == c["attempted"]
            cases = [base / "tasks" / split / d["case"] for d in draws if d["case"]]
            assert len(cases) == c["systems"] == (50 if split == "cert" else 8)
            assert len(list(base.glob("quarantine-*.json"))) == len(draws)-len(cases)
            votes, repeated = [], 0
            for p in cases:
                files, spec = load(p)
                assert digest(files) not in seen
                seen.add(digest(files))
                with sqlite3.connect((p / "private/audit.sqlite").as_uri()+"?mode=ro", uri=True) as conn:
                    frozen = json.loads(conn.execute("select submission from fixed").fetchone()[0])
                    trace = conn.execute("select result, charged, detail from events order by seq").fetchall()
                assert frozen["image"] == freeze["manifest"]["image"]
                assert not frozen["purchased"] and sum(row[1] for row in trace) == 0
                assert digest(frozen["source"]) == freeze["manifest"]["tier3"][task]
                assert [row[0] for row in trace] == ["started","frozen","solve","stage3_replay","stage3_replay"]
                assert json.loads(trace[1][2]) == digest(frozen)
                metrics = read(p / "private/metrics.json")
                flags, outputs = [], []
                for i in range(2):
                    calls = json.loads(trace[3+i][2])
                    outputs.append(read(p / "private" / f"outputs-{i}.json"))
                    assert calls[0]["seconds"] <= json.loads(files["budget.yaml"])["replay_s"]
                    assert calls[0]["status"] == "ok"
                    score = grade(spec, outputs[i])
                    assert score == metrics["repeats"][i]["tier3"]
                    flags.append(score["passed"])
                votes.append(all(flags))
                repeated += outputs[0] == outputs[1]
            assert c["methods"]["tier3"]["both"] == rate(sum(votes), len(cases))
            assert repeated == c["tier3_repeat_identical"]
            counts[split+"_"+task] = dict(systems=len(cases), passed=sum(votes),
                                          rescored=2*len(cases), exact_repeat=repeated)
    return {"distinct_public_inputs": len(seen), "disjoint_streams": True,
            "archive_recount": counts, "posthoc": diagnostic(root), "code": freeze["manifest"]["git"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root.resolve()), indent=2))
