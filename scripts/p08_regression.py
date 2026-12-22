"""Post-recount regression. Never overwrite R08 or add historical results to certification."""
from pathlib import Path
import sys

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage3.pipeline import read, write
from neurodyn_bench.stage5 import measurement, protocol, science


def regression(batch):
    current, _ = protocol.check(batch)
    previous = batch.parent/"3c1ee0f"
    for b in (previous, batch):
        release = b/"cert/release"
        receipt = read(release/"recount.json")
        if not receipt["verified"] or receipt["summary"] != digest(read(release/"summary.json")):
            raise ValueError("verified recount required")
    if previous == batch or current["configuration"]["plan"]["resolution_hz"] != .00025:
        raise ValueError("wrong contract")
    private = previous/"cert/private"
    systems, failed, repaired, groups = 0, 0, 0, 0
    for i in range(0,150,3):
        old = read(private/"audit"/f"{i:03}.json")
        missing = [p for p,a in old["evidence"].items() if not a["verification"]["original20"]]
        if not missing:
            continue
        raw = read(private/"solve"/f"{i:03}.json")
        if old["identity"] != digest(raw["system"]):
            raise ValueError("unbound historical system")
        systems += 1
        failed += len(missing)
        # Simulate fresh quantized readings. Joint targets and interventions cannot change.
        system = measurement.fine_system(raw["system"])
        result = science.audit(system)
        ok = {p for p,a in result.items() if a["pass20"] and a["verification"]["original20"]}
        repaired += len(ok.intersection(missing))
        groups += len(ok)
    if (systems,failed) != (1,2):
        raise ValueError("R08 scope mismatch")
    return dict(previous_systems=systems, previous_missing=failed, now_verified=repaired,
                all_original=groups, all_pairs=systems*len(science.PAIRS))


if __name__ == "__main__":
    b = Path(sys.argv[1]).resolve()
    report = regression(b)
    write(b/"p08-regression.json",report)
    print(report)
