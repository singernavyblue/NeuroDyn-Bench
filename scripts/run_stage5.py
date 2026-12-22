"""Precommit, certify once and recount the frozen F3 functional pilot."""
import argparse
import os
from pathlib import Path

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage3.pipeline import stamp, write
from neurodyn_bench.stage5 import forward, paired, protocol, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","draw","forward","solve","compare","audit","report","verify"))
    parser.add_argument("batch", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1,7))
    args = parser.parse_args()
    stage, batch, n = args.stage, args.batch.resolve(), args.workers
    os.umask(0o077)
    if not __debug__ or batch.is_relative_to(Path.cwd()):
        raise ValueError("use a private evidence directory outside the repository and enable checks")
    if stage == "freeze":
        protocol.freeze(batch, n)
        return
    m, streams = protocol.check(batch, stage == "draw")
    root = batch/"cert"
    if stage == "draw":
        print("Committed independent streams", digest(streams), flush=True)
    elif stage == "forward":
        forward.run(root, streams, n)
    elif stage in ("solve","compare","audit"):
        paired.run(root/"private", streams, m["configuration"]["image"], m["fixed"], stage, n)
    else:
        summary = report.summarize(root, m, streams, n, stage == "verify")
        for k, v in summary["templates"].items():
            print(k, v["gates"], v["difficulty"], flush=True)
        if stage == "verify":
            write(root/"release"/"recount.json", dict(utc=stamp(), verified=True,
                  summary=digest(summary), certification_passed=summary["passed"],
                  forward_regraded=100, inverse_ledgers=600, control_ledgers=350,
                  paired_witness_sets=1200))
        print("PASS" if summary["passed"] else "HOLD", flush=True)


if __name__ == "__main__":
    main()
