"""Run the F3 development gate, persist even failed diagnostics, and fail closed."""

import argparse
import json
from pathlib import Path

from neurodyn_bench.f3.gate0 import run_gate0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write full development evidence in JSON")
    args = parser.parse_args()
    report = run_gate0()
    payload = json.dumps(report, indent=2, allow_nan=False, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
        report["matched"].pop("groups", None)
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
