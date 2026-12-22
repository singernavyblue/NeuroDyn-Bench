"""Operator CLI. Keep the task root, raw results and replay output private."""
import argparse
from pathlib import Path

from neurodyn_bench.stage2.bundle import load, encode
from neurodyn_bench.stage2.evaluate import execute, replay
from neurodyn_bench.stage2.fixtures import build_demo, EXAMPLES
from neurodyn_bench.stage2.gateway import SimulatorGateway


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--root", type=Path, default=Path("tasks"))
    gen.add_argument("--entry", choices=EXAMPLES, required=True)
    gen.add_argument("--active", action="store_true")
    for cmd in ("validate", "execute", "replay", "audit"):
        p = sub.add_parser(cmd)
        p.add_argument("path", type=Path)
        if cmd == "execute":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--submission", type=Path)
            group.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.cmd == "generate":
        print(build_demo(args.root, args.entry, args.active))
        return
    files, spec = load(args.path)
    if args.cmd == "validate":
        print(encode({"valid": True, "files": len(files)}))
    elif args.cmd == "execute":
        if args.demo and not spec.get("demo"):
            parser.error("sample agents are only allowed on fixtures")
        source = EXAMPLES[spec["entry"]] if args.demo else args.submission.read_text()
        print(encode({"frozen": execute(args.path, source)}))
    elif args.cmd == "replay":
        result = replay(args.path)
        print(encode({"frozen": result["frozen"], "units": result["units"],
                      "tracks": sorted(result["scores"]), "private_report_saved": True}))
    else:
        print(encode(SimulatorGateway(args.path).ledger.audit()))


if __name__ == "__main__":
    main()
