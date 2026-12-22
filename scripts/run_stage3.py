"""Stage 3 operator commands. Only the release/ subdirectories may be shared."""
import argparse
from pathlib import Path

from neurodyn_bench.stage3.pipeline import freeze, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("dev", "freeze", "cert"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.step == "freeze":
        freeze(root)
        print("Frozen before drawing cert streams", flush=True)
    elif not run(root, args.step, args.workers):
        raise SystemExit("Gate failed. Preserve the batch and investigate.")


if __name__ == "__main__":
    main()
