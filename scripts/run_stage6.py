"""Frozen Stage 6 server entry point. No inference credentials."""
import argparse
import json
import os
from pathlib import Path
import sys

from neurodyn_bench.stage2.bundle import encode
from neurodyn_bench.stage6 import runner, study


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("draw","public","buy1","buy2","seal","evaluate","report","verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1,7), default=5)
    args=parser.parse_args()
    root=args.root.resolve(strict=True)
    if not __debug__ or root.is_relative_to(Path.cwd()) or root.parent.name!="stage6":
        raise ValueError("expected private Stage 6 directory")
    mode=args.mode
    if mode=="draw":
        print(encode(runner.prepare(root)))
    elif mode=="public":
        _,public,_,_=runner.context(root)
        print(encode(dict(packets=public,registration=study.registration())))
    elif mode in ("buy1","buy2","seal"):
        raw=sys.stdin.buffer.read(32000001)
        if len(raw)>32000000:
            raise ValueError("request too large")
        data=json.loads(raw)
        reply=runner.seal(root,data) if mode=="seal" else runner.buy(root,int(mode[-1]),data)
        print(encode(reply))
    elif mode=="evaluate":
        runner.evaluate(root,args.workers)
    else:
        runner.report(root,verify=mode=="verify")


if __name__=="__main__":
    main()
