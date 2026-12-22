"""Local inference only. No submitted code or test answer is executed or loaded here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import time

from neurodyn_bench.stage2.bundle import digest, encode
from neurodyn_bench.stage3.pipeline import read, write, stamp
from neurodyn_bench.stage6 import study


def bridge(args, mode, data=None):
    """Only fixed project commands, no credential, model text or case ids on command lines."""
    if (mode not in ("public","buy1","buy2","seal") or
            not re.fullmatch(r"[a-zA-Z0-9@.-]+",args.host) or args.host.startswith("-") or
            not re.fullmatch(r"[a-zA-Z0-9_-]+",args.batch) or
            not re.fullmatch(r"/[a-zA-Z0-9/_-]+",args.project)):
        raise ValueError("invalid bridge")
    run = ["env","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","MKL_NUM_THREADS=1",
           "PYTHONDONTWRITEBYTECODE=1","TMPDIR="+args.project+"/tmp",
           ".venv/bin/python","scripts/run_stage6.py",mode,args.project+"/evidence/stage6/"+args.batch]
    cmd = ["ssh","-F","/dev/null","-T","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes",
           "-o","UpdateHostKeys=no","-o","ForwardAgent=no","-o","ClearAllForwardings=yes",
           "-o","ConnectTimeout=15","-o","LogLevel=ERROR","-p",str(args.port),args.host,
           "cd "+shlex.quote(args.project+"/repo")+" && "+shlex.join(run)]
    wire = "" if data is None else encode(data)
    res = subprocess.run(cmd, input=wire, capture_output=True, text=True,timeout=240)
    if res.returncode != 0:
        # The remote runner does not print submitted code or model output.
        print("Bridge failed",mode,res.returncode,res.stderr[-600:],flush=True)
        raise RuntimeError("no API retries on bridge failure")
    return json.loads(res.stdout)


def generate(key, model, files, purchases, path):
    question, kind = study.prompt(files, purchases)
    body = dict(model=model, input=question, stream=False, max_output_tokens=study.CAP[kind])
    if key in question:
        raise ValueError("sensitive input")
    # Never put a key in argv, disk, environment, a prompt, an exception or the SSH connection.
    # Public-only request body goes in an auto-removed private temporary file.
    start = time.monotonic()
    out = dict(model=model, kind=kind, prompt=digest(question), time=stamp(), input_tokens=0,
               output_tokens=0, text="", error="transport", status=0, returned="", seconds=0.)
    if path.exists():
        rec = read(path)
        if any(rec[k] != out[k] for k in ("model","kind","prompt")):
            raise ValueError("changed request")
        return rec
    ticket = path.with_suffix(".sent")
    if ticket.exists():
        out["error"]="unknown"
        write(path,out)
        return out
    write(ticket,dict(time=out["time"],request=digest(body)))
    try:
        with tempfile.NamedTemporaryFile("w",dir=path.parent) as f:
            f.write(encode(body))
            f.flush()
            response = subprocess.run(["curl","-q","--proto","=https","-sS","-w","\n%{response_code}",
                "--max-time","180","--max-filesize","4000000","--header","@-",
                "-H","Content-Type: application/json","--data-binary","@"+f.name,study.API],
                capture_output=True,text=True,input="Authorization: Bearer "+key+"\nAccept: application/json\n",
                timeout=190)
        raw,_,status=response.stdout.rpartition("\n")
        out["status"]=int(status)
        if response.returncode==0 and status=="200":
            d=json.loads(raw)
            u=d.get("usage") or {}
            for name in ("input_tokens","output_tokens"):
                out[name]=int(u.get(name) or 0)
            mid=d.get("model")
            if mid!=model:
                out["error"]="identity"
            else:
                out["returned"]=model
                text="\n".join(c["text"] for v in d["output"] if v.get("type","message")=="message"
                                for c in v["content"] if c.get("type","output_text")=="output_text")
                if key in text or len(text)>100000:
                    out["error"]="invalid"
                else:
                    out["text"]=text
                    out["error"]="" if text.strip() else "empty"
                out["response"]=digest(d.get("id",""))
                out["truncated"]=d.get("status")=="incomplete"
        elif out["status"] in (401,402,403):
            out["error"]="access"
        elif out["status"]==429:
            out["error"]="rate"
    except (KeyError, ValueError,IndexError, AttributeError,TypeError,subprocess.TimeoutExpired):
        out["error"]="transport"
    out["seconds"]=round(time.monotonic()-start,4)
    write(path,out)
    return out


def run(args):
    os.umask(0o077)
    if args.out.resolve().is_relative_to(Path.cwd()):
        raise ValueError("private scratch must be outside repository")
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    key=getpass.getpass("Bearer (hidden) ")
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("expected bearer credential")
    incoming = bridge(args,"public")
    if incoming["registration"]!=study.registration():
        raise ValueError("pre-registration mismatch")
    packets=incoming["packets"]
    if len(packets)!=8*study.N:
        raise ValueError("wrong number of packets")
    plan=list(study.jobs(packets))
    bought={rid:[] for rid,*_ in plan}
    records={rid:[] for rid,*_ in plan}
    failed=set()
    total=0
    errors=0
    unsafe=False
    with ThreadPoolExecutor(max_workers=study.registration()["max_parallel"]) as pool:
        for step in (1,2,3):
            todo=[job for job in plan if job[0] not in failed and
                  (step==3 or study.active(packets[job[3]]))]
            print("Round",step,"requests",len(todo),flush=True)
            for i in range(0,len(todo),4):
                group=todo[i:i+4]
                if total+len(group)>study.MAX_CALLS:
                    raise ValueError("request cap")
                futures={rid:pool.submit(generate,key,study.MODELS[role],packets[tok],bought[rid],
                           args.out/f"{rid}-{step}.json") for rid,role,rep,tok in group}
                throttle=False
                for rid, future in futures.items():
                    row=future.result()
                    records[rid].append(row)
                    total+=1
                    if row["error"]:
                        failed.add(rid)
                        throttle |= row["error"]=="rate"
                    errors=errors+1 if row["error"] in ("transport","rate") else 0
                    unsafe |= row["error"] in ("access","identity") or errors>=3
                if total%20<4 or i==0 or i+4>=len(todo):
                    print("API calls",total,"incomplete",len(failed),
                          "output tokens",sum(r["output_tokens"] for rs in records.values() for r in rs),
                          flush=True)
                if unsafe:
                    print("Stopped",[(f.result()["status"],f.result()["error"]) for f in futures.values()],flush=True)
                    raise RuntimeError("stop rule reached, do not repeat submitted requests")
                if throttle:
                    time.sleep(20)
            if step<=2:
                choices={rid:records[rid][-1] for rid,*_ in todo}
                results=bridge(args,"buy"+str(step),choices)
                if set(results)!=set(choices):
                    raise ValueError("missing query receipts")
                for rid,purchase in results.items():
                    if purchase is None:
                        failed.add(rid)
                    else:
                        bought[rid].append(purchase)
                print("Round",step,"charged",sum(r is not None for r in results.values()),flush=True)
    receipt = bridge(args,"seal",records)
    if receipt["commitment"]!=digest(records) or receipt["count"]!=len(plan):
        raise ValueError("receipt mismatch")
    print("Completed",total,"requests and",len(plan),"attempts",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",required=True)
    parser.add_argument("--port",type=int,required=True)
    parser.add_argument("--project",required=True)
    parser.add_argument("--batch",required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args())
