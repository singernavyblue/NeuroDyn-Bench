"""Post-hoc failure attribution only. All submitted Python stays in the Stage 2 sandbox."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import sqlite3

from neurodyn_bench.stage2.bundle import digest, encode, load
from neurodyn_bench.stage2.sandbox import Sandbox, image_id
from neurodyn_bench.stage3 import nd09
from neurodyn_bench.stage3.pipeline import read,write
from neurodyn_bench.stage6 import study
from neurodyn_bench.stage6.scoring import REPLAY_ERRORS


# Trusted reporting code appended inside the untrusted container. Never return error text.
PROBE = '''
import json as _diagnostic_json
def _diagnostic(public,purchases):
    try:
        obj=solve(public=public,purchases=purchases)
        _diagnostic_json.dumps(obj, allow_nan=False, default=lambda v:v.tolist())
        return "returned"
    except Exception as exc:
        s=str(exc).lower()
        for hint in ("shape mismatch","operands could not be broadcast","could not convert string",
                     "not enough values to unpack","too many values to unpack","not defined",
                     "initial guess","infeasible","read-only","not positive definite",
                     "has no attribute","must be finite","out of bounds","singular matrix",
                     "not subscriptable","unexpected keyword","not callable","setting an array element",
                     "incompatible dimensions","not in list","maximum number","zero-size array",
                     "residuals are not finite","out of range","not supported","not a valid",
                     "too many indices","must have at most 1 dimension"):
            if hint in s:
                return "hint_"+hint
        return type(exc).__name__
'''
ALLOWED = {"ValueError","RuntimeError","AttributeError","NameError","KeyError","IndexError",
           "UnboundLocalError","TypeError","AssertionError","OverflowError","LinAlgError",
           "ZeroDivisionError","ImportError","RecursionError","returned"}


def probe(job):
    dest,rid,image,source,inputs=job
    key=digest([source,image,inputs,PROBE])
    path=dest/(rid+".json")
    if not path.exists():
        box=Sandbox(600,image=image)
        try:
            out,=box.call(source+"\n"+PROBE,"_diagnostic",[inputs])
            allowed=type(out) is str and (out in ALLOWED or
                   (out.startswith("hint_") and '"'+out[5:]+'"' in PROBE and len(out)>7))
            result=out if allowed else "other"
        except REPLAY_ERRORS as exc:
            result="worker_"+type(exc).__name__
        write(path,dict(key=key,result=result,audit=box.audit))
    record=read(path)
    assert record["key"]==key
    return record["result"]


def run(root):
    assert __debug__ and root.parent.name=="stage6"
    release=read(root/"release.json")
    assert read(root/"verified.json")==dict(verified=True,count=240,summary=digest(release))
    records=read(root/"answers.json")
    assert digest(records)==read(root/"api-seal.json")["commitment"]
    image=read(root/"private/freeze.json")["configuration"]["image"]
    assert image_id()==image
    dest=root/"supplement-errors"
    dest.mkdir(mode=0o700,exist_ok=True)
    jobs=[]
    regions=Counter()
    models={k:Counter() for k in study.MODELS}
    for rid,path in sorted(read(root/"runs.json").items()):
        row=read(root/"scores"/(rid+".json"))
        p=root/"runs/test"/path
        m=row["metrics"]
        role=row["model"]
        if row["task"]=="ND09":
            _,spec=load(p)
            ref=spec["hidden"][0]["target"]
            if row["repeat"]==0 and role=="A":
                for k in nd09.LABELS:
                    regions[k+"_nonempty"]+=int(bool(ref[k]))
            if not row["failure"] and not m["passed"]:
                raw=read(p/"private/stage6-outputs-0.json")["final"][0]
                if not isinstance(raw,dict) or set(raw)!=set(nd09.LABELS):
                    regions[role+"_schema"]+=1
                    continue
                for k in nd09.LABELS:
                    if not nd09._valid(raw[k]):
                        regions[role+"_"+k+"_invalid"]+=1
                        if isinstance(raw[k],list):
                            for pair in raw[k]:
                                if isinstance(pair,list) and len(pair)==2 and all(type(x) in (float,int) for x in pair):
                                    regions[role+"_outside_range"]+=int(min(pair)<.5 or max(pair)>10)
                                    regions[role+"_nonpositive_width"]+=int(pair[0]>=pair[1])
                    elif len(raw[k])!=len(ref[k]):
                        regions[role+"_"+k+"_count"]+=1
                    elif any(abs(x-y)>.01 for a,b in zip(raw[k],ref[k]) for x,y in zip(a,b)):
                        regions[role+"_"+k+"_endpoint"]+=1
        if row["task"]=="ND01":
            src=records[rid][-1]["text"]
            models[role]["mentions_solve_ivp_timeout"]+=int("solve_ivp" in src and
                               any(t.get("failure")=="TimeoutError" for t in m["repeats"]))
        if row["failure"]=="execution":
            assert row["task"]=="paired" and role=="C"
            files,spec=load(p)
            paid=[dict(protocol=k,reading=spec["menu"][k]["reading"]) for k in row["protocols"]]
            source=study.source(records[rid][-1]["text"])
            jobs.append((dest,rid,image,source,dict(public=files,purchases=paid)))
        if row["task"]=="paired" and not row["failure"]:
            with sqlite3.connect((p/"private/audit.sqlite").as_uri()+"?mode=ro",uri=True) as db:
                frozen=json.loads(db.execute("SELECT submission FROM fixed").fetchone()[0])
            assert digest(frozen)==m["seal"]
            d=frozen["decision"]["final"]
            se,sp=(d[k]>0 for k in ("se","sp"))
            pattern="both" if se and sp else "HE" if se else "HP" if sp else "H0"
            models[role][row["structure"]+"_estimated_"+pattern]+=1
    assert len(jobs)==18
    with ThreadPoolExecutor(4) as pool:
        reasons=Counter(pool.map(probe,jobs))
    out=dict(verified_summary=digest(release),regions=regions,models=models,
             exploratory_C_execution_diagnostics=reasons,n=len(jobs))
    if not (dest/"summary.json").exists():
        write(dest/"summary.json",out)
    assert read(dest/"summary.json")==json.loads(encode(out))
    print(encode(out))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
