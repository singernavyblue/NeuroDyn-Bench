"""Secondary ND01 diagnostic only. Never edits the frozen scores or original ledgers."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
from statistics import median
import time

from neurodyn_bench.stage2.bundle import digest, encode, load
from neurodyn_bench.stage2.sandbox import Sandbox, image_id
from neurodyn_bench.stage3.pipeline import read, stamp, write
from neurodyn_bench.stage3.tasks import grade, public_source
from neurodyn_bench.stage6.scoring import REPLAY_ERRORS
from neurodyn_bench.stage6 import study


def one(spec, source, image, batch):
    box=Sandbox(30,image=image)
    start=time.monotonic()
    trials=[t["input"] for t in spec["public"]+spec["hidden"]]
    assert len(trials)==16
    try:
        if batch:
            values=box.call(source,"simulate",trials)
        else:
            values=[box.call(source,"simulate",[t])[0] for t in trials]
        grades=grade(spec,values)
        result=dict(passed=grades["passed"],grades=grades,outputs=digest(values))
    except REPLAY_ERRORS as exc:
        result=dict(passed=False,error=type(exc).__name__)
    return dict(result,seconds=round(time.monotonic()-start,4),audit=box.audit)


def compare(job):
    dest,rid,path,source,image,batch=job
    save=dest/(rid+".json")
    _,spec=load(path)
    assert spec["entry"]=="simulate" and image_id()==image
    key=digest([spec,source,image,batch])
    if not save.exists():
        reports=[one(spec,source,image,batch) for _ in range(2)]
        write(save,dict(key=key,rows=reports))
    r=read(save)
    assert r["key"]==key
    return r["rows"]


def summarize(rows):
    seconds=[r["seconds"] for pair in rows for r in pair]
    errors=Counter(r["error"] for pair in rows for r in pair if "error" in r)
    stable=[bool(a.get("outputs")) and a.get("outputs")==b.get("outputs") for a,b in rows]
    passed=[v and a["passed"] and b["passed"] for v,(a,b) in zip(stable,rows)]
    criteria=Counter()
    for pair in rows:
        for k in ("valid","physical","coarse","fine","convergence"):
            criteria[k]+=int(all(r.get("grades",{}).get("criteria",{}).get(k) for r in pair))
    return dict(attempts=len(rows),stable=sum(stable),passed=sum(passed),errors=errors,
                seconds=[min(seconds),median(seconds),max(seconds)],criteria=criteria),passed


def run(root):
    assert __debug__ and root.parent.name=="stage6"
    release=read(root/"release.json")
    assert read(root/"verified.json")==dict(verified=True,count=240,summary=digest(release))
    records=read(root/"answers.json")
    assert digest(records)==read(root/"api-seal.json")["commitment"]
    image=read(root/"private/freeze.json")["configuration"]["image"]
    dest=root/"supplement-nd01"
    dest.mkdir(mode=0o700,exist_ok=True)
    jobs=[]
    timings=defaultdict(list)
    stop=Counter()
    mapping=read(root/"runs.json")
    ids=[]
    for rid in sorted(mapping):
        r=read(root/"scores"/(rid+".json"))
        if r["task"]!="ND01":
            continue
        p=root/"runs/test"/mapping[rid]
        files,spec=load(p)
        assert json.loads(files["budget.yaml"])["replay_s"]==30
        assert r["calls"]==1 and not records[rid][0]["error"]
        source=study.source(records[rid][0]["text"])
        assert source
        with sqlite3.connect((p/"private/audit.sqlite").as_uri()+"?mode=ro",uri=True) as db:
            for detail, in db.execute("SELECT detail FROM events WHERE result='stage6_replay'"):
                events=json.loads(detail)["calls"]
                stop[sum(e["status"]=="ok" for e in events)]+=1
                timings[r["model"]].extend(e["seconds"] for e in events if e["status"]=="ok")
        jobs.append((dest,rid,p,source,image,True))
        ids.append((r["model"],r["token"],r["repeat"]))
    assert len(jobs)==30 and len(set(ids))==30
    # The first opaque packet in sorted order is chosen without regard to outcomes.
    reference=public_source("ND01")
    for name,batch in [("control-isolated",False),("control-batch",True)]:
        jobs.append((dest,name,jobs[0][2],reference,image,batch))
    plan=dict(order=digest(ids),image=image,answers=digest(records),reference=digest(reference),
              n=30,repeat=2,workers=5,case_budget=30)
    if not (dest/"plan.json").exists():
        write(dest/"plan.json",dict(utc=stamp(),plan=plan))
    assert read(dest/"plan.json")["plan"]==plan
    with ThreadPoolExecutor(5) as pool:
        result=list(pool.map(compare,jobs))
    out=dict(plan=plan,original_completed_calls=dict(stop),models={},archive=digest(result))
    for role in study.MODELS:
        which=[i for i,(m,_,_) in enumerate(ids) if m==role]
        summary,passes=summarize([result[i] for i in which])
        grouped=defaultdict(list)
        for i,p in zip(which,passes):
            grouped[ids[i][1]].append(p)
        assert len(grouped)==5 and all(len(v)==2 for v in grouped.values())
        summary["both"]=sum(all(v) for v in grouped.values())
        summary["original_median_seconds_per_completed_call"]=median(timings[role]) if timings[role] else None
        out["models"][role]=summary
    out["reference_16_containers"]=summarize([result[-2]])[0]
    out["reference_1_container"]=summarize([result[-1]])[0]
    if not (dest/"summary.json").exists():
        write(dest/"summary.json",out)
    assert read(dest/"summary.json")==json.loads(encode(out))
    print(encode(out))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
