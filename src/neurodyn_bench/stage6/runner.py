"""Isolated Stage 6 host. No inference credentials and no model imports."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import shutil
from pathlib import Path

from ..stage2.bundle import digest, load
from ..stage2.evaluate import execute
from ..stage2.gateway import SimulatorGateway
from ..stage2.sandbox import SandboxError
from ..stage3.pipeline import read, snapshot, write
from . import draw, interactive, scoring, stats, study


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(root):
    result=draw.create(root,study.N,study.registration())
    cases=draw.cases(root)
    mapping={}
    for rid,_,_,token in study.jobs(cases):
        path=draw.clone(cases[token]["path"],root/"runs")
        mapping[rid]=path.name
        if cases[token]["view"]=="active":
            interactive.begin(path,digest([study.registration(),rid]))
    write(root/"runs.json",mapping)
    return result


def context(root):
    freeze=read(root/"private/freeze.json")
    cfg=freeze["configuration"]
    current=snapshot()
    require(all(cfg[k]==current[k] for k in ("git","tree","lock","image","threads"))
            and freeze["registration"]==study.registration(),"registration drift")
    cases=draw.cases(root)
    mapping=read(root/"runs.json")
    public=read(root/"public.json")
    require(set(mapping)=={j[0] for j in study.jobs(cases)} and
            len(set(mapping.values()))==len(mapping),"attempt mismatch")
    return cases,public,{k:root/"runs/test"/v for k,v in mapping.items()},cfg["image"]


def check_call(record,role,files,purchases):
    text,kind=study.prompt(files,purchases)
    require(record["model"]==study.MODELS[role] and record["kind"]==kind and
            record["prompt"]==digest(text) and (record["error"] or
            (record["status"]==200 and record["returned"]==study.MODELS[role])) and
            math.isfinite(record["seconds"]) and record["seconds"]>=0 and
            all(type(record[k]) is int and record[k]>=0 for k in ("input_tokens","output_tokens")),
            "unbound API call")


def buy(root,step,records):
    cases,public,paths,_=context(root)
    path=root/f"choices-{step}.json"
    if path.exists():
        old=read(path)
        require(old["commitment"]==digest(records),"changed choices")
        return old["results"]
    first=read(root/"choices-1.json")["results"] if step==2 else None
    wanted={rid for rid,_,_,t in study.jobs(public) if study.active(public[t]) and
            (step==1 or first[rid] is not None)}
    require(set(records)==wanted,"unmatched choices")
    results={}
    for rid,role,_,t in study.jobs(public):
        if rid not in wanted:
            continue
        r=records[rid]
        check_call(r,role,public[t],[] if step==1 else [first[rid]])
        key=study.query(r["text"]) if not r["error"] else None
        results[rid]=None
        if key:
            try:
                results[rid]=interactive.buy(paths[rid],key)
            except ValueError as exc:
                if str(exc) not in ("invalid","duplicate","same_channel","pv_required"):
                    raise
    write(path,dict(results=results,commitment=digest(records)))
    return results


def seal(root,records,verify=False):
    cases,public,paths,image=context(root)
    require(set(records)==set(paths),"incomplete API calls")
    replies=[read(root/f"choices-{step}.json") for step in (1,2)]
    for i,table in enumerate(replies):
        require(digest({k:records[k][i] for k in table["results"]})==table["commitment"],
                "changed probe history")
    jobs=[]
    for rid,role,repeat,t in study.jobs(public):
        files,case,path=public[t],cases[t],paths[rid]
        require(load(path)==load(case["path"]),"copied template drift")
        calls=records[rid]
        bought=[]
        failure=""
        if study.active(files):
            for i,table in enumerate(replies):
                check_call(calls[i],role,files,bought)
                choice=table["results"][rid]
                if choice is None:
                    failure="api" if calls[i]["error"] else "query"
                    require(len(calls)==i+1,"request after failure")
                    break
                k=choice["protocol"]
                require(k==study.query(calls[i]["text"]) and
                        choice["reading"]==case["system"]["readings"][k],"wrong purchase")
                bought.append(choice)
        if not failure:
            require(len(calls)==1+len(bought),"call count")
            check_call(calls[-1],role,files,bought)
            if calls[-1]["error"]:
                failure="api"
            elif not study.source(calls[-1]["text"]):
                failure="format"
        source=study.source(calls[-1]["text"]) if not failure else None
        result=dict(model=role,token=t,repeat=repeat,task=case["task"],view=case["view"],
            structure=case["structure"],system_key=digest(case["system"]) if case["system"] else t,
            failure=failure,calls=len(calls),seconds=sum(x["seconds"] for x in calls),metrics={},
            input_tokens=sum(x["input_tokens"] for x in calls),
            output_tokens=sum(x["output_tokens"] for x in calls),
            protocols=[b["protocol"] for b in bought],units=len(bought),
            truncated=any(x.get("truncated",False) for x in calls))
        jobs.append((root,rid,path,source,case["system"],image,result))
    require(sum(len(x) for x in records.values())<=study.MAX_CALLS,"budget exceeded")
    receipt=dict(commitment=digest(records),count=len(jobs))
    if verify or (root/"api-seal.json").exists():
        require(read(root/"api-seal.json")==receipt and digest(read(root/"answers.json"))==receipt["commitment"],
                "changed answers")
    else:
        write(root/"answers.json",records)
        write(root/"api-seal.json",receipt)
    return jobs if verify else receipt


def assess(job):
    root,rid,path,source,system,image,row=job
    target=root/"scores"/(rid+".json")
    if target.exists():
        return read(target)["failure"]
    if source is not None:
        try:
            if row["view"]=="active":
                sealed=interactive.execute(path,source,image)
            else:
                sealed=execute(path,source)
        except TimeoutError:
            row["failure"]="timeout"
        except (SandboxError,ValueError,TypeError,OverflowError,RecursionError) as exc:
            row["failure"]="invalid_declaration" if "declaration" in str(exc) else "execution"
        else:
            m=scoring.score(path,system,image)
            require(sealed==m["seal"] and m["purchased"]==row["protocols"],"changed submission")
            if row["view"]=="active":
                require(m["interview"]==digest([study.registration(),rid]),"swapped interview")
            row["metrics"]=m
            if not m["declaration_valid"]:
                row["failure"]="invalid_declaration"
            elif not m["eligible"]:
                row["failure"]="budget"
    write(target,row)
    return row["failure"]


def evaluate(root,workers):
    jobs=seal(root,read(root/"answers.json"),verify=True)
    (root/"scores").mkdir(exist_ok=True)
    require(shutil.disk_usage(root).free>1024**3,"insufficient project disk")
    with ProcessPoolExecutor(workers) as pool:
        for i,_ in enumerate(pool.map(assess,jobs),1):
            if i%20==0 or i==1:
                print("assessed",i,len(jobs),flush=True)


def audit_result(job):
    root,rid,path,source,system,image,expected=job
    row=read(root/"scores"/(rid+".json"))
    require(all(row[k]==v for k,v in expected.items() if k not in ("failure","metrics")),
            "changed response binding")
    g=SimulatorGateway(path)
    events=g.ledger.audit()
    require([e["protocol"] for e in events if e["charged"]]==row["protocols"],"charge drift")
    if expected["failure"]:
        require(row["failure"]==expected["failure"] and not row["metrics"],"unearned score")
    elif row["metrics"]:
        m=row["metrics"]
        f=g.ledger.frozen()
        require(f["source"]==source and f["image"]==image and digest(f)==m["seal"]
                and f["purchased"]==row["protocols"],"frozen source drift")
        replay=[json.loads(e["detail"]) for e in events if e["result"]=="stage6_replay"]
        if m["declaration_valid"]:
            require(len(replay)==len(m["repeats"])==2,"missing replay")
            for i,d in enumerate(replay):
                require(d["seal"]==m["seal"] and d["image"]==image and
                        digest(m["repeats"][i])==d["grade"] and d["outputs"]==digest(
                        read(path/"private"/f"stage6-outputs-{i}.json")),"replay mismatch")
            if system:
                for track in ("original","final"):
                    require(scoring._summary([r[track] for r in m["repeats"]],m["eligible"])==m[track],
                            "changed grade")
            else:
                require(m["passed"]==(scoring._stable(m["repeats"]) and
                                       all(r["passed"] for r in m["repeats"])),"changed grade")
        else:
            require(row["failure"]=="invalid_declaration","invalid result")
    else:
        require(row["failure"] in ("execution","timeout","invalid_declaration")
                and any(r["result"]=="started" for r in events),"unaccounted failure")
    return row


def report(root,verify=False):
    jobs=seal(root,read(root/"answers.json"),verify=True)
    rows=[audit_result(job) for job in jobs]
    summary=stats.summarize(rows,n=study.N)
    for role,m in summary["models"].items():
        failures=Counter()
        for row in rows:
            if row["model"]!=role:
                continue
            if row["truncated"]:
                failures["truncated"]+=1
            if row["failure"]:
                continue
            grade=row["metrics"]
            if not grade["passed"]:
                if row["task"]=="paired":
                    f=grade["final"]
                    failures["public_miss"]+=int(not f["public"])
                    failures["hidden_miss"]+=int(not f["hidden"])
                elif row["task"]=="ND09":
                    failures["region_counts_miss"]+=int(not grade["repeats"][0].get("counts_ok",False))
                    failures["region_miss"]+=1
                else:
                    failures["trajectory_miss"]+=1
        m["diagnostics"]=dict(failures)
    summary["test"]=read(root/"summary.json")
    summary["registration"]=study.registration()
    if verify:
        require(summary==read(root/"release.json"),"recount mismatch")
        receipt=dict(verified=True,count=len(rows),summary=digest(summary))
        if (root/"verified.json").exists():
            require(read(root/"verified.json")==receipt,"verification receipt mismatch")
        else:
            write(root/"verified.json",receipt)
    else:
        write(root/"release.json",summary)
    print("Recount" if verify else "Report",len(rows),
          {k:(m["graded_attempts"],m["passed_attempts"],m["usage"]["calls"])
           for k,m in summary["models"].items()},flush=True)
