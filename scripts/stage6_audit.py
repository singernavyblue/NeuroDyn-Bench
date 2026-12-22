"""Read only verified Stage 6 records. Output counts and provenance only."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import sqlite3
from neurodyn_bench.stage2.bundle import digest, encode, load
from neurodyn_bench.stage3 import nd09
from neurodyn_bench.stage3.pipeline import read
from neurodyn_bench.stage6 import study


def diagnose(root):
    if not __debug__:
        raise RuntimeError("assertions required")
    release = read(root/"release.json")
    verification = read(root/"verified.json")
    assert verification == dict(verified=True, count=240, summary=digest(release))
    answers = read(root/"answers.json")
    paths = read(root/"runs.json")
    seal = read(root/"api-seal.json")
    assert digest(answers)==seal["commitment"] and answers.keys()==paths.keys()
    freeze = read(root/"private/freeze.json")
    info = dict(summary=digest(release), verified=verification, answer_commitment=seal["commitment"],
                draw_commitment=digest(read(root/"private/draw.json")),
                freeze=digest(freeze), git=freeze["configuration"]["git"],
                frozen_utc=freeze["frozen_utc"], thread_control=freeze["configuration"]["threads"],
                history_excluded=freeze["configuration"]["history"]["distinct"],
                image=freeze["configuration"]["image"], models={})
    for role in study.MODELS:
        api, protocol, route = Counter(),Counter(),defaultdict(Counter)
        source_hashes, outputs = defaultdict(set),set()
        cell_checks = defaultdict(list)
        for rid,calls in answers.items():
            row=read(root/"scores"/(rid+".json"))
            if row["model"]!=role:
                continue
            group=row["task"]
            paired=group=="paired"
            if paired:
                group="ND28_"+row["structure"]+"_"+row["view"]
            c=route[group]
            c["n"]+=1
            m=row["metrics"]
            assert sum(r["output_tokens"] for r in calls)==row["output_tokens"]
            for r in calls:
                k=r["kind"]
                api[k+"_sent"]+=1
                api["http_"+str(int(r["status"]))]+=1
                api[k+"_http200"]+=int(r["status"]==200)
                api[k+"_matching"]+=int(r["returned"]==study.MODELS[role])
                api[k+"_above_cap"]+=int(r["output_tokens"]>study.CAP[k])
                api[k+"_tokens"]+=r["output_tokens"]
                api["truncated"]+=int(r.get("truncated",False))
                if r["error"]:
                    api["error_"+r["error"]]+=1
                if r.get("response"):
                    outputs.add(r["response"])
            if row["view"]=="active":
                protocol[",".join(row["protocols"]) or "none"]+=1
            for track in (["original","final"] if paired else ["final"]):
                val=bool(not row["failure"] and (m[track]["functional"] if paired else m["passed"]))
                cell_checks[group,track,row["token"]].append(val)
            if not row["failure"] and paired:
                assert m["passed"]==m["final"]["functional"]
            if not calls[-1]["error"] and calls[-1]["kind"]!="query":
                src=calls[-1]["text"].lower()
                for name in ("solve_ivp","k4","least_squares","linspace","brentq","random"):
                    if name in src:
                        c["mentions_"+name]+=1
                if group=="ND01":
                    c["dt_ms_once"]+=int(src.count("dt_ms")==1)
            if row["failure"]:
                c[row["failure"]]+=1
                continue
            c["graded"]+=1
            c["passed"]+=int(m["passed"])
            source_hashes[group].add(digest(study.source(calls[-1]["text"])))
            path=root/"runs/test"/paths[rid]
            rr=m["repeats"]
            assert len(rr)==2
            for i,rep in enumerate(rr):
                c["replays"]+=1
                c["wall_replay_timeouts"]+=int(any(rep[k].get("failure")=="TimeoutError" for k in ("original","final"))
                    if paired else rep.get("failure")=="TimeoutError")
            if paired:
                c["reported_original_ok_final_failure"]+=int(m["original"]["functional"] and not m["final"]["functional"])
            if paired:
                with sqlite3.connect((path/"private/audit.sqlite").as_uri()+"?mode=ro",uri=True) as db:
                    frozen=json.loads(db.execute("SELECT submission FROM fixed").fetchone()[0])
                assert digest(frozen)==m["seal"]
                if row["structure"] in ("HP","HE"):
                    d=frozen["decision"]["final"]
                    on,off=("sp","se") if row["structure"]=="HP" else ("se","sp")
                    c["true_channel_larger"]+=int(d[on]>d[off])
                    c["other_below_generator_min"]+=int(d[off]<0.16)
                for track in ["original","final"]:
                    key=track+"_"
                    errors={r[track]["failure"] for r in rr if "failure" in r[track]}
                    if errors:
                        for e in errors:
                            c[key+"replay_"+e]+=1
                        continue
                    c[key+"complete"]+=1
                    c[key+"unstable"]+=int(not m[track]["stable"])
                    c[key+"predict_matches_declared"]+=int(m[track]["consistent"])
                    c[key+"declared_pass"]+=int(all(r[track].get("declared_functional") for r in rr))
                    c[key+"public_pass"]+=int(m[track]["public"])
                    c[key+"hidden_pass"]+=int(m[track]["hidden"])
                    c[key+"public_only"]+=int(m[track]["public"] and not m[track]["hidden"])
                    c[key+"hidden_only"]+=int(not m[track]["public"] and m[track]["hidden"])
                    c[key+"pass"]+=int(m[track]["functional"])
                c[m["action"]+"_pass"]+=int(m["passed"])
                c["keep_to_rescue"]+=int(m["passed"] and not m["original"]["functional"] and m["action"]=="keep_original")
                continue
            errors={r["failure"] for r in rr if "failure" in r}
            if errors:
                for e in errors:
                    c["replay_"+e]+=1
                continue
            c["complete"]+=1
            c["unstable"]+=int(not m["stable"])
            if group=="ND01":
                for key in rr[0]["criteria"]:
                    c[key+"_pass"]+=int(all(r["criteria"][key] for r in rr))
                for p in ("rest","pv_step","som_ramp","joint_pulse"):
                    sub=[d for r in rr for d in r["details"] if d["protocol"]==p]
                    if sub:
                        c[p+"_all"]+=int(all(d["passed"] for d in sub))
            else:
                for k in ("valid","counts_ok","interior_ok"):
                    c[k]+=int(all(r[k] for r in rr))
                if all(r["valid"] for r in rr):
                    expected=load(path)[1]["hidden"][0]["target"]
                    outs=[read(path/"private"/f"stage6-outputs-{i}.json")["final"][0] for i in range(2)]
                    for label in nd09.LABELS:
                        truth=expected[label]
                        c[label+"_nonempty"]+=int(bool(truth))
                        correct=all(len(o[label])==len(truth) and
                                    nd09._interior(o[label],truth,nd09.ENDPOINT_HZ) and
                                    all(abs(a-b)<=nd09.ENDPOINT_HZ for pair,ref in zip(o[label],truth)
                                        for a,b in zip(pair,ref)) for o in outs)
                        c[label+"_pass"]+=int(correct)
                        c[label+"_nonempty_pass"]+=int(correct and bool(truth))
        ag=release["models"][role]
        assert sum(x["n"] for x in route.values())==80
        assert sum(x["passed"] for x in route.values())==ag["passed_attempts"]
        for group,c in route.items():
            c["distinct_graded_sources"]=len(source_hashes[group])
            assert c["n"]==10
            for track in (["original","final"] if group.startswith("ND28_H0_") else ["final"]):
                pairs=[v for (g,t,_),v in cell_checks.items() if g==group and t==track]
                assert len(pairs)==5 and all(len(v)==2 for v in pairs)
                s=ag["cells"][group] if track=="final" else ag["ND22"][group.split("_")[-1]]
                assert sum(all(v) for v in pairs)==s["both"]
                assert sum(sum(v) for v in pairs)==s["passed_attempts"]
        info["models"][role]=dict(cells=dict(route),api=api,ordered_queries=protocol,
                                   response_id_hashes_distinct=len(outputs))
    return info


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(encode(diagnose(parser.parse_args().root)))
