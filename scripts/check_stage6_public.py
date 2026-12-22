"""Recompute public Stage 6 denominators, limits and reported intervals without test items."""
import argparse
from pathlib import Path
import math

from scipy.stats import binomtest
from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage3.pipeline import read
from neurodyn_bench.stage6 import stats, study


def verify(root):
    if not __debug__:
        raise RuntimeError("assertions required")
    summary=read(root/"release.json")
    extra=read(root/"audit.json")
    supp=read(root/"nd01.json")
    errors=read(root/"failures.json")
    assert errors["verified_summary"]==digest(summary)
    assert supp["plan"]["answers"]==extra["answer_commitment"]
    assert supp["plan"]["image"]==extra["image"] and supp["plan"]["case_budget"]==30
    assert sum(supp["original_completed_calls"].values())==60
    assert sum(errors["exploratory_C_execution_diagnostics"].values())==errors["n"]==summary["models"]["C"]["failures"]["execution"]
    assert extra["verified"]==dict(verified=True,count=240,summary=digest(summary))
    assert extra["summary"]==digest(summary)
    assert summary["registration"]==study.registration()
    assert summary["n_per_stratum"]==5 and summary["independent_systems"]==25
    assert summary["attempts"]==240 and summary["test"]["templates"]==40
    assert set(summary["models"])==set(extra["models"])==set(study.MODELS)
    total=0
    tokens=0
    for model,x in summary["models"].items():
        a=extra["models"][model]
        cells=x["cells"]
        s=supp["models"][model]
        assert s["attempts"]==10 and 0<=s["passed"]<=s["stable"]<=10
        assert 0<=s["both"]<=5 and 2*s["both"]<=s["passed"]<=5+s["both"]
        assert a["cells"]["ND01"]["wall_replay_timeouts"]==2*a["cells"]["ND01"]["replay_TimeoutError"]
        assert sum(v for k,v in a["api"].items() if k.startswith("http_"))==x["usage"]["calls"]
        assert sum(v for k,v in a["api"].items() if k.endswith("_matching"))==a["api"]["http_200"]
        assert set(cells)==set(stats.CELLS)
        assert set(x["ND22"])=={"active","direct"}
        assert x["attempts"]==80==x["graded_attempts"]+sum(x["failures"].values())
        for k in ("attempts","passed_attempts","graded_attempts"):
            assert sum(v[k] for v in cells.values())==x[k]
        for k in stats.USAGE:
            assert sum(v["usage"][k] for v in cells.values())==x["usage"][k]
        for cell in [*cells.values(),*x["ND22"].values()]:
            assert cell["attempts"]==10==cell["graded_attempts"]+sum(cell["failures"].values())
            assert cell["n"]==5
            assert cell["passed_attempts"]==cell["first"]+cell["second"]==2*cell["both"]+cell["discordant"]
            assert 0<=cell["both"]<=min(cell["first"],cell["second"])<=5
            assert cell["both"]+cell["discordant"]<=5
            ci=binomtest(cell["both"],5).proportion_ci(.95,method="exact")
            assert all(math.isclose(v,w,abs_tol=1e-10) for v,w in zip(ci,cell["ci95"]))
        for name,v in cells.items():
            assert a["cells"][name]["n"]==10 and a["cells"][name]["passed"]==v["passed_attempts"]
        for view,orig in x["ND22"].items():
            final=cells["ND28_H0_"+view]
            assert orig["usage"]==final["usage"] and orig["failures"]==final["failures"]
        for name,c in x["view_differences"].items():
            direct,active=[(x["ND22"][v] if name=="ND22" else cells[name+"_"+v])["both"]
                           for v in ("direct","active")]
            assert active-direct==c["active_only"]-c["direct_only"]
            assert math.isclose(c["delta"],(active-direct)/5)
        actions=x["actions"]
        assert actions["attempts"]==60==actions["keep_original"]+actions["extend_model"]+actions["undeclared"]
        assert sum(v["passed_attempts"] for k,v in cells.items() if k.startswith("ND28"))==(
            actions["original_passed"]+actions["rescued"]-actions["regressed"])
        b=x["buying"]
        assert b["zero"]+b["one"]+b["two"]==30==sum(a["ordered_queries"].values())
        assert b["two"]==sum(b["pairs"].values())
        assert x["usage"]["units"]==sum(b["probes"].values())==b["one"]+2*b["two"]
        assert x["usage"]["calls"]==80+x["usage"]["units"]<=140
        assert sum(a["api"].get(k+"_sent",0) for k in study.CAP)==x["usage"]["calls"]
        assert sum(a["api"].get(k+"_tokens",0) for k in study.CAP)==x["usage"]["output_tokens"]
        total+=x["usage"]["calls"]
        tokens+=x["usage"]["output_tokens"]
        print(model,x["passed_attempts"],"/ 80, both",sum(v["both"] for v in cells.values()),
              "/ 40, requests",x["usage"]["calls"])
    assert total<=study.MAX_CALLS
    print("Verified public counts and intervals",total,"calls",tokens,"reported output tokens")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("docs/reports/stage6-r10"))
    verify(parser.parse_args().root)
