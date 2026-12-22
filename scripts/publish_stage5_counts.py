"""Materialize an aggregate-only Stage 5 release from stage5_public_counts.py on stdin."""
import argparse
from datetime import date
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage3.pipeline import write
from neurodyn_bench.stage3.tasks import public_source
from neurodyn_bench.stage5 import measurement
from neurodyn_bench.stage5.protocol import PLAN
from stage5_public_counts import ARMS, DESIGNS, FAMILIES, TASKS, VIEWS

SCOPE = dict(ND01="transient simulation", ND09="interval localization",
             ND22="H0 original 20 joint predictions and readings",
             ND28="final 20 joint predictions and readings")
LEVELS = ("ungraded", "D1", "D2", "D3")


def schema():
    """Exhaustive allowlist. Unknown fields may contain private values, even if numeric."""
    def fields(names):
        return dict.fromkeys(names.split())

    out = {"review": fields("verified certification_passed forward_regraded inverse_ledgers "
                            "control_ledgers paired_witness_sets")}
    meta = fields("distinct_inputs metadata_patterns pair_exchanges passed")
    interval = fields("k n lower95 upper95")
    tiers = dict.fromkeys(("tier1","tier2","tier3"), interval)
    for key in TASKS:
        row = out[key] = dict(gates=fields("A B C D E"), passed=None, difficulty=None)
        if key in TASKS[:2]:
            row.update(fields("systems attempted tier3_repeat_identical max_crosscheck_hz ledger_ok"))
            errors = ("sign","swap","units","euler") if key == "ND01" else ("confused",)
            row.update(metadata=meta, methods={**tiers, **dict.fromkeys(errors, interval)},
                       family=dict.fromkeys(FAMILIES, fields("k n")))
            if key == "ND01":
                row["swap"] = dict.fromkeys(("equal","unequal"), fields("k n"))
            else:
                row["alternatives"] = dict.fromkeys(("bisection","grid","analytic","continuation"),
                                                    fields("k n"))
            continue
        row["audit"] = fields("n_systems n_pairs n_failed_systems n_failed_pairs pass20 "
                              "reference_common20 hull_errors lp_fallbacks min_blind points "
                              "stress_only root_retries strict_joint_conflict strict_block_conflict "
                              "multiple_supports multiple_base_weights")
        row["metadata"] = {v+r:meta for v in VIEWS for r in ("_1","_2")}
        cell = dict(tiers=tiers, selected_common20=None, common20=None, repeat=fields("k n"),
                    wrong=dict.fromkeys(("reversed_PV","tau_seconds"), fields("k n upper95")),
                    controls=dict.fromkeys(ARMS, fields("functional extend degraded rescued")),
                    contrasts={k:fields("mean_improvement lower95 upper95") for k in ARMS if k != "unified"})
        groups = ("H0",) if key == "ND22" else FAMILIES
        row["strata"] = {h+"_"+v:cell for h in groups for v in VIEWS}
        if key == "ND22":
            row["design"] = dict.fromkeys(DESIGNS, fields("functional mean_error eligible"))
            row["differences"] = dict.fromkeys(
                ("primary","extra_data","fixed_first","fixed_vs_random","baseline_choice"),
                fields("mean_improvement lower95 upper95 wins ties losses"))
    return out


def validate(data):
    def visit(value, spec, key):
        if spec is not None:
            if not isinstance(value, dict) or value.keys() != spec.keys():
                raise ValueError("unexpected or missing aggregate fields")
            for k in spec:
                visit(value[k], spec[k], k)
        elif key in ("passed","verified","certification_passed", *"ABCDE"):
            if type(value) is not bool:
                raise ValueError("expected a verification flag")
        elif key in ("max_crosscheck_hz","lower95","upper95","mean_improvement","mean_error"):
            if type(value) not in (int,float) or not abs(value) <= 10**7 or not math.isfinite(value):
                raise ValueError("invalid aggregate metric")
        elif type(value) is not int or not 0 <= value <= 10**7:
            raise ValueError("invalid aggregate count")
    visit(data, schema(), "")
    review = data["review"]
    if not review["verified"] or review["certification_passed"] != all(data[t]["passed"] for t in TASKS):
        raise ValueError("inconsistent verification")
    for task in TASKS:
        r = data[task]
        if r["difficulty"] >= len(LEVELS) or r["passed"] != all(r["gates"].values()):
            raise ValueError("inconsistent gate status")
        if "audit" in r:
            a = r["audit"]
            if (a["n_pairs"] != a["pass20"] + a["n_failed_pairs"]
                    or (a["n_failed_pairs"] == 0) != r["gates"]["D"]):
                raise ValueError("inconsistent audit")


def version(args):
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], text=True)
    if not re.fullmatch(r"[a-f0-9]{7,40}", args.git):
        raise ValueError("expected frozen commit")
    rev = git("rev-parse", "--verify", args.git+"^{commit}").strip()
    if git("diff", "--name-only", rev, "--", "src/neurodyn_bench", "uv.lock"):
        raise ValueError("live solver or plan differs from frozen source")
    if not (re.fullmatch(r"sha256:[a-f0-9]{64}", args.image)
            and re.fullmatch(r"R[0-9]{2,3}", args.release)
            and re.fullmatch(r"(?:\.\./)*[\w./-]+\.md", args.trace)
            and all(re.fullmatch(r"\d+\.\d+\.\d+", v) for v in (args.python,args.numpy,args.scipy))):
        raise ValueError("invalid public version arguments")
    day = date.fromisoformat(args.date or git("show", "-s", "--format=%cs", rev).strip())
    plan = {k:v for k,v in PLAN.items() if k not in ("stream_sizes","bootstrap")}
    return dict(release=args.release, date=day.isoformat(), git=rev,
                tree=git("rev-parse", rev+"^{tree}").strip(), plan=plan,
                environment=dict(host="Linux", image=args.image, python=args.python,
                                 numpy=args.numpy, scipy=args.scipy, threads_per_worker=1),
                cards={k:digest(git("show", rev+":docs/task_cards/"+k+".md")) for k in TASKS},
                lock=digest(git("show", rev+":uv.lock")),
                solver={k:digest(public_source(k) if k in TASKS[:2] else measurement.source())
                        for k in TASKS},
                scope="Public protocol and frozen source digests only.")


def publish(root, data, info, trace):
    validate(data)
    root.mkdir(parents=True, exist_ok=False)
    write(root/"version.json", info)
    summary = dict(review=data["review"], release=info["release"], templates={},
                   version=digest(info), scope="Verified aggregate counts only.")
    for name in TASKS:
        c = data[name].copy()
        rec = dict(template=name, version="../version.json", trace=trace,
                   release=info["release"], status="public aggregate", scope=SCOPE[name],
                   gates=c.pop("gates"), passed=c.pop("passed"), difficulty=LEVELS[c.pop("difficulty")],
                   independent=PLAN["n_per_stratum"]*(3 if name == "ND28" else 1),
                   repetitions=PLAN["repetitions"], exclusions=PLAN["excluded"],
                   intervals="exact one-sided 95 percent binomial limits",
                   unit="one system, two passing repeats, reject severe errors accepted on either",
                   controls="control_experiments.json", audit="identifiability_audit.json")
        a = c.pop("audit", {}).copy()
        def status(k):
            return "counterexample_found" if a.get(k) else "insufficient_evidence"
        a.update(template=name, scope="finite search or paired numerical verification only",
                 mechanism=status("multiple_supports"), parameters=status("multiple_base_weights"),
                 prediction="no_conflict_under_search" if rec["gates"]["D"] else status("strict_joint_conflict"))
        if name in TASKS[:2]:
            a["max_crosscheck_hz"] = c.pop("max_crosscheck_hz")
            for k in ("attempted","systems","tier3_repeat_identical","methods"):
                rec[k] = c.pop(k)
        else:
            rows = c.pop("strata")
            rec["strata"] = {}
            c["strata"] = {}
            for k, row in rows.items():
                values = row.copy()
                c["strata"][k] = {field:values.pop(field) for field in ("controls","contrasts")}
                rec["strata"][k] = values
            c["contrasts"] = "Unified minus arm. Descriptive paired bootstrap one-sided limits."
            if name == "ND22":
                a["restriction"] = "Original structure required for each of the eight legal pairs."
                c["differences_definition"] = "Baseline error minus alternative error per frozen design."
        folder = root/name
        folder.mkdir()
        files = {rec["audit"]:a, rec["controls"]:c, "certification_record.yaml":rec}
        for file, value in files.items():
            write(folder/file, value)
        summary["templates"][name] = dict(gates=rec["gates"], passed=rec["passed"],
                                         files={k:digest(v) for k,v in files.items()})
    write(root/"summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="New public report directory")
    for opt in ("git","image","python","numpy","scipy","trace"):
        p.add_argument("--"+opt, required=True)
    p.add_argument("--release", default="R09")
    p.add_argument("--date", help="YYYY-MM-DD, defaults to frozen commit date")
    args = p.parse_args()
    publish(args.root, json.load(sys.stdin), version(args), args.trace)
