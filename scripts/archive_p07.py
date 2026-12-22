"""Materialize per-submission private Gate D records after verification, never overwrite them."""
import argparse
from collections import Counter
import json
from pathlib import Path

from neurodyn_bench.stage2.bundle import digest, encode
from neurodyn_bench.stage4 import cases, crossed, pv_crossed
from audit_p07 import key, load_gz, read


def archive(root, audit, recount):
    plan = read(root/"plan.json")
    report = read(audit/"release/coverage.json")
    result = read(recount)
    if (digest(plan) != report["plan"] or digest(report) != result["coverage_sha256"]
            or result["contexts"] != 600 or result["repeat_pairs"] != 300):
        raise ValueError("unverified study")
    kind = plan["contract"]
    role = "v4" if kind == "pv_crossed" else "v3"
    coverage_digest = digest(report)
    counts = Counter()
    protocols, changed, joint_misses = Counter(), Counter(), Counter()
    regression = []
    checked = result["recount"]["legal"]
    total = report[kind]["n"]
    complete = checked["multiple_supports"] == checked["multiple_base_weights"] == total
    if not complete:
        raise ValueError("check mechanism and parameter witnesses per item")
    for i in range(150):
        raw = read(root/"raw"/f"{i:03}.json")
        detail = load_gz(audit/f"{i:03}.json.gz")
        if detail["system"] != raw["system"]:
            raise ValueError("unmatched archive")
        choices = detail["selected"]
        protocols[key(choices[role])] += 1
        for policy in ("v2", "v3", "v4"):
            old = detail["audits"][key(choices[policy])]["summary"]
            changed[policy] += int(old["status20"] == "counterexample_found")
        flagged = [a["summary"]["status20"] for name, a in detail["audits"].items()
                   if name in {key(p) for p in crossed.PAIRS}
                   and a["summary"]["status20"] != "no_conflict_under_search"]
        if flagged:
            allowed = [detail["audits"][key(p)]["summary"] for p in pv_crossed.PAIRS]
            regression.append({"v3_flagged": dict(Counter(flagged)),
                               "v4_all_eight_common": all(a["common20"] and a["common22"] for a in allowed),
                               "v4_controller": detail["audits"][key(choices["v4"])]["summary"]["status20"]})
        for view in ("direct", "active"):
            pair = cases.DIRECT if view == "direct" else choices[role]
            a = detail["audits"][key(pair)]
            s = a["summary"]
            if not s["reference_common20"]:
                joint_misses[view] += 1
            if not s["support_ambiguous"] or not s["enough"]:
                raise ValueError("unresolved structural witness")
            for item in raw["views"][view]:
                path = root/"dev"/item["case"]/"private"/"identifiability_audit.json"
                data = {"split": "dev", "contract": kind, "seal": item["seal"],
                        "coverage": coverage_digest, "verified": digest(result),
                        "assumptions": "positive Bos branch, bounded weights, two optional pathways",
                        "mechanism": {"status": "counterexample_found", "claim": "unique nonzero support"},
                        "parameters": {"status": "counterexample_found", "claim": "unique six base weights"},
                        "prediction": {"status": s["status20"], "all_22_status": s["status22"],
                                       "reference_common20": s["reference_common20"],
                                       "reference_common22": s["reference_common22"]},
                        "policy_screen": result["search_screen_only"],
                        "independent_certification": False,
                        "frozen_claims": ["unique_parameters", "specific_mechanism", "adaptive_advantage"],
                        "evidence": a}
                if not path.exists():
                    with path.open("x") as f:
                        f.write(encode(data))
                if read(path) != data:
                    raise ValueError("existing record mismatch")
                counts[view] += 1
    return {"dev_private_records": dict(counts), "controller_pairs": dict(protocols),
            "controller_conflicts_on_same_draws": dict(changed), "reference_outside_common20": dict(joint_misses),
            "v3_flagged_systems_replayed": regression, "coverage_sha256": digest(report),
            "recount_sha256": digest(result)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "audit", "recount"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(archive(args.root, args.audit, args.recount), sort_keys=True, indent=2))
