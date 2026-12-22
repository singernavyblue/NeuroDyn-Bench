"""Print allow-listed numerical totals only, for an external Stage 5 report."""
import json
import math
from pathlib import Path
import sys

from neurodyn_bench.stage2.bundle import digest

TASKS = ("ND01","ND09","ND22","ND28")
VIEWS = ("direct","active")
FAMILIES = ("H0","HP","HE")
ARMS = ("refit","wrong","always_pv","both","oracle","sign","zero","unified")
DESIGNS = ("none","random","fixed","one_shot","feedback","e_first_blind","e_first_feedback")


def pick(row, names):
    result = {}
    for key in names.split():
        v = row[key]
        if type(v) not in (int, float, bool) or not math.isfinite(v) or abs(v) > 10**7:
            raise ValueError("not a publishable aggregate")
        result[key] = v
    return result


def totals(directory):
    def read(name):
        return json.loads((directory/name).read_text())

    summary = read("summary.json")
    check = read("recount.json")
    if not check["verified"] or digest(summary) != check["summary"]:
        raise ValueError("unverified release")
    output = dict(review=pick(check, "verified certification_passed forward_regraded "
                              "inverse_ledgers control_ledgers paired_witness_sets"))
    for task in TASKS:
        t = summary["templates"][task]
        def verified(name):
            x = read(task+"/"+name)
            if digest(x) != t["records"][name]:
                raise ValueError("aggregate mismatch")
            return x
        c = verified("control_experiments.json")
        a = verified("identifiability_audit.json")
        record = verified("certification_record.yaml")
        item = output[task] = dict(gates=pick(t["gates"], "A B C D E"), **pick(t, "passed"))
        item["difficulty"] = ("ungraded","D1","D2","D3").index(t["difficulty"])
        fields = "distinct_inputs metadata_patterns pair_exchanges passed"
        if task in TASKS[:2]:
            names = ("tier1","tier2","tier3") + (
                ("sign","swap","units","euler") if task == "ND01" else ("confused",))
            item.update(pick(c, "systems attempted tier3_repeat_identical max_crosscheck_hz ledger_ok"))
            item["metadata"] = pick(c["metadata_checks"], fields)
            item["methods"] = {k:pick(c["methods"][k]["both" if k.startswith("tier") else "either"],
                                      "k n lower95 upper95") for k in names}
            item["family"] = {h:pick(c["tier3_by_structure"][h],"k n") for h in FAMILIES}
            if task == "ND09":
                item["alternatives"] = {k:pick(c["method_comparison"][k]["accepted"], "k n")
                                        for k in ("bisection","grid","analytic","continuation")}
            else:
                item["swap"] = {k:pick(c["swap_by_tau"][k], "k n") for k in ("equal","unequal")}
            continue
        audit = item["audit"] = pick(a,"n_systems n_pairs n_failed_systems n_failed_pairs")
        audit.update(pick(a["all_pairs"], "pass20 reference_common20 hull_errors lp_fallbacks min_blind"))
        audit.update(pick(a["all_pairs"]["verification"], "points stress_only root_retries "
                          "strict_joint_conflict strict_block_conflict multiple_supports multiple_base_weights"))
        item["metadata"] = {v+u:pick(c["metadata"][v+u],fields)
                            for v in VIEWS for u in ("_1","_2")}
        strata = item["strata"] = {}
        for h in (("H0",) if task == "ND22" else FAMILIES):
            for view in VIEWS:
                key = h+"_"+view
                s = record["strata"][key]
                d = c["by_stratum"][key]
                cell = strata[key] = pick(s,"selected_common20 common20")
                cell["tiers"] = {k:pick(s["tiers"][k],"k n lower95 upper95")
                                 for k in ("tier1","tier2","tier3")}
                cell["wrong"] = {k:pick(s["wrong_accepts"][k],"k n upper95")
                                 for k in ("reversed_PV","tau_seconds")}
                cell["repeat"] = pick(s["repeat_identical"],"k n")
                cell["controls"] = {k:pick(d[k],"functional extend degraded rescued") for k in ARMS}
                cell["contrasts"] = {k:pick(d["contrasts"][k],"mean_improvement lower95 upper95")
                                     for k in ARMS if k != "unified"}
        if task == "ND22":
            d = c["design"]
            item["design"] = {k:pick(d["arms"][k], "functional mean_error eligible") for k in DESIGNS}
            item["differences"] = {k:pick(d[k], "mean_improvement lower95 upper95 wins ties losses")
                                   for k in ("primary","extra_data","fixed_first","fixed_vs_random","baseline_choice")}
    return output


if __name__ == "__main__":
    print(json.dumps(totals(Path(sys.argv[1])), separators=(",",":"), allow_nan=False))
