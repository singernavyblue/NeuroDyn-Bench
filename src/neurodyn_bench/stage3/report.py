"""Aggregate over independent systems, never individual time steps or repetitions."""
from collections import Counter
from statistics import median, mean

from scipy.stats import beta

from .tasks import STRUCTURES


def rate(k, n):
    if not (0 <= k <= n and n > 0):
        raise ValueError("invalid count")
    return {"k": k, "n": n, "rate": k/n,
            "lower95": float(beta.ppf(.05, k, n-k+1)) if k else 0.,
            "upper95": float(beta.ppf(.95, k+1, n-k)) if k < n else 1.}


def describe(values):
    return {"mean": mean(values), "median": median(values), "max": max(values)}


def summary(task, rows, rejected, anonymity, isolation):
    n = len(rows)
    methods = list(rows[0]["repeats"][0])
    tier = {}
    for name in methods:
        votes = [[bool(rep[name]["passed"]) for rep in r["repeats"]] for r in rows]
        if any(len(v) != 2 for v in votes):
            raise ValueError("expected two runs per system")
        tier[name] = {
            "both": rate(sum(all(v) for v in votes), n),
            "either": rate(sum(any(v) for v in votes), n),
            "agreement": rate(sum(v[0] == v[1] for v in votes), n),
        }
    counts = {}
    for h in STRUCTURES:
        group = [r for r in rows if r["structure"] == h]
        if group:
            counts[h] = rate(sum(all(rep["tier3"]["passed"] for rep in r["repeats"])
                                 for r in group), len(group))
    errors = [name for name in methods if not name.startswith("tier")]
    controls = {"systems": n, "attempted": n+len(rejected),
                "retention": n/(n+len(rejected)), "rejections": dict(Counter(rejected)),
                "methods": tier, "tier3_by_structure": counts,
                "tier3_repeat_identical": sum(r["stable"] for r in rows),
                "replay_seconds": describe([t for r in rows for t in r["replay_seconds"]]),
                "metadata_checks": anonymity}
    if task == "ND01":
        controls["max_crosscheck_hz"] = max(r["verification"]["max_abs_hz"] for r in rows)
        controls["max_tier3_ratio"] = max(
            (a["tier3"]["worst_ratio"] for r in rows for a in r["repeats"]
             if a["tier3"].get("worst_ratio") is not None), default=None)
        controls["swap_by_tau"] = {
            key: rate(sum(all(rep["swap"]["by_tau"][key] for rep in r["repeats"])
                          for r in rows), n) for key in ("equal", "unequal")
        }
        controls["failed_criteria_first_run"] = {
            name: dict(Counter(k for r in rows for k, v in
                              r["repeats"][0][name].get("criteria", {}).items() if not v))
            for name in methods}
        controls["worst_abs_hz_by_population"] = {
            name: {pop: max((d["accuracy"]["by_population"][pop]["max_abs_hz"]
                             for r in rows for a in r["repeats"]
                             for d in a[name].get("details", [])
                             if "by_population" in d.get("accuracy", {})), default=None)
                   for pop in ("E", "PV", "SOM")} for name in methods}
        independently_checked = all(r["verification"]["passed"] for r in rows)
        equivalent = all(a["swap"]["by_tau"]["equal"] and not a["swap"]["by_tau"]["unequal"]
                         for r in rows for a in r["repeats"])
    else:
        controls["max_crosscheck_hz"] = max(r["gap"] for r in rows)
        controls["interval_count_distribution"] = {
            key: dict(Counter(str(r["counts"][key]) for r in rows))
            for key in rows[0]["counts"]}
        controls["method_comparison"] = {}
        for method in ("analytic", "continuation", "bisection", "grid"):
            v = [r["methods"][method] for r in rows]
            controls["method_comparison"][method] = {
                "accepted": rate(sum(bool(d["passed"]) for d in v), n),
                "evaluations": describe([d["evaluations"] for d in v]),
                "seconds": describe([d["seconds"] for d in v])}
        independently_checked = controls["max_crosscheck_hz"] <= .002
        equivalent = True
    gates = {
        "A": bool(anonymity["passed"]),
        "B": equivalent and all(tier[m]["either"]["k"] == 0 for m in errors),
        "C": (tier["tier1"]["both"]["rate"] >= .95 and tier["tier3"]["both"]["rate"] >= .9),
        "D": independently_checked and all(tier[m]["either"]["k"] == 0 for m in errors),
        "E": isolation and all(r["ledger_ok"] and r["stable"] for r in rows),
    }
    return {"template": task, "passed": all(gates.values()), "gates": gates, "controls": controls}
