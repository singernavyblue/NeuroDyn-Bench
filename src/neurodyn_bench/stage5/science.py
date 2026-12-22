"""Private Stage 5 Gate D. Only the twenty joint predictions are scored."""
from collections import Counter

import numpy as np

from . import measurement
from ..stage4 import cases, controls, inverse as inv, p07, pv_crossed

LIMIT = measurement.LIMIT
DIRECT = ",".join(sorted(cases.DIRECT))
PAIRS = tuple(",".join(sorted(pair)) for pair in pv_crossed.PAIRS)
OK = "no_conflict_under_search"
CONFLICT = "counterexample_found"
UNKNOWN = "insufficient_evidence"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(system, a):
    """Recompute retained extrema and independently replay whole candidate models."""
    keys, meta, s = a["keys"], a["search"], a["summary"]
    _require(len(keys) == 3 and keys.count("base") == 1 and
             ",".join(sorted(k for k in keys if k != "base")) in PAIRS, "illegal pair")
    truth = a["truth_id"]
    _require(truth == meta["compatible"] == s["blind_n"] and not meta["global_bound"]
             and meta["limit_hz"] == LIMIT and meta["starts_per_family"] == 8
             and set(meta["families"]) == set(inv.FAMILIES)
             and meta["hull_errors"] == s["hull_errors"], "inconsistent search")
    ids = sorted(map(int, a["witnesses"]))
    ps = np.array([inv._vector(a["witnesses"][str(i)]) for i in ids])
    lower, upper = inv.bounds("H_both")
    _require(all(0 <= i <= truth for i in ids) and np.all((ps >= lower) & (ps <= upper))
             and inv._dict(ps[ids.index(truth)]) == system["params"], "invalid witnesses")
    x = [cases.STEPS[k] for k in keys]
    y = np.asarray([system["readings"][k] for k in keys])
    rest = np.asarray(system["rest"])
    error = abs(inv.observations(rest, ps, x, n=128)-y).max(axis=(1, 2))
    v = inv.predict_targets(rest, ps, cases.JOINT)
    b = p07.block_values(rest, ps)
    _require(all(np.isfinite(z).all() for z in (v, b, error)), "nonfinite replay")
    targets, effects, ok20, ok22 = p07.ranges(v, b)
    _require(len(a["targets"]) == len(targets) == 20 and len(a["effects"]) == 2,
             "incomplete predictions")
    columns = np.column_stack((v.reshape(len(ids), 20), b, ps))
    old = a["targets"] + a["effects"] + [a["parameters"][k] for k in inv.KEYS]
    for col, row in zip(columns.T, old):
        for side, endpoint in (("low", col.min()), ("high", col.max())):
            pos = ids.index(row[side+"_id"])
            _require(abs(col[pos]-row[side]) < 1e-8 and abs(endpoint-row[side]) < 1e-8,
                     "invalid endpoint")
    for new, row in zip(targets + effects, old):
        _require(all(new.get(k) == row.get(k) for k in
                     ("step", "field", "conflict", "positive", "negative"))
                 and all(abs(new[k]-row[k]) < 1e-8 for k in ("accepted_low", "accepted_high")),
                 "invalid acceptance interval")

    # The guard selects points for DOP853. It never enlarges an admissible cell.
    strict = error <= LIMIT
    replay = {}
    examine = {ids[pos] for pos in np.flatnonzero(error > LIMIT-1e-8)}
    examine.update(a["support_ids"].values())
    for name, mask in (("common20", ok20), ("common22", ok22)):
        i = a[name+"_id"]
        _require(s[name] == (i is not None), "inconsistent common model")
        if i is not None:
            _require(i < truth and mask[ids.index(i)], "common model must be blind and feasible")
            examine.add(i)
    original = s.get("original_id")
    if original is not None:
        j = ids.index(original)
        _require(original < truth and ok20[j] and (ps[j, 6:] == 0.).all(),
                 "invalid original track witness")
        examine.add(original)
    for i in sorted(examine):
        out = controls.simulate(system, keys, a["witnesses"][str(i)])
        reads, joint, cuts = map(np.asarray, (out[:3], out[3:7], out[7]))
        _require(reads.shape == (3, 6) and joint.shape == (4, 5) and cuts.shape == (2,)
                 and all(np.isfinite(z).all() for z in (reads, joint, cuts)), "bad simulator output")
        visible_error = float(abs(reads-y).max())
        strict[ids.index(i)] = visible_error <= LIMIT
        # Independently apply each retained model's own tolerance, including tau.
        radius = np.full_like(v, .05)
        radius[..., 4] = 1 + .02*abs(v[..., 4])
        all20 = bool(np.all((joint >= v-radius) & (joint <= v+radius)))
        block = all(row["accepted_low"] <= value <= row["accepted_high"]
                    and (not row["positive"] or value > 1e-10)
                    and (not row["negative"] or value < -1e-10)
                    for row, value in zip(effects, cuts))
        replay[str(i)] = dict(public_error=visible_error, joint=all20, blocks=bool(block))

    def common(name):
        i = a[name+"_id"]
        if i is None:
            return False
        result = replay[str(i)]
        return (result["public_error"] <= LIMIT and result["joint"]
                and (name == "common20" or result["blocks"]))

    _require(strict[ids.index(truth)], "generating model failed replay")
    t, e, _, _ = p07.ranges(v[strict], b[strict])
    modes = {}
    for i, p, keep in zip(ids, ps, strict):
        if keep:
            modes.setdefault(inv._support(p), i)
    return dict(points=len(ids), rk128_outside=int((error > LIMIT).sum()),
                stress_only=int((~strict).sum()), replay=replay, independent=len(a["rechecks"]),
                root_retries=sum(r["retries"] for r in a["rechecks"].values()),
                enough=bool(np.ptp(ps[strict], axis=0).max() > 1e-7),
                multiple_base_weights=bool(np.ptp(ps[strict, :6], axis=0).max() > 1e-7),
                multiple_supports=len(modes) > 1, strict_support_ids=modes,
                strict_joint_conflict=any(r["conflict"] for r in t),
                strict_block_conflict=any(r["conflict"] for r in e),
                stress_joint_conflict=any(r["conflict"] for r in targets),
                original20=original is not None and replay[str(original)]["joint"]
                           and replay[str(original)]["public_error"] <= LIMIT,
                common20=common("common20"), common22=common("common22"))


def audit(system):
    """Audit all legal v4 evidence, including the direct pair exactly once."""
    expected = {",".join(sorted((pv, other))) for pv in ("PV+", "PV-")
                for other in ("E+", "E-", "SOM+", "SOM-")}
    _require(len(PAIRS) == 8 and set(PAIRS) == expected and DIRECT in expected, "v4 policy drift")
    result = {}
    for pair in PAIRS:
        a = p07.audit(system, pair.split(","), recheck=True, cell=measurement.CELL, original_track=system["structure"] == "H0")
        check = verify(system, a)
        s = a["summary"]
        passed = (s["status20"] == OK and s["enough"] and not s["hull_errors"]
                  and check["enough"] and check["common20"] and not check["stress_joint_conflict"]
                  and not check["strict_joint_conflict"])
        a.update(pass20=bool(passed), verification=check,
                 prediction_status=CONFLICT if check["strict_joint_conflict"] else OK if passed else UNKNOWN,
                 mechanism=CONFLICT if check["multiple_supports"] else UNKNOWN,
                 parameters_status=CONFLICT if check["multiple_base_weights"] else UNKNOWN)
        result[pair] = a
    return result


def summary(records):
    """The sampling unit is a system. Pair counts are correlated diagnostics."""
    records = list(records)
    _require(records and all(set(r) == set(PAIRS) for r in records), "missing v4 evidence")

    def counts(rows):
        result = p07.aggregate([a["summary"] for a in rows])
        result["pass20"] = sum(a["pass20"] for a in rows)
        for field in ("prediction_status", "mechanism", "parameters_status"):
            result[field] = dict(Counter(a[field] for a in rows))
        result["verification"] = {k: sum(int(a["verification"][k]) for a in rows)
                                  for k in ("points", "rk128_outside", "stress_only", "independent",
                                            "root_retries", "strict_joint_conflict", "strict_block_conflict",
                                            "original20", "common20", "common22", "multiple_supports", "multiple_base_weights")}
        return result

    pairs = [a for record in records for a in record.values()]
    by_pair = {key: counts([r[key] for r in records]) for key in PAIRS}
    failed = sum(not all(a["pass20"] for a in record.values()) for record in records)
    return dict(passed=failed == 0, n_systems=len(records), n_pairs=len(pairs),
                n_failed_systems=failed, n_failed_pairs=sum(not a["pass20"] for a in pairs),
                by_pair=by_pair, direct=by_pair[DIRECT], all_pairs=counts(pairs))
