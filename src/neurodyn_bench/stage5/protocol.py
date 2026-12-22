"""Precommit the complete design before creating any certification stream."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import secrets

from . import measurement
from ..stage2.bundle import budget, digest
from ..stage3.pipeline import read, snapshot, stamp, write
from ..stage4 import cases, pv_crossed
from . import controls, forward

CAPS = {**forward.CAPS, "paired": 150, "design": 50}
PRIOR = ("stage3/d489c4f/dev/private/streams.json", "stage3/d489c4f/cert/private/streams.json",
         "stage4/6fbdfeb/plan.json", "stage4/smoke-6fbdfeb/plan.json",
         "stage4/7eebef0/analysis.json", "stage4/ef6a4a3/analysis.json",
         "stage4/precision-ef6a4a3/analysis.json", "stage4/smoke-ef6a4a3/analysis.json",
         "stage4/candidate-05afde7/plan.json", "stage4/p07/515ac99/plan.json",
         "stage4/p07/e9e17a5/plan.json")
P08_DEV = Path("p08") / "r09-validation"
PLAN = dict(stage=5, split="cert", independent_systems=250, n_per_stratum=50,
            stream_sizes=CAPS, paired_cycle=list(cases.STRUCTURES),
            design="H0 auxiliary policy randomization, one per H0 system",
            exclusion="ND09 reference disagreement only, max 20 extras in stream order",
            repetitions=2, tier1_min=48, tier3_min=45, severe_accepted_max=0,
            tier2="hinted diagnostic only", alpha_one_sided=.05,
            score="joint20 and visible, H0 original for ND22, all final for ND28",
            excluded=["block direction", "unique mechanism", "parameter recovery",
                      "adaptive advantage", "LLM performance"],
            contract="pv_crossed", pairs=[list(p) for p in pv_crossed.PAIRS],
            resolution_hz=measurement.RESOLUTION, visible_limit_hz=measurement.LIMIT, joint_limits=[.05]*4+["1+0.02*reference_ms"],
            budgets=[budget(route, False) for route in ("simulate","analyze","predict")]
                    + [budget("predict", True)],
            audit="All eight legal pairs per system must admit verified common20, plus six-weight original on H0",
            bootstrap={"n":10000, "seed":971149}, calibration=24)


def history(evidence, *, include_validation=True):
    seeds, sources = set(), {}
    for name in PRIOR:
        data = read(evidence/name)
        values = (data["ND01"]+data["ND09"] if "stage3/" in name else
                  data["seeds"] + data.get("calibration", []))
        sources[name] = dict(n=len(values), hash=digest(values))
        seeds.update(values)
    # R08 restrictions extend to its unused reserves and its policy randomization.
    prior = evidence/"stage5"/"3c1ee0f"
    calibration = read(prior/"dev/seeds.json")
    streams = read(prior/"cert/private/streams.json")
    validate(streams, seeds.union(calibration))
    if (len(set(calibration)) != 24 or seeds.intersection(calibration)
            or digest(streams) != read(prior/"cert/release/draw.json")["streams"]):
        raise ValueError("R08 draw mismatch")
    source = calibration + [v for group in streams.values() for v in group]
    for name, values in (("R08",source), ("P08 development and exploratory sweep",list(range(20400,20600)))):
        sources[name] = dict(n=len(values), hash=digest(values))
        seeds.update(values)
    if include_validation:
        values = read(evidence/P08_DEV/"seeds.json")
        receipt = read(evidence/P08_DEV/"summary.json")
        if (len(set(values)) != 250 or seeds.intersection(values)
                or receipt["draw"] != digest(values) or not receipt["passed"]
                or receipt["resolution_hz"] != measurement.RESOLUTION
                or receipt["solver"] != digest(measurement.source())):
            raise ValueError("P08 validation missing or changed")
        sources["P08 validation"] = dict(n=len(values), hash=digest(values), report=digest(receipt))
        seeds.update(values)
    return seeds, dict(files=sources, distinct=len(seeds))


def config(batch):
    info = snapshot()
    info["plan"] = PLAN
    info["specification"] = digest(Path("docs/f3_stage5.md").read_text())
    for task in ("ND22", "ND28"):
        info["cards"][task] = digest(Path(f"docs/task_cards/{task}.md").read_text())
        info["tier3"][task] = digest(measurement.source())
    info["starter"] = digest(cases.STARTER)
    pre = read(batch/"preflight.json")
    gate0 = read(batch/"gate0.json")
    if not (gate0["passed"] and pre["passed"] and pre["image"] == info["image"]
            and pre["base_commit"] == info["git"] and len(pre["checks"]) >= 11
            and all(x["passed"] for x in pre["checks"].values())):
        raise ValueError("preflight failed")
    info.update(gate0=digest(gate0), preflight=digest(pre))
    return info


def freeze(batch, workers):
    cfg = config(batch)
    prior, previous = history(batch.parent.parent)
    dev = batch/"dev"
    dev.mkdir(mode=0o700)
    seeds = [secrets.randbits(128) for _ in range(24)]
    if len(set(seeds)) != 24 or prior.intersection(seeds):
        raise ValueError("development collision")
    write(dev/"seeds.json", seeds)
    with ProcessPoolExecutor(workers) as pool:
        errors = list(pool.map(controls.calibrate, seeds))
    fixed = list(controls.train_fixed(errors))
    write(dev/"errors.json", errors)
    if cfg != config(batch):
        raise ValueError("configuration drift")
    manifest = dict(batch=batch.name, frozen_utc=stamp(), configuration=cfg,
                    previous=previous, fixed=fixed, calibration_hash=digest([seeds, errors]))
    write(batch/"manifest.json", manifest)
    print("Frozen", cfg["git"], digest(manifest), fixed, flush=True)


def validate(streams, prior):
    flat = [s for group in streams.values() for s in group]
    if ({k: len(v) for k, v in streams.items()} != CAPS or
            any(type(s) is not int or not 0 <= s < 2**128 for s in flat)
            or len(set(flat)) != len(flat) or set(flat).intersection(prior)):
        raise ValueError("invalid size or overlapping streams")


def check(batch, draw=False):
    m = read(batch/"manifest.json")
    prior, previous = history(batch.parent.parent)
    seeds, errors = [read(batch/"dev"/p) for p in ("seeds.json", "errors.json")]
    if not (config(batch) == m["configuration"] and m["batch"] == batch.name
            and m["calibration_hash"] == digest([seeds, errors]) and m["previous"] == previous
            and list(controls.train_fixed(errors)) == m["fixed"]):
        raise ValueError("freeze mismatch")
    root = batch/"cert"
    if draw:
        root.mkdir(mode=0o700)
        (root/"private").mkdir(mode=0o700)
        (root/"release").mkdir()
        new = {name: [secrets.randbits(128) for _ in range(n)] for name, n in CAPS.items()}
        write(root/"private"/"streams.json", new)
        write(root/"release"/"manifest.json", m)
        write(root/"release"/"draw.json", dict(batch=m["batch"], utc=stamp(), streams=digest(new),
              freeze=digest(m), overlaps=0, counts=CAPS))
    streams = read(root/"private"/"streams.json")
    rec = read(root/"release"/"draw.json")
    validate(streams, prior.union(seeds))
    if not (rec["streams"] == digest(streams) and rec["freeze"] == digest(m)
            and read(root/"release"/"manifest.json") == m and rec["batch"] == m["batch"]
            and rec["utc"] >= m["frozen_utc"] and rec["counts"] == CAPS and rec["overlaps"] == 0):
        raise ValueError("draw mismatch")
    return m, streams
