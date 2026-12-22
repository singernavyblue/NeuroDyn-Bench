"""One frozen, evaluator-only test draw. Only public.json goes to the caller."""
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

from ..stage2.bundle import digest, encode, load, no_observations, pack
from ..stage3 import pipeline, tasks
from ..stage3.pipeline import read, stamp, write
from ..stage4 import cases as systems
from ..stage5 import forward, measurement, paired, protocol, receipts


R09 = Path("docs/reports/stage5-r09")
SUMMARY = "16132dbd335f6264fd80c95f523b6b050c9807852643256e47a0c99d63f1473a"
DISAGREEMENT = "independent interval counts, interiors or endpoints disagree"
# R09 public wire digests after removing only the observation values. Even
# constant hints would pass a within-batch exchange check on a small pilot.
METADATA = {
    "ND01": "8b98784e65d1be678a554d8c54c5e3e21caeb0dcbb1b9792d0064d1eac3663e4",
    "ND09": "c7ca8733062d6c438c6cdb8726aaa4422616ea4fcc2492d25065220c9741fc5f",
    "direct": "f51a1254df5885fdad377d195ac131244e94b6f653a99108951167ee398f7a6a",
    "active": "eced9d68f80b2a558f5a13712a069305dd3c760fcb56e183f537d00a5b23f888",
}


def _release():
    summary, version = read(R09/"summary.json"), read(R09/"version.json")
    if (digest(summary) != SUMMARY or summary["version"] != digest(version)
            or version["release"] != "R09" or not summary["review"]["verified"]
            or not summary["review"]["certification_passed"]):
        raise ValueError("verified R09 release required")
    for task, row in summary["templates"].items():
        if (not row["passed"] or row["gates"] != dict.fromkeys("ABCDE", True)
                or any(digest(read(R09/task/k)) != v for k, v in row["files"].items())):
            raise ValueError("R09 gate or record mismatch")
    return summary, version


def _history(evidence, summary, version):
    prior, previous = protocol.history(evidence)
    batch = evidence/"stage5"/version["git"][:7]
    release = batch/"cert"/"release"
    manifest = read(batch/"manifest.json")
    cfg = manifest["configuration"]
    calibration, errors = [read(batch/"dev"/k) for k in ("seeds.json", "errors.json")]
    streams = read(batch/"cert"/"private"/"streams.json")
    draw, result, receipt = [read(release/k) for k in ("draw.json", "summary.json", "recount.json")]
    if (any(cfg[k] != version[k] for k in ("git", "tree", "lock", "cards"))
            or cfg["tier3"] != version["solver"] or cfg["image"] != version["environment"]["image"]
            or manifest["previous"] != previous or read(release/"manifest.json") != manifest
            or manifest["calibration_hash"] != digest([calibration, errors])
            or len(calibration) != len(set(calibration)) or len(calibration) != version["plan"]["calibration"]
            or prior.intersection(calibration) or draw["streams"] != digest(streams)
            or not draw["freeze"] == digest(manifest) == result["manifest"]
            or result["draw"] != digest(draw) or not result["passed"]
            or receipt["summary"] != digest(result)
            or any(receipt[k] != v for k, v in summary["review"].items())):
        raise ValueError("R09 archive mismatch")
    prior.update(calibration)
    protocol.validate(streams, prior)  # Includes the unused ND09 reserve and design randomization.
    for group in streams.values():
        prior.update(group)
    return prior, dict(previous=previous, R09=digest(receipt), distinct=len(prior))


def _configuration(root):
    summary, version = _release()
    cfg = pipeline.snapshot()  # Clean HEAD, locked image, single-threaded runtime.
    cfg.pop("plan")
    for name in ("ND22", "ND28"):
        cfg["cards"][name] = digest(Path(f"docs/task_cards/{name}.md").read_text())
        cfg["tier3"][name] = digest(measurement.source())
    if (cfg["cards"] != version["cards"] or cfg["tier3"] != version["solver"]
            or cfg["lock"] != version["lock"] or cfg["git"] == version["git"]
            or any(cfg[k] != version["environment"][k] for k in ("image", "python", "numpy", "scipy"))):
        raise ValueError("Stage 6 requires the frozen R09 cards, solvers and environment")
    cfg.update(preflight=pipeline.preflight(root, cfg), release=digest(summary))
    prior, cfg["history"] = _history(root.parent.parent, summary, version)
    return prior, cfg


def _paired(private, system, active):
    # paired.instance hard-codes cert. Start with its dev builder, add exactly
    # the same scoring instructions and pack directly into test.
    with TemporaryDirectory(dir=private) as tmp:
        files, spec = load(measurement.make_case(tmp, system, active))
    task = json.loads(files["task.yaml"])
    task["instructions"] += (
        " Scoring requires all available readings and all 20 joint values together. "
        "Block effects are diagnostic only. Exact connectivity and exact parameter "
        "recovery are not scored.")
    files["task.yaml"] = encode(task)
    return pack(private, "test", files, spec)


def _check_public(files, spec, task, view, seed, system):
    key = view if task == "paired" else task
    if digest(no_observations(files)) != METADATA[key]:
        raise ValueError("unexpected public metadata")
    if task == "ND01":
        if spec["seed"] != seed or not spec["verification"]["passed"]:
            raise ValueError("unverified trajectory")
        circuits = [t["input"]["circuit"] for t in spec["public"][::2]]
        expected = "circuit\n" + "".join(
            encode({k: c[k] for k in ("W", "rest", "tau_ms")}) + "\n" for c in circuits)
    elif task == "ND09":
        scan = spec["public"][0]["input"]["scan"]
        forward._check_scan(seed, spec["structure"], scan)
        if not spec["audit"]["accepted"]:
            raise ValueError("unverified scan")
        expected = "name\tjson\nscan\t" + encode(scan) + "\n"
    else:
        receipts._check_inputs(files, spec, system, view == "active")
        keys = ("base",) if view == "active" else ("base", *systems.DIRECT)
        data = dict(rest=system["rest"], readings={k: system["readings"][k] for k in keys})
        expected = "system_json\n" + encode(data) + "\n"
    if files["observables.tsv"] != expected:
        raise ValueError("unexpected public observation fields")


def _generate(private, streams, n):
    public, index, rejected = {}, {}, {}

    def keep(path, task, i, view="direct", system=None):
        files, spec = load(path)
        _check_public(files, spec, task, view, streams[task][i], system)
        token = secrets.token_hex(16)
        if token in public or files in public.values():
            raise ValueError("duplicate test identity or public input")
        public[token] = files
        index[token] = dict(case=path.name, task=task, position=i, view=view, system=system,
                            structure=spec["structure"], identity=digest([path.name, files, spec]))

    for task in tasks.TEMPLATES:
        retained = 0
        for i, seed in enumerate(streams[task]):
            path, excluded = tasks.generate((private, "test", task, seed))
            if excluded is not None:
                if (task != "ND09" or path is not None or excluded["audit"]["accepted"] is not False
                        or excluded["audit"]["reason"] != DISAGREEMENT or len(rejected) >= 20):
                    raise ValueError("unregistered exclusion or exhausted ND09 reserve")
                forward._check_scan(seed, excluded["structure"], excluded["scan"])
                rejected[str(i)] = excluded
                continue
            keep(path, task, i)
            retained += 1
            if retained == n:
                break
        if retained != n:
            raise ValueError("incomplete test stream")
    for i, seed in enumerate(streams["paired"]):
        system = measurement.fine_system(systems.generate(seed, systems.STRUCTURES[i % 3]))
        for view in paired.VIEWS:
            keep(_paired(private, system, view == "active"), "paired", i, view, system)
    counts = dict(n_per_stratum=n, independent_systems=5*n, templates=len(index),
                  nd09_quarantined=len(rejected))
    return public, index, rejected, counts


def create(root: Path, n: int, registration: dict) -> dict:
    """Commit the plan before drawing. Even a failed generation consumes the slot."""
    root = root.resolve(strict=True)
    if (root.parent.name != "stage6" or root.is_relative_to(Path.cwd())
            or type(n) is not int or not 1 <= n <= 5 or not isinstance(registration, dict)
            or not registration or not __debug__):
        raise ValueError("expected a registered private Stage 6 batch with 1..5 per stratum")
    if any((root/k).exists() for k in ("test", "public.json", "summary.json", "private")):
        raise FileExistsError("batch already in use")
    prior, cfg = _configuration(root)
    caps = dict(ND01=n, ND09=n+20, paired=3*n)
    freeze = dict(stage=6, split="test", batch=root.name, frozen_utc=stamp(), configuration=cfg,
                  registration=registration, n_per_stratum=n, stream_sizes=caps)
    private = root/"private"
    private.mkdir(mode=0o700)
    write(private/"freeze.json", freeze)
    streams = {k: [secrets.randbits(128) for _ in range(size)] for k, size in caps.items()}
    write(private/"streams.json", streams)
    flat = [seed for group in streams.values() for seed in group]
    if len(set(flat)) != len(flat) or prior.intersection(flat):
        raise ValueError("overlapping streams")
    write(private/"draw.json", dict(utc=stamp(), freeze=digest(freeze), streams=digest(streams)))
    public, index, rejected, counts = _generate(private, streams, n)
    if _configuration(root)[1] != cfg:
        raise ValueError("configuration changed during generation")
    write(private/"index.json", index)
    write(private/"quarantine.json", rejected)
    write(private/"seal.json", dict(draw=digest(read(private/"draw.json")), index=digest(index),
          quarantine=digest(rejected), public=digest(public), counts=digest(counts)))
    write(root/"summary.json", counts)
    write(root/"public.json", public)  # Sorted random IDs obscure stream, family and view order.
    return counts


def _index(root):
    private = root/"private"
    index, seal = read(private/"index.json"), read(private/"seal.json")
    if digest(index) != seal["index"]:
        raise ValueError("template index changed")
    return index


def _load_template(path, row):
    if (path.is_symlink() or (path/"private").is_symlink()
            or {p.name for p in (path/"private").iterdir()} != {"manifest.json", "ground_truth.yaml"}):
        raise ValueError("expected an unused template")
    files, spec = load(path)
    if digest([path.name, files, spec]) != row["identity"]:
        raise ValueError("template changed")
    return files, spec


def cases(root: Path) -> dict:
    """Reopen the matched evaluator index after verifying the complete draw."""
    root = root.resolve(strict=True)
    private = root/"private"
    freeze, draw, seal = [read(private/k) for k in ("freeze.json", "draw.json", "seal.json")]
    public, index = read(root/"public.json"), _index(root)
    if (freeze["batch"] != root.name
            or freeze["configuration"]["preflight"] != digest(read(root/"preflight.json"))
            or draw["freeze"] != digest(freeze) or draw["streams"] != digest(read(private/"streams.json"))
            or seal["draw"] != digest(draw) or seal["quarantine"] != digest(read(private/"quarantine.json"))
            or seal["counts"] != digest(read(root/"summary.json")) or seal["public"] != digest(public)
            or index.keys() != public.keys() or len(index) != 8*freeze["n_per_stratum"]
            or {p.name for p in (private/"test").iterdir()} != {r["case"] for r in index.values()}):
        raise ValueError("test commitment mismatch")
    out = {}
    for token, row in index.items():
        path = private/"test"/row["case"]
        if _load_template(path, row)[0] != public[token]:
            raise ValueError("unmatched public packet")
        out[token] = dict(path=path, **{k: row[k] for k in ("system", "task", "view", "structure")})
    return out


def clone(template_path: Path, dest: Path) -> Path:
    """One new runtime and ledger identity for each model attempt."""
    path = template_path
    if (path.parent.name != "test" or path.parent.parent.name != "private"
            or (dest/"test").resolve().is_relative_to(path.parent.resolve())):
        raise ValueError("expected a separate Stage 6 template")
    index = _index(path.parents[2])
    row, = [r for r in index.values() if r["case"] == path.name]
    return pack(dest, "test", *_load_template(path, row))
