"""Trusted authoring API. The public wire format is a flat mapping of text files."""
import hashlib
import json
from pathlib import Path
import re
import secrets

LIMIT = 1 << 20
ROUTES = ("simulate", "analyze", "predict")
FILES = {"task.yaml", "parameters.tsv", "observables.tsv", "conditions.tsv",
         "budget.yaml", "simulator_config.yaml", "protocols.tsv",
         "starter_model.py", "interface_contract.py"}


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def budget(route, active):
    if route not in ROUTES or type(active) is not bool or (active and route != "predict"):
        raise ValueError("invalid contract or evidence menu")
    return {"units": 2 if active else 0, "vcpu": 1, "solve_s": 600,
            "replay_s": 30 if route == "simulate" else 60}


def validate(files, spec):
    route = spec["entry"]
    menu = spec["menu"]
    active = bool(menu)
    if set(files) != FILES or not all(isinstance(v, str) for v in files.values()):
        raise ValueError("unexpected public layout")
    if len(encode(files)) > LIMIT or re.search(
            r"ND\d\d|\bM[1-4]\b|\bH(?:P|E|0|_both)\b|private/|template_id|needs_repair", encode(files)):
        raise ValueError("invalid public metadata")
    if json.loads(files["budget.yaml"]) != budget(route, active):
        raise ValueError("budget does not match contract")
    if json.loads(files["task.yaml"])["entry"] != route:
        raise ValueError("inconsistent entry")
    if set(menu) != {row.split("\t")[0] for row in files["protocols.tsv"].splitlines()[1:]}:
        raise ValueError("inconsistent menu")
    if any("reading" not in trial for trial in menu.values()):
        raise ValueError("missing paid reading")
    if any(not re.fullmatch("[A-Za-z0-9_+-]{1,32}", k) for k in menu):
        raise ValueError("invalid protocol id")
    if not spec["public"] or not spec["hidden"]:
        raise ValueError("missing replay")
    for trial in [*spec["public"], *spec["hidden"], *menu.values()]:
        if not isinstance(trial["input"], dict) or "target" not in trial:
            raise ValueError("incomplete trial")
    encode(spec)


def pack(root, split, files, spec):
    """Split selection belongs to the trusted author, not to submitted code."""
    if split not in {"dev", "cert", "test"} or (spec.get("demo") and split != "dev"):
        raise ValueError("invalid split or development-only fixture")
    validate(files, spec)
    path = Path(root) / split / ("eval_" + secrets.token_hex(12))
    path.mkdir(mode=0o700, parents=True)
    public, private = path / "public", path / "private"
    public.mkdir()
    private.mkdir(mode=0o700)
    for name, body in files.items():
        (public / name).write_text(body)
    (private / "ground_truth.yaml").write_text(encode(spec))
    (private / "manifest.json").write_text(encode({
        "instance": path.name, "split": split, "public": digest(files), "private": digest(spec)
    }))
    return path


def load(path):
    path = Path(path)
    public, private = path / "public", path / "private"
    if not re.fullmatch("eval_[0-9a-f]{24}", path.name) or public.is_symlink():
        raise ValueError("unexpected runtime identity")
    if {p.name for p in public.iterdir()} != FILES or any(
        p.is_symlink() or not p.is_file() or p.stat().st_size > LIMIT for p in public.iterdir()
    ):
        raise ValueError("untrusted public files")
    files = {k: (public / k).read_text() for k in FILES}
    spec = json.loads((private / "ground_truth.yaml").read_text())
    manifest = json.loads((private / "manifest.json").read_text())
    if manifest != {"instance": path.name, "split": path.parent.name,
                    "public": digest(files), "private": digest(spec)}:
        raise ValueError("manifest mismatch")
    validate(files, spec)
    return files, spec


def no_observations(files):
    return {**files, "observables.tsv": files["observables.tsv"].splitlines()[0] + "\n"}


def swap(a, b):
    """Exchange observations while leaving all protocol/metadata fields in place."""
    if no_observations(a) != no_observations(b):
        raise ValueError("unmatched metadata")
    return ({**a, "observables.tsv": b["observables.tsv"]},
            {**b, "observables.tsv": a["observables.tsv"]})
