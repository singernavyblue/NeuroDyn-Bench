"""Local, deterministic fixtures only. No private archive, Docker or live draw."""
from copy import deepcopy
import json
import re

import pytest

from neurodyn_bench.stage2.bundle import FILES, digest, encode, load, pack
from neurodyn_bench.stage3 import nd09, pipeline, tasks
from neurodyn_bench.stage3.pipeline import read, write
from neurodyn_bench.stage5 import paired, protocol
from neurodyn_bench.stage6 import draw


@pytest.fixture
def batch(tmp_path, monkeypatch):
    root = tmp_path/"stage6"/"fixture"
    root.mkdir(parents=True)
    public, v = draw._release()
    old = tmp_path/"stage5"/v["git"][:7]
    release = old/"cert"/"release"
    for p in (old/"dev", old/"cert"/"private", release):
        p.mkdir(parents=True)
    prior = {"distinct": 1}
    monkeypatch.setattr(protocol, "history", lambda _: ({200}, prior))
    calibration = list(range(201, 225))
    seeds = iter(range(300, 620))
    streams = {k: [next(seeds) for _ in range(n)] for k, n in protocol.CAPS.items()}
    env = {k: v["environment"][k] for k in ("image", "python", "numpy", "scipy")}
    cfg = dict(git=v["git"], tree=v["tree"], cards=v["cards"], tier3=v["solver"], lock=v["lock"], **env)
    manifest = dict(configuration=cfg, previous=prior, calibration_hash=digest([calibration, []]))
    rec = dict(streams=digest(streams), freeze=digest(manifest))
    result = dict(manifest=digest(manifest), passed=True, draw=digest(rec))
    write(old/"manifest.json", manifest)
    write(old/"dev"/"seeds.json", calibration)
    write(old/"dev"/"errors.json", [])
    write(old/"cert"/"private"/"streams.json", streams)
    write(release/"manifest.json", manifest)
    write(release/"draw.json", rec)
    write(release/"summary.json", result)
    write(release/"recount.json", dict(summary=digest(result), **public["review"]))
    checks = ("ledger_contract_and_anonymity isolation timeout abnormal_exit malformed output_limit "
              "simulate_direct analyze_direct predict_direct predict_active live_overspend").split()
    write(root/"preflight.json", dict(base_commit="fixture", passed=True, image=env["image"],
          checks={key: dict(passed=True) for key in checks}))
    monkeypatch.setattr(pipeline, "snapshot", lambda: dict(deepcopy(cfg), git="fixture", plan={}))
    monkeypatch.setattr(draw.secrets, "randbits", lambda bits, seq=iter(range(3160, 3300)): next(seq))
    return root


def test_matched_draw_and_fresh_ledgers(batch, monkeypatch):
    registration = dict(models=["m1", "m2"], repeats=2)
    counts = draw.create(batch, 1, registration)
    private = batch/"private"
    assert read(private/"freeze.json")["registration"] == registration
    assert read(batch/"summary.json") == counts == dict(n_per_stratum=1, independent_systems=5,
                                                       templates=8, nd09_quarantined=0)
    assert {p.name for p in private.iterdir() if p.is_dir()} == {"test"}
    # Reopening a frozen batch must not rerun a Docker preflight.
    monkeypatch.setattr(pipeline, "snapshot", lambda: pytest.fail("unexpected snapshot"))
    rows, public = draw.cases(batch), read(batch/"public.json")
    assert rows.keys() == public.keys() and all(re.fullmatch("[a-f0-9]{32}", k) for k in rows)
    for k, row in rows.items():
        files, spec = load(row["path"])
        assert files == public[k] and set(files) == FILES
        assert not re.search(r"ND\d\d|\bH[0PE]\b|eval_|private|structure|seed|audit|target", encode(files))
        assert row["path"].parent == private/"test"
        if row["task"] != "paired":
            assert row["system"] is None and row["view"] == "direct"
        else:
            # Compare to the R09 adapter on a disposable dev pack.
            monkeypatch.setattr(paired, "pack", lambda root, split, f, s: pack(root, "dev", f, s))
            ref = paired.instance(batch/"reference", row["system"], row["view"] == "active")
            assert load(ref) == (files, spec)
    for h in ("H0", "HP", "HE"):
        pair = {r["view"]: r for r in rows.values() if r["task"] == "paired" and r["structure"] == h}
        assert pair["direct"]["system"] == pair["active"]["system"]
    source = pair["active"]["path"]
    with pytest.raises(ValueError, match="separate"):
        draw.clone(source, private)
    first = draw.clone(source, batch/"run")
    (first/"private"/"audit.sqlite").touch()
    second = draw.clone(source, batch/"run")
    assert len({source, first, second}) == 3 and load(first) == load(second) == load(source)
    assert not (second/"private"/"audit.sqlite").exists()
    with pytest.raises(FileExistsError):
        draw.create(batch, 1, registration)
    (source/"private"/"audit.sqlite").touch()
    with pytest.raises(ValueError, match="unused"):
        draw.clone(source, batch/"run")


def test_five_system_strata_without_repeat_inflation(batch):
    for n in (0, 6, True, 1.5):
        with pytest.raises(ValueError, match="per stratum"):
            draw.create(batch, n, dict(model="fixture"))
    counts = draw.create(batch, 5, dict(models=["a", "b"], repeats=2))
    assert counts["independent_systems"] == 25 and counts["templates"] == 40
    rows = list(draw.cases(batch).values())
    for task in tasks.TEMPLATES:
        assert sum(r["task"] == task for r in rows) == 5
    for h in ("H0", "HP", "HE"):
        for view in paired.VIEWS:
            assert sum((r["task"], r["structure"], r["view"]) == ("paired", h, view) for r in rows) == 5


@pytest.mark.parametrize("seed", [200, 201, 419, 619, 3160])
def test_overlap_stops_without_redraw(batch, monkeypatch, seed):
    # Earlier history, calibration, ND09 reserve, design stream, duplicate within draw.
    seq = iter([*range(3160, 3184), seed])
    monkeypatch.setattr(draw.secrets, "randbits", lambda bits: next(seq))
    with pytest.raises(ValueError, match="overlapping"):
        draw.create(batch, 1, dict(model="fixture"))
    assert (batch/"private"/"streams.json").exists() and not (batch/"public.json").exists()
    with pytest.raises(FileExistsError):
        draw.create(batch, 1, dict(model="fixture"))


def test_environment_and_archive_gate_before_drawing(batch, monkeypatch):
    good = pipeline.snapshot()
    for key, value in (("image", "bad"), ("lock", "bad"), ("git", "other"),
                       ("tier3", {"ND01": "bad"}), ("cards", {"ND09": "bad"})):
        monkeypatch.setattr(pipeline, "snapshot", lambda: {**deepcopy(good), key: value})
        with pytest.raises(ValueError):
            draw.create(batch, 1, dict(model="fixture"))
    monkeypatch.setattr(pipeline, "snapshot", lambda: deepcopy(good))
    stream = next((batch.parent.parent/"stage5").glob("*/cert/private/streams.json"))
    stream.write_text("{}")
    with pytest.raises(ValueError, match="archive"):
        draw.create(batch, 1, dict(model="fixture"))
    assert not (batch/"private").exists()


def test_only_nd09_disagreement_can_consume_reserve(batch, monkeypatch):
    real = nd09.certify
    calls = []

    def first_excluded(scan):
        calls.append(scan)
        if len(calls) == 1:
            return {}, dict(accepted=False, reason=draw.DISAGREEMENT)
        return real(scan)

    monkeypatch.setattr(nd09, "certify", first_excluded)
    counts = draw.create(batch, 1, dict(model="fixture"))
    assert counts["nd09_quarantined"] == 1 and len(calls) == 2
    assert read(batch/"private"/"quarantine.json")["0"]["scan"] == calls[0]
    row, = [r for r in draw.cases(batch).values() if r["task"] == "ND09"]
    assert load(row["path"])[1]["public"][0]["input"]["scan"] == calls[1]


@pytest.mark.parametrize("reason,n", [(draw.DISAGREEMENT, 21), ("static K consistency failed", 1)])
def test_exclusion_stop(batch, monkeypatch, reason, n):
    calls = []

    def reject(scan):
        calls.append(scan)
        return {}, dict(accepted=False, reason=reason)

    monkeypatch.setattr(nd09, "certify", reject)
    with pytest.raises(ValueError, match="exclusion"):
        draw.create(batch, 1, dict(model="fixture"))
    assert len(calls) == n and not (batch/"public.json").exists()


@pytest.mark.parametrize("name", ["observables.tsv", "interface_contract.py"])
def test_injected_public_hints_are_not_exported(batch, monkeypatch, name):
    generate = tasks.generate

    def leak(job):
        path, _ = generate(job)
        files, spec = load(path)
        files[name] += 'hint=42\n'
        return pack(job[0], "test", files, spec), None

    monkeypatch.setattr(tasks, "generate", leak)
    with pytest.raises(ValueError, match="unexpected public"):
        draw.create(batch, 1, dict(model="fixture"))
    assert not (batch/"public.json").exists()


def test_frozen_inputs_and_public_map_cannot_be_substituted(batch):
    draw.create(batch, 1, dict(model="fixture"))
    row = next(iter(draw.cases(batch).values()))
    for name in ("preflight.json", "public.json", "private/freeze.json", "private/index.json",
                 "private/streams.json", "private/quarantine.json", "summary.json"):
        file = batch/name
        original = file.read_text()
        file.write_text(json.dumps(dict(read(file), changed=True)))
        with pytest.raises(ValueError):
            draw.cases(batch)
        file.write_text(original)
    (row["path"]/"public"/"task.yaml").write_text("{}")
    with pytest.raises(ValueError):
        draw.cases(batch)
    with pytest.raises(ValueError):
        draw.clone(row["path"], batch/"run")


def test_registration_to_recount_on_bad_submissions(batch, monkeypatch):
    """Exercise the full ledger protocol using local fixtures. Never contact the router."""
    from neurodyn_bench.stage6 import runner, study
    monkeypatch.setattr(study, "N", 1)
    snapshot = pipeline.snapshot
    monkeypatch.setattr(pipeline, "snapshot", lambda: dict(snapshot(), threads={"one": "1"}))
    monkeypatch.setattr(runner, "snapshot", pipeline.snapshot)
    runner.prepare(batch)
    _, public, _, _ = runner.context(batch)
    jobs = list(study.jobs(public))
    assert len(jobs)==48
    bought = {rid: [] for rid,*_ in jobs}
    records = {rid: [] for rid,*_ in jobs}
    for step, answer in enumerate(('{"query":"PV+"}', '{"query":"E+"}', ''), 1):
        calls = {}
        for rid,role,_,token in jobs:
            if step<3 and not study.active(public[token]):
                continue
            question,kind = study.prompt(public[token],bought[rid])
            assert token not in question
            calls[rid] = dict(model=study.MODELS[role],returned=study.MODELS[role],kind=kind,
                              prompt=digest(question),text=answer,error="",status=200,
                              seconds=1.,input_tokens=1,output_tokens=1)
            records[rid].append(calls[rid])
        if step<3:
            replies = runner.buy(batch,step,calls)
            assert runner.buy(batch,step,calls)==replies
            for rid,r in replies.items():
                assert r
                bought[rid].append(r)
    assert runner.seal(batch,records)["count"]==48
    (batch/"scores").mkdir()
    for job in runner.seal(batch,records,verify=True):
        assert runner.assess(job)=="format"
    runner.report(batch)
    runner.report(batch,True)
    assert read(batch/"verified.json")["count"]==48
    assert read(batch/"release.json")["models"]["A"]["usage"]["calls"]==28
