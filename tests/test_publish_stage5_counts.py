"""Round-trip synthetic counts and ensure private additions cannot be published."""
import json
from pathlib import Path

import pytest

from neurodyn_bench.stage3.report import rate


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import publish_stage5_counts as export
    import check_stage5_public as checker
    return export, checker


def fixture(export, passed=False):
    def sample(spec):
        if "k" in spec:
            test = rate(0, 50)
            return {k:test[k] for k in spec}
        return {k:sample(v) if v is not None else True if k in ("passed","verified",*"ABCDE")
                else 0 for k,v in spec.items()}
    data = sample(export.schema())
    data["review"]["certification_passed"] = passed
    for name in export.TASKS:
        r = data[name]
        if "audit" in r:
            count = 50 if name == "ND22" else 150
            r["audit"].update(n_systems=count, n_pairs=8*count, pass20=8*count)
            for row in r["strata"].values():
                row["repeat"]["k"] = 50
            groups = [c["tiers"] for c in r["strata"].values()]
        else:
            r.update(tier3_repeat_identical=50, attempted=50, systems=50)
            groups = [r["methods"]]
        for scores in groups:
            for k in ("tier1","tier2","tier3"):
                scores[k] = {field:rate(50,50)[field] for field in scores[k]}
    if not passed:
        data["ND22"]["gates"]["D"] = data["ND22"]["passed"] = False
        data["ND22"]["audit"].update(n_failed_systems=1, n_failed_pairs=2, pass20=398)
    return data


@pytest.mark.parametrize("passed", [False, True])
def test_public_round_trip(scripts, tmp_path, passed):
    export, checker = scripts
    info = json.loads(Path("docs/reports/stage5/version.json").read_text())
    root = tmp_path/"test"
    data = fixture(export, passed)
    export.publish(root, data, info, "../../report.md")
    checker.verify(root)
    summary = json.loads((root/"summary.json").read_text())
    assert summary["review"]["certification_passed"] is passed
    with pytest.raises(FileExistsError):
        export.publish(root, data, info, "../../report.md")


@pytest.mark.parametrize("extra", [{"seed": 1}, {"streams": []}, {"lower95": float("nan")},
                                   {"lower95":"private"}, {"n":2**120}])
def test_reject_private_or_malformed_fields(scripts, tmp_path, extra):
    export, _ = scripts
    data = fixture(export)
    data["ND28"]["strata"]["HE_active"]["tiers"]["tier3"].update(extra)
    with pytest.raises(ValueError):
        export.publish(tmp_path/"test", data, {}, "../../report.md")
    assert not (tmp_path/"test").exists()
