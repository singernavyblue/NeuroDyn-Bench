"""Verify the public Stage 5 summaries locally. Optional private-side comparison by totals only."""
import argparse
from pathlib import Path
import subprocess

from neurodyn_bench.stage2.bundle import digest
from neurodyn_bench.stage3.pipeline import read
from neurodyn_bench.stage3.report import rate
from stage5_public_counts import totals, TASKS


def check(condition, name):
    if not condition:
        raise ValueError("inconsistent public evidence: " + name)


def verify(root, private=None):
    version = read(root/"version.json")
    summary = read(root/"summary.json")
    check(summary["version"] == digest(version), "version")
    def git(*args):
        return subprocess.check_output(["git", *args]).decode()
    check(git("rev-parse", version["git"]+"^{tree}").strip() == version["tree"], "source tree")
    for name in TASKS:
        card = git("show", version["git"]+":docs/task_cards/"+name+".md")
        check(digest(card) == version["cards"][name], name+" card")
    check(digest(git("show", version["git"]+":uv.lock")) == version["lock"], "lockfile")
    numeric = totals(private) if private else None
    if numeric:
        check(numeric["review"] == summary["review"], "private recount")
    for name in TASKS:
        s = summary["templates"][name]
        files = {k:read(root/name/k) for k in s["files"]}
        check(all(digest(v) == s["files"][k] for k,v in files.items()), name+" files")
        rec, a, c = [files[k] for k in ("certification_record.yaml","identifiability_audit.json",
                                      "control_experiments.json")]
        check(s["gates"] == rec["gates"] and set(s["gates"]) == set("ABCDE")
              and s["passed"] == rec["passed"] == all(s["gates"].values()), name+" gates")
        check((a["prediction"] == "no_conflict_under_search") == s["gates"]["D"], name+" audit")
        if numeric:
            raw = numeric[name]
            check(s["passed"] == raw["passed"] and s["gates"] == raw["gates"], name+" source")
            check(c["metadata"] == raw["metadata"], name+" metadata")
        if name in TASKS[:2]:
            rows = [(rec["methods"],rec["tier3_repeat_identical"])]
            if numeric:
                check(rec["methods"] == raw["methods"] and raw["attempted"] == rec["attempted"]
                      and raw["max_crosscheck_hz"] == a["max_crosscheck_hz"], name+" raw")
        else:
            check(a["pass20"]+a["n_failed_pairs"] == a["n_pairs"] == 8*rec["independent"]
                  and a["n_systems"] == rec["independent"]
                  and (a["n_failed_pairs"] == 0) == s["gates"]["D"], name+" paired counts")
            rows = [({**r["tiers"], **r["wrong"]}, r["repeat"]["k"]) for r in rec["strata"].values()]
            check(len(rows) == (2 if name == "ND22" else 6), name+" strata")
            if numeric:
                check(all(a[k] == v for k,v in raw["audit"].items()), name+" audit sums")
                check(all({**r, **c["strata"][k]} == raw["strata"][k]
                          for k,r in rec["strata"].items()), name+" stratum totals")
                if name == "ND22":
                    check(c["design"] == raw["design"] and c["differences"] == raw["differences"],
                          "design contrasts")
        for scores, repeat in rows:
            for method, v in scores.items():
                expected = rate(v["k"], 50)
                check(all(abs(expected[k]-x) < 1e-12 for k,x in v.items()), name+" interval")
                if not method.startswith("tier"):
                    check(v["k"] == 0, name+" severe error")
            check(scores["tier3"]["k"] >= 45 and scores["tier1"]["k"] >= 48 and repeat == 50,
                  name+" threshold")
        print(name, "PASS" if s["passed"] else "HOLD", rec["gates"])
    check(summary["review"]["verified"] and summary["review"]["certification_passed"]
          == all(v["passed"] for v in summary["templates"].values()), "overall")
    print("Verified aggregate report. Certification:",
          "PASS" if summary["review"]["certification_passed"] else "HOLD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", type=Path, help="On the trusted server only, path to cert/release")
    parser.add_argument("--root", type=Path, default=Path("docs/reports/stage5"))
    args = parser.parse_args()
    verify(args.root, args.against)
