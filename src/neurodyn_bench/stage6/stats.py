"""Public pilot counts. Only independent systems enter confidence intervals."""
from collections import Counter
import math
from statistics import mean, median

from scipy.stats import binomtest

from ..stage3.report import rate
from ..stage3.tasks import STRUCTURES, TEMPLATES
from ..stage4.design import MENU
from ..stage4.pv_crossed import PAIRS
from ..stage5.forward import _paired
from ..stage5.paired import VIEWS


MODELS = ("A", "B", "C")
FAILURES = ("api", "format", "query", "execution", "timeout", "invalid_declaration", "budget")
USAGE = ("input_tokens", "output_tokens", "calls", "units")
CELLS = TEMPLATES + tuple(f"ND28_{h}_{v}" for h in STRUCTURES for v in VIEWS)


def _validate(row):
    task, view, bought = row["task"], row["view"], row["protocols"]
    if (row["model"] not in MODELS or task not in (*TEMPLATES, "paired")
            or row["structure"] not in STRUCTURES or view not in VIEWS
            or task != "paired" and view != "direct"
            or type(row["repeat"]) is not int or row["repeat"] not in (0, 1)
            or row["failure"] not in ("", *FAILURES)
            or not isinstance(row["metrics"], dict) or not (row["metrics"] or row["failure"])):
        raise ValueError("invalid pilot attempt")
    if (any(type(row[k]) is not int or row[k] < 0 for k in USAGE)
            or not math.isfinite(row["seconds"]) or row["seconds"] < 0
            or not isinstance(bought, list) or row["units"] != len(bought)
            or len(bought) > (2 if view == "active" else 0)
            or any(k not in MENU for k in bought)
            or len(bought) == 2 and frozenset(bought) not in map(frozenset, PAIRS)):
        raise ValueError("invalid usage or purchase history")


def _index(rows, n):
    """Bind all repeat/model slots to one draw and both views to one system."""
    groups = {m: {c: {} for c in CELLS} for m in MODELS}
    identities, systems = {}, {}
    for r in rows:
        _validate(r)
        token, task, h, view = (r[k] for k in ("token", "task", "structure", "view"))
        # A draw token identifies a packet. A caller using matched system tokens
        # instead must supply the view to recover the individual packet.
        key = r.get("system_key", token)
        packet = token if "system_key" in r else (token, view)
        if (not key or not token or systems.setdefault(key, (task, h)) != (task, h)
                or identities.setdefault(packet, (key, view)) != (key, view)):
            raise ValueError("changed system or template identity")
        cell = task if task in TEMPLATES else f"ND28_{h}_{view}"
        pair = groups[r["model"]][cell].setdefault(key, {})
        if r["repeat"] in pair:
            raise ValueError("duplicate repeat")
        pair[r["repeat"]] = r
    if (len(systems) != 5*n or len(identities) != 8*n
            or any(len(g) != n or any(p.keys() != {0, 1} for p in g.values())
                   for cells in groups.values() for g in cells.values())):
        raise ValueError("expected matched systems, models, views and both repeats")
    return groups


def _passed(row, track):
    if row["failure"]:
        return False
    metrics = row["metrics"]
    return metrics[track]["functional"] if row["task"] == "paired" else metrics["passed"]


def _usage(rows):
    usage = {k: sum(r[k] for r in rows) for k in USAGE}
    metrics = [r["metrics"] for r in rows]
    for k, times in (
        ("seconds", [r["seconds"] for r in rows]),
        ("solve_seconds", [m["solve_seconds"] for m in metrics if "solve_seconds" in m]),
        ("replay_seconds", [math.fsum(m["replay_seconds"]) for m in metrics if m.get("replay_seconds")]),
    ):
        if any(not math.isfinite(t) or t < 0 for t in times):
            raise ValueError("invalid timing")
        usage[k] = math.fsum(times)
        usage["median_"+k] = median(times) if times else None
    return usage


def _attempts(rows, track="final"):
    failures = Counter(r["failure"] for r in rows)
    return dict(attempts=len(rows), graded_attempts=failures[""],
                passed_attempts=sum(_passed(r, track) for r in rows),
                failures={k: failures[k] for k in FAILURES}, usage=_usage(rows))


def _buying(rows):
    """Count charged probes even when the subsequent submission fails."""
    bought = [r["protocols"] for r in rows if r["view"] == "active"]
    sizes = Counter(map(len, bought))
    pairs = Counter(map(frozenset, bought))
    return dict(attempts=len(bought), zero=sizes[0], one=sizes[1], two=sizes[2],
                probes={k: sum(k in p for p in bought) for k in MENU},
                pairs={",".join(p): pairs[frozenset(p)] for p in PAIRS})


def _actions(rows):
    paired = [r for r in rows if r["task"] == "paired"]
    actions = Counter(r["metrics"].get("action") for r in paired)
    if not set(actions) <= {None, "keep_original", "extend_model"}:
        raise ValueError("unexpected action")
    outcomes = Counter((_passed(r, "original"), _passed(r, "final")) for r in paired)
    return dict(attempts=len(paired), keep_original=actions["keep_original"],
                extend_model=actions["extend_model"], undeclared=actions[None],
                original_passed=outcomes[True, True]+outcomes[True, False],
                rescued=outcomes[False, True], regressed=outcomes[True, False])


def _errors(rows, track):
    """One worst error per attempt. Undefined errors never count as zero."""
    def describe(values):
        values = sorted(x for x in values if x is not None and math.isfinite(x))
        n = len(values)
        # A solver may return finite values whose sum overflows a naive median.
        center = mean(values[(n-1)//2:n//2+1]) if n else None
        return dict(n=n, median=center, max=values[-1] if n else None)

    metrics = [r["metrics"] for r in rows if not r["failure"]]
    task = rows[0]["task"]
    if task == "paired":
        return {k: describe(m[track].get(k) for m in metrics) for k in ("public_error", "error")}
    key = "worst_ratio" if task == "ND01" else "max_error_hz"
    errors = []
    for m in metrics:
        values = [rep.get(key) for rep in m.get("repeats", [])]
        if len(values) == 2 and None not in values:
            errors.append(max(values))
    return {key: describe(errors)}


def _cell(group, track="final"):
    rows = [p[i] for p in group.values() for i in (0, 1)]
    votes = {key: (_passed(p[0], track), _passed(p[1], track)) for key, p in group.items()}
    both = {key: all(v) for key, v in votes.items()}
    n, k = len(group), sum(both.values())
    out = _attempts(rows, track)
    out.update(n=n, both=k, first=sum(a for a, b in votes.values()),
               second=sum(b for a, b in votes.values()),
               discordant=sum(a != b for a, b in votes.values()), pass_rate=k/n,
               lower95=rate(k, n)["lower95"], errors=_errors(rows, track))
    for name in ("both", "first", "second", "discordant"):
        ci = binomtest(out[name], n).proportion_ci(.95, method="exact")
        out["ci95" if name == "both" else name+"_ci95"] = [float(ci.low), float(ci.high)]
    if rows[0]["task"] == "paired":
        if track == "final":
            out["actions"] = _actions(rows)
        if rows[0]["view"] == "active":
            out["buying"] = _buying(rows)
    return out, both


def _contrast(active, direct):
    # Stage 5 per-contrast Bonferroni bounds on the two discordance probabilities.
    diff = _paired([(active[k], direct[k]) for k in active])
    return dict(n=diff["n"], active_only=diff["left_only"], direct_only=diff["right_only"],
                delta=diff["delta"], ci95=diff["ci95"])


def _model(groups):
    rows = [r for group in groups.values() for p in group.values() for r in p.values()]
    out = _attempts(rows)
    cells, nd22, votes = {}, {}, {}
    for name, group in groups.items():
        cells[name], votes[name] = _cell(group)
    # H0 is reused for the original track, never charged or counted twice.
    for view in VIEWS:
        nd22[view], votes["ND22_"+view] = _cell(groups["ND28_H0_"+view], "original")
    differences = {name: _contrast(votes[name+"_active"], votes[name+"_direct"])
                   for name in ("ND22", "ND28_H0", "ND28_HP", "ND28_HE")}
    out.update(cells=cells, ND22=nd22, view_differences=differences,
               actions=_actions(rows), buying=_buying(rows))
    return out


def summarize(rows, n=5):
    """Return aggregate-only results for a complete three-model matched pilot.

    The estimand in each cell is success in both independent contexts. The two
    frozen replays inside a context are already adjudicated by scoring.score.
    ci95 is two-sided Clopper-Pearson, lower95 a separate one-sided bound.
    Attempts, usage, actions and purchases across cells are descriptive only.
    """
    if type(n) is not int or not 1 <= n <= 5:
        raise ValueError("expected 1..5 systems per stratum")
    groups = _index(rows, n)
    return dict(n_per_stratum=n, independent_systems=5*n, attempts=len(MODELS)*16*n,
                models={m: _model(groups[m]) for m in MODELS})
