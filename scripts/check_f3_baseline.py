"""Post-hoc dev control for ND22/ND28. Separate from Gate 0 and its pass criteria."""

import json
from collections import Counter

from neurodyn_bench.f3 import Circuit, Segment, integrate
from neurodyn_bench.f3.gate0 import SEED, matched_draws, rate_ticks

STEP = (0.04, 0.0, 0.0)


def predict(rest_som, observed_som):
    """Use only the two rounded observations, with no paid probes."""
    delta = int(rate_ticks(observed_som)) - int(rate_ticks(rest_som))
    return ("HP" if delta < 0 else "HE" if delta > 0 else "H0"), delta


def run():
    results = {}
    for rest, weights in matched_draws():
        for truth in ("H0", "HP", "HE"):
            net = Circuit(truth, weights)
            final = net.fixed_point(net.drive_for(rest) + STEP, rest)
            transient = integrate(net, rest, [Segment(10, STEP)])[-1]
            for label, obs in (("steady", final), ("10ms", transient)):
                pred, delta = predict(rest[2], obs[2])
                row = results.setdefault(label, {}).setdefault(
                    truth,
                    {
                        "predicted": Counter(),
                        "ticks": Counter(),
                    },
                )
                row["predicted"][pred] += 1
                row["ticks"][delta] += 1
    return {
        "split": "dev",
        "seed": SEED,
        "exploratory": True,
        "E_step": STEP[0],
        "resolution_hz": 0.01,
        "by_time_then_truth": results,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
