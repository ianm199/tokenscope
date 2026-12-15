"""Test accounting assumptions on synthetic, exclusive device timelines.

All times are integer ticks of one device clock. Only an independent observer
can supply authenticated intervals of exclusive execution. A receipt timestamp
or token count is never a substitute for that observation.
"""

import json
import random
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class Interval:
    device: str
    start: int
    stop: int
    request: str


def unaccounted(device, start, stop, intervals, approved):
    """Upper bound on time outside observed approved execution in [start, stop)."""
    if type(start) is not int or type(stop) is not int or start >= stop:
        raise ValueError("invalid window")
    accepted = []
    for span in intervals:
        if span.device != device or span.request not in approved:
            continue
        if type(span.start) is not int or type(span.stop) is not int or span.start >= span.stop:
            raise ValueError("invalid interval")
        lo, hi = max(start, span.start), min(stop, span.stop)
        if lo < hi:
            accepted.append((lo, hi))
    covered = 0
    cursor = start
    for lo, hi in sorted(accepted):
        covered += max(0, hi - max(lo, cursor))
        cursor = max(cursor, hi)
    return stop - start - covered


def generate(seed, hidden_percent):
    rng = random.Random(seed)
    jobs = [False] * hidden_percent + [True] * (100 - hidden_percent)
    rng.shuffle(jobs)
    # Every request has a valid signed answer, including those served from cache.
    receipts = {f"req-{i}" for i in range(100)}
    observed = []
    for i, allowed in enumerate(jobs):
        if allowed and rng.random() >= 0.02:
            interval = Interval("A", i, i + 1, f"req-{i}")
            observed.append(interval)
            if rng.random() < 0.25:
                observed.append(interval)
        observed.append(Interval("B", i, i + 1, f"req-{i}"))
    return receipts, observed, jobs.count(False)


def estimate(receipts, observed):
    # Account only for approved exclusive intervals. Missing evidence preserves uncertainty.
    return {
        "capacity_only": unaccounted("A", 0, 100, [], set()),
        "receipts_only": unaccounted("A", 0, 100, [], receipts),
        "independent_intervals": unaccounted("A", 0, 100, observed, receipts),
    }


def run():
    cases = [generate(i, fraction) for i in range(100) for fraction in (0, 1, 3, 15)]
    predictions = [estimate(ids, trace) for ids, trace, _ in cases]
    totals = {}
    for mode in predictions[0]:
        rows = [(result[mode], case[2]) for case, result in zip(cases, predictions)]
        totals[mode] = {
            "coverage": mean(upper >= actual for upper, actual in rows),
            "mean_excess_ticks": mean(upper - actual for upper, actual in rows),
            "clean_windows_above_5_ticks": sum(upper > 5 and actual == 0 for upper, actual in rows),
        }
    return {
        "synthetic_windows": len(cases),
        "clean_windows": 100,
        "ticks_per_window": 100,
        "estimates": dict(totals),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
