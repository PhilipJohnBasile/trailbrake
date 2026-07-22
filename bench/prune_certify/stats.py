"""Median + CI helpers for the certification's per-(length, arm) tok/s
summaries, plus reuse of bench/analysis.py's existing paired-bootstrap
machinery (Amendment #7's convention: "per-block paired deltas with
bootstrap CI, not min/max bands" -- see that module's docstring) for the
pruned-vs-dense speedup verdict per length and the start-vs-end baseline
drift check.

`single_arm_median_ci` below is the SAME percentile-bootstrap-of-the-median
algorithm as bench/sinq_eval/bootstrap_raw.py's `bootstrap_raw_ci` and
bench/analysis.py's `bootstrap_ci` -- no new resampling method invented --
just applied to a plain (unpaired) list of one arm's own per-block
measurements, which is a shape neither existing helper covers (one is
NLL-delta-specific with a sinq-specific win_fraction field, the other is a
paired percent-delta). This is a minimal, same-algorithm third sibling, not
a reinvention.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from bench.analysis import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_CI,
    WIN_THRESHOLD_PERCENT,
    PairedDelta,
    bootstrap_ci,
    verdict_from_bootstrap,
)


@dataclass(frozen=True, slots=True)
class MedianCI:
    n: int
    median: float
    ci_low: float
    ci_high: float
    ci_level: float
    resamples: int
    seed: int


def single_arm_median_ci(
    values: list[float],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = DEFAULT_CI,
    seed: int = 0,
) -> MedianCI:
    """Percentile bootstrap CI on the median of one arm's block-level tok/s
    values at one generation length. Same tail-index convention as
    bench/analysis.py's `bootstrap_ci` (`int(tail * resamples)` /
    `int((1 - tail) * resamples)`, clamped into range)."""
    clean = [v for v in values if v == v]  # drop NaN
    n = len(clean)
    if n == 0:
        return MedianCI(0, float("nan"), float("nan"), float("nan"), ci_level, resamples, seed)
    if n == 1:
        return MedianCI(1, clean[0], clean[0], clean[0], ci_level, resamples, seed)

    rng = random.Random(seed)
    medians = []
    for _ in range(resamples):
        sample = [clean[rng.randrange(n)] for _ in range(n)]
        medians.append(statistics.median(sample))
    medians.sort()
    tail = (1.0 - ci_level) / 2.0
    lo_index = max(0, int(tail * resamples))
    hi_index = min(resamples - 1, int((1.0 - tail) * resamples))
    return MedianCI(
        n=n,
        median=statistics.median(clean),
        ci_low=medians[lo_index],
        ci_high=medians[hi_index],
        ci_level=ci_level,
        resamples=resamples,
        seed=seed,
    )


def paired_speedup_verdict(
    dense_values: list[float],
    pruned_values: list[float],
    *,
    threshold_percent: float = WIN_THRESHOLD_PERCENT,
    seed: int = 0,
) -> dict:
    """Pairs the i-th OBSERVED dense block against the i-th OBSERVED pruned
    block, by order of occurrence -- a randomized ABBA/BAAB schedule does
    not put a given arm at a fixed position-in-cycle (a cycle can draw
    ABBA -- dense at positions 0,3 -- or BAAB -- dense at 1,2), so
    occurrence-order is the only alignment that is well-defined regardless
    of which pattern each cycle happened to draw. Runs it through
    bench/analysis.py's own PairedDelta/bootstrap_ci/verdict_from_bootstrap
    -- the SAME machinery and 5%-threshold analyze_results.py already uses
    for this exact metric -- so this harness's drop-12 speedup verdict is
    directly comparable to the original (wounded) sweep's own verdict
    convention, not a new incompatible one."""
    n = min(len(dense_values), len(pruned_values))
    deltas = [
        PairedDelta(primary_value=pruned_values[i], other_value=dense_values[i], higher_is_better=True)
        for i in range(n)
    ]
    result = bootstrap_ci(deltas, seed=seed)
    verdict = verdict_from_bootstrap(result, threshold_percent=threshold_percent)
    return {
        "n_paired_blocks": result.n,
        "median_percent_delta": result.median_percent_delta,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "ci_level": result.ci_level,
        "threshold_percent": threshold_percent,
        "verdict": verdict,  # "WIN" ("pruned reliably faster") | "LOSS" | "TIE" | "INSUFFICIENT_DATA"
    }


_DRIFT_RELABEL = {"WIN": "IMPROVED", "LOSS": "DEGRADED", "TIE": "STABLE", "INSUFFICIENT_DATA": "INSUFFICIENT_DATA"}


def baseline_drift_verdict(
    start_values: list[float],
    end_values: list[float],
    *,
    threshold_percent: float = WIN_THRESHOLD_PERCENT,
    seed: int = 0,
) -> dict:
    """Same machinery applied to the start-of-run vs end-of-run DENSE
    baseline re-measure (fixes the WOUNDED sweep's confound #3 directly):
    positive delta means the end baseline is FASTER than the start baseline
    (primary_value=end, other_value=start, higher_is_better=True). The verdict
    is relabeled from WIN/LOSS to IMPROVED/DEGRADED/STABLE so it reads
    correctly for a drift check rather than a competitive comparison --
    "DEGRADED" here is the harness's OWN thermal/drift red flag, e.g. if the
    box measurably slowed down over the course of the run."""
    n = min(len(start_values), len(end_values))
    deltas = [
        PairedDelta(primary_value=end_values[i], other_value=start_values[i], higher_is_better=True)
        for i in range(n)
    ]
    result = bootstrap_ci(deltas, seed=seed)
    raw_verdict = verdict_from_bootstrap(result, threshold_percent=threshold_percent)
    return {
        "n_paired_runs": result.n,
        "median_percent_delta": result.median_percent_delta,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "ci_level": result.ci_level,
        "threshold_percent": threshold_percent,
        "verdict": _DRIFT_RELABEL[raw_verdict],
    }
