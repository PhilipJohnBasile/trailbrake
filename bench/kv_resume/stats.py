"""Dependency-free bootstrap statistics for the KV-resume ABBA harness.

Deliberately stdlib-only (`random` + `statistics`, no numpy/scipy) --
matching bench/analysis.py's and bench/sinq_eval/bootstrap_raw.py's own
percentile-bootstrap convention exactly (seeded `random.Random`, resample
with replacement, sort, slice at the tail percentiles), applied here to raw
per-arm TTFT samples instead of paired percent-deltas. No mlx import,
directly; also no bench-internal import at all -- this module is pure
statistics over plain floats and is unit-testable/importable in total
isolation, which is exactly what --self-test relies on to validate it with
zero model/GPU/HTTP dependency.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_CI = 0.95


@dataclass(frozen=True, slots=True)
class MedianCIResult:
    n: int
    median: float
    ci_low: float
    ci_high: float
    ci_level: float
    resamples: int
    seed: int


def bootstrap_median_ci(
    values: list[float],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = DEFAULT_CI,
    seed: int = 0,
) -> MedianCIResult:
    """Percentile bootstrap CI on the median of `values` (one arm's raw TTFT
    samples, in seconds). Mirrors bench/sinq_eval/bootstrap_raw.py's
    `bootstrap_raw_ci` almost line-for-line (same resample-sort-slice
    algorithm); the only difference is this operates directly on raw
    samples rather than a paired per-document delta, since a KV-resume
    trial has no natural per-document/per-block partner the way a
    cross-framework NLL comparison does."""
    clean = [v for v in values if v == v]  # drop NaN
    n = len(clean)
    if n == 0:
        return MedianCIResult(0, float("nan"), float("nan"), float("nan"), ci_level, resamples, seed)
    if n == 1:
        return MedianCIResult(1, clean[0], clean[0], clean[0], ci_level, resamples, seed)

    rng = random.Random(seed)
    medians = []
    for _ in range(resamples):
        sample = [clean[rng.randrange(n)] for _ in range(n)]
        medians.append(statistics.median(sample))
    medians.sort()
    tail = (1.0 - ci_level) / 2.0
    lo_index = max(0, int(tail * resamples))
    hi_index = min(resamples - 1, int((1.0 - tail) * resamples))
    return MedianCIResult(
        n=n,
        median=statistics.median(clean),
        ci_low=medians[lo_index],
        ci_high=medians[hi_index],
        ci_level=ci_level,
        resamples=resamples,
        seed=seed,
    )


@dataclass(frozen=True, slots=True)
class SpeedupCIResult:
    n_cold: int
    n_resume: int
    point_estimate: float  # median(cold) / median(resume)
    ci_low: float
    ci_high: float
    ci_level: float
    resamples: int
    seed: int


def bootstrap_speedup_ci(
    cold_values: list[float],
    resume_values: list[float],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = DEFAULT_CI,
    seed: int = 0,
) -> SpeedupCIResult:
    """Percentile bootstrap CI on the speedup ratio median(cold)/median(resume)
    -- the "Nx" figure this whole harness exists to make trustworthy, in
    place of the un-citable ~142x point estimate. Deliberately an
    INDEPENDENT (unpaired) bootstrap: each arm's own trial list is resampled
    with replacement on its own, not resampled by shared ABBA-block index --
    an ABBA block contributes 2 trials per arm, not a 1:1 pairing, so
    treating them as paired observations would assume a correspondence this
    design doesn't actually establish. Unpaired is the honest,
    assumption-light choice here; it also means this is a straightforward
    extension of the exact same percentile-bootstrap convention
    `bootstrap_median_ci` (and bench/analysis.py, and
    bench/sinq_eval/bootstrap_raw.py) already use, not a new statistical
    method invented for this ratio.

    TTFT is a strictly positive duration by construction, so both value
    lists are filtered to `> 0` (in addition to dropping NaN) purely as a
    defensive measure against degenerate input (e.g. a mock generator bug in
    --self-test) -- a real StreamResult.ttft_seconds can be small but is
    never <= 0.
    """
    cold_clean = [v for v in cold_values if v == v and v > 0]
    resume_clean = [v for v in resume_values if v == v and v > 0]
    n_cold, n_resume = len(cold_clean), len(resume_clean)
    if n_cold == 0 or n_resume == 0:
        return SpeedupCIResult(n_cold, n_resume, float("nan"), float("nan"), float("nan"), ci_level, resamples, seed)

    point_estimate = statistics.median(cold_clean) / statistics.median(resume_clean)
    if n_cold == 1 and n_resume == 1:
        return SpeedupCIResult(n_cold, n_resume, point_estimate, point_estimate, point_estimate, ci_level, resamples, seed)

    rng = random.Random(seed)
    ratios = []
    for _ in range(resamples):
        cold_sample = [cold_clean[rng.randrange(n_cold)] for _ in range(n_cold)]
        resume_sample = [resume_clean[rng.randrange(n_resume)] for _ in range(n_resume)]
        ratios.append(statistics.median(cold_sample) / statistics.median(resume_sample))
    ratios.sort()
    tail = (1.0 - ci_level) / 2.0
    lo_index = max(0, int(tail * resamples))
    hi_index = min(resamples - 1, int((1.0 - tail) * resamples))
    return SpeedupCIResult(
        n_cold=n_cold,
        n_resume=n_resume,
        point_estimate=point_estimate,
        ci_low=ratios[lo_index],
        ci_high=ratios[hi_index],
        ci_level=ci_level,
        resamples=resamples,
        seed=seed,
    )
