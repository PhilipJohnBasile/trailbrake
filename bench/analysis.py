"""Paired-delta bootstrap analysis, superseding the original min/max-band verdict rule.

Amendment #7 (external review, folded into the registration before any data was
collected -- see the head-to-head pre-registration's dated
amendment section): "analysis = per-block paired deltas with bootstrap CI
(iliria style), not min/max bands." Reps also moved 5 -> 7.

This module has no numpy/scipy dependency (neither is in this project's
dependency set); the bootstrap is a plain stdlib percentile bootstrap over
`random.Random`, seeded so a re-run reproduces the same CI bounds for the same
input data.

The original >5%-median threshold from the pre-registered verdict rule is kept
as the effect-size bar; what changes is HOW significance is established. A
cell is no longer called a WIN just because the median beats the band -- the
bootstrap CI on the paired percent-delta must also exclude the threshold.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

WIN_THRESHOLD_PERCENT = 5.0
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_CI = 0.95


@dataclass(frozen=True, slots=True)
class PairedDelta:
    """One block's (primary_value, other_value) pair for a lower-is-better OR
    higher-is-better metric; `higher_is_better` controls delta sign convention
    so that a positive `percent_delta` always means "trailbrake ahead"."""

    primary_value: float
    other_value: float
    higher_is_better: bool

    @property
    def percent_delta(self) -> float:
        if self.other_value == 0:
            return float("nan")
        raw = (self.primary_value - self.other_value) / abs(self.other_value) * 100.0
        return raw if self.higher_is_better else -raw


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    n: int
    median_percent_delta: float
    ci_low: float
    ci_high: float
    ci_level: float
    resamples: int
    seed: int


def bootstrap_ci(
    deltas: list[PairedDelta],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = DEFAULT_CI,
    seed: int = 0,
) -> BootstrapResult:
    values = [d.percent_delta for d in deltas if d.percent_delta == d.percent_delta]  # drop NaN
    n = len(values)
    if n == 0:
        return BootstrapResult(0, float("nan"), float("nan"), float("nan"), ci_level, resamples, seed)
    if n == 1:
        return BootstrapResult(1, values[0], values[0], values[0], ci_level, resamples, seed)

    rng = random.Random(seed)
    medians = []
    for _ in range(resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        medians.append(statistics.median(sample))
    medians.sort()
    tail = (1.0 - ci_level) / 2.0
    lo_index = max(0, int(tail * resamples))
    hi_index = min(resamples - 1, int((1.0 - tail) * resamples))
    return BootstrapResult(
        n=n,
        median_percent_delta=statistics.median(values),
        ci_low=medians[lo_index],
        ci_high=medians[hi_index],
        ci_level=ci_level,
        resamples=resamples,
        seed=seed,
    )


Verdict = str  # "WIN" | "LOSS" | "TIE" | "INSUFFICIENT_DATA"


def verdict_from_bootstrap(result: BootstrapResult, *, threshold_percent: float = WIN_THRESHOLD_PERCENT) -> Verdict:
    if result.n < 2:
        return "INSUFFICIENT_DATA"
    if result.ci_low > threshold_percent:
        return "WIN"
    if result.ci_high < -threshold_percent:
        return "LOSS"
    return "TIE"


def campaign_pass(cell_verdicts: dict[str, Verdict], *, contexts: int = 4) -> dict:
    """CAMPAIGN PASS: wins cached-TTFT AND decode at >= 3 of `contexts` contexts.

    `cell_verdicts` keys are expected as "{context_label}:{metric}" ->
    verdict, e.g. "4K:cached_ttft" -> "WIN". Losses are recorded honestly
    regardless of the overall pass/fail roll-up.
    """
    cached_wins = sum(1 for key, v in cell_verdicts.items() if key.endswith(":cached_ttft") and v == "WIN")
    decode_wins = sum(1 for key, v in cell_verdicts.items() if key.endswith(":decode") and v == "WIN")
    passed = cached_wins >= 3 and decode_wins >= 3
    return {
        "cached_ttft_wins": cached_wins,
        "decode_wins": decode_wins,
        "contexts_required": 3,
        "contexts_total": contexts,
        "campaign_pass": passed,
    }
