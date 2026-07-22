"""Document-level percentile bootstrap over RAW (nats) paired differences.

``bench/analysis.py`` already implements exactly this resampling algorithm
(seeded ``random.Random`` percentile bootstrap over per-block paired deltas,
the external reviewer Amendment #7) and this module deliberately mirrors it line-for-line --
but that module's ``PairedDelta.percent_delta`` divides by ``other_value``,
which is the right convention for throughput/TTFT deltas (always positive,
bounded away from zero) and the wrong one here.

Here the paired quantity is itself already a delta: for document *d*,
``delta_int4(d) = NLL_int4(d) - NLL_mlx_fp16(d)`` and
``delta_sinq(d) = NLL_sinq(d) - NLL_pytorch_fp16(d)``. Both can legitimately
sit near zero or go slightly negative (a quantized model can beat its own fp16
reference on an individual document by chance), so dividing by one of them as
a percent-of-baseline is numerically unstable in exactly the regime this
comparison lives in. This module bootstraps the plain nats difference
``d(doc) = delta_int4(doc) - delta_sinq(doc)`` instead: positive means SINQ
int3 loses LESS quality (relative to its own fp16) than MLX int4 loses
(relative to its own fp16) on that document -- i.e. SINQ "wins" that document.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_CI = 0.95


@dataclass(frozen=True, slots=True)
class DocumentDelta:
    doc_id: str
    domain: str
    delta_int4: float  # NLL_int4(doc)  - NLL_mlx_fp16(doc)      [nats/token]
    delta_sinq: float  # NLL_sinq(doc)  - NLL_pytorch_fp16(doc)   [nats/token]

    @property
    def sinq_advantage(self) -> float:
        """positive => SINQ int3 degrades less than MLX int4 on this doc."""
        return self.delta_int4 - self.delta_sinq


@dataclass(frozen=True, slots=True)
class RawBootstrapResult:
    n: int
    median: float
    ci_low: float
    ci_high: float
    ci_level: float
    resamples: int
    seed: int
    win_fraction: float  # fraction of documents where sinq_advantage > 0


def bootstrap_raw_ci(
    values: list[float],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    ci_level: float = DEFAULT_CI,
    seed: int = 0,
) -> RawBootstrapResult:
    clean = [v for v in values if v == v]  # drop NaN
    n = len(clean)
    if n == 0:
        return RawBootstrapResult(0, float("nan"), float("nan"), float("nan"), ci_level, resamples, seed, float("nan"))
    win_fraction = sum(1 for v in clean if v > 0) / n
    if n == 1:
        return RawBootstrapResult(1, clean[0], clean[0], clean[0], ci_level, resamples, seed, win_fraction)

    rng = random.Random(seed)
    medians = []
    for _ in range(resamples):
        sample = [clean[rng.randrange(n)] for _ in range(n)]
        medians.append(statistics.median(sample))
    medians.sort()
    tail = (1.0 - ci_level) / 2.0
    lo_index = max(0, int(tail * resamples))
    hi_index = min(resamples - 1, int((1.0 - tail) * resamples))
    return RawBootstrapResult(
        n=n,
        median=statistics.median(clean),
        ci_low=medians[lo_index],
        ci_high=medians[hi_index],
        ci_level=ci_level,
        resamples=resamples,
        seed=seed,
        win_fraction=win_fraction,
    )


Verdict = str  # "SINQ_COMPETITIVE" | "SINQ_WORSE" | "SINQ_BETTER" | "INCONCLUSIVE"


def verdict_from_bootstrap(result: RawBootstrapResult, *, nats_threshold: float = 0.0) -> Verdict:
    """No baked-in 'materiality' bar (unlike bench/analysis.py's 5%) because
    nats-of-NLL doesn't have an agreed materiality convention the way a
    percent-throughput-delta does in this repo. Default threshold is 0: any
    CI that excludes zero is directional. Callers wanting a materiality bar
    (e.g. 'CI_low must clear 0.02 nats, not just >0') pass nats_threshold.
    """
    if result.n < 2:
        return "INCONCLUSIVE"
    if result.ci_low > nats_threshold:
        return "SINQ_BETTER"          # SINQ int3 reliably degrades less than int4
    if result.ci_high < -nats_threshold:
        return "SINQ_WORSE"           # SINQ int3 reliably degrades more than int4
    return "SINQ_COMPETITIVE"          # CI straddles zero -- can't separate them
