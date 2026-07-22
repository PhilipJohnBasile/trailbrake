"""Randomized ABBA block scheduling -- the fix for the WOUNDED sweep's fixed
dense-then-pruned ordering confound (see package __init__.py).

Classic ABBA/BAAB counterbalancing: group blocks into 4-block cycles, each
visiting both arms twice in a PALINDROMIC order (dense,pruned,pruned,dense
or pruned,dense,dense,pruned). That palindrome is what cancels a linear
drift exactly, not mere alternation: give position t in a cycle a linear
drift value v(t) = v0 + k*t for t in (1,2,3,4). In ABBA (dense at 1,4;
pruned at 2,3), mean(dense) = v0 + k*(1+4)/2 = v0 + 2.5k and mean(pruned) =
v0 + k*(2+3)/2 = v0 + 2.5k -- identical, so any monotonic drift within the
cycle (thermal ramp, frequency-governor creep, anything trending with
wall-clock time) contributes equally to both arms' means. BAAB cancels the
same way with the arms swapped. A plain alternating A-B-A-B schedule does
NOT have this property (mean position-weight of A is 1.67, of B is 2.33 for
a 3-cycle A-B-A-B-A-B run) -- ABBA/BAAB specifically is the textbook
counterbalancing design for this reason.

On top of that, WHICH pattern (ABBA vs BAAB) each cycle draws is itself
randomized. That is the second, independent fix: the original sweep did not
just fail to counterbalance within a run, it used a FIXED global order
(dense phase, then pruned phase) every single time, so whichever arm always
ran first carried any first-vs-second-arm effect (e.g. one-time MLX
lazy-graph compilation cost for that skip_layers configuration, or
scheduler/cache state left over from process start) systematically onto
one arm, run after run. Randomizing the leading arm per cycle means that
kind of effect washes out across the run instead of biasing one arm always
the same direction.

Pure/dependency-free (no mlx, no model, no subprocess) so --self-test
exercises the EXACT same scheduling code the real run uses -- there is no
separate "test" scheduler to drift out of sync with the real one.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass

DENSE = "dense"
PRUNED = "pruned"

ABBA: tuple[str, str, str, str] = (DENSE, PRUNED, PRUNED, DENSE)
BAAB: tuple[str, str, str, str] = (PRUNED, DENSE, DENSE, PRUNED)
_PATTERNS: tuple[tuple[str, tuple[str, str, str, str]], ...] = (("ABBA", ABBA), ("BAAB", BAAB))


@dataclass(frozen=True, slots=True)
class ScheduleBlock:
    global_index: int  # position in the full schedule, in run order
    cycle_index: int  # which 4-block cycle this block belongs to
    position_in_cycle: int  # 0..3
    pattern: str  # "ABBA" | "BAAB" -- which pattern this block's cycle drew
    arm: str  # "dense" | "pruned"


def build_abba_schedule(n_cycles: int, *, seed: int) -> list[ScheduleBlock]:
    """`n_cycles` independent 4-block cycles, each randomly assigned the
    ABBA or BAAB pattern by a seeded RNG. Deterministic for a given seed
    (two calls with the same seed produce an identical schedule -- the real
    run and any later audit of it must be reproducible), but NOT fixed
    across seeds (this is what makes it "randomized ABBA": which pattern
    leads, cycle by cycle, varies with the seed rather than always being
    "dense first").

    Every cycle contributes exactly 2 dense + 2 pruned blocks, so ANY
    whole-cycle-count schedule is perfectly balanced by construction --
    `n_cycles` blocks of statistical power, not schedule balance, is the
    only thing raising it changes.
    """
    if n_cycles < 1:
        raise ValueError(f"n_cycles must be >= 1, got {n_cycles}")
    rng = random.Random(seed)
    schedule: list[ScheduleBlock] = []
    global_index = 0
    for cycle_index in range(n_cycles):
        pattern_name, pattern = rng.choice(_PATTERNS)
        for position, arm in enumerate(pattern):
            schedule.append(
                ScheduleBlock(
                    global_index=global_index,
                    cycle_index=cycle_index,
                    position_in_cycle=position,
                    pattern=pattern_name,
                    arm=arm,
                )
            )
            global_index += 1
    return schedule


def schedule_as_dicts(schedule: list[ScheduleBlock]) -> list[dict]:
    return [asdict(block) for block in schedule]


def balance_summary(schedule: list[ScheduleBlock]) -> dict:
    """Per-arm block counts (balance is GUARANTEED by construction for any
    whole-cycle schedule, but checked explicitly here rather than assumed --
    a caller could in principle hand this a sliced/truncated schedule) plus
    the realized ABBA-vs-BAAB pattern mix, which is the direct evidence that
    the leading arm was actually randomized and not fixed."""
    dense_count = sum(1 for b in schedule if b.arm == DENSE)
    pruned_count = sum(1 for b in schedule if b.arm == PRUNED)
    pattern_by_cycle = {b.cycle_index: b.pattern for b in schedule}
    pattern_counts = Counter(pattern_by_cycle.values())
    return {
        "n_blocks": len(schedule),
        "n_cycles": len(pattern_by_cycle),
        "dense_count": dense_count,
        "pruned_count": pruned_count,
        "balanced": dense_count == pruned_count,
        "pattern_counts": dict(pattern_counts),  # {"ABBA": x, "BAAB": y}
    }
