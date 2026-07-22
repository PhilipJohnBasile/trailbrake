"""Certification harness for the layer-skip "drop-12" decode-speed finding.

bench/layer_skip/run_sweep.py measured a 1.22x decode-speedup for
skip_set=[10,13,16,17,18,19,20,21,22,23,24,29] (12 of Qwen3-32B-4bit's 64
decoder layers dropped, no retraining -- see that package's own docstring
for the mechanism). A red-team review ruled that number WOUNDED, not
shippable, for three concrete reasons:

  1. FIXED ordering -- the sweep measured dense THEN pruned, always in that
     order. Any monotonic drift across the run (thermal throttling as the
     box heats up, an OS scheduler/frequency-governor effect, anything that
     trends with wall-clock time) falls entirely on whichever arm ran
     second, biasing the comparison in a fixed, undetectable direction.
  2. Only ~700-token generations -- no evidence the speedup holds at the
     longer generation lengths a real workload actually uses.
  3. NO end-of-run baseline re-measure -- nothing in the original sweep
     re-checks whether the dense arm's OWN throughput held steady across the
     run's wall-clock duration, so thermal drift specifically is invisible
     to it even in principle.

This package re-measures the SAME skip_set under a protocol that closes all
three gaps, without touching the original bench/layer_skip/ code:

  - ``abba.py``    -- randomized ABBA/BAAB block scheduling (fixes #1: every
                      4-block cycle visits both arms twice in a palindromic
                      order that cancels a linear drift exactly, AND which
                      pattern -- ABBA vs BAAB -- each cycle draws is itself
                      randomized, so the leading arm is not fixed either).
  - ``thermal.py`` -- a per-block macOS thermal-pressure snapshot (fixes #3
                      together with the start/end baseline re-measure below)
                      via ``pmset -g therm`` -- see that module's docstring
                      for why this is the one signal actually available,
                      verified directly rather than assumed.
  - ``stats.py``   -- median + bootstrap CI per (length, arm), a paired
                      pruned-vs-dense speedup verdict, and a start-vs-end
                      baseline drift verdict -- reusing bench/analysis.py's
                      existing percentile-bootstrap machinery (Amendment #7)
                      rather than inventing new statistics.
  - ``common.py``  -- shared constants (the skip_set under certification,
                      results dir, the certification's bench prompt).
  - ``run_certify.py`` -- the CLI: three generation lengths (128/512/2048
                      tokens by default), each run as its own randomized
                      ABBA schedule (fixes #2 -- the SAME protocol at all
                      three lengths, not just one), plus an explicit
                      start-of-run and end-of-run dense-baseline re-measure
                      (fixes #3 directly). ``--self-test`` proves the
                      scheduling/stats/thermal-parse logic on mock data,
                      no model, no GPU; the real run is gated on
                      bench/layer_skip/common.py's OWN
                      ``wait_for_gpu_clear``/``GPU_POLL_PATTERN`` (reused
                      exactly, not reimplemented).

Nothing here retrains or re-selects the skip_set -- that question (WHICH
layers to drop) was already answered by bench/layer_skip/select_candidates.py.
This package only asks: is the ALREADY-CHOSEN drop-12 speedup real once the
three confounds above are closed?
"""

from __future__ import annotations
