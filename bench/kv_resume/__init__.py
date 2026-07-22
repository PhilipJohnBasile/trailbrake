"""Clean, same-prompt cold-vs-resume ABBA for trailbrake's KV-cache RESUME
claim (reusing a cached KV prefix vs paying a cold prefill).

Replaces an un-citable ad hoc benchmark of the ~142x TTFT claim that a
red-team review ruled WOUNDED on three independent grounds: N=1 (a single
sample, no interval at all); the cold control was measured against a
DIFFERENT prompt than the resume arm (so the delta could just as easily be a
prompt-length/content difference as a caching effect); and TTFT accounting
never stated what wall-clock it did or didn't cover (process start? model
load? the KV-cache lookup itself? the first decode step?). This package
fixes all three at once rather than patching the original script:

- ``common.py`` -- the ABBA schedule builder (randomized per-block lead
  assignment, so which arm is "A" in a given ABBA block is not fixed --
  guards against thermal/scheduler drift silently favoring whichever arm
  happens to run first, same rationale as bench/run_campaign1.py's own
  ``block_order``), the one explicit ``TTFT_DEFINITION`` string every trial
  in both arms is measured against, and ``run_real_trial`` -- the real,
  GPU-gated trial executor built entirely out of already-established bench
  infrastructure (``bench.util.post_stream_completion``,
  ``bench.contenders.trailbrake.TrailbrakeAdapter``): an untimed flush (a
  different prompt) or prime (the identical target prompt) request runs
  immediately before every timed request, forcing a guaranteed cache MISS
  for a cold trial or a guaranteed cache HIT for a resume trial, on ONE
  trailbrake server process that is started once and never restarted
  mid-sequence -- so "fresh process vs warm process" is never a confound,
  only the KV-cache hit-vs-miss decision itself varies between arms.
- ``stats.py`` -- dependency-free (stdlib ``random``/``statistics`` only,
  matching bench/analysis.py's and bench/sinq_eval/bootstrap_raw.py's own
  no-numpy/no-scipy percentile-bootstrap convention) per-arm median+CI and a
  bootstrap CI on the cold/resume median speedup ratio -- the number this
  package exists to make trustworthy enough to cite in place of the original
  ~142x figure.
- ``run_kv_resume.py`` -- the CLI. Real run is GATED on the GPU being clear
  (mirrors bench/layer_skip/common.py's own
  ``GPU_POLL_PATTERN``/``wait_for_gpu_clear`` exactly, reused not
  reinvented). ``--self-test`` validates the ABBA scheduling, the
  flush-vs-prime cache-forcing decision, and the bootstrap stats end to end
  on scripted mock TTFT samples -- no model, no GPU, no HTTP, no server
  process.
"""

from __future__ import annotations
