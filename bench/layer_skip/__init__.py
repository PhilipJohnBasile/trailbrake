"""THE decisive model-surgery experiment: does dropping whole decoder layers
give trailbrake a real decode-speed win?

Mechanism under test lives entirely in src/mlx_engine/{config,models/qwen3}.py
(`Transformer.skip_layers` -- a runtime bitmask, no retraining, no weight
rewrite; see that class's own docstring). This package only decides WHICH
layers to skip and measures what happens:

- ``common.py`` -- shared infrastructure: the GPU-clear gate (mirrors
  bench/sinq_eval/run_heavy_sweep.py's poll_gpu_clear/wait_for_gpu_clear
  almost exactly), model loading with skip_layers injected, the
  hidden-state-capturing forward pass (cosine prefilter) and the
  teacher-forced logp forward pass (ablation ranking / perplexity), the
  calibration/held-out corpus split, and a dependency-free long-generation
  repetition detector.
- ``select_candidates.py`` -- Stage 1: cosine-prefilter near-identity layers
  on a calibration set, THEN rank the shortlist by ACTUAL one-block ablation
  KL/NLL-delta vs the full model, greedily re-ranking after each simulated
  deletion (the best next-drop changes as layers are removed). Writes
  ``results/candidate_ranking.json``.
- ``run_sweep.py`` -- Stage 2: for drop-counts 0/4/8/12/16 (prefixes of the
  greedy drop order), measure decode tok/s (GATED on the GPU being clear --
  contended timing numbers lie), held-out perplexity, campaign2 task-score,
  and a 500+-token long-generation degeneration check. No healing in this
  pass (the external reviewer: no-heal sweep first). Writes
  ``results/sweep_results.json``, checkpointed per drop-count.

Why this lever, in one sentence: decode on this box is bandwidth-bound by
the ~17GB weight read (~81% of decode bytes per the frontier-levers notes's
own table); every engine-side lever tried so far (KV quantization, fused
quantized SDPA) only touches the ~19% KV side. Dropping whole decoder layers
removes whole weight tensors from the per-token read -- the one lever that
reaches the dominant 81%.
"""

from __future__ import annotations
