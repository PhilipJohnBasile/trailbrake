"""External-drafter speculative decoding for trailbrake's Qwen3-32B-4bit coding
tier -- measures whether mlx-lm's own `--draft-model` lever (a small model
drafts several tokens; the big model verifies all of them in ONE forward
pass; every token the big model would not itself have picked greedy is
discarded) is a real, LOSSLESS decode-speed win on this box. This lever is
expected to stack multiplicatively with bench/layer_skip's layer-pruning
lever (different bottleneck: drafting trades extra small-model compute for
fewer big-model forward passes, vs. layer-skip's fewer-weights-read-per-pass).

Mechanism under test lives entirely in mlx-lm's own
`mlx_lm.generate.speculative_generate_step` -- confirmed by reading the
local clone at a local mlx-lm checkout, not assumed: both mlx_lm/generate.py's
CLI (`--draft-model`/`--num-draft-tokens`) and mlx_lm/server.py's HTTP path
build on that same generator. trailbrake deliberately does not
depend on mlx-lm itself -- see bench/contenders/mlx_lm_baseline.py's own
docstring: "the whole point of trailbrake is 'no mlx-lm runtime
dependency'". This package follows that file's own established pattern for
the same problem: `uv run --with mlx-lm python ...` resolves an isolated,
cached mlx-lm environment on demand, rather than adding mlx-lm to
pyproject.toml or this repo's own venv.

Registered drafter: Qwen3-0.6B-4bit (mlx-community, same quantization
family as the target, already cached locally), 66-72% acceptance expected
per prior registration.

- ``common.py`` -- pure-Python, zero-mlx-import accounting: EXACT (not
  approximated) acceptance-rate reconstruction from mlx-lm's own
  `(token, logprobs, from_draft)` output stream (see
  `compute_acceptance_stats`'s docstring for the round-boundary math),
  decode-tok/s arithmetic (mirrors src/mlx_engine/engine.py's
  `GenerationStats.decode_tokens_per_second` formula exactly -- not
  reinvented), the lossless token-sequence comparison, end-to-end
  aggregation of one variant's repeat-run results, and the subprocess
  boundary to the mlx-lm worker (invocation + defensive stdout parsing,
  itself factored so the parsing half is self-testable without a real
  subprocess). Fully exercised by
  ``run_spec_decode.py --self-test``, with zero mlx, mlx-lm, subprocess, or
  17GB-checkpoint dependency.
- ``_mlx_lm_worker.py`` -- standalone (zero `bench.*` imports) script that
  actually calls `mlx_lm.load` / `mlx_lm.generate.generate_step` /
  `mlx_lm.generate.speculative_generate_step`; the only file in this
  package that imports mlx-lm or mlx. Runs exclusively inside the ephemeral
  `uv run --with mlx-lm` environment, invoked as a subprocess -- never
  imported directly by anything else in this package.
- ``run_spec_decode.py`` -- CLI entry point: GPU-clear gate (reuses
  bench/layer_skip/common.py's `wait_for_gpu_clear`/`GPU_POLL_PATTERN`
  exactly, not reinvented), runs the baseline (target-only) and speculative
  (target+drafter) variants each via one worker subprocess -- model(s)
  loaded ONCE per variant, with `--warmups` discarded plus `--runs`
  measured generations inside that SAME process (mirrors bench/layer_skip's
  own "load once, measure many" convention and cli.py's own
  `--reuse-prompt-cache`-off-by-default methodology, rather than paying a
  fresh ~17GB weight load per repeat measurement) -- computes acceptance
  rate, decode tok/s (with vs without the drafter), and the losslessness
  check, and writes results/spec_decode_results.json.
"""

from __future__ import annotations
