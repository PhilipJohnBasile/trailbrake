"""THE shipping gate for bench/layer_skip's decode-speed/quality Pareto sweep.

The shipping-path dependency this package answers (quoted verbatim from the
governing requirement): pick "the least-pruned point meeting a predefined
coding-quality floor," then "run a compact regression pack." bench/layer_skip/
answers "does dropping layers make trailbrake faster, and how much does its OWN
narrow eval (perplexity + campaign2 task-score + a long-generation
degeneration check) degrade" -- it does not answer "is a given Pareto point
good enough to ship as the daily-driver coding model." This package is that
second, separate question, pre-registered BEFORE this harness scored anything
real (see the quality-floor design notes for the thresholds and their
justification). This package covers capability dimensions only (coding,
long-context, tool/format); it makes no safety/refusal claim.

- ``floor_spec.py`` -- the registered quality floor itself: numeric
  thresholds per dimension (matching the quality-floor design notes
  section-for-section) and ``evaluate_floor``, a pure function from a
  candidate's + baseline's per-dimension scores to a PASS/FAIL verdict with
  named, auditable checks (never a single opaque boolean).
- ``coding.py`` -- dimension (a): campaign2's 8 category=="code" unit_test
  tasks. Reuses bench/campaign2/scoring.py's verifiers; reuses an
  already-measured bench/layer_skip/results/sweep_results.json entry's own
  task_scores when available (zero added GPU cost) instead of re-running
  generation, since the sweep already exercises exactly these 8 tasks.
- ``long_context.py`` -- dimension (b): a dependency-free, seeded,
  needle-in-a-haystack long-input recall/consistency check (does pruning
  break long-context coherence?). Multiple needles at multiple depths per
  synthetic document; scored by exact per-needle substring match plus a
  per-document "were ALL needles recalled together, not just some"
  consistency signal.
- ``tool_format.py`` -- dimension (c): tool-call adherence against the
  checkpoint's OWN native Qwen3 tool-calling chat-template convention
  (`<tool_call>{"name":...,"arguments":...}</tool_call>`, verified directly
  against this repo's checkpoint's tokenizer_config.json, not assumed from a
  generic Hermes-format memory) plus plain strict-JSON format-adherence
  tasks with exactly-checkable expected values.
- ``common.py`` -- shared, mlx-import-free-at-module-load helpers: the
  tools-aware chat-template renderer (mirrors bench/layer_skip/common.py's
  own `render_chat_prompt`, extended with `tools=` passthrough -- kept as a
  separate small copy rather than editing that concurrently-owned module),
  a dependency-free repetition detector for the long-context bright-line
  check, and ``ScriptedEngine``, a canned-response fake used by
  ``run_quality_floor.py --self-test`` to prove the scoring/floor/
  candidate-selection plumbing end-to-end with no model and no GPU.
- ``run_quality_floor.py`` -- the CLI. Reads bench/layer_skip/results/
  sweep_results.json (falling back to candidate_ranking.json's
  sweep_drop_sets if the sweep hasn't produced measurements yet), scores
  every candidate skip-set across all three dimensions, and prints/writes the
  single least-pruned skip-set that clears every dimension's floor -- "sweep
  lands -> run_quality_floor.py on each candidate -> the shippable point
  falls out automatically." GATED on the GPU being clear (mirrors
  bench/layer_skip/common.py's `GPU_POLL_PATTERN`/`wait_for_gpu_clear`
  exactly, reused not reinvented) for the real run; `--self-test` bypasses
  the gate entirely (no model, no GPU, canned inputs only).
"""

from __future__ import annotations
