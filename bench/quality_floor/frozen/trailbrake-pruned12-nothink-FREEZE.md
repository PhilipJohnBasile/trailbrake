# FROZEN RELEASE CANDIDATE — `trailbrake-pruned12-nothink`

**Status: NON-DEPLOYABLE release candidate.** PASS on the pre-registered initial
coding/long-context/tool-call quality-floor screen (frozen 2026-07-19). **This
record does not include a safety/refusal evaluation** -- the quality-floor
harness this candidate was screened against covers capability dimensions only
(coding, long-context, tool/format adherence); treat this candidate as
non-deployable pending an independent safety review before any canary traffic.
Ruling authority: external review, 2026-07-19.

## Frozen configuration (the artifact)

| field | value |
|---|---|
| artifact id | `trailbrake-pruned12-nothink` |
| base model | `mlx-community/Qwen3-32B-4bit` |
| model snapshot revision (content-addressed weight hash) | pinned HF Hub snapshot revision (see local cache manifest) |
| quantization | MLX 4-bit (as published in the snapshot) |
| pruning mechanism | runtime layer-skip bitmask, **no retraining** (empty skip-set = bit-identical stock); trailbrake engine 0.2.6 |
| **removed layer IDs (the skip-set)** | `[10, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 29]` (12 of 64 layers, 18.75%) |
| removed-layer greedy order (first 12 of the ranking) | `[19, 20, 22, 13, 23, 18, 24, 10, 17, 21, 16, 29]` |
| thinking mode | **no-think default** (`_DEFAULT_ENABLE_THINKING=False`); template injects a literal empty `<think>\n\n</think>\n\n` into the prompt so completions never contain a think block; runtime-verified 2026-07-19 (checks A–D PASS) |
| sampling for all gate evals | greedy, `temperature=0` (deterministic; per-prompt output is a behavioral fact, not a sample) |
| trailbrake code commit | pre-release commit (private dev history; not present in this export) |
| context / generation limits | context_length 8192; gate max_tokens per dimension as in `bench/quality_floor/*` |

## Initial quality-floor screen result (the PASS being frozen)

Measured 2026-07-19, the quality-floor results (measured internally; not shipped in this public release),
no-think, dense drop-0 as same-run control:

| dimension | drop-12 result |
|---|---|
| coding | PASS (pass_rate 0.875, ≥ floor 0.75) |
| long-context recall | PASS (recall 1.0) |
| tool-call / format | PASS (adherence 1.0) |

## Provenance
Initial screen the quality-floor results (measured internally; not shipped in this public release); sweep
`bench/layer_skip/results/sweep_results.json`; no-think verify 2026-07-19 (PASS
A–D); external release review, 2026-07-19.
