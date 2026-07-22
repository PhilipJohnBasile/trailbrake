# trailbrake — product requirements

## Problem

High-end Apple Silicon can run models that once required server GPUs, but most
local runtimes optimize for a wide range of machines. That forces conservative
defaults and compatibility paths onto M5 Max-class hardware.

## User

An engineer or researcher using an M5 Max or later Max/Ultra Mac for local
coding agents, long-context inference, and large MLX checkpoints.

## Product promise

trailbrake admits only machines at or above its performance floor,
calculates whether the requested model and context fit before loading, and runs
the model through a direct MLX execution path with measurable memory and speed
telemetry.

## Version 0.2 requirements

1. Reject macOS hosts below M5 Max class before model allocation.
2. Require one explicit local MLX model path.
3. Reject GGUF and unsupported model architectures.
4. Plan model, KV, runtime, cache, application, and OS memory separately.
5. Run a Qwen3 dense checkpoint with greedy and top-p generation.
6. Expose streaming CLI output plus loopback completion and chat-completion APIs.
7. Benchmark exactly 112 output tokens across repeated warm runs.
8. Report TTFT, median decode speed, range, and peak MLX memory.
9. Preserve correctness ahead of unverified optimization claims.
10. Reuse allocated KV buffers and exact repeated prompts in the serialized
    single-session engine without weakening deterministic output parity.
11. Emit exact streamed token usage and distinguish `stop` from `length`.

## Non-goals for version 0.2

- Intel, base-M, or Pro-tier support
- CUDA or Linux inference
- CPU fallback inference
- GGUF or llama.cpp integration
- model downloading or conversion
- training or fine-tuning
- a graphical interface
- concurrent request scheduling
- multi-tenant or restart-persistent prompt caching

## Native acceptance criteria

- `trailbrake doctor` admits an M5 Max and rejects an M4 Max.
- `trailbrake plan` refuses a model/context pair that exceeds the safe budget.
- Greedy Qwen3 output tokens match an independent MLX reference.
- Cached and uncached logits match within the declared tolerance.
- Greedy output token IDs match the independent reference through 112 tokens.
- Exact repeated-prompt cache reuse matches a fresh uncached generation.
- Five 112-token runs complete without memory growth or token-count drift.
- The demo can show doctor, plan, generation, and benchmark evidence in under
  three minutes.

## Next architecture milestone

Add Qwen3.5/3.6 Gated DeltaNet support with an independent recurrence oracle,
then replace only the proven hot recurrence with a custom Metal kernel. MoE
support follows after the dense hybrid path is correct.
