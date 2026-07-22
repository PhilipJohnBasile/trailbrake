# Engine architecture

## Admission before allocation

`hardware.py` rejects unsupported hosts before importing model code or
allocating weights. The accepted family is generation M5 or later and tier Max
or Ultra. The narrow hardware floor is a product decision, not a temporary
limitation.

## Planning before loading

`memory.py` resolves the exact indexed safetensor shards, estimates KV storage
from the checkpoint activation dtype, reserves memory for macOS and an attached
development application, and configures MLX memory/cache/wired limits. A plan
that does not fit fails before loading a shard. Contexts beyond the declared
model limit and unimplemented RoPE scaling are rejected rather than silently
producing incorrect positions.

## Runtime boundary

The runtime imports `mlx.core` and `mlx.nn` directly. Model weights must already
be in MLX safetensor layout. Tokenization uses the Rust `tokenizers` package;
it is not involved in model execution.

## Generation pipeline

Prefill is split into bounded chunks. Intermediate chunks materialize cache
state without evaluating an unused vocabulary projection; the final prompt
token produces the first sampled logits. Decode keeps one token of asynchronous
GPU lookahead so CPU detokenization and streaming can overlap the next model
step. MLX's fused `"causal"` attention sentinel avoids rebuilding an additive
mask in every layer.

The serialized engine owns a capacity-bounded, multi-slot KV pool
(`InferenceEngine._slots`, default `TB_PROMPT_CACHE_SLOTS=4`, RAM-capped by
`TB_PROMPT_CACHE_MAX_GB`): each slot is an independent, full-context-length
set of per-layer caches with its own token history. A new request is matched
against every slot's longest common token-id prefix (`_best_slot_match`); the
best match's slot has its cache rewound to that length and only the
unmatched suffix is prefilled, reserving the rounded prompt-plus-output
capacity as before. A request with no match clearing the reuse floor evicts
the least-recently-used slot for a fresh prefill. After generation, the
active slot's history is extended with what was generated, so the next turn
of the same conversation finds its entire previous turn as a ready-made
prefix -- the common multi-turn-agent case this design targets.

Reuse is not unconditionally safe at an arbitrary offset: changing prefill
chunk boundaries can introduce enough floating-point drift to change greedy
tokens (`ml-explore/mlx#878`-class kernel nondeterminism, not something this
engine can fix). Two prefix positions are proven safe to reuse unrounded --
where a slot's own last prefill call stopped, and a slot's current full
length (pure decode continuation) -- documented in full, with the exact
argument, in `engine.py`'s own module docstring. Any other (interior) match
is rounded down to a `prefill_chunk_size` boundary before being reused,
matching the chunk boundaries a cold recompute of that span would use.
`matched_prefix_tokens`/`prefilled_tokens` (engine-level) and
`prompt_cached_tokens` (the same count, over HTTP) report how much of each
request was served from cache. This is per-process, in-memory reuse; it is
not a multi-tenant cache or a persistence layer.

Incremental output uses `tokenizers.decoders.DecodeStream`, avoiding quadratic
full-prefix decoding and handling split UTF-8 byte sequences correctly.

## Serving boundary

HTTP socket handling is threaded so an idle keep-alive client cannot block
health checks or other connections. A generation lock still serializes model
work because the model and KV pool have one mutable lifecycle. The server
exposes completions and chat completions in JSON or chunked SSE, renders the
checkpoint's own chat template, and reports exact stream usage. Continuous
batching requires an explicit scheduler and is not implied by concurrent socket
handling.

## Model adapters

Adapters own only architecture-specific modules and weight naming. The engine,
sampling, memory plan, telemetry, CLI, and server remain model-agnostic.

Version 0.2 implements Qwen3 dense. Planned adapters:

1. Qwen3.5/3.6 dense Gated DeltaNet
2. Qwen3.5/3.6 MoE
3. GLM MoE/DSA with bounded expert residency

Each adapter must pass a deterministic logit comparison against an independent
reference before performance work begins.
