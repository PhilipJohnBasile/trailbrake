# Competitive validation — 2026-07-18

## Verdict

trailbrake 0.2 is faster end to end than the tested current oMLX and Rapid-MLX
builds on two deliberately narrow tracks: deterministic, single-request,
short-prompt Qwen3-0.6B-4bit and Qwen3-8B-4bit generation on this M5 Max. The
underlying 112 generated token IDs match the independent `mlx-lm` reference and
both competitors.

This is not evidence that trailbrake is a better general-purpose server. oMLX and
Rapid-MLX have continuous batching, much broader model and API coverage,
persistent/paged cache systems, speculative paths, and mature multi-client
schedulers that trailbrake does not yet implement.

## Host and reproducibility caveat

- Apple M5 Max, 128 GiB unified memory, 18 logical CPUs
- macOS 27.0, build `26A5378n`
- MLX 0.32.0
- `pmset -g therm`: no thermal or performance warnings
- The machine was not idle. PID 70568, an unrelated model-container build,
  held roughly one CPU core throughout. background apps and WindowServer were also
  active. Runs were sequential rather than randomized.

The results below are useful engineering evidence, not publication-quality
benchmarks. Re-run on an idle host with randomized target order before making a
public performance claim.

## Primary model and request contract

- Checkpoint: `mlx-community/Qwen3-0.6B-4bit`, revision
  `73e3e38d981303bc594367cd910ea6eb48349da8`
- Weight SHA-256:
  `392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2`
- Config SHA-256:
  `15d3ac26c043ae477273ed5802ee0f0b33bb14f18c9d3dd70910c02d906e3f1f`
- Architecture: 28 dense layers, hidden size 1024, 16 query heads, 8 BF16 KV
  heads, head dimension 128, native context 40,960
- Raw prompt: `Implement an LRU cache in Python`
- Prompt token IDs: `[62980, 458, 444, 36003, 6500, 304, 13027]`
- Output: exactly 112 tokens, EOS ignored until the requested length
- Sampling: temperature 0, top-p 1, top-k 0, min-p 0, penalties 0/1, seed 0
- Batch/concurrency: one request and one sequence
- Disabled: prompt/prefix cache, response cache, speculative decode, PFlash,
  thinking, tool parsing, reasoning parsing, multimodal routing
- KV dtype: BF16
- Warmup/measured runs: 2/7
- HTTP transport: one persistent HTTP/1.1 connection and per-token SSE where
  the server supports it

The comma-separated output-token-ID SHA-256 was
`fd20b0e2c9ff05dc7fd0fa7f5c3d0437edfbaf2bb209268121fc9467d47f41d6`.
The raw UTF-8 continuation SHA-256 was
`88e20ae54b8b8543038535d8be897eb2833e1f769ad270f9cb952453cd06a746`.

## Versions tested

| Target | Version/build | Runtime |
|---|---:|---|
| trailbrake | 0.2.0, current workspace | Python 3.13.14, MLX 0.32.0 |
| Rapid-MLX | 0.10.12, commit `d56ae629` | Python 3.12.13, MLX 0.32.0, mlx-lm 0.31.3 |
| oMLX | 0.5.1, Homebrew build `260712191424-macos26-27` | embedded Python 3.11, MLX 0.32.0, mlx-lm 0.31.3 |
| Reference | mlx-lm 0.31.3 | Python 3.14.6, MLX 0.32.0 |

The latest releases were checked on the test date: [oMLX
0.5.1](https://github.com/jundot/omlx/releases/tag/v0.5.1) and [Rapid-MLX
0.10.12](https://github.com/raullenchai/Rapid-MLX/releases/tag/v0.10.12).

The measurements in this report were taken against an earlier trailbrake
snapshot (v0.2.0); file contents have since changed. Treat this as a
historical validation record, not a live self-check of the current tree —
whose exact state is pinned by this repository's release commit.

## 0.6B current streaming A/B: trailbrake versus Rapid-MLX 0.10.12

The same `scripts/compare_http.py` client measured both targets. It timestamps
the first non-empty content event, drains the complete chunked response before
reusing the connection, requires exact usage, and rejects output-length drift.

| Metric | trailbrake 0.2 | Rapid-MLX 0.10.12 | trailbrake delta |
|---|---:|---:|---:|
| Median decode tokens/s | 501.477 | 410.947 | +22.03% |
| Decode range | 496.548–504.831 | 394.041–416.348 | — |
| Decode coefficient of variation | 0.55% | 1.72% | — |
| Median client TTFT | 8.849 ms | 19.509 ms | 54.64% lower |
| Median end-to-end time | 230.195 ms | 288.930 ms | 20.33% lower |
| Median end-to-end output tokens/s | 486.544 | 387.637 | +25.52% |
| Peak Metal memory | 368.0 MB | 370.0 MB | effectively tied |
| Raw UTF-8 output hash | `88e20a…a746` | `88e20a…a746` | exact |

Rapid's peak came from its `/metrics` gauge, while the trailbrake number came
from `mx.get_peak_memory()`. A later allocator audit established that the
latter is an active-allocation high-water only and excludes freed Metal
buffers retained in MLX's allocator cache. The two historical values are
therefore not comparable measures of process footprint. Treat this memory row
as uncalibrated, not as evidence of parity or a win.

### trailbrake command

```bash
trailbrake serve \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port 18080 \
  --context 32768 \
  --prefill-chunk 2048 \
  --no-prompt-cache

python scripts/compare_http.py \
  --base-url http://127.0.0.1:18080 \
  --model mlx-community/Qwen3-0.6B-4bit \
  --prompt 'Implement an LRU cache in Python' \
  --tokens 112 --warmups 2 --runs 7
```

### Rapid-MLX command

```bash
RAPID_MLX_TELEMETRY=0 rapid-mlx --no-telemetry serve "$MODEL" \
  --served-model-name qwen3-0.6b-4bit \
  --host 127.0.0.1 --port 18082 --log-level INFO \
  --max-num-seqs 1 --max-concurrent-requests 1 \
  --prefill-batch-size 1 --completion-batch-size 1 \
  --disable-prefix-cache --kv-cache-dtype bf16 \
  --kv-disk-checkpoint-interval 0 --stream-interval 1 \
  --max-tokens 112 --no-spec-decode --pflash off --no-thinking \
  --no-tool-call-parser --no-reasoning-parser --no-mllm \
  --chunked-prefill-tokens 0 --prefill-step-size 2048 \
  --default-temperature 0 --default-top-p 1 --default-top-k 0 \
  --default-min-p 0 --default-repetition-penalty 1 \
  --default-presence-penalty 0 --default-frequency-penalty 0

python scripts/compare_http.py \
  --base-url http://127.0.0.1:18082 \
  --model qwen3-0.6b-4bit \
  --prompt 'Implement an LRU cache in Python' \
  --tokens 112 --warmups 2 --runs 7
```

## 0.6B oMLX 0.5.1 result

oMLX's default balanced-burst policy coalesced this 112-token response into
three visible content chunks. Its internal post-buffer decode timer therefore
reported roughly 840 tokens/s, but that excludes the work completed before the
first visible chunk and is not comparable to per-token streaming decode.

The client-observed measurements remain useful:

- Median visible TTFT: 177.779 ms with balanced-burst streaming
- Median non-streaming wall time: 310.981 ms
- Median non-streaming throughput: 360.151 output tokens/s
- Direct embedded-engine wall time: 309.682 ms
- Underlying token IDs: exact match

Current-source trailbrake's matching seven-run non-streaming median was 222.716 ms,
or 502.882 output tokens/s. On this track trailbrake therefore had 28.38% lower wall
time and 39.63% higher end-to-end throughput than oMLX. oMLX's public HTTP path
stripped the leading space from the continuation; its embedded engine retained
the same underlying token IDs.

The oMLX server was run with one concurrent request, cache disabled, no
Hugging Face cache discovery, prefill step 2048, completion batch one, and its
default non-speculative Qwen3 dense path. Its current documentation describes
the much broader [continuous-batching and tiered hot/SSD cache
stack](https://github.com/jundot/omlx/blob/ed8337ebb4a295df6db8dbd525a09e6066f8c473/README.md#L238-L258),
which this smoke test intentionally does not exercise.

## 8B current streaming A/B

The second track used the same prompt, sampling, output length, cache settings,
warmups, measured runs, persistent client, and 32K configured context with the
pinned `mlx-community/Qwen3-8B-4bit` revision
`545dc4251c05440727734bcd94334791f6ab0192`.

- Payload size: 4,623,784,971 bytes (4.31 GiB)
- Weight SHA-256:
  `f2d29621aab300336ad645567ff38c42aac755513006ef4e8a579cf7ef5256d8`
- Config SHA-256:
  `e5485285fd7e289e76e9cffa112f6dc2e3426519082f7db9b69041589f81a218`
- Architecture: 36 dense layers, hidden size 4096, 32 query heads, 8 BF16 KV
  heads, head dimension 128, native context 40,960
- Full 112-token little-endian uint32 hash:
  `0886fc62fa71e33d09e3c9dd336fe6accc922ada31d9ac0e98356692aaeef40f`
- Raw UTF-8 continuation hash:
  `74a1a10247cabea15e6bd4512608646dfe4dd1c6b8470bc81e1295ef2dbdaf6f`

All three HTTP servers returned the same raw continuation, and trailbrake's complete
112 token IDs matched `mlx-lm` exactly.

| Metric | trailbrake 0.2 | Rapid-MLX 0.10.12 | oMLX 0.5.1 |
|---|---:|---:|---:|
| Median decode tokens/s | 98.282 | 96.439 | not comparable¹ |
| Decode range | 97.040–99.154 | 95.410–96.841 | not comparable¹ |
| Decode coefficient of variation | 0.67% | 0.45% | — |
| Median client TTFT | 35.490 ms | 47.373 ms | 216.298 ms¹ |
| Median end-to-end time | 1,164.573 ms | 1,197.366 ms | 1,224.467 ms |
| Median end-to-end output tokens/s | 96.173 | 93.539 | 91.468 |
| Peak Metal memory | 4,659.7 MB | 4,670.0 MB | not exposed comparably |
| Raw UTF-8 output hash | `74a1a1…af6f` | `74a1a1…af6f` | `74a1a1…af6f` |

¹ oMLX again emitted only three balanced-burst content chunks. Its measured
post-first-chunk rate was about 110 tokens/s, but that window omits generation
performed before the first visible burst. Only its client-observed TTFT and
end-to-end result are used.

On this 8B track:

- trailbrake had 2.82% higher end-to-end throughput and 25.08% lower TTFT than
  Rapid-MLX.
- trailbrake had 5.14% higher end-to-end throughput and 4.89% lower wall time than
  oMLX.
- trailbrake's decode rate was only 1.91% above Rapid-MLX. That is close enough to
  noise that it should be described as core parity, not a kernel-performance
  win.
- trailbrake and Rapid-MLX had effectively identical peak Metal memory.

The trailbrake 32K memory plan estimated a 4.50 GiB maximum KV cache and retained
88.81 GiB of configured headroom. The short request allocated only its rounded
request capacity rather than the full 32K cache.

## Correctness gates

- 40 local tests pass *(count as of the v0.2.0 snapshot this report validates;
  the current tree carries 309 test functions)*, including MLX cache growth/reservation, exact-cache
  expansion fallback, reset invariants, chunked causal prefill, sampling
  boundaries, real loopback JSON/SSE framing, idle keep-alive isolation, request
  body error handling, serialized generation under concurrent connections, usage
  accounting, chat rendering, and error handling.
- The canonical 112-token greedy output matches independent `mlx-lm` token for
  token. Its little-endian uint32 token hash is
  `33235cd618be0ace907f3b7258bdc5585392f904c690ef1eb54ad09b8dc3ff9c`.
- The full 8B 112-token output also matches `mlx-lm` exactly, with hash
  `0886fc62fa71e33d09e3c9dd336fe6accc922ada31d9ac0e98356692aaeef40f`.
- A 2,700-token prompt crossed multiple KV allocation blocks. Prefill chunk
  sizes 256 and 2,048 produced the same 32-token hash, and that hash matched
  `mlx-lm`:
  `a7457b0c78f70f08e6044351a6f1d5990d36ab9a418c9162e771f797e3dec3d9`.
- Exact repeated-prompt cache output matches cold generation and skips prefill.
- Partially shared prompts are deliberately recomputed. Reusing an arbitrary
  prefix changed prefill reduction shapes and was observed to flip greedy
  tokens through floating-point drift, so that optimization was removed rather
  than weakening the deterministic contract. *(Since superseded: the current
  engine ships longest-common-prefix reuse again, restricted to the two
  boundary positions proven drift-safe plus chunk-boundary rounding for
  interior matches — the drift finding above is why those restrictions exist.
  See docs/ARCHITECTURE.md.)*
- The checkpoint's Qwen3 chat template matches the server-rendered system,
  user, assistant, and tool-role prompts in the exercised cases.

## What changed after the initial audit

The original 0.1 path failed on MLX 0.32 because it called an obsolete cache
update API. After that correctness fix, its early 112-token diagnostic was
roughly 354 tokens/s. Version 0.2 adds:

- a bounded BF16 KV cache with request-sized reservation and exact prompt reuse;
- full-context capacity planning without full-context eager allocation;
- chunked prefill that avoids unused vocabulary projections;
- asynchronous one-token decode lookahead;
- linear-time incremental detokenization;
- independent-reference token parity;
- robust safetensor/config validation;
- deterministic sampling validation and minimum-token EOS suppression;
- persistent HTTP/1.1 JSON and chunked SSE completion/chat endpoints;
- checkpoint-native sandboxed chat-template rendering;
- a reusable cross-server HTTP benchmark client.

The highest-impact performance defect was eager 32K KV allocation. Before the
fix, the optimized decode path fell to roughly 424 tokens/s and peaked near
4.095 GB. The final short request reserves one 256-token block per layer: about
28 MiB of allocated KV, roughly 368 MB total Metal peak, and about 500–524
tokens/s in repeated diagnostics while retaining 32K/40,960 configured-context
capability.

## Scope trailbrake still loses

The current trailbrake generation path is serialized and Qwen3-dense-only. Its
threaded HTTP layer prevents idle keep-alive clients from blocking unrelated
connections, but it does not compete with:

- oMLX's multi-model management, continuous batching, VLM/OCR/embedding and
  reranking paths, dashboard, copy-on-write block cache, or restart-persistent
  SSD cache;
- Rapid-MLX's continuous batching, broad OpenAI/Anthropic routes, multimodal and
  audio paths, radix/hybrid caches, response cache, or broad model adapters.
  *(This list originally included Rapid-MLX's speculative decoding; trailbrake
  has since shipped its own opt-in external-drafter path — `TB_DRAFT_MODEL`,
  receipt in `bench/spec_decode/results/`.)*

Rapid-MLX's current README explicitly advertises [continuous batching, prompt
cache, and its wider API
surface](https://github.com/raullenchai/Rapid-MLX/blob/d56ae629a9c4fd6d76ef713a7342bd1bf19a8dad/README.md#L270-L291).
The independent `mlx-lm` reference also supports [thousands of Hub models,
fine-tuning, distributed execution, and batch
generation](https://github.com/ml-explore/mlx-lm#readme), none of which are trailbrake
0.2 goals.

## Evidence required for a broader claim

Before saying “better than oMLX or Rapid-MLX” without qualification, run an
idle-host, randomized paired matrix with at least:

1. A Qwen3 32B checkpoint in addition to the completed 0.6B and 8B tracks.
2. Short, 2K, 16K, and near-limit prompts.
3. 128, 512, and 2,048 generated tokens.
4. Concurrency 1, 2, 4, and 8 with latency percentiles and aggregate throughput.
5. Cold prefill, exact cache hit, shared-prefix agent turns, and restart cache.
6. Completion, chat-template, tool-call, cancellation, disconnect, and
   backpressure correctness.
7. A multi-hour memory/thermal soak.

The present defensible statement is: **trailbrake 0.2 wins end to end on the
tested deterministic B=1 Qwen3 0.6B and 8B short-request tracks, while oMLX and
Rapid-MLX remain substantially more capable servers overall.**

## Methodology input from internal research notes

Internal research notes informed three choices but were not treated
as competitor benchmark evidence:

- separate cold and cache-hit tracks;
- use bounded chunked prefill to avoid transient-memory cliffs;
- require a paired multi-prompt matrix before generalizing a small speedup.

The specific internal notes are not part of this public release.
