#!/usr/bin/env python3
"""THE decisive benchmark: FUSED quantized-SDPA (MLX PR #3026) vs A1
(`int8_composition`, the unfused 3-op composition) vs `fp16` on Qwen3-32B
decode-shaped attention.

Context: `the MLX-contribution feasibility notes` and the
2026-07-19 overnight validation session (banked in
`internal benchmark notes`) found (a)
A1 is quality-safe but REGRESSES -1.77% at 16K decode tok/s because its
3-dispatch + materialized-attention-scores tax grows with context, and (b)
MLX PR #3026's fused kernel (`mx.fast.quantized_scaled_dot_product_attention`)
builds clean and reaches Qwen3-32B's real decode shape (head_dim=128, GQA
8:1, query_sequence_length=1) via the genuine fused kernel, not its
fallback. This script is the registered next step: a real, paired,
kernel-level + decode-loop-simulation benchmark of all three arms.

REQUIRES a build of MLX with PR #3026 (`mx.fast.quantized_scaled_dot_product_attention`
present in `mx.fast`) -- trailbrake's own pinned stock `mlx>=0.32.0,<0.33` does not
have it. Run under the custom-built venv, e.g.:

    PYTHONPATH=src <mlx-quant-sdpa-venv>/bin/python bench/fused_sdpa_kernel_benchmark.py

Four phases, in order:
  1. Kernel-level attention timing: fp16 / int8_composition (A1) /
     fused_quantized (FUSED), N reps, arm order INTERLEAVED (shuffled per
     context, not blocked), one Metal-compilation warm-up per arm per
     context before timed reps. Batches `INNER_BATCH` independent calls
     (fresh query each, same KV snapshot) per timed sample and syncs once,
     matching how a pipelined/best-case decode-loop would overlap
     independent attention dispatches -- an intentionally optimistic ceiling
     read, distinct from phase 2's honestly-sequential simulation.
  2. Decode-loop simulation: real `KVCache`/`QuantizedKVCache` objects
     (production code, not a benchmark reimplementation), growing by one
     token per step for `DECODE_STEPS` sequential steps (each step's
     `mx.eval` is a real barrier -- no pipelining across steps, matching a
     real autoregressive loop's true dependency chain), at each of the 5
     registered context points. Gives effective attention-only tok/s per
     arm -- explicitly NOT end-to-end decode tok/s (no MLP/weights involved
     here at all).
  3. Peak memory per arm per context (sequential, not interleaved --
     `mx.get_peak_memory` is process-global, so interleaving would
     conflate arms).
  4. Kernel-vs-fallback proof: mirrors
     `QuantizedScaledDotProductAttention::use_fallback`
     (`mlx/backend/metal/scaled_dot_product_attention.cpp:855-879` at commit
     `bfed86b`, branch `trailbrake/quant-sdpa` -- read directly, quoted in the
     docstring below) in pure Python against our exact runtime shapes, plus
     an empirical differential-timing check (FUSED at query_sequence_length=1
     vs a forced-fallback query_sequence_length=9, both against A1 at the
     same shapes) as a behavioral cross-check on top of the source read.

All three arms are timed under the SAME MLX build (build flags identical by
construction -- one interpreter, one `mlx.core` import, no cross-build
comparison). A1 and FUSED additionally read the byte-identical quantized
K/V storage for a given context (one `QuantizedKVCache`, `.backend`
flipped between arms -- not independently re-quantized per arm).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlx.core as mx  # noqa: E402

from bench.analysis import PairedDelta, bootstrap_ci, verdict_from_bootstrap  # noqa: E402
from mlx_engine.attention_backends import (  # noqa: E402
    FP16,
    FUSED_QUANTIZED,
    INT8_COMPOSITION,
    QuantizedKVCache,
    compute_attention,
)
from mlx_engine.config import ModelConfig  # noqa: E402
from mlx_engine.models.qwen3 import KVCache  # noqa: E402

MODEL_PATH = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/"
    "snapshots/bcaaf7f538adf166c1080a2befdb4f6019f66639"
).expanduser()

GROUP_SIZE = 64
BITS = 8
ARMS = (FP16, INT8_COMPOSITION, FUSED_QUANTIZED)
CONTEXTS = [
    ("0.5K", 512),
    ("4K", 4096),
    ("8K", 8192),
    ("16K", 16384),
    ("32K", 32768),
]
PRIMARY_CONTEXT = "16K"
SHIP_BAR_PERCENT = 3.0  # the external reviewer's +3%@16K end-to-end ship bar (kernel-level here; projected later)

KERNEL_N_REPS = 9
KERNEL_INNER_BATCH = 20
DECODE_N_REPS = 9
DECODE_STEPS = 32
INTER_TASK_SLEEP = 0.05
INTER_CONTEXT_SLEEP = 1.5
SEED = 20260719


def _bf16_randn(shape) -> mx.array:
    return mx.random.normal(shape).astype(mx.bfloat16)


@dataclass
class KernelTiming:
    context_label: str
    context_len: int
    per_call_seconds: dict  # arm -> list[float]


@dataclass
class DecodeSimTiming:
    context_label: str
    context_len: int
    tokens_per_second: dict  # arm -> list[float]


@dataclass
class MemoryResult:
    context_label: str
    context_len: int
    peak_bytes: dict  # arm -> int


def _synced_call(fn) -> float:
    """Run fn() (a zero-arg closure returning one or more mx.array outputs),
    force a GPU barrier via mx.eval, and return elapsed wall seconds."""
    t0 = time.perf_counter()
    out = fn()
    if isinstance(out, (list, tuple)):
        mx.eval(*out)
    else:
        mx.eval(out)
    return time.perf_counter() - t0


def run_kernel_level_benchmark(
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    *,
    n_reps: int = KERNEL_N_REPS,
    inner_batch: int = KERNEL_INNER_BATCH,
) -> list[KernelTiming]:
    print(f"\n=== PHASE 1: kernel-level attention timing (N={n_reps} reps, "
          f"inner_batch={inner_batch}, interleaved) ===", flush=True)
    scale = head_dim ** -0.5
    results: list[KernelTiming] = []

    for ctx_label, ctx_len in CONTEXTS:
        mx.random.seed(SEED)
        k_hist = _bf16_randn((1, n_kv_heads, ctx_len, head_dim))
        v_hist = _bf16_randn((1, n_kv_heads, ctx_len, head_dim))
        mx.eval(k_hist, v_hist)

        fp16_cache = KVCache(
            max_length=ctx_len, num_heads=n_kv_heads, head_dim=head_dim,
            dtype=mx.bfloat16, backend=FP16,
        )
        fp16_cache.reserve(ctx_len)
        fp16_keys, fp16_values = fp16_cache.update(k_hist, v_hist)

        quant_cache = QuantizedKVCache(
            max_length=ctx_len, num_heads=n_kv_heads, head_dim=head_dim,
            dtype=mx.bfloat16, group_size=GROUP_SIZE, bits=BITS, backend=INT8_COMPOSITION,
        )
        quant_cache.reserve(ctx_len)
        quant_keys, quant_values = quant_cache.update(k_hist, v_hist)
        mx.eval(*quant_keys, *quant_values)

        # Pre-generate distinct queries outside the timed region so RNG cost
        # never pollutes a timed sample, and so no two calls share an
        # identical input (defeats any accidental graph memoization).
        query_pool = [
            _bf16_randn((1, n_q_heads, 1, head_dim)) for _ in range(inner_batch)
        ]
        mx.eval(*query_pool)

        def batch_call(arm: str, pool=query_pool):
            if arm == FP16:
                return [
                    mx.fast.scaled_dot_product_attention(
                        q, fp16_keys, fp16_values, scale=scale, mask=None
                    )
                    for q in pool
                ]
            quant_cache.backend = arm  # flip between INT8_COMPOSITION / FUSED_QUANTIZED
            return [
                compute_attention(quant_cache, q, quant_keys, quant_values, scale=scale, mask=None)
                for q in pool
            ]

        # Warm-up: one batch call per arm (Metal shader-compile + allocator warm-up).
        for arm in ARMS:
            _synced_call(lambda a=arm: batch_call(a))

        tasks = [(rep, arm) for rep in range(n_reps) for arm in ARMS]
        rng = random.Random(SEED + ctx_len)
        rng.shuffle(tasks)

        per_call: dict = {arm: [] for arm in ARMS}
        for rep, arm in tasks:
            elapsed = _synced_call(lambda a=arm: batch_call(a))
            per_call[arm].append(elapsed / inner_batch)
            time.sleep(INTER_TASK_SLEEP)

        results.append(KernelTiming(context_label=ctx_label, context_len=ctx_len, per_call_seconds=per_call))
        medians = {arm: statistics.median(v) * 1e6 for arm, v in per_call.items()}
        print(f"  {ctx_label:>5} (kv_len={ctx_len:6d}): median us/call "
              f"fp16={medians[FP16]:8.2f}  A1={medians[INT8_COMPOSITION]:8.2f}  "
              f"FUSED={medians[FUSED_QUANTIZED]:8.2f}", flush=True)
        del k_hist, v_hist, fp16_cache, quant_cache, fp16_keys, fp16_values
        del quant_keys, quant_values, query_pool
        mx.clear_cache()
        time.sleep(INTER_CONTEXT_SLEEP)

    return results


def run_decode_loop_simulation(
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    *,
    n_reps: int = DECODE_N_REPS,
    m_steps: int = DECODE_STEPS,
) -> list[DecodeSimTiming]:
    print(f"\n=== PHASE 2: decode-loop simulation (N={n_reps} reps x {m_steps} "
          f"sequential steps, interleaved) ===", flush=True)
    scale = head_dim ** -0.5
    results: list[DecodeSimTiming] = []

    def simulate(arm: str, base_ctx_len: int, steps: int, seed: int) -> float:
        mx.random.seed(seed)
        max_len = base_ctx_len + steps
        if arm == FP16:
            cache = KVCache(
                max_length=max_len, num_heads=n_kv_heads, head_dim=head_dim,
                dtype=mx.bfloat16, backend=FP16,
            )
        else:
            cache = QuantizedKVCache(
                max_length=max_len, num_heads=n_kv_heads, head_dim=head_dim,
                dtype=mx.bfloat16, group_size=GROUP_SIZE, bits=BITS, backend=arm,
            )
        cache.reserve(max_len)
        k_hist = _bf16_randn((1, n_kv_heads, base_ctx_len, head_dim))
        v_hist = _bf16_randn((1, n_kv_heads, base_ctx_len, head_dim))
        mx.eval(k_hist, v_hist)
        cache.update(k_hist, v_hist)  # untimed: represents "already at this depth"

        t0 = time.perf_counter()
        for _ in range(steps):
            q = _bf16_randn((1, n_q_heads, 1, head_dim))
            k_new = _bf16_randn((1, n_kv_heads, 1, head_dim))
            v_new = _bf16_randn((1, n_kv_heads, 1, head_dim))
            keys, values = cache.update(k_new, v_new)
            out = compute_attention(cache, q, keys, values, scale=scale, mask=None)
            mx.eval(out)
        elapsed = time.perf_counter() - t0
        del cache, k_hist, v_hist
        mx.clear_cache()
        return elapsed

    for ctx_label, ctx_len in CONTEXTS:
        # Warm-up once per arm (untimed, short).
        for arm in ARMS:
            simulate(arm, ctx_len, steps=2, seed=SEED)

        tasks = [(rep, arm) for rep in range(n_reps) for arm in ARMS]
        rng = random.Random(SEED + ctx_len + 1)
        rng.shuffle(tasks)

        tok_s: dict = {arm: [] for arm in ARMS}
        for rep, arm in tasks:
            elapsed = simulate(arm, ctx_len, steps=m_steps, seed=SEED + rep)
            tok_s[arm].append(m_steps / elapsed)
            time.sleep(INTER_TASK_SLEEP)

        results.append(DecodeSimTiming(context_label=ctx_label, context_len=ctx_len, tokens_per_second=tok_s))
        medians = {arm: statistics.median(v) for arm, v in tok_s.items()}
        print(f"  {ctx_label:>5} (kv_len={ctx_len:6d}): median attn-tok/s "
              f"fp16={medians[FP16]:9.1f}  A1={medians[INT8_COMPOSITION]:9.1f}  "
              f"FUSED={medians[FUSED_QUANTIZED]:9.1f}", flush=True)
        time.sleep(INTER_CONTEXT_SLEEP)

    return results


def run_memory_benchmark(n_q_heads: int, n_kv_heads: int, head_dim: int) -> list[MemoryResult]:
    """Two distinct, deliberately-separated memory signals per arm/context:

    - `cache_nbytes`: exact, deterministic resident KV-cache bytes
      (`cache.nbytes`, no GPU high-water-mark subtlety at all) -- the direct
      "int8 KV uses fewer resident bytes" claim.
    - `attention_call_peak_bytes`: incremental GPU peak of ONE attention call
      given an ALREADY-BUILT, ALREADY-EVALUATED cache (`mx.reset_peak_memory`
      called only after the cache's construction and its own `mx.eval` have
      both completed, and after the transient bf16 source tensors are freed)
      -- isolates the materialized-attention-scores tax A1 pays and FUSED
      doesn't, rather than conflating it with cache-construction transients
      (an earlier version of this function reset peak memory BEFORE cache
      construction, which meant the quantized arms' peak included both the
      bf16 source tensors AND their quantized copy alive simultaneously,
      washing out the expected bytes-reduction signal -- fixed here).

      This is deliberately an active-allocation micro-metric, not a process
      footprint or OOM-safety signal. `mx.get_peak_memory()` excludes the
      retained Metal allocator pool.
    """
    print("\n=== PHASE 3: peak memory per arm per context (sequential) ===", flush=True)
    scale = head_dim ** -0.5
    results: list[MemoryResult] = []
    for ctx_label, ctx_len in CONTEXTS:
        cache_nbytes: dict = {}
        call_peak: dict = {}
        for arm in ARMS:
            mx.clear_cache()
            mx.random.seed(SEED)
            k_hist = _bf16_randn((1, n_kv_heads, ctx_len, head_dim))
            v_hist = _bf16_randn((1, n_kv_heads, ctx_len, head_dim))
            mx.eval(k_hist, v_hist)
            if arm == FP16:
                cache = KVCache(
                    max_length=ctx_len, num_heads=n_kv_heads, head_dim=head_dim,
                    dtype=mx.bfloat16, backend=FP16,
                )
            else:
                cache = QuantizedKVCache(
                    max_length=ctx_len, num_heads=n_kv_heads, head_dim=head_dim,
                    dtype=mx.bfloat16, group_size=GROUP_SIZE, bits=BITS, backend=arm,
                )
            cache.reserve(ctx_len)
            keys, values = cache.update(k_hist, v_hist)
            flat_kv = (
                (list(keys) if isinstance(keys, tuple) else [keys])
                + (list(values) if isinstance(values, tuple) else [values])
            )
            mx.eval(*flat_kv)
            del k_hist, v_hist
            mx.clear_cache()

            cache_nbytes[arm] = cache.nbytes

            mx.reset_peak_memory()
            q = _bf16_randn((1, n_q_heads, 1, head_dim))
            out = compute_attention(cache, q, keys, values, scale=scale, mask=None)
            mx.eval(out)
            call_peak[arm] = mx.get_peak_memory()

            del cache, keys, values, q, out
            mx.clear_cache()
        results.append(MemoryResult(
            context_label=ctx_label, context_len=ctx_len,
            peak_bytes={"cache_nbytes": cache_nbytes, "attention_call_peak_bytes": call_peak},
        ))
        print(f"  {ctx_label:>5}: cache MiB fp16={cache_nbytes[FP16] / 2**20:8.1f}  "
              f"A1={cache_nbytes[INT8_COMPOSITION] / 2**20:8.1f}  "
              f"FUSED={cache_nbytes[FUSED_QUANTIZED] / 2**20:8.1f}   |   "
              f"attn-call peak MiB fp16={call_peak[FP16] / 2**20:7.2f}  "
              f"A1={call_peak[INT8_COMPOSITION] / 2**20:7.2f}  "
              f"FUSED={call_peak[FUSED_QUANTIZED] / 2**20:7.2f}", flush=True)
    return results


def kernel_vs_fallback_proof(n_q_heads: int, n_kv_heads: int, head_dim: int, kv_len: int = 16384) -> dict:
    """Mirrors QuantizedScaledDotProductAttention::use_fallback exactly, read
    directly from mlx/backend/metal/scaled_dot_product_attention.cpp (commit
    bfed86b, branch trailbrake/quant-sdpa):

        int query_sequence_length = q.shape(2);
        int key_sequence_length = k.shape(2);
        int query_head_dim = q.shape(-1);
        int gqa_factor = q.shape(1) / k.shape(1);
        return query_sequence_length > 8 ||
            query_sequence_length > key_sequence_length ||
            !(query_head_dim == 64 || query_head_dim == 128 ||
              query_head_dim == 256 || query_head_dim == 512) ||
            (query_sequence_length * gqa_factor > 32);

    Cross-checked empirically: FUSED timed at query_sequence_length=1 (real
    Qwen3-32B decode shape -- expected to hit the kernel) vs
    query_sequence_length=9 (one above the <=8 gate -- forced fallback) at
    the same kv_len, alongside A1 at query_sequence_length=9 for reference
    (the fallback and A1 are the same underlying unfused composition, so
    their costs should land close together; FUSED's own qlen=1 cost should
    look structurally different, not just proportionally scaled).
    """
    print("\n=== PHASE 4: kernel-vs-fallback proof ===", flush=True)
    gqa_factor = n_q_heads // n_kv_heads

    def use_fallback(query_seq_len: int, key_seq_len: int) -> bool:
        return (
            query_seq_len > 8
            or query_seq_len > key_seq_len
            or head_dim not in (64, 128, 256, 512)
            or (query_seq_len * gqa_factor > 32)
        )

    decode_is_fallback = use_fallback(1, kv_len)
    qlen9_is_fallback = use_fallback(9, kv_len)

    print(f"  gqa_factor={gqa_factor}, head_dim={head_dim} (in {{64,128,256,512}}: "
          f"{head_dim in (64, 128, 256, 512)})")
    print(f"  decode (query_sequence_length=1) use_fallback = {decode_is_fallback} "
          f"(False => hits the real fused kernel)")
    print(f"  forced-prefill probe (query_sequence_length=9) use_fallback = {qlen9_is_fallback} "
          f"(True => silently and correctly routes to the unfused composition)")
    assert not decode_is_fallback, "Qwen3-32B decode shape unexpectedly hits the FUSED fallback!"
    assert qlen9_is_fallback, "sanity check on the mirrored gate itself failed"

    scale = head_dim ** -0.5
    mx.random.seed(SEED)
    k_hist = _bf16_randn((1, n_kv_heads, kv_len, head_dim))
    v_hist = _bf16_randn((1, n_kv_heads, kv_len, head_dim))
    mx.eval(k_hist, v_hist)
    cache = QuantizedKVCache(
        max_length=kv_len, num_heads=n_kv_heads, head_dim=head_dim,
        dtype=mx.bfloat16, group_size=GROUP_SIZE, bits=BITS, backend=FUSED_QUANTIZED,
    )
    cache.reserve(kv_len)
    keys, values = cache.update(k_hist, v_hist)

    def timed_median(fn, reps=15):
        for _ in range(3):
            _synced_call(fn)
        samples = []
        for _ in range(reps):
            samples.append(_synced_call(fn))
            time.sleep(0.02)
        return statistics.median(samples)

    q1 = _bf16_randn((1, n_q_heads, 1, head_dim))
    q9 = _bf16_randn((1, n_q_heads, 9, head_dim))
    mx.eval(q1, q9)

    cache.backend = FUSED_QUANTIZED
    t_fused_q1 = timed_median(lambda: compute_attention(cache, q1, keys, values, scale=scale, mask=None))
    t_fused_q9 = timed_median(lambda: compute_attention(cache, q9, keys, values, scale=scale, mask=None))
    cache.backend = INT8_COMPOSITION
    t_a1_q9 = timed_median(lambda: compute_attention(cache, q9, keys, values, scale=scale, mask=None))
    t_a1_q1 = timed_median(lambda: compute_attention(cache, q1, keys, values, scale=scale, mask=None))

    # Per-query-token cost (q9 does 9x the query work of q1) so the
    # kernel-vs-fallback comparison is apples-to-apples.
    result = {
        "gqa_factor": gqa_factor,
        "head_dim": head_dim,
        "kv_len_tested": kv_len,
        "decode_qlen1_use_fallback_by_source": decode_is_fallback,
        "qlen9_use_fallback_by_source": qlen9_is_fallback,
        "fused_qlen1_us_per_call": t_fused_q1 * 1e6,
        "fused_qlen9_us_per_call": t_fused_q9 * 1e6,
        "fused_qlen9_us_per_query_token": t_fused_q9 * 1e6 / 9,
        "a1_qlen1_us_per_call": t_a1_q1 * 1e6,
        "a1_qlen9_us_per_call": t_a1_q9 * 1e6,
        "a1_qlen9_us_per_query_token": t_a1_q9 * 1e6 / 9,
    }
    print(f"  FUSED qlen=1:  {result['fused_qlen1_us_per_call']:.2f} us/call")
    print(f"  FUSED qlen=9 (forced fallback): {result['fused_qlen9_us_per_call']:.2f} us/call "
          f"({result['fused_qlen9_us_per_query_token']:.2f} us/query-token)")
    print(f"  A1    qlen=9 (reference, same underlying math as the fallback): "
          f"{result['a1_qlen9_us_per_call']:.2f} us/call "
          f"({result['a1_qlen9_us_per_query_token']:.2f} us/query-token)")
    print(f"  A1    qlen=1: {result['a1_qlen1_us_per_call']:.2f} us/call")
    del cache, keys, values, k_hist, v_hist, q1, q9
    mx.clear_cache()
    return result


def _pairwise_analysis(kernel_results: list[KernelTiming]) -> dict:
    """Paired-delta bootstrap (bench/analysis.py, Division A's own
    machinery) on kernel-level per-call times, FUSED-vs-A1 and FUSED-vs-fp16,
    at every context -- lower-is-better metric (time), so higher_is_better=False."""
    out = {}
    for kt in kernel_results:
        cell = {}
        for other_name, other_key in (("fp16", FP16), ("A1", INT8_COMPOSITION)):
            deltas = [
                PairedDelta(primary_value=f, other_value=o, higher_is_better=False)
                for f, o in zip(kt.per_call_seconds[FUSED_QUANTIZED], kt.per_call_seconds[other_key])
            ]
            boot = bootstrap_ci(deltas)
            verdict = verdict_from_bootstrap(boot, threshold_percent=0.0)
            cell[f"fused_vs_{other_name}"] = {
                "median_percent_delta": boot.median_percent_delta,
                "ci_low": boot.ci_low,
                "ci_high": boot.ci_high,
                "verdict": verdict,
            }
        out[kt.context_label] = cell
    return out


def _pairwise_analysis_decode(decode_results: list[DecodeSimTiming]) -> dict:
    """Same paired-delta bootstrap machinery applied to decode-loop-simulation
    effective attention tok/s -- higher-is-better metric, so
    higher_is_better=True (opposite convention from the kernel-level time
    analysis above)."""
    out = {}
    for dt in decode_results:
        cell = {}
        for other_name, other_key in (("fp16", FP16), ("A1", INT8_COMPOSITION)):
            deltas = [
                PairedDelta(primary_value=f, other_value=o, higher_is_better=True)
                for f, o in zip(dt.tokens_per_second[FUSED_QUANTIZED], dt.tokens_per_second[other_key])
            ]
            boot = bootstrap_ci(deltas)
            verdict = verdict_from_bootstrap(boot, threshold_percent=0.0)
            cell[f"fused_vs_{other_name}"] = {
                "median_percent_delta": boot.median_percent_delta,
                "ci_low": boot.ci_low,
                "ci_high": boot.ci_high,
                "verdict": verdict,
            }
        out[dt.context_label] = cell
    return out


# HF-cache-verified Qwen3-32B-4bit weight size (bytes), reused as-is (not
# re-derived here) -- same number `the MLX-contribution feasibility notes` SS1.3
# and the 2026-07-19 findings entries already cite.
QWEN3_32B_4BIT_WEIGHT_BYTES = 18_429_850_874


def _attention_byte_fraction(context_len: int, n_kv_heads: int, head_dim: int, n_layers: int) -> float:
    """KV bytes as a fraction of (KV + weight) bytes at this context length --
    same formula as memory.py's estimate_kv_cache_bytes (2 x batch x layers x
    kv_heads x ctx x head_dim x bf16-bytes-per-element), evaluated fresh at
    exactly this script's own tested context points (512/4096/8192/16384/32768
    -- raw KV length, NOT the feasibility doc's "+256 generated tokens"
    bucket convention, so these fractions differ slightly, honestly, from
    that doc's own table at the same nominal label)."""
    kv_bytes = 2 * n_layers * n_kv_heads * context_len * head_dim * 2  # bf16 = 2 bytes/element
    return kv_bytes / (kv_bytes + QWEN3_32B_4BIT_WEIGHT_BYTES)


def _honest_e2e_projection(
    kernel_results: list[KernelTiming],
    decode_results: list[DecodeSimTiming],
    n_kv_heads: int, head_dim: int, n_layers: int,
) -> dict:
    """HONEST projection, exactly as specified: attention-level
    percent delta (FUSED vs fp16) x attention's fraction of total decode
    bytes at that context. Attention is a FRACTION of end-to-end decode (KV
    bytes vs ~16GB dense weights dominating); this projects from the
    attention-level measurement, it does NOT claim to BE an end-to-end
    measurement -- a real end-to-end number requires re-wiring trailbrake's engine
    against this MLX build, which is explicitly the honest follow-up, not
    done here."""
    kernel_by_ctx = {kt.context_label: kt for kt in kernel_results}
    decode_by_ctx = {dt.context_label: dt for dt in decode_results}
    out = {}
    for ctx_label, ctx_len in CONTEXTS:
        fraction = _attention_byte_fraction(ctx_len, n_kv_heads, head_dim, n_layers)

        kt = kernel_by_ctx[ctx_label]
        kernel_deltas = [
            PairedDelta(primary_value=f, other_value=o, higher_is_better=False)
            for f, o in zip(kt.per_call_seconds[FUSED_QUANTIZED], kt.per_call_seconds[FP16])
        ]
        kernel_median = statistics.median(d.percent_delta for d in kernel_deltas)

        dt = decode_by_ctx[ctx_label]
        decode_deltas = [
            PairedDelta(primary_value=f, other_value=o, higher_is_better=True)
            for f, o in zip(dt.tokens_per_second[FUSED_QUANTIZED], dt.tokens_per_second[FP16])
        ]
        decode_median = statistics.median(d.percent_delta for d in decode_deltas)

        out[ctx_label] = {
            "context_len": ctx_len,
            "kv_byte_fraction_of_decode": fraction,
            "attention_level_delta_percent_kernel": kernel_median,
            "attention_level_delta_percent_decode_sim": decode_median,
            "projected_e2e_delta_percent_from_kernel": kernel_median * fraction,
            "projected_e2e_delta_percent_from_decode_sim": decode_median * fraction,
        }
    return out


def main(*, quick: bool = False) -> dict:
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"MLX version: {mx.__version__}")
    print(f"MLX device: {mx.default_device()}")
    has_fused = hasattr(mx.fast, "quantized_scaled_dot_product_attention")
    print(f"mx.fast.quantized_scaled_dot_product_attention present: {has_fused}")
    if not has_fused:
        raise RuntimeError(
            "This MLX build does not have mx.fast.quantized_scaled_dot_product_attention "
            "(MLX PR #3026). Run under the custom-built venv, not stock mlx."
        )

    model_cfg = ModelConfig.load(MODEL_PATH)
    n_q_heads, n_kv_heads, head_dim = (
        model_cfg.num_attention_heads,
        model_cfg.num_key_value_heads,
        model_cfg.head_dim,
    )
    print(f"Qwen3-32B shape: n_q_heads={n_q_heads}, n_kv_heads={n_kv_heads} "
          f"(GQA {n_q_heads // n_kv_heads}:1), head_dim={head_dim}")

    global CONTEXTS
    if quick:
        CONTEXTS[:] = [("0.5K", 512), ("16K", 16384)]

    proof = kernel_vs_fallback_proof(n_q_heads, n_kv_heads, head_dim)

    kernel_n_reps = 3 if quick else KERNEL_N_REPS
    decode_n_reps = 3 if quick else DECODE_N_REPS
    decode_steps = 4 if quick else DECODE_STEPS

    kernel_results = run_kernel_level_benchmark(n_q_heads, n_kv_heads, head_dim, n_reps=kernel_n_reps)
    decode_results = run_decode_loop_simulation(
        n_q_heads, n_kv_heads, head_dim, n_reps=decode_n_reps, m_steps=decode_steps
    )
    memory_results = run_memory_benchmark(n_q_heads, n_kv_heads, head_dim)
    pairwise = _pairwise_analysis(kernel_results)
    pairwise_decode = _pairwise_analysis_decode(decode_results)
    projection = _honest_e2e_projection(
        kernel_results, decode_results, n_kv_heads, head_dim, model_cfg.num_hidden_layers
    )

    print("\n=== HONEST end-to-end projection (attention-level delta x KV-byte-fraction) ===")
    for ctx_label, cell in projection.items():
        print(f"  {ctx_label:>5}: KV-fraction={cell['kv_byte_fraction_of_decode']*100:5.1f}%  "
              f"kernel-delta={cell['attention_level_delta_percent_kernel']:+7.2f}%  "
              f"decode-sim-delta={cell['attention_level_delta_percent_decode_sim']:+7.2f}%  "
              f"=> projected e2e (kernel)={cell['projected_e2e_delta_percent_from_kernel']:+6.2f}%  "
              f"projected e2e (decode-sim)={cell['projected_e2e_delta_percent_from_decode_sim']:+6.2f}%")

    report = {
        "started_at": started,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "quick": quick,
        "mlx_version": mx.__version__,
        "mlx_device": str(mx.default_device()),
        "model_config": {
            "n_q_heads": n_q_heads, "n_kv_heads": n_kv_heads, "head_dim": head_dim,
            "gqa_ratio": f"{n_q_heads // n_kv_heads}:1",
        },
        "group_size": GROUP_SIZE,
        "bits": BITS,
        "kernel_vs_fallback_proof": proof,
        "kernel_level_timing_seconds": [
            {"context_label": r.context_label, "context_len": r.context_len,
             "per_call_seconds": r.per_call_seconds}
            for r in kernel_results
        ],
        "decode_loop_simulation_tok_s": [
            {"context_label": r.context_label, "context_len": r.context_len,
             "tokens_per_second": r.tokens_per_second}
            for r in decode_results
        ],
        "peak_memory_bytes": [
            {"context_label": r.context_label, "context_len": r.context_len, "peak_bytes": r.peak_bytes}
            for r in memory_results
        ],
        "memory_metric_scope": (
            "cache_nbytes is exact KV storage; attention_call_peak_bytes is MLX active-only "
            "call-local high-water after cache construction, not allocator/process footprint"
        ),
        "kernel_level_pairwise_bootstrap": pairwise,
        "decode_loop_sim_pairwise_bootstrap": pairwise_decode,
        "honest_e2e_projection": projection,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="fast mechanical smoke run, not a real result")
    args = parser.parse_args()

    result = main(quick=args.quick)

    results_dir = _REPO_ROOT / "bench" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"fused-sdpa-kernel-benchmark-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\nWrote {out_path}", file=sys.stderr)
