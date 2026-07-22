#!/usr/bin/env python3
"""Real-model correctness: forced-token replay, KL divergence + argmax
agreement, fp16 vs A1 (int8_composition) vs FUSED (fused_quantized, MLX PR
#3026's kernel) on the real Qwen3-32B-4bit checkpoint.

Three-arm extension of `bench/real_model_quality_validation.py`'s own
two-arm (fp16/A1) methodology (SS1.4 of
`the MLX-contribution feasibility notes`): one model, loaded once;
three KV caches run in lockstep over the SAME committed prompt fixtures
Division A already uses, teacher-forced next-token prediction against each
fixture's own real continuation tokens.

IMPORTANT methodology note (found by running this, not assumed): scoring
every position via one big batched/chunked call (as
`real_model_quality_validation.py` does for its fp16-vs-A1 quality gate)
makes EVERY call prefill-shaped (`query_sequence_length` = the chunk length,
always > 8). Per `QuantizedScaledDotProductAttention::use_fallback`
(`mlx/backend/metal/scaled_dot_product_attention.cpp`), `query_sequence_length
> 8` alone forces the fallback regardless of anything else -- so a
prefill-only pass makes FUSED silently run the identical unfused composition
A1 already runs, and the two arms come out bit-identical (confirmed
empirically: first version of this script showed
`agreement_a1_fused == 1.0` and every KL/ppl figure exactly equal between
A1 and FUSED -- a real signal that the fused kernel was never actually
invoked, not a correctness finding). Fixed here: PREFILL the bulk of each
fixture normally (chunked, matching production), then switch to genuine
one-token-at-a-time DECODE-shaped calls (`query_sequence_length == 1`,
Qwen3-32B's real generation shape and the fused kernel's actual target) for
the last `DECODE_CHECK_POSITIONS` positions -- KL/argmax/perplexity are
scored ONLY over that decode-shaped stretch, which is both the shape that
matters for this research question and the only one that actually
exercises FUSED's real kernel rather than its (A1-identical) fallback.

REQUIRES a build of MLX with PR #3026
(`mx.fast.quantized_scaled_dot_product_attention`) -- run under the
custom-built venv:

    PYTHONPATH=src <mlx-quant-sdpa-venv>/bin/python bench/fused_sdpa_correctness.py [--smoke]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlx.core as mx  # noqa: E402

from mlx_engine.attention_backends import FP16, FUSED_QUANTIZED, INT8_COMPOSITION  # noqa: E402
from mlx_engine.config import EngineConfig, ModelConfig  # noqa: E402
from mlx_engine.engine import load_engine  # noqa: E402
from mlx_engine.hardware import detect_hardware, require_supported_hardware  # noqa: E402
from mlx_engine.models import create_model  # noqa: E402
from mlx_engine.weights import load_mlx_weights  # noqa: E402

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_RESULTS_DIR = Path(__file__).resolve().parent / "results"
MODEL_PATH = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/"
    "snapshots/bcaaf7f538adf166c1080a2befdb4f6019f66639"
).expanduser()

KV_GROUP_SIZE = 64
PREFILL_CHUNK_SIZE = 2048  # matches EngineConfig's own default prefill_chunk_size
DECODE_CHECK_POSITIONS = 64  # sequential, one-token-at-a-time positions actually scored
CONTEXT_BUCKETS = [
    ("0.5K", "ctx_000512.json"),
    ("4K", "ctx_004096.json"),
    ("16K", "ctx_016384.json"),
]
ARMS = (FP16, INT8_COMPOSITION, FUSED_QUANTIZED)


def _cache_state(cache) -> list:
    state = []
    for layer in cache:
        if layer.keys is None:
            continue
        if isinstance(layer.keys, tuple):
            state.extend(layer.keys)
            state.extend(layer.values)
        else:
            state.append(layer.keys)
            state.append(layer.values)
    return state


def _load_fixture(filename: str) -> dict:
    return json.loads((_PROMPTS_DIR / filename).read_text())


@dataclass
class CorrectnessResult:
    context_label: str
    n_positions: int
    agreement_fp16_a1: float
    agreement_fp16_fused: float
    agreement_a1_fused: float
    mean_kl_fp16_a1: float
    mean_kl_fp16_fused: float
    max_kl_fp16_a1: float
    max_kl_fp16_fused: float
    ppl_fp16: float
    ppl_a1: float
    ppl_fused: float


def run_correctness_pass(
    model, fixture: dict, *,
    chunk_size: int = PREFILL_CHUNK_SIZE,
    decode_check: int = DECODE_CHECK_POSITIONS,
    token_limit: int | None = None,
) -> CorrectnessResult:
    token_ids = fixture["token_ids"]
    if token_limit is not None:
        token_ids = token_ids[:token_limit]
    inputs = token_ids[:-1]
    targets = token_ids[1:]
    total = len(inputs)
    max_context = total + 1
    n_decode = min(decode_check, total - 1)  # leave >=1 position for prefill
    n_prefill = total - n_decode

    caches = {arm: model.make_cache(max_context, backend=arm, kv_group_size=KV_GROUP_SIZE) for arm in ARMS}
    for cache in caches.values():
        for layer in cache:
            layer.reserve(total)

    # Phase A: PREFILL the bulk of the context normally (chunked, matching
    # production's own prefill_chunk_size) -- not scored. This is
    # query_sequence_length > 8 for every arm, so it never exercises FUSED's
    # real kernel (always the fallback) -- fine, since prefill isn't what
    # we're testing; it just builds up realistic KV state for phase B.
    prefill_inputs = inputs[:n_prefill]
    for start in range(0, n_prefill, chunk_size):
        chunk_inputs = prefill_inputs[start : start + chunk_size]
        tokens = mx.array([chunk_inputs], dtype=mx.int32)
        for arm in ARMS:
            model(tokens, caches[arm])
            mx.eval(*_cache_state(caches[arm]))
            mx.clear_cache()

    # Phase B: genuine one-token-at-a-time DECODE-shaped teacher forcing
    # (query_sequence_length == 1 every step, Qwen3-32B's real generation
    # shape) over the last n_decode positions -- this is what's scored, and
    # the only phase that actually reaches FUSED's real kernel rather than
    # its (A1-identical) fallback.
    sum_logp = {arm: 0.0 for arm in ARMS}
    agree_fp16_a1 = 0.0
    agree_fp16_fused = 0.0
    agree_a1_fused = 0.0
    kl_fp16_a1_sum = 0.0
    kl_fp16_fused_sum = 0.0
    kl_fp16_a1_max = 0.0
    kl_fp16_fused_max = 0.0
    n = 0

    for pos in range(n_prefill, total):
        token = mx.array([[inputs[pos]]], dtype=mx.int32)
        target = mx.array([targets[pos]], dtype=mx.int32)

        logits = {}
        for arm in ARMS:
            out = model(token, caches[arm])[:, -1, :].astype(mx.float32)
            mx.eval(out, *_cache_state(caches[arm]))
            mx.clear_cache()
            logits[arm] = out

        logp = {arm: (logits[arm] - mx.logsumexp(logits[arm], axis=-1, keepdims=True)) for arm in ARMS}
        tgt_logp = {arm: mx.take_along_axis(logp[arm], target[:, None], axis=-1)[:, 0] for arm in ARMS}
        argmax = {arm: mx.argmax(logits[arm], axis=-1) for arm in ARMS}

        agree_fp16_a1_step = (argmax[FP16] == argmax[INT8_COMPOSITION]).astype(mx.float32)
        agree_fp16_fused_step = (argmax[FP16] == argmax[FUSED_QUANTIZED]).astype(mx.float32)
        agree_a1_fused_step = (argmax[INT8_COMPOSITION] == argmax[FUSED_QUANTIZED]).astype(mx.float32)

        p_fp16 = mx.exp(logp[FP16])
        kl_a1_step = mx.sum(p_fp16 * (logp[FP16] - logp[INT8_COMPOSITION]), axis=-1)
        kl_fused_step = mx.sum(p_fp16 * (logp[FP16] - logp[FUSED_QUANTIZED]), axis=-1)

        mx.eval(
            *(tgt_logp[arm] for arm in ARMS),
            agree_fp16_a1_step, agree_fp16_fused_step, agree_a1_fused_step,
            kl_a1_step, kl_fused_step,
        )

        for arm in ARMS:
            sum_logp[arm] += float(mx.sum(tgt_logp[arm]).item())
        agree_fp16_a1 += float(mx.sum(agree_fp16_a1_step).item())
        agree_fp16_fused += float(mx.sum(agree_fp16_fused_step).item())
        agree_a1_fused += float(mx.sum(agree_a1_fused_step).item())
        kl_fp16_a1_sum += float(mx.sum(kl_a1_step).item())
        kl_fp16_fused_sum += float(mx.sum(kl_fused_step).item())
        kl_fp16_a1_max = max(kl_fp16_a1_max, float(mx.max(kl_a1_step).item()))
        kl_fp16_fused_max = max(kl_fp16_fused_max, float(mx.max(kl_fused_step).item()))
        n += 1

        del logits, logp, tgt_logp, argmax, p_fp16
        del agree_fp16_a1_step, agree_fp16_fused_step, agree_a1_fused_step, kl_a1_step, kl_fused_step
        mx.clear_cache()

    ppl = {arm: math.exp(-sum_logp[arm] / n) for arm in ARMS}

    return CorrectnessResult(
        context_label=fixture["label"],
        n_positions=n,
        agreement_fp16_a1=agree_fp16_a1 / n,
        agreement_fp16_fused=agree_fp16_fused / n,
        agreement_a1_fused=agree_a1_fused / n,
        mean_kl_fp16_a1=kl_fp16_a1_sum / n,
        mean_kl_fp16_fused=kl_fp16_fused_sum / n,
        max_kl_fp16_a1=kl_fp16_a1_max,
        max_kl_fp16_fused=kl_fp16_fused_max,
        ppl_fp16=ppl[FP16],
        ppl_a1=ppl[INT8_COMPOSITION],
        ppl_fused=ppl[FUSED_QUANTIZED],
    )


def main(*, smoke: bool = False) -> dict:
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"MLX version: {mx.__version__}")
    has_fused = hasattr(mx.fast, "quantized_scaled_dot_product_attention")
    print(f"mx.fast.quantized_scaled_dot_product_attention present: {has_fused}")
    if not has_fused:
        raise RuntimeError("This MLX build lacks PR #3026's kernel -- run under the custom venv.")

    hardware = require_supported_hardware(detect_hardware())
    buckets = CONTEXT_BUCKETS[:1] if smoke else CONTEXT_BUCKETS
    token_limit = 96 if smoke else None

    model_config = ModelConfig.load(MODEL_PATH)
    print(f"Loading Qwen3-32B-4bit from {MODEL_PATH} ...", flush=True)
    t0 = time.time()
    model = create_model(model_config)
    model.prepare_for_quantized_weights()
    load_mlx_weights(model, model_config.model_path)
    model.eval()
    mx.eval(model.parameters())
    print(f"Loaded in {time.time() - t0:.1f}s", flush=True)

    results: list[CorrectnessResult] = []
    for label, filename in buckets:
        fixture = _load_fixture(filename)
        t0 = time.time()
        result = run_correctness_pass(model, fixture, token_limit=token_limit)
        results.append(result)
        print(json.dumps(asdict(result)), flush=True)
        print(f"  ({label} done in {time.time() - t0:.1f}s)", flush=True)
        mx.clear_cache()

    report = {
        "started_at": started,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "smoke": smoke,
        "model_path": str(MODEL_PATH),
        "mlx_version": mx.__version__,
        "hardware": hardware.to_dict(),
        "kv_group_size": KV_GROUP_SIZE,
        "results": [asdict(r) for r in results],
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="fast mechanical smoke test, not a real result")
    args = parser.parse_args()

    result = main(smoke=args.smoke)

    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _RESULTS_DIR / f"fused-sdpa-correctness-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\nWrote {out_path}", file=sys.stderr)
    print(json.dumps(result, indent=2))
