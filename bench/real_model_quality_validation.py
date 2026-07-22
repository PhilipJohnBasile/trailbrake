#!/usr/bin/env python3
"""Real-model quality/perf validation for A1 (`int8_composition`) vs `fp16` KV attention.

Implements the pre-registered experiment from
`the MLX-contribution feasibility notes` SS1.4, extended with the
quality gate SS1.4 itself requires ("int8 KV is lossy ... must clear trailbrake's
own task-quality suite before being enabled by default") and the
greedy-parity / perplexity / logit-KL trio named in this repo's own
`tests/test_attention_backends.py::RealModelQualityAndPerfValidation`
docstring. Machine-gated (needs a real, HF-cached Qwen3-32B-4bit checkpoint
and a free GPU) -- not run in CI.

Invoke directly (from the trailbrake repo root, so `bench` resolves
as a namespace package exactly like the existing test suite's own
`from bench.xxx import yyy` imports):

    .venv/bin/python -m bench.real_model_quality_validation [--smoke]

or via the gated unittest:

    TB_RUN_REAL_MODEL_VALIDATION=1 .venv/bin/python -m pytest \
        tests/test_attention_backends.py::RealModelQualityAndPerfValidation -v -s

Methodology
-----------
QUALITY (per context bucket): one model, loaded once; two KV caches
(`fp16`, `int8_composition` @ group_size=64, mlx-lm's own default and this
repo's CLI default) run in lockstep, chunked, over the SAME committed
prompt fixture (`bench/prompts/ctx_0*.json`) Division A already uses --
teacher-forced next-token prediction against the fixture's own real
continuation tokens (standard perplexity methodology; NOT the model's own
greedy rollout, so both backends are scored against one fixed, shared
ground truth). Per position: greedy-argmax agreement (top-1 parity),
target-token log-probability (-> perplexity), and full-vocab
KL(fp16 || int8) (-> mean logit-KL). Both backends see byte-identical input
tokens at every position -- only the KV storage/attention math differs.

PERF (per context bucket): one `InferenceEngine`, loaded once at the
largest context length needed; every slot in `engine._slots` (the
multi-slot prompt cache -- see engine.py) rebuilt with the new backend's
cache before each arm (backend is a pure cache-level concern -- see
`attention_backends.py` / `qwen3.py`'s `Attention.__call__`, which never
itself branches on backend).
Warmup + repeated timed `generate_with_stats` calls, 256-token greedy
decode (matching `bench/prompt_gen.py`'s own "256 generated tokens added on
top" convention, so context buckets land exactly on SS1.3's ceiling-table
rows: 512+256=768="0.5K", 4096+256=4352="4K", 16384+256=16640="16K").
Median decode tok/s per arm, paired percent-delta bootstrap reusing
`bench/analysis.py`'s existing machinery (Division A's own convention).

Decision rule (SS1.4): express A1's measured decode-tok/s gain as a
fraction of the theoretical zero-overhead ceiling (+0.5/+3.0/+10.6% at
0.5K/4K/16K, SS1.3's table) and report whether it clears the "+3% at 16K"
bar (the same number the external reviewer's 2026-07-18 ruling used as A2's marginal-value
ship bar; used here as A1's own ship-worthiness read).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx

from bench.analysis import PairedDelta, bootstrap_ci, verdict_from_bootstrap
from mlx_engine.attention_backends import FP16, INT8_COMPOSITION
from mlx_engine.config import EngineConfig
from mlx_engine.engine import InferenceEngine, load_engine
from mlx_engine.hardware import detect_hardware, require_supported_hardware

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_RESULTS_DIR = Path(__file__).resolve().parent / "results"
MODEL_PATH = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/"
    "snapshots/bcaaf7f538adf166c1080a2befdb4f6019f66639"
).expanduser()

GENERATED_TOKENS = 256  # matches bench/prompt_gen.py's own convention
KV_GROUP_SIZE = 64
PERF_WARMUPS = 1
PERF_REPS = 5
MAX_CONTEXT = 16384 + GENERATED_TOKENS + 256  # headroom above the largest bucket

# SS1.3's zero-overhead ceiling table (context "0.5K" = 768 total tokens =
# 512 prompt + 256 generated, etc. -- prompt-only counts per bucket file).
CEILING_PERCENT = {"0.5K": 0.5, "4K": 3.0, "16K": 10.6}
SHIP_BAR_CONTEXT = "16K"
SHIP_BAR_PERCENT = 3.0
CONTEXT_BUCKETS = [
    ("0.5K", "ctx_000512.json"),
    ("4K", "ctx_004096.json"),
    ("16K", "ctx_016384.json"),
]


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


def _git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class QualityResult:
    context_label: str
    n_positions: int
    agreement_rate: float
    perplexity_fp16: float
    perplexity_int8: float
    perplexity_ratio: float
    mean_logit_kl: float


def run_quality_pass(
    model, fixture: dict, *, chunk_size: int = 2048, token_limit: int | None = None
) -> QualityResult:
    token_ids = fixture["token_ids"]
    if token_limit is not None:
        token_ids = token_ids[:token_limit]
    inputs = token_ids[:-1]
    targets = token_ids[1:]
    total = len(inputs)
    max_context = total + 1

    cache_fp16 = model.make_cache(max_context, backend=FP16)
    cache_int8 = model.make_cache(max_context, backend=INT8_COMPOSITION, kv_group_size=KV_GROUP_SIZE)
    for layer in cache_fp16:
        layer.reserve(total)
    for layer in cache_int8:
        layer.reserve(total)

    sum_logp_fp16 = 0.0
    sum_logp_int8 = 0.0
    agree = 0.0
    kl_sum = 0.0
    n = 0

    for start in range(0, total, chunk_size):
        chunk_inputs = inputs[start : start + chunk_size]
        chunk_targets = mx.array(targets[start : start + chunk_size], dtype=mx.int32)
        tokens = mx.array([chunk_inputs], dtype=mx.int32)

        logits_fp16 = model(tokens, cache_fp16)[0].astype(mx.float32)
        mx.eval(logits_fp16, *_cache_state(cache_fp16))
        mx.clear_cache()

        logits_int8 = model(tokens, cache_int8)[0].astype(mx.float32)
        mx.eval(logits_int8, *_cache_state(cache_int8))
        mx.clear_cache()

        logp_fp16 = logits_fp16 - mx.logsumexp(logits_fp16, axis=-1, keepdims=True)
        logp_int8 = logits_int8 - mx.logsumexp(logits_int8, axis=-1, keepdims=True)

        tgt_logp_fp16 = mx.take_along_axis(logp_fp16, chunk_targets[:, None], axis=-1)[:, 0]
        tgt_logp_int8 = mx.take_along_axis(logp_int8, chunk_targets[:, None], axis=-1)[:, 0]
        argmax_fp16 = mx.argmax(logits_fp16, axis=-1)
        argmax_int8 = mx.argmax(logits_int8, axis=-1)
        agree_chunk = (argmax_fp16 == argmax_int8).astype(mx.float32)
        p_fp16 = mx.exp(logp_fp16)
        kl_chunk = mx.sum(p_fp16 * (logp_fp16 - logp_int8), axis=-1)

        mx.eval(tgt_logp_fp16, tgt_logp_int8, agree_chunk, kl_chunk)

        sum_logp_fp16 += float(mx.sum(tgt_logp_fp16).item())
        sum_logp_int8 += float(mx.sum(tgt_logp_int8).item())
        agree += float(mx.sum(agree_chunk).item())
        kl_sum += float(mx.sum(kl_chunk).item())
        n += len(chunk_inputs)

        del logits_fp16, logits_int8, logp_fp16, logp_int8, p_fp16
        del tgt_logp_fp16, tgt_logp_int8, argmax_fp16, argmax_int8, agree_chunk, kl_chunk
        mx.clear_cache()

    ppl_fp16 = math.exp(-sum_logp_fp16 / n)
    ppl_int8 = math.exp(-sum_logp_int8 / n)

    return QualityResult(
        context_label=fixture["label"],
        n_positions=n,
        agreement_rate=agree / n,
        perplexity_fp16=ppl_fp16,
        perplexity_int8=ppl_int8,
        perplexity_ratio=ppl_int8 / ppl_fp16,
        mean_logit_kl=kl_sum / n,
    )


@dataclass
class PerfResult:
    context_label: str
    fp16_tok_s: list
    int8_tok_s: list
    median_fp16: float
    median_int8: float
    median_delta_percent: float
    ci_low: float
    ci_high: float
    verdict: str
    ceiling_percent: float
    fraction_of_ceiling: float


def run_perf_pass(
    engine: InferenceEngine, fixture: dict, *, max_context: int, reps: int = PERF_REPS
) -> PerfResult:
    prompt_text = fixture["decoded_text"]
    label = fixture["label"]
    fp16_speeds: list[float] = []
    int8_speeds: list[float] = []

    for backend, target in ((FP16, fp16_speeds), (INT8_COMPOSITION, int8_speeds)):
        # Rebuild EVERY slot with the new backend, not just one -- the
        # multi-slot prompt cache (engine.py) picks whichever slot has the
        # longest matching prefix, so leaving any slot on the old backend
        # risks silently measuring a mix of backends instead of a clean A/B.
        for slot in engine._slots:
            slot.cache = engine.model.make_cache(
                max_context, backend=backend, kv_group_size=KV_GROUP_SIZE
            )
        engine.clear_prompt_cache()
        for _ in range(PERF_WARMUPS):
            engine.generate_with_stats(
                prompt_text, max_tokens=GENERATED_TOKENS, temperature=0.0, stop_on_eos=False
            )
        for _ in range(reps):
            _, stats = engine.generate_with_stats(
                prompt_text, max_tokens=GENERATED_TOKENS, temperature=0.0, stop_on_eos=False
            )
            if stats.generated_tokens != GENERATED_TOKENS:
                raise RuntimeError(
                    f"expected {GENERATED_TOKENS} generated tokens, got {stats.generated_tokens}"
                )
            target.append(stats.decode_tokens_per_second)
        mx.clear_cache()

    deltas = [
        PairedDelta(primary_value=i8, other_value=f16, higher_is_better=True)
        for i8, f16 in zip(int8_speeds, fp16_speeds)
    ]
    boot = bootstrap_ci(deltas)
    verdict = verdict_from_bootstrap(boot)  # standard 5%-bar WIN/LOSS/TIE, Division-A convention
    ceiling = CEILING_PERCENT[label]
    median_delta_percent = statistics.median(d.percent_delta for d in deltas)
    fraction = median_delta_percent / ceiling if ceiling else float("nan")

    return PerfResult(
        context_label=label,
        fp16_tok_s=fp16_speeds,
        int8_tok_s=int8_speeds,
        median_fp16=statistics.median(fp16_speeds),
        median_int8=statistics.median(int8_speeds),
        median_delta_percent=median_delta_percent,
        ci_low=boot.ci_low,
        ci_high=boot.ci_high,
        verdict=verdict,
        ceiling_percent=ceiling,
        fraction_of_ceiling=fraction,
    )


def main(*, smoke: bool = False) -> dict:
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    hardware = require_supported_hardware(detect_hardware())

    buckets = CONTEXT_BUCKETS[:1] if smoke else CONTEXT_BUCKETS
    reps = 1 if smoke else PERF_REPS
    token_limit = 96 if smoke else None
    # Smoke mode still runs the PERF pass against the bucket's real, full-length
    # prompt (only the QUALITY pass is truncated via token_limit) -- so max_context
    # must cover the smallest real bucket's prompt + GENERATED_TOKENS regardless.
    max_context = 512 + GENERATED_TOKENS + 128 if smoke else MAX_CONTEXT

    engine_config = EngineConfig(
        context_length=max_context, prefill_chunk_size=min(2048, max_context)
    )
    engine = load_engine(hardware, MODEL_PATH, engine_config)

    quality_results: list[QualityResult] = []
    perf_results: list[PerfResult] = []
    for label, filename in buckets:
        fixture = _load_fixture(filename)
        quality = run_quality_pass(engine.model, fixture, token_limit=token_limit)
        quality_results.append(quality)
        print(json.dumps({"quality": asdict(quality)}), flush=True)
        mx.clear_cache()

        perf = run_perf_pass(engine, fixture, max_context=max_context, reps=reps)
        perf_results.append(perf)
        print(json.dumps({"perf": asdict(perf)}), flush=True)
        mx.clear_cache()

    ship_bar = next((p for p in perf_results if p.context_label == SHIP_BAR_CONTEXT), None)
    ship_bar_clears_point_estimate = (
        ship_bar is not None and ship_bar.median_delta_percent > SHIP_BAR_PERCENT
    )
    ship_bar_clears_significant = (
        ship_bar is not None and ship_bar.ci_low > SHIP_BAR_PERCENT
    )

    report = {
        "started_at": started,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "smoke": smoke,
        "model_path": str(MODEL_PATH),
        "trailbrake_engine_commit": _git_commit(_REPO_ROOT),
        "hardware": hardware.to_dict(),
        "generated_tokens_per_rep": GENERATED_TOKENS,
        "perf_reps": reps,
        "kv_group_size": KV_GROUP_SIZE,
        "quality": [asdict(q) for q in quality_results],
        "perf": [asdict(p) for p in perf_results],
        "ship_bar": {
            "context": SHIP_BAR_CONTEXT,
            "bar_percent": SHIP_BAR_PERCENT,
            "clears_point_estimate": ship_bar_clears_point_estimate,
            "clears_bootstrap_significant": ship_bar_clears_significant,
        },
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="fast mechanical smoke test, not a real result")
    args = parser.parse_args()

    result = main(smoke=args.smoke)

    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _RESULTS_DIR / f"real-model-quality-validation-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\nWrote {out_path}", file=sys.stderr)
    print(json.dumps(result, indent=2))
