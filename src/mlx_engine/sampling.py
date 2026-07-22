from __future__ import annotations

import math

import mlx.core as mx


def validate_sampling(*, temperature: float, top_p: float) -> None:
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be finite and in the interval (0, 1]")


def sample(
    logits: mx.array,
    *,
    temperature: float,
    top_p: float,
    excluded_token_ids: tuple[int, ...] = (),
) -> mx.array:
    if excluded_token_ids:
        logits = logits.at[:, list(excluded_token_ids)].add(-float("inf"))
    if temperature <= 0:
        return mx.argmax(logits, axis=-1)
    # Upcast before dividing by temperature: a half-precision (fp16)
    # checkpoint's logits can overflow to +inf at realistic magnitudes once
    # divided by a small-but-valid temperature (e.g. 20.0 / 3e-4 overflows
    # fp16's ~65504 max), which then turns softmax/cumsum into all-NaN and
    # silently defeats top-p filtering (the NaN comparison below is always
    # False, so nothing gets masked) -- collapsing "random" sampling into a
    # deterministic pick with no error or warning. float32 has ~1e38 headroom,
    # matching bf16 (the project's default dtype), which was never at risk.
    logits = logits.astype(mx.float32) / temperature
    if top_p >= 1.0:
        return mx.random.categorical(logits)
    order = mx.argsort(logits, axis=-1)[:, ::-1]
    sorted_logits = mx.take_along_axis(logits, order, axis=-1)
    probabilities = mx.softmax(sorted_logits, axis=-1)
    cumulative = mx.cumsum(probabilities, axis=-1)
    masked = mx.where(cumulative - probabilities > top_p, -float("inf"), sorted_logits)
    sampled_sorted = mx.random.categorical(masked)
    return mx.take_along_axis(order, sampled_sorted[:, None], axis=-1).squeeze(-1)
