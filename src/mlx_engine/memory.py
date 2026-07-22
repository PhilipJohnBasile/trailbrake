from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import EngineConfig, ModelConfig
from .errors import ModelLayoutError
from .hardware import HardwareProfile
from .weights import resolve_weight_shards


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    unified_memory_bytes: int
    model_file_bytes: int
    kv_cache_bytes: int
    runtime_reserve_bytes: int
    os_app_reserve_bytes: int
    mlx_cache_bytes: int
    mlx_memory_limit_bytes: int
    wired_limit_bytes: int
    fits: bool
    headroom_bytes: int
    context_length: int
    # Multi-slot prompt-cache accounting (see _resolve_prompt_cache_slot_count
    # below -- the exact function InferenceEngine.__init__ calls to decide
    # how many independent KV-cache slots to build; slot count is resolved
    # unconditionally there, regardless of EngineConfig.enable_prompt_cache).
    # `kv_cache_bytes` above is, and remains, ONE slot's worth -- the same
    # number InferenceEngine sizes slot 0 with -- so every existing reader
    # of that field is unaffected. These two fields are the line item the
    # pre-multi-slot plan was missing: `required`/`headroom_bytes`/`fits`
    # below are now computed against `prompt_cache_total_bytes` (=
    # `kv_cache_bytes * prompt_cache_slots`), the TRUE footprint, instead of
    # `kv_cache_bytes` alone. Defaults (slots=1, total=0) are the legacy
    # single-cache equivalent, for MemoryPlan instances built by hand (e.g.
    # in tests) rather than via build_memory_plan, which always sets both
    # from the real resolver.
    prompt_cache_slots: int = 1
    prompt_cache_total_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def model_file_size(model_path: Path) -> int:
    shards = resolve_weight_shards(model_path)
    return sum(shard.stat().st_size for shard in shards)


def estimate_kv_cache_bytes(model: ModelConfig, context_length: int, batch_size: int = 1) -> int:
    # K and V, using the checkpoint activation dtype, one cache per decoder layer.
    elements = (
        2
        * batch_size
        * model.num_hidden_layers
        * model.num_key_value_heads
        * context_length
        * model.head_dim
    )
    return elements * model.kv_cache_bytes_per_element


# ---------------------------------------------------------------------------
# Multi-slot prompt-cache slot-count resolution
# ---------------------------------------------------------------------------
#
# Lives here (moved from engine.py, its original home) so build_memory_plan
# below can call it directly -- engine.py already imports MemoryPlan/
# build_memory_plan/estimate_kv_cache_bytes from this module, so keeping the
# resolver in engine.py and having this module import it back would be
# circular. This function has no engine-specific dependency (no mlx.core,
# no tokenizers, just os.environ and ModelConfig/EngineConfig arithmetic), so
# moving it here is a relocation, not a redesign: engine.py now re-exports
# these same names (`from .memory import ...`) so `InferenceEngine.__init__`
# and every existing test that imports them from mlx_engine.engine keep
# working unchanged, and this stays the single implementation either module
# calls -- no duplicated math.
PROMPT_CACHE_SLOTS_ENV_VAR = "TB_PROMPT_CACHE_SLOTS"
PROMPT_CACHE_MAX_GB_ENV_VAR = "TB_PROMPT_CACHE_MAX_GB"

_DEFAULT_PROMPT_CACHE_SLOTS = 4
# See _resolve_prompt_cache_slot_count's docstring for the exact derivation.
# Qwen3-32B (mlx-community/Qwen3-32B-4bit's own config.json, verified
# directly: 64 layers, 8 KV heads (GQA), head_dim 128, bf16 KV activations)
# costs 256 KiB of KV per token per slot, i.e. 8 GiB for one full
# 32768-token slot -- the engine's own EngineConfig.context_length default.
# 16 GiB therefore buys 2 full slots at that 32K default, or all 4 requested
# slots at a ~16K-token context_length (close to this task's own measured
# opencode working set, ~14K tokens). Both numbers, and the formula behind
# them, are spelled out in the resolver's own docstring below -- this
# constant is a documented, deliberate default, not a guess.
_DEFAULT_PROMPT_CACHE_MAX_GIB = 16.0


def _resolve_prompt_cache_slot_count(
    model_config: ModelConfig, engine_config: EngineConfig, *, env: "dict[str, str] | None" = None
) -> "tuple[int, int]":
    """Resolve how many prompt-cache slots to actually build, trading off
    the requested slot count (`TB_PROMPT_CACHE_SLOTS`, default
    `_DEFAULT_PROMPT_CACHE_SLOTS`) against a RAM budget
    (`TB_PROMPT_CACHE_MAX_GB`, default `_DEFAULT_PROMPT_CACHE_MAX_GIB`).

    Each slot holds a full independent set of per-layer KV caches sized for
    up to `engine_config.context_length` tokens -- i.e. one slot costs
    exactly `estimate_kv_cache_bytes(model_config, context_length)` bytes at
    full occupancy (this module's own existing estimator, reused rather than
    reimplemented; this is the SAME formula `build_memory_plan` already uses
    for the pre-multi-slot single cache, so slot 0's cost is not double-
    counted against a separate concept -- it is simply this same number,
    now possibly multiplied by more than one slot).

    Returns `(num_slots, bytes_per_slot)`. `num_slots` is always >= 1
    (there must always be somewhere to prefill into, even under a
    pathologically small budget) -- documented headroom violation, not a
    silent one: a `max_gb` too small for even one slot still yields exactly
    one slot, which can exceed the configured budget by construction. Never
    raises for an under-budget config; only raises for malformed env values
    (mirrors config.py's `parse_skip_layers` / speculative.py's
    `SpeculativeConfig.from_env` -- unset/blank is the default, a present
    but unparseable value is a hard error).
    """
    source = env if env is not None else os.environ

    requested = _DEFAULT_PROMPT_CACHE_SLOTS
    raw_slots = source.get(PROMPT_CACHE_SLOTS_ENV_VAR)
    if raw_slots is not None and raw_slots.strip():
        try:
            requested = int(raw_slots.strip())
        except ValueError as error:
            raise ValueError(
                f"{PROMPT_CACHE_SLOTS_ENV_VAR} must be an integer, got {raw_slots!r}"
            ) from error
        if requested < 1:
            raise ValueError(f"{PROMPT_CACHE_SLOTS_ENV_VAR} must be >= 1, got {requested}")

    max_gib = _DEFAULT_PROMPT_CACHE_MAX_GIB
    raw_gb = source.get(PROMPT_CACHE_MAX_GB_ENV_VAR)
    if raw_gb is not None and raw_gb.strip():
        try:
            max_gib = float(raw_gb.strip())
        except ValueError as error:
            raise ValueError(
                f"{PROMPT_CACHE_MAX_GB_ENV_VAR} must be a number, got {raw_gb!r}"
            ) from error
        if not max_gib > 0:
            raise ValueError(f"{PROMPT_CACHE_MAX_GB_ENV_VAR} must be positive, got {max_gib}")

    bytes_per_slot = estimate_kv_cache_bytes(model_config, engine_config.context_length, batch_size=1)
    if bytes_per_slot <= 0:
        # Degenerate model/context shape (e.g. a unit-test stub) -- nothing
        # to budget against; honor the requested count as-is.
        return requested, bytes_per_slot
    affordable = max(1, int(max_gib * 2**30) // bytes_per_slot)
    return max(1, min(requested, affordable)), bytes_per_slot


def build_memory_plan(
    hardware: HardwareProfile,
    model: ModelConfig,
    engine: EngineConfig,
    *,
    batch_size: int = 1,
) -> MemoryPlan:
    if engine.context_length > model.max_position_embeddings:
        raise ModelLayoutError(
            f"Requested context {engine.context_length} exceeds the model limit "
            f"{model.max_position_embeddings}; rope scaling is not enabled."
        )
    total = hardware.memory_bytes
    model_bytes = model_file_size(model.model_path)
    kv_bytes = estimate_kv_cache_bytes(model, engine.context_length, batch_size=batch_size)
    # Same resolver InferenceEngine.__init__ calls to size its real slot
    # list (imported above, not reimplemented). Read against the real
    # environment (no `env=` override) so this preflight reports the same
    # slot count a `serve`/`run` in this same process/shell would actually
    # build -- regardless of EngineConfig.enable_prompt_cache, since the
    # engine resolves and allocates every slot unconditionally (see
    # engine.py's InferenceEngine.__init__).
    prompt_cache_slots, _ = _resolve_prompt_cache_slot_count(model, engine)
    prompt_cache_total_bytes = kv_bytes * prompt_cache_slots
    os_app_reserve = engine.os_reserve_bytes + engine.app_reserve_bytes
    runtime_reserve = max(4 * 2**30, int(model_bytes * 0.08))
    cache_bytes = int(total * engine.cache_fraction)
    limit = min(int(total * engine.memory_utilization), total - os_app_reserve)
    wired = max(0, limit - 2 * 2**30)
    required = model_bytes + prompt_cache_total_bytes + runtime_reserve + cache_bytes
    headroom = limit - required
    return MemoryPlan(
        unified_memory_bytes=total,
        model_file_bytes=model_bytes,
        kv_cache_bytes=kv_bytes,
        runtime_reserve_bytes=runtime_reserve,
        os_app_reserve_bytes=os_app_reserve,
        mlx_cache_bytes=cache_bytes,
        mlx_memory_limit_bytes=limit,
        wired_limit_bytes=wired,
        fits=headroom >= 0,
        headroom_bytes=headroom,
        context_length=engine.context_length,
        prompt_cache_slots=prompt_cache_slots,
        prompt_cache_total_bytes=prompt_cache_total_bytes,
    )


def apply_memory_plan(plan: MemoryPlan) -> None:
    if not plan.fits:
        raise MemoryError(
            f"Model and {plan.prompt_cache_slots}x {plan.context_length}-token KV cache "
            f"slot(s) exceed the configured unified-memory limit by "
            f"{-plan.headroom_bytes / 2**30:.2f} GiB."
        )
    import mlx.core as mx

    mx.set_memory_limit(plan.mlx_memory_limit_bytes)
    mx.set_cache_limit(plan.mlx_cache_bytes)
    mx.set_wired_limit(plan.wired_limit_bytes)
