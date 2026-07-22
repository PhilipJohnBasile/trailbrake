# Portions of this file are adapted from ml-explore/mlx-lm
# (https://github.com/ml-explore/mlx-lm), Copyright (c) Apple Inc.,
# licensed under the MIT License. See THIRD_PARTY_LICENSES.
"""KV-attention backend abstraction: swappable kernels behind one interface.

Context (see `the MLX-contribution feasibility notes` and
`the frontier-levers notes` for the full analysis): decode on
trailbrake's dense, in-RAM, M5-Max regime is bandwidth-bound, and the one
present-day decode-byte lever is quantizing the KV cache. `mlx-lm` already
ships a working, GQA-correct, *unfused* int8-KV composition
(`mlx_lm/models/cache.py:232` `QuantizedKVCache`,
`mlx_lm/models/base.py:64` `quantized_scaled_dot_product_attention` +
`:110` `scaled_dot_product_attention` dispatch) -- this module adapts that
pattern into trailbrake's own model/cache instead of depending on `mlx-lm` at
runtime (trailbrake does not import `mlx-lm`; see `NOTICE.md`).

Per the external reviewer's ruling, the durable moat here is not any single kernel -- it is
the *auto-selection policy* that decides which one to use, evidenced and
swappable, so a better kernel can slot in later without touching call
sites. This module is therefore two things, kept deliberately separate:

1. Three interchangeable KV-attention backends, named by string and looked
   up in `BACKEND_SPECS`:

   - ``fp16``            -- current `mx.fast.scaled_dot_product_attention`
                             over bf16/fp16 KV. DEFAULT. Lossless, exact
                             parity with pre-0.2.3 behavior.
   - ``int8_composition`` -- "A1": the unfused `quantized_matmul` ->
                             `softmax` -> `quantized_matmul` composition,
                             adapted from mlx-lm. Real KV-bandwidth win.
                             LOSSY -- opt-in only.
   - ``fused_quantized``  -- "A2": a single fused Metal kernel for
                             quantized SDPA. NOT YET IMPLEMENTED (raises
                             `NotImplementedError`) -- reserved so MLX PR
                             #3026 (or trailbrake's own fork of it) can land
                             behind this exact interface later.

   The interface a cache object must expose to work with
   `compute_attention` is intentionally small (matching this codebase's
   existing duck-typed style -- see `mlx_engine.models.qwen3.KVCache`, no
   ABC/Protocol anywhere in this repo): a `.backend` attribute naming one of
   the three backends above, plus whatever `reserve()`/`update()`/
   `reset()`/`nbytes` lifecycle `Attention.__call__` and `InferenceEngine`
   already rely on. `update()`'s return shape is backend-dependent (a plain
   `mx.array` pair for `fp16`; a quantized `(packed, scales, biases)` tuple
   pair otherwise) -- callers never need to know which, they just forward
   whatever `cache.update(...)` returned into `compute_attention`.

2. `select_attention_backend` -- the auto-selection policy itself (the
   moat). Conservative and honest today: it always returns the lossless
   default unless the user explicitly opts in. See its own docstring for
   the registered TODOs this will grow into.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
from mlx.utils import tree_map

from .config import EngineConfig

FP16 = "fp16"
INT8_COMPOSITION = "int8_composition"
FUSED_QUANTIZED = "fused_quantized"

KV_ATTENTION_BACKENDS: tuple[str, ...] = (FP16, INT8_COMPOSITION, FUSED_QUANTIZED)

# MLX's `mx.quantize`/`mx.quantized_matmul` (mode="affine", trailbrake's only
# supported mode) only accept these group sizes -- verified directly against
# the installed mlx==0.32.0 (`mx.quantize.__doc__`), not assumed.
SUPPORTED_KV_GROUP_SIZES: tuple[int, ...] = (32, 64, 128)
# trailbrake's CLI/config surface (`--kv-bits {none,8}`) only exposes int8 today;
# `QuantizedKVCache.bits` itself is not hardcoded to 8 for forward-compat.
SUPPORTED_KV_BITS: tuple[int, ...] = (8,)


@dataclass(frozen=True, slots=True)
class AttentionBackendSpec:
    """One entry in the swappable KV-attention backend registry."""

    name: str
    lossless: bool
    description: str


BACKEND_SPECS: dict[str, AttentionBackendSpec] = {
    FP16: AttentionBackendSpec(
        name=FP16,
        lossless=True,
        description=(
            "mx.fast.scaled_dot_product_attention over bf16/fp16 KV -- the engine's "
            "unchanged default. Exact parity with pre-0.2.3 behavior."
        ),
    ),
    INT8_COMPOSITION: AttentionBackendSpec(
        name=INT8_COMPOSITION,
        lossless=False,
        description=(
            "A1: unfused 3-op composition (quantized_matmul -> softmax -> "
            "quantized_matmul) over int8 K/V, adapted from mlx-lm's "
            "QuantizedKVCache + quantized_scaled_dot_product_attention "
            "(mlx_lm/models/{cache,base}.py). Real KV-bandwidth win: each "
            "quantized_matmul dequantizes packed int8 K/V inline, so fewer KV "
            "bytes move through memory even though the 3 dispatches (and the "
            "materialized attention-scores matrix between them) stay unfused. "
            "LOSSY -- opt-in only via --kv-bits 8 / EngineConfig.kv_bits=8."
        ),
    ),
    FUSED_QUANTIZED: AttentionBackendSpec(
        name=FUSED_QUANTIZED,
        lossless=False,
        description=(
            "A2/FUSED: mx.fast.quantized_scaled_dot_product_attention -- a single "
            "fused Metal kernel for quantized SDPA (no separate softmax dispatch, "
            "no materialized attention-scores matrix) -- the dispatch/"
            "materialization tax int8_composition still pays. Implemented "
            "(see fused_quantized_scaled_dot_product_attention below), but only "
            "callable when the active mlx.core build ships the symbol: trailbrake's own "
            "pinned stock mlx>=0.32.0,<0.33 does not; a build of MLX PR #3026 "
            "(ml-explore/mlx#3026) or trailbrake's fork (`trailbrake/quant-sdpa`) does -- "
            "raises NotImplementedError with a clear message on stock mlx."
        ),
    ),
}


# ---------------------------------------------------------------------------
# Backend (b): int8_composition -- "A1"
# ---------------------------------------------------------------------------


@dataclass
class QuantizedKVCache:
    """int8-KV cache: same reserve/update/reset lifecycle and axis layout as
    `mlx_engine.models.qwen3.KVCache`, but keys/values are stored packed via
    `mx.quantize` (group_size/bits) instead of as plain bf16/fp16 arrays.

    Adapted from mlx-lm's `QuantizedKVCache.update_and_fetch`
    (`mlx_lm/models/cache.py:232-292`) to trailbrake's own two-phase
    reserve()-then-update() allocation flow -- mlx-lm instead lazily grows
    inside a single `update_and_fetch` call with no separate reservation
    step. The packing arithmetic (`el_per_int`, group-shape derivation) and
    the `mx.quantize`/`mx.quantized_matmul` call shapes are carried over
    exactly; only the growth bookkeeping is trailbrake's own, mirroring
    `KVCache.reserve`/`.update`/`.reset` field-for-field and
    message-for-message so both backends read as the same contract.

    `keys`/`values` are each a 3-tuple `(packed_uint32, scales, biases)` --
    the same shape `mx.quantize` returns -- rather than a single `mx.array`.
    This is the one structural difference `compute_attention` (this module)
    and `Attention.__call__` (qwen3.py) must already know how to route, but
    neither needs to know the tuple's internal layout.

    LOSSY by construction -- only ever constructed when `int8_composition`
    or `fused_quantized` is explicitly selected (see
    `select_attention_backend`); never the default.
    """

    max_length: int
    num_heads: int
    head_dim: int
    batch_size: int = 1
    dtype: object | None = None
    allocation_step: int = 256
    group_size: int = 64
    bits: int = 8
    backend: str = INT8_COMPOSITION

    def __post_init__(self) -> None:
        if self.group_size not in SUPPORTED_KV_GROUP_SIZES:
            raise ValueError(
                "group_size must be one of "
                f"{SUPPORTED_KV_GROUP_SIZES} (MLX quantize's supported sizes); "
                f"got {self.group_size}"
            )
        if self.head_dim % self.group_size != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be a multiple of group_size ({self.group_size})"
            )
        el_per_int = self._el_per_int()
        if self.head_dim % el_per_int != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) must be a multiple of {el_per_int} "
                f"(elements packed per uint32 word at {self.bits} bits)"
            )
        self.keys: tuple[mx.array, mx.array, mx.array] | None = None
        self.values: tuple[mx.array, mx.array, mx.array] | None = None
        self.offset = 0

    def _el_per_int(self) -> int:
        return 8 * mx.uint32.size // self.bits

    def _alloc(self, capacity: int) -> tuple[mx.array, mx.array, mx.array]:
        packed_shape = (
            self.batch_size,
            self.num_heads,
            capacity,
            self.head_dim // self._el_per_int(),
        )
        group_shape = (
            self.batch_size,
            self.num_heads,
            capacity,
            self.head_dim // self.group_size,
        )
        scale_dtype = self.dtype or mx.float16
        return (
            mx.zeros(packed_shape, dtype=mx.uint32),
            mx.zeros(group_shape, dtype=scale_dtype),
            mx.zeros(group_shape, dtype=scale_dtype),
        )

    def reserve(self, length: int) -> None:
        """Reserve one rounded cache allocation for an upcoming request.

        Mirrors `KVCache.reserve` (qwen3.py) exactly -- same bounds checks,
        same rounding, same error messages -- operating on the 3-tuple
        quantized storage instead of a single array.
        """
        if length <= 0 or length > self.max_length:
            raise ValueError(
                f"KV cache reservation must be between 1 and {self.max_length}; got {length}"
            )
        if self.allocation_step <= 0:
            raise ValueError("KV cache allocation_step must be positive")
        capacity = min(
            self.max_length,
            ((length + self.allocation_step - 1) // self.allocation_step) * self.allocation_step,
        )
        current_capacity = 0 if self.keys is None else self.keys[0].shape[2]
        if capacity <= current_capacity:
            return

        if self.offset == 0:
            self.keys = self._alloc(capacity)
            self.values = self._alloc(capacity)
            return

        growth = capacity - current_capacity

        def _grow(components: tuple[mx.array, ...]) -> tuple[mx.array, ...]:
            grown = []
            for component in components:
                pad_shape = (*component.shape[:2], growth, component.shape[3])
                grown.append(
                    mx.concatenate([component, mx.zeros(pad_shape, dtype=component.dtype)], axis=2)
                )
            return tuple(grown)

        assert self.keys is not None and self.values is not None
        self.keys = _grow(self.keys)
        self.values = _grow(self.values)

    def update(
        self, keys: mx.array, values: mx.array
    ) -> tuple[tuple[mx.array, mx.array, mx.array], tuple[mx.array, mx.array, mx.array]]:
        """Quantize `keys`/`values` and write them into the reserved slice.

        Mirrors `KVCache.update`'s contract exactly (same growth-on-demand
        fallback, same overflow error), but returns the quantized 3-tuples
        `mx.quantize` produces instead of plain arrays.
        """
        length = keys.shape[2]
        end = self.offset + length
        if end > self.max_length:
            raise ValueError(f"KV cache capacity {self.max_length} exceeded by position {end}")
        if self.allocation_step <= 0:
            raise ValueError("KV cache allocation_step must be positive")
        if self.keys is None or end > self.keys[0].shape[2]:
            self.reserve(end)
        assert self.keys is not None and self.values is not None

        q_keys = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        q_values = mx.quantize(values, group_size=self.group_size, bits=self.bits)
        for component in range(3):
            self.keys[component][..., self.offset : end, :] = q_keys[component]
            self.values[component][..., self.offset : end, :] = q_values[component]
        self.offset = end
        return (
            tuple(component[:, :, :end, :] for component in self.keys),
            tuple(component[:, :, :end, :] for component in self.values),
        )

    def reset(self, offset: int = 0) -> None:
        if offset < 0 or offset > self.max_length:
            raise ValueError(f"KV cache offset must be between 0 and {self.max_length}")
        if offset and self.keys is None:
            raise ValueError("Cannot reuse an unallocated KV cache")
        if offset > self.offset:
            raise ValueError(
                f"Cannot advance KV cache from logical offset {self.offset} to {offset} without "
                "writing the intervening positions"
            )
        self.offset = offset

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return sum(component.nbytes for component in (*self.keys, *self.values))


def quantized_scaled_dot_product_attention(
    queries: mx.array,
    keys: tuple[mx.array, mx.array, mx.array],
    values: tuple[mx.array, mx.array, mx.array],
    *,
    scale: float,
    mask,
    group_size: int = 64,
    bits: int = 8,
) -> mx.array:
    """A1: the unfused int8-KV attention composition.

    Adapted from mlx-lm's `quantized_scaled_dot_product_attention`
    (`mlx_lm/models/base.py:64-107`) -- the GQA repeat-expand, the mask
    handling (both the `"causal"` string sentinel trailbrake's own
    `_causal_mask` produces, and a real boolean/float mask array), and the
    two `mx.quantized_matmul` calls are carried over as-is; only naming
    (`q_keys`/`q_values` -> `keys`/`values`, matching this call's own local
    variable names in `Attention.__call__`) and keyword-only style differ.

    Three separate GPU dispatches (`quantized_matmul` -> `softmax` ->
    `quantized_matmul`); the intermediate attention-scores matrix is
    materialized to unified memory between them -- exactly the tax a true
    fused kernel (`fused_quantized`, still a stub -- see MLX PR #3026)
    would eliminate. Still a real, immediate KV-bandwidth win: each
    `mx.quantized_matmul` dequantizes packed int8 K/V inline as part of the
    matmul, so fewer KV bytes move through memory even though the compute
    itself stays unfused.

    LOSSY -- only ever reached when `int8_composition` is explicitly
    selected (see `select_attention_backend`); never the default.

    Args:
        queries: `(B, n_q_heads, L, D)`, NOT pre-scaled (this function
            applies `scale` itself, matching `mx.fast.scaled_dot_product_attention`'s
            own calling convention so both backends share one call shape).
        keys: the quantized `(packed, scales, biases)` 3-tuple for K.
        values: the quantized `(packed, scales, biases)` 3-tuple for V.
        mask: `None`, the `"causal"` sentinel string, or an explicit
            boolean/float mask array.
    """
    B, n_q_heads, L, D = queries.shape
    n_kv_heads = keys[0].shape[-3]
    n_repeats = n_q_heads // n_kv_heads

    queries = queries * scale

    if n_repeats > 1:
        queries = mx.reshape(queries, (B, n_kv_heads, n_repeats, L, D))
        keys = tree_map(lambda x: mx.expand_dims(x, axis=-3), keys)
        values = tree_map(lambda x: mx.expand_dims(x, axis=-3), values)

    scores = mx.quantized_matmul(queries, *keys, transpose=True, group_size=group_size, bits=bits)
    if mask is not None:
        if isinstance(mask, str):
            qL, kL = scores.shape[-2:]
            q_indices = mx.arange(kL - qL, kL)
            k_indices = mx.arange(kL)
            mask = q_indices[:, None] >= k_indices[None]
        if n_repeats > 1 and mask.ndim > 3:
            mask = mx.expand_dims(mask, -3)
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    scores = mx.softmax(scores, axis=-1, precise=True)
    out = mx.quantized_matmul(scores, *values, transpose=False, group_size=group_size, bits=bits)

    if n_repeats > 1:
        out = mx.reshape(out, (B, n_q_heads, L, D))

    return out


# ---------------------------------------------------------------------------
# Backend (c): fused_quantized -- "A2"
# ---------------------------------------------------------------------------


def fused_quantized_scaled_dot_product_attention(
    queries: mx.array,
    keys,
    values,
    *,
    scale: float,
    mask,
    group_size: int = 64,
    bits: int = 8,
) -> mx.array:
    """A2/FUSED: `mx.fast.quantized_scaled_dot_product_attention` -- MLX PR
    #3026's single fused Metal kernel for quantized SDPA (no separate softmax
    dispatch, no materialized attention-scores matrix -- the
    `int8_composition` 3-dispatch tax this eliminates; see
    `the MLX-contribution feasibility notes` SS1.1/SS1.2).

    Only callable when the *active* `mlx.core` build actually ships the
    symbol: trailbrake's own pinned stock `mlx>=0.32.0,<0.33` does not (confirmed
    directly -- no `quantized_scaled_dot_product_attention` in `mx.fast`); a
    build of MLX PR #3026 / trailbrake's fork (`PhilipJohnBasile/mlx`, branch
    `trailbrake/quant-sdpa`) does. Checked at call time via `hasattr` so importing
    this module never fails and stock-mlx callers get the same clear
    `NotImplementedError` as before this was implemented.

    `keys`/`values` are the quantized `(packed, scales, biases)` 3-tuples
    `QuantizedKVCache` produces -- same storage `int8_composition` reads,
    passed straight through to the kernel's `k`/`k_scales`/`k_biases` and
    `v`/`v_scales`/`v_biases` positional/keyword slots. `mode="affine"` is
    trailbrake's only supported KV quantization scheme (matches
    `QuantizedKVCache`/`int8_composition`, and the group_size/bits this
    function receives). The `"causal"` string sentinel `Attention.__call__`
    (`qwen3.py`) passes for prefill (`_causal_mask`, query_length > 1) is
    translated to this kernel's own native `causal=True` bool flag rather
    than materializing a boolean mask array -- exactly the case the kernel's
    own API documents ("lower-right aligned causal masking... cannot be used
    together with mask"). Decode (query_length == 1) passes `mask=None`
    either way, matching `int8_composition`/`fp16`'s existing behavior.
    """
    if not hasattr(mx.fast, "quantized_scaled_dot_product_attention"):
        raise NotImplementedError(
            "The 'fused_quantized' attention backend requires an MLX build with "
            "mx.fast.quantized_scaled_dot_product_attention (MLX PR #3026, "
            "https://github.com/ml-explore/mlx/pull/3026, or trailbrake's fork "
            "`trailbrake/quant-sdpa`). The active mlx.core build does not have it. Use "
            "'int8_composition' (--kv-bits 8) for the unfused-but-real "
            "KV-bandwidth win available today, or 'fp16' (the default) for the "
            "lossless path."
        )
    k_packed, k_scales, k_biases = keys
    v_packed, v_scales, v_biases = values
    causal = False
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"Unknown mask sentinel: {mask!r}")
        causal = True
        mask = None
    return mx.fast.quantized_scaled_dot_product_attention(
        queries,
        k_packed,
        k_scales,
        v_packed,
        v_scales,
        k_biases=k_biases,
        v_biases=v_biases,
        scale=scale,
        mask=mask,
        group_size=group_size,
        bits=bits,
        mode="affine",
        causal=causal,
    )


# ---------------------------------------------------------------------------
# The interface seam: one dispatch call, backend chosen by `cache.backend`
# ---------------------------------------------------------------------------


def compute_attention(
    cache,
    queries: mx.array,
    keys,
    values,
    *,
    scale: float,
    mask,
) -> mx.array:
    """Dispatch to the attention math paired with `cache`'s selected backend.

    This is the one call `Attention.__call__` (qwen3.py) makes -- the
    "swappable behind one interface" seam. `cache.backend` (set at
    construction time by `Model.make_cache`, see qwen3.py) decides which
    kernel composition runs; callers never branch on backend themselves,
    and adding a fourth backend later means adding one branch here, not
    touching qwen3.py's forward pass again.

    `keys`/`values` are whatever `cache.update(...)` just returned: a plain
    `mx.array` pair for `fp16`, or a quantized `(packed, scales, biases)`
    tuple pair for `int8_composition`/`fused_quantized`.

    Defaults to `fp16` for any cache that doesn't declare `.backend` at all
    (e.g. a hand-rolled test double), matching mlx-lm's own defensive
    `hasattr(cache, "bits")` dispatch pattern (`mlx_lm/models/base.py:119`)
    and keeping today's behavior for every existing stub in this repo's own
    test suite unchanged.
    """
    backend = getattr(cache, "backend", FP16)
    if backend == FP16:
        return mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask=mask)
    if backend == INT8_COMPOSITION:
        return quantized_scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=mask,
            group_size=cache.group_size,
            bits=cache.bits,
        )
    if backend == FUSED_QUANTIZED:
        return fused_quantized_scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=mask,
            group_size=cache.group_size,
            bits=cache.bits,
        )
    raise ValueError(f"Unknown attention backend: {backend!r}")


# ---------------------------------------------------------------------------
# The moat: auto-selection policy
# ---------------------------------------------------------------------------


def select_attention_backend(context_len: int, batch: int, config: EngineConfig) -> str:
    """The auto-selection policy -- trailbrake's durable moat per the external reviewer's ruling
    (`the MLX-contribution feasibility notes`): not any single
    kernel, but the *policy* that decides which one to use, evidenced and
    swappable behind `compute_attention`'s one interface.

    CONSERVATIVE AND HONEST, today: this always returns the lossless
    default (`fp16`) unless the user explicitly opted in via
    `--kv-bits 8` / `EngineConfig.kv_bits=8`. There is no context/batch-aware
    auto-promotion to a quantized backend yet -- that is real, unbuilt
    future work, registered below as TODOs, not a silent gap.

    Args:
        context_len: the run's configured/target sequence length in
            tokens. Accepted now for a stable call signature; not yet
            consulted -- see the TODO below.
        batch: the forward call's batch/verify-batch width (trailbrake is
            single-sequence-decode only today, so callers pass `1`; a
            future speculative-decode verify-batch would pass `K + 1`).
            Accepted now for a stable call signature; not yet consulted.
        config: the resolved `EngineConfig`. Only `config.kv_bits` is
            consulted today: `None` (default) means lossless fp16 always;
            `8` means the user explicitly opted in to int8 KV.

    Returns:
        One of the `KV_ATTENTION_BACKENDS` names -- today, always `fp16`
        or `int8_composition`; `fused_quantized` is never auto-selected
        (see the second TODO below).
    """
    # TODO(context/batch-aware promotion): once real measurements exist
    # (the MLX-contribution feasibility notes SS1.4's registered
    # experiment: Qwen3-32B, 16K context, fp16 baseline vs int8_composition,
    # paired bootstrap decode tok/s), this is where a context_len/batch
    # threshold would auto-promote to int8_composition even without an
    # explicit opt-in -- e.g. "only above 16K context, where KV is >=19% of
    # per-step bytes per the frontier-levers notes's own table." Not
    # implemented: nothing here has been measured yet, and the product
    # default must stay lossless until it is.
    #
    # TODO(fused_quantized auto-promotion): once MLX PR #3026 (or trailbrake's
    # fork of it) lands a real fused kernel behind the `fused_quantized`
    # backend, this is where it would earn auto-selection over
    # `int8_composition` -- gated on the pre-registered bar, not on
    # availability alone:
    #
    #   A2 fused kernel only earns selection at >=3% end-to-end @16K or
    #   >=5% @max, no <4K regression (the external reviewer 2026-07-18); marginal
    #   A2-over-A1 ~= 0.14/0.75/2.6/5.6% at 0.5K/4K/16K/max -- A1 is the
    #   honest default below ~16K.
    #
    # Until that measurement exists, `fused_quantized` is never selected
    # here -- it is reachable only by explicit, direct construction (see
    # `fused_quantized_scaled_dot_product_attention`, which raises
    # NotImplementedError today).
    if config.kv_bits is not None:
        return INT8_COMPOSITION
    return FP16
