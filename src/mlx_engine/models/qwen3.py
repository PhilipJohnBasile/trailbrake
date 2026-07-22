from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from ..attention_backends import (
    FP16,
    FUSED_QUANTIZED,
    INT8_COMPOSITION,
    QuantizedKVCache,
    compute_attention,
)
from ..config import ModelConfig


@dataclass
class KVCache:
    max_length: int
    num_heads: int
    head_dim: int
    batch_size: int = 1
    dtype: object | None = None
    allocation_step: int = 256
    # Tags this cache for attention_backends.compute_attention's dispatch.
    # Plain KVCache is always the lossless fp16 path; see QuantizedKVCache
    # (attention_backends.py) for the opt-in int8 variant.
    backend: str = FP16

    def __post_init__(self) -> None:
        self.keys = None
        self.values = None
        self.offset = 0

    def reserve(self, length: int) -> None:
        """Reserve one rounded cache allocation for an upcoming request."""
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
        current_capacity = 0 if self.keys is None else self.keys.shape[2]
        if capacity <= current_capacity:
            return

        dtype = self.dtype or mx.float32
        if self.offset == 0:
            shape = (self.batch_size, self.num_heads, capacity, self.head_dim)
            self.keys = mx.zeros(shape, dtype=dtype)
            self.values = mx.zeros(shape, dtype=dtype)
            return

        growth = capacity - current_capacity
        shape = (self.batch_size, self.num_heads, growth, self.head_dim)
        self.keys = mx.concatenate([self.keys, mx.zeros(shape, dtype=dtype)], axis=2)
        self.values = mx.concatenate([self.values, mx.zeros(shape, dtype=dtype)], axis=2)

    def update(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        length = keys.shape[2]
        end = self.offset + length
        if end > self.max_length:
            raise ValueError(f"KV cache capacity {self.max_length} exceeded by position {end}")
        if self.allocation_step <= 0:
            raise ValueError("KV cache allocation_step must be positive")
        if self.keys is None or self.values is None or end > self.keys.shape[2]:
            if self.keys is None and self.dtype is None:
                self.dtype = keys.dtype
            self.reserve(end)
        self.keys[..., self.offset : end, :] = keys
        self.values[..., self.offset : end, :] = values
        self.offset = end
        return self.keys[:, :, :end, :], self.values[:, :, :end, :]

    def reset(self, offset: int = 0) -> None:
        if offset < 0 or offset > self.max_length:
            raise ValueError(f"KV cache offset must be between 0 and {self.max_length}")
        if offset and (self.keys is None or self.values is None):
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
        return self.keys.nbytes + self.values.nbytes


def _causal_mask(query_length: int) -> str | None:
    # MLX's fused sentinel accounts for the query/key length difference caused
    # by a populated cache and avoids rebuilding an additive mask in every layer.
    return "causal" if query_length > 1 else None


class Attention(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            args.hidden_size, self.num_heads * self.head_dim, bias=args.attention_bias
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.num_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.num_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, args.hidden_size, bias=args.attention_bias
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=args.rope_theta)

    def __call__(self, x: mx.array, cache: "KVCache | QuantizedKVCache") -> mx.array:
        batch, length, _ = x.shape
        offset = cache.offset
        q = self.q_proj(x).reshape(batch, length, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, length, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, length, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        keys, values = cache.update(k, v)
        mask = _causal_mask(length)
        # Swappable behind one interface (attention_backends.py): `cache.backend`
        # decides fp16 (default, unchanged) vs int8_composition vs fused_quantized.
        out = compute_attention(cache, q, keys, values, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.self_attn = Attention(args)
        self.mlp = MLP(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x: mx.array, cache: "KVCache | QuantizedKVCache") -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class Transformer(nn.Module):
    """Decoder stack. `skip_layers` (default empty -- stock behavior) names
    zero-indexed decoder-layer positions to bypass entirely at inference
    time: NO retraining, NO weight rewrite -- the residual stream `x` simply
    passes through untouched for a skipped index, exactly as if that layer
    had been removed from the graph for this forward call. This is the
    runtime mechanism for the no-training layer-skip Pareto sweep (candidate
    selection -- which layers to skip -- and the tok/s + quality measurement
    live in bench/layer_skip/, not here; this class only implements the
    on/off switch).

    A skipped layer's KV cache entry (`cache[index]`) is simply never
    WRITTEN: `update()` is never called on it (only this class's own
    __call__ below invokes a layer, and it skips that call entirely), so its
    offset stays at 0 for the whole request. That's harmless -- nothing
    reads a layer's cache except that same layer's own next forward call,
    and a skipped layer never makes one. Note this is about writes, not
    allocation: `InferenceEngine._prefill`/`_reserve_cache` (engine.py) calls
    `reserve()` uniformly across every layer's cache before the forward
    call, independent of skip_layers, so a skipped layer's cache array is
    still allocated (as zeros) on that serving path -- only a raw/manual
    `model()` call with no such external reserve sweep (as this repo's own
    layer-skip unit tests use) actually sees `nbytes == 0` for a skipped
    layer. This mechanism targets the dominant decode-bandwidth cost (the
    per-token WEIGHT read, ~81% of decode bytes) via skipped compute, not
    the smaller, one-time KV allocation (~19%) -- teaching engine.py to also
    skip reserving for skipped layers would be a real but separate,
    engine-level follow-up, out of this class's scope.

    `skip_layers` is a plain mutable attribute, deliberately not an
    mx.array/nn.Module -- it is invisible to `nn.quantize`/`load_weights`'s
    weight-tree walk, so toggling it between forward calls on an
    already-loaded model (as bench/layer_skip/'s candidate-ablation loop
    does, to avoid re-reading ~17GB of weights per candidate) never disturbs
    the loaded weights. `ModelConfig.skip_layers` (config.py, driven by the
    `TB_SKIP_LAYERS` env var) is the config/env entry point for normal
    (CLI/serve) use; direct attribute mutation (`model.model.skip_layers =
    frozenset({...})`) is the fast in-process path for sweeps.

    Empty `skip_layers` (the default) is exactly the pre-existing forward
    pass: every layer called, in order, byte-identical to before this
    mechanism existed.
    """

    def __init__(self, args: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args) for _ in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        skip_layers = frozenset(args.skip_layers)
        invalid = sorted(i for i in skip_layers if i < 0 or i >= len(self.layers))
        if invalid:
            raise ValueError(
                f"skip_layers indices must be within [0, {len(self.layers)}) for this "
                f"{len(self.layers)}-layer model; got out-of-range {invalid}"
            )
        self.skip_layers = skip_layers

    def __call__(self, tokens: mx.array, cache: "list[KVCache | QuantizedKVCache]") -> mx.array:
        x = self.embed_tokens(tokens)
        for index, (layer, layer_cache) in enumerate(zip(self.layers, cache, strict=True)):
            if index in self.skip_layers:
                continue
            x = layer(x, layer_cache)
        return self.norm(x)


class Model(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.args = args
        self.model = Transformer(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, tokens: mx.array, cache: "list[KVCache | QuantizedKVCache]") -> mx.array:
        hidden = self.model(tokens, cache)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(hidden)
        return self.lm_head(hidden)

    def make_cache(
        self,
        max_length: int,
        batch_size: int = 1,
        *,
        backend: str = FP16,
        kv_group_size: int = 64,
    ) -> "list[KVCache | QuantizedKVCache]":
        """Build one cache per decoder layer for the selected attention
        backend (see attention_backends.py). `backend` is normally the
        return value of `select_attention_backend`; defaults to the
        lossless `fp16` path so every existing caller (this repo's own test
        suite included) is unaffected unless it opts in explicitly.
        """
        cache_dtype = {
            "bfloat16": mx.bfloat16,
            "float16": mx.float16,
            "float32": mx.float32,
        }[self.args.torch_dtype]
        if backend == FP16:
            return [
                KVCache(
                    max_length=max_length,
                    num_heads=self.args.num_key_value_heads,
                    head_dim=self.args.head_dim,
                    batch_size=batch_size,
                    dtype=cache_dtype,
                )
                for _ in range(self.args.num_hidden_layers)
            ]
        if backend in (INT8_COMPOSITION, FUSED_QUANTIZED):
            # Both quantized backends share the same int8 KV storage; they
            # differ only in which attention math compute_attention picks
            # for a cache tagged this way -- fused_quantized's is still a
            # NotImplementedError stub (attention_backends.py) until MLX PR
            # #3026 or trailbrake's fork of it lands.
            return [
                QuantizedKVCache(
                    max_length=max_length,
                    num_heads=self.args.num_key_value_heads,
                    head_dim=self.args.head_dim,
                    batch_size=batch_size,
                    dtype=cache_dtype,
                    group_size=kv_group_size,
                    bits=8,
                    backend=backend,
                )
                for _ in range(self.args.num_hidden_layers)
            ]
        raise ValueError(f"Unknown attention backend: {backend!r}")

    def prepare_for_quantized_weights(self) -> None:
        quant = self.args.quantization
        if quant is None:
            return
        nn.quantize(self, group_size=quant.group_size, bits=quant.bits)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        return weights
