from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .errors import ModelLayoutError, ModelNotSupported

SUPPORTED_MODEL_TYPES = {"qwen3"}

# Config/env entry point for the no-training runtime layer-skip mechanism
# (see models/qwen3.py's `Transformer.skip_layers`): a comma-separated list
# of zero-indexed decoder-layer positions to bypass entirely at inference
# time. Unset/empty (the default) is stock behavior -- every layer runs,
# byte-identical to before this mechanism existed. This is the single
# highest-value falsifier for whether whole-layer pruning is a real
# decode-speed lever on trailbrake's dense, bandwidth-bound M5-Max regime (the
# ~17GB weight read is ~81% of decode bytes; dropping a layer's weights from
# the per-token read is the one lever engine-side tricks -- KV quantization,
# fused SDPA -- can't reach, because those only touch the ~19% KV side).
# Candidate selection (which layers to skip) lives entirely in
# bench/layer_skip/, out of scope for this module -- this is only the
# mechanism's on/off switch.
SKIP_LAYERS_ENV_VAR = "TB_SKIP_LAYERS"


def parse_skip_layers(value: str | None) -> frozenset[int]:
    """Parse a comma-separated layer-index list (e.g. ``"4,9,17"``) into a
    frozenset of layer indices to skip. `None`/empty/blank -> an empty
    frozenset, i.e. stock behavior (nothing skipped). Whitespace around
    entries and a trailing comma are tolerated; duplicates are collapsed.
    """
    if not value or not value.strip():
        return frozenset()
    indices: set[int] = set()
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            indices.add(int(chunk))
        except ValueError as error:
            raise ModelLayoutError(
                f"Invalid layer index {chunk!r} in {SKIP_LAYERS_ENV_VAR}: expected a "
                "comma-separated list of integers, e.g. '4,9,17'"
            ) from error
    return frozenset(indices)


@dataclass(frozen=True, slots=True)
class QuantizationConfig:
    bits: int
    group_size: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "QuantizationConfig | None":
        if not value:
            return None
        bits = int(value.get("bits", 0))
        group_size = int(value.get("group_size", 0))
        if bits not in {2, 3, 4, 6, 8} or group_size <= 0:
            raise ModelLayoutError(
                f"Unsupported MLX quantization declaration: bits={bits}, group_size={group_size}"
            )
        return cls(bits=bits, group_size=group_size)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    model_path: Path
    model_type: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    head_dim: int
    tie_word_embeddings: bool
    attention_bias: bool
    eos_token_id: int | tuple[int, ...] | None
    torch_dtype: str = "bfloat16"
    kv_cache_bytes_per_element: int = 2
    quantization: QuantizationConfig | None = None
    # Runtime layer-skip bitmask (see SKIP_LAYERS_ENV_VAR above and
    # models/qwen3.py's `Transformer`). Default empty = stock behavior.
    skip_layers: frozenset[int] = field(default_factory=frozenset)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, model_path: str | Path) -> "ModelConfig":
        path = Path(model_path).expanduser()
        if not path.is_absolute():
            raise ModelLayoutError(
                "Model path must be absolute; the engine never guesses model paths."
            )
        path = path.resolve()
        config_path = path / "config.json"
        if not config_path.is_file():
            raise ModelLayoutError(f"Missing config.json in {path}")
        if not (path / "tokenizer.json").is_file():
            raise ModelLayoutError(f"Missing tokenizer.json in {path}")
        if not any(path.glob("*.safetensors")):
            raise ModelLayoutError(f"No MLX safetensor shards found in {path}")

        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ModelLayoutError(
                f"Could not read valid JSON from {config_path}: {error}"
            ) from error
        if not isinstance(raw, Mapping):
            raise ModelLayoutError(f"Expected a JSON object in {config_path}")
        text = raw.get("text_config") or raw
        if not isinstance(text, Mapping):
            raise ModelLayoutError("text_config must be a JSON object")
        model_type = str(text.get("model_type") or raw.get("model_type") or "")
        if model_type not in SUPPORTED_MODEL_TYPES:
            raise ModelNotSupported(
                f"model_type '{model_type}' is not supported by version 0.2; "
                f"supported: {', '.join(sorted(SUPPORTED_MODEL_TYPES))}"
            )

        rope_scaling = text.get("rope_scaling", raw.get("rope_scaling"))
        if rope_scaling is not None:
            raise ModelNotSupported(
                "Qwen3 rope_scaling is not implemented; refusing to run with incorrect positions."
            )

        try:
            heads = int(text["num_attention_heads"])
            kv_heads = int(text.get("num_key_value_heads", heads))
            hidden = int(text["hidden_size"])
            head_dim = int(text.get("head_dim") or hidden // heads)
            intermediate = int(text["intermediate_size"])
            layers = int(text["num_hidden_layers"])
            vocab = int(text["vocab_size"])
            max_positions = int(text.get("max_position_embeddings", 32768))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            raise ModelLayoutError(f"Invalid Qwen3 dimensions in {config_path}: {error}") from error

        dimensions = {
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "vocab_size": vocab,
            "max_position_embeddings": max_positions,
            "head_dim": head_dim,
        }
        invalid = [name for name, value in dimensions.items() if value <= 0]
        if invalid:
            raise ModelLayoutError(f"Qwen3 dimensions must be positive: {', '.join(invalid)}")
        if heads % kv_heads:
            raise ModelLayoutError(
                "num_attention_heads must be divisible by num_key_value_heads for grouped attention"
            )

        dtype_name = str(text.get("torch_dtype") or raw.get("torch_dtype") or "float32").lower()
        dtype_aliases = {
            "bf16": ("bfloat16", 2),
            "bfloat16": ("bfloat16", 2),
            "fp16": ("float16", 2),
            "float16": ("float16", 2),
            "half": ("float16", 2),
            "fp32": ("float32", 4),
            "float32": ("float32", 4),
            "float": ("float32", 4),
        }
        try:
            torch_dtype, kv_element_bytes = dtype_aliases[dtype_name]
        except KeyError as error:
            raise ModelLayoutError(
                f"Unsupported torch_dtype for KV planning: {dtype_name}"
            ) from error

        eos = raw.get("eos_token_id", text.get("eos_token_id"))
        if isinstance(eos, list):
            eos = tuple(int(item) for item in eos)
        elif eos is not None:
            eos = int(eos)

        skip_layers = parse_skip_layers(os.environ.get(SKIP_LAYERS_ENV_VAR))
        out_of_range_layers = sorted(i for i in skip_layers if i < 0 or i >= layers)
        if out_of_range_layers:
            raise ModelLayoutError(
                f"{SKIP_LAYERS_ENV_VAR} names layer indices {out_of_range_layers} outside "
                f"this {layers}-layer model's valid range [0, {layers})"
            )

        return cls(
            model_path=path,
            model_type=model_type,
            hidden_size=hidden,
            intermediate_size=intermediate,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            vocab_size=vocab,
            max_position_embeddings=max_positions,
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            rope_theta=float(text.get("rope_theta", 1_000_000.0)),
            head_dim=head_dim,
            tie_word_embeddings=bool(
                text.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
            ),
            attention_bias=bool(text.get("attention_bias", False)),
            eos_token_id=eos,
            torch_dtype=torch_dtype,
            kv_cache_bytes_per_element=kv_element_bytes,
            quantization=QuantizationConfig.from_mapping(
                raw.get("quantization") or raw.get("quantization_config")
            ),
            skip_layers=skip_layers,
            raw=raw,
        )


@dataclass(frozen=True, slots=True)
class EngineConfig:
    context_length: int = 32768
    prefill_chunk_size: int = 2048
    os_reserve_bytes: int = 12 * 2**30
    app_reserve_bytes: int = 8 * 2**30
    cache_fraction: float = 0.05
    memory_utilization: float = 0.90
    seed: int = 0
    enable_prompt_cache: bool = True
    # KV-attention backend selection (see attention_backends.py). Both fields
    # are opt-in only: `kv_bits=None` (default) keeps the lossless fp16 path
    # with unchanged behavior; `kv_bits=8` explicitly opts into int8-quantized
    # KV attention, which changes outputs (lossy) in exchange for lower KV
    # read bandwidth. `kv_group_size` only matters once `kv_bits` is set.
    kv_bits: int | None = None
    kv_group_size: int = 64

    def __post_init__(self) -> None:
        if self.context_length <= 0:
            raise ValueError("context_length must be positive")
        if self.prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be positive")
        if self.prefill_chunk_size > self.context_length:
            raise ValueError("prefill_chunk_size cannot exceed context_length")
        if not 0.50 <= self.memory_utilization <= 0.97:
            raise ValueError("memory_utilization must be between 0.50 and 0.97")
        if not 0.0 <= self.cache_fraction <= 0.20:
            raise ValueError("cache_fraction must be between 0.0 and 0.20")
        if self.kv_bits is not None and self.kv_bits != 8:
            raise ValueError(
                "kv_bits must be None (fp16, lossless default) or 8 (int8 KV, opt-in, lossy)"
            )
        if self.kv_group_size not in (32, 64, 128):
            raise ValueError(
                "kv_group_size must be one of 32, 64, 128 (MLX quantize's supported group sizes)"
            )
