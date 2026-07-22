from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .errors import ModelLayoutError


def resolve_weight_shards(model_path: Path) -> list[Path]:
    index_files = sorted(model_path.glob("*.safetensors.index.json"))
    if index_files:
        if len(index_files) != 1:
            raise ModelLayoutError(f"Multiple safetensor index files found in {model_path}")
        payload = json.loads(index_files[0].read_text(encoding="utf-8"))
        names = sorted(set(payload.get("weight_map", {}).values()))
        shards = [model_path / name for name in names]
    else:
        shards = sorted(model_path.glob("*.safetensors"))
    missing = [str(path) for path in shards if not path.is_file()]
    if missing:
        raise ModelLayoutError(f"Weight index references missing shards: {missing}")
    if not shards:
        raise ModelLayoutError(f"No safetensor shards found in {model_path}")
    return shards


def iter_mlx_weights(shards: Iterable[Path]):
    import mlx.core as mx

    for shard in shards:
        values = mx.load(str(shard))
        if not isinstance(values, dict):
            raise ModelLayoutError(f"Expected named tensors in {shard}")
        yield from values.items()


def load_mlx_weights(model, model_path: Path) -> None:
    weights = {}
    for name, value in iter_mlx_weights(resolve_weight_shards(model_path)):
        if name in weights:
            raise ModelLayoutError(f"Duplicate tensor {name!r} across weight shards")
        weights[name] = value
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
    model.load_weights(list(weights.items()), strict=True)
