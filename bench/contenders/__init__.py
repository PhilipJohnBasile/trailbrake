from __future__ import annotations

from .trailbrake import TrailbrakeAdapter
from .base import CacheHitProof, CheckpointRef, ContenderAdapter, MemoryReading, ServerInstance
from .mlx_lm_baseline import MLXLMAdapter
from .omlx import OMLXAdapter
from .rapid_mlx import RapidMLXAdapter

# Registration order. Randomized-balanced block order is computed from this
# list by run_campaign1.py; it is NOT the order contenders are actually run in.
REGISTRY: dict[str, type[ContenderAdapter]] = {
    "trailbrake": TrailbrakeAdapter,
    "rapid-mlx": RapidMLXAdapter,
    "mlx-lm": MLXLMAdapter,
    "omlx": OMLXAdapter,
}

__all__ = [
    "REGISTRY",
    "TrailbrakeAdapter",
    "CacheHitProof",
    "CheckpointRef",
    "ContenderAdapter",
    "MLXLMAdapter",
    "MemoryReading",
    "OMLXAdapter",
    "RapidMLXAdapter",
    "ServerInstance",
]
