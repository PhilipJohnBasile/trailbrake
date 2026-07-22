from __future__ import annotations

from ..config import ModelConfig
from ..errors import ModelNotSupported


def create_model(config: ModelConfig):
    if config.model_type == "qwen3":
        from .qwen3 import Model

        return Model(config)
    raise ModelNotSupported(f"No adapter registered for {config.model_type}")


__all__ = ["create_model"]
