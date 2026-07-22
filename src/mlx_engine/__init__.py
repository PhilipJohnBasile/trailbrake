"""trailbrake: pure-MLX inference for M5 Max+ Apple Silicon."""

from .config import EngineConfig, ModelConfig
from .hardware import HardwareProfile, detect_hardware, require_supported_hardware
from .memory import MemoryPlan, build_memory_plan

__all__ = [
    "EngineConfig",
    "HardwareProfile",
    "MemoryPlan",
    "ModelConfig",
    "build_memory_plan",
    "detect_hardware",
    "require_supported_hardware",
]

__version__ = "0.2.6"
