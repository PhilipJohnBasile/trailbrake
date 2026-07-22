class EngineError(RuntimeError):
    """Base error for expected engine failures."""


class HardwareNotSupported(EngineError):
    """Raised when the host is outside the deliberate M5 Max+ support floor."""


class ModelNotSupported(EngineError):
    """Raised when a checkpoint does not match a registered architecture."""


class ModelLayoutError(EngineError):
    """Raised when a local MLX checkpoint is missing or internally inconsistent."""
