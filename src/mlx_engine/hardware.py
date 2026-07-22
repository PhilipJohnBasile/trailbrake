from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .errors import HardwareNotSupported

_CHIP_RE = re.compile(r"(?:Apple\s+)?M(?P<generation>\d+)\s+(?P<tier>Max|Ultra)\b", re.I)
_SUPPORTED_TIERS = {"max", "ultra"}


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    chip_name: str
    generation: int
    tier: str
    memory_bytes: int
    cpu_count: int
    machine: str
    macos_version: str
    metal_available: bool | None = None

    @property
    def supported(self) -> bool:
        try:
            macos_major = int(self.macos_version.split(".", 1)[0])
        except (AttributeError, ValueError):
            macos_major = 0
        return (
            self.machine == "arm64"
            and self.generation >= 5
            and self.tier.lower() in _SUPPORTED_TIERS
            and macos_major >= 27
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "supported": self.supported}


def parse_chip_name(chip_name: str) -> tuple[int, str]:
    match = _CHIP_RE.search(chip_name.strip())
    if not match:
        raise HardwareNotSupported(
            f"Unsupported chip '{chip_name}'. This engine requires M5 Max or a newer "
            "Max/Ultra-class Apple chip."
        )
    return int(match.group("generation")), match.group("tier").title()


def _run(command: list[str]) -> str:
    completed = subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10,
    )
    return completed.stdout.strip()


def _system_profiler_payload() -> Mapping[str, Any]:
    payload = json.loads(_run(["system_profiler", "SPHardwareDataType", "-json"]))
    rows = payload.get("SPHardwareDataType") or []
    if not rows:
        raise HardwareNotSupported("macOS did not return an SPHardwareDataType record.")
    return rows[0]


def _read_memory_bytes(row: Mapping[str, Any]) -> int:
    try:
        return int(_run(["sysctl", "-n", "hw.memsize"]))
    except (OSError, subprocess.SubprocessError, ValueError):
        raw = str(row.get("physical_memory", "0 GB"))
        match = re.search(r"([\d.]+)\s*(TB|GB|MB)", raw, re.I)
        if not match:
            return 0
        amount = float(match.group(1))
        scale = {"MB": 2**20, "GB": 2**30, "TB": 2**40}[match.group(2).upper()]
        return int(amount * scale)


def detect_hardware(*, probe_mlx: bool = True) -> HardwareProfile:
    if platform.system() != "Darwin":
        raise HardwareNotSupported("This engine runs only on macOS.")
    if platform.machine() != "arm64":
        raise HardwareNotSupported("This engine requires Apple Silicon arm64.")

    row = _system_profiler_payload()
    chip_name = str(row.get("chip_type") or row.get("machine_name") or "Unknown")
    generation, tier = parse_chip_name(chip_name)

    metal_available: bool | None = None
    if probe_mlx:
        try:
            import mlx.core as mx

            metal_available = bool(mx.metal.is_available())
        except ImportError:
            metal_available = False

    return HardwareProfile(
        chip_name=chip_name,
        generation=generation,
        tier=tier,
        memory_bytes=_read_memory_bytes(row),
        cpu_count=os.cpu_count() or 1,
        machine=platform.machine(),
        macos_version=platform.mac_ver()[0],
        metal_available=metal_available,
    )


def require_supported_hardware(profile: HardwareProfile) -> HardwareProfile:
    if not profile.supported:
        raise HardwareNotSupported(
            f"{profile.chip_name} is outside the M5 Max+ support floor. "
            "The engine requires macOS 27+, and a Max or Ultra tier from M5 onward."
        )
    if profile.metal_available is False:
        raise HardwareNotSupported("MLX Metal backend is not available.")
    return profile
