"""Native memory telemetry: MLX allocator counters, macOS physical footprint,
process RSS, and KV-pool byte accounting folded into one snapshot dict.

This exists because Campaign 1 (bench/run_campaign1.py via
bench/contenders/trailbrake.py) recorded trailbrake's memory as
`native_source: None` for every rep: this engine exposed no memory gauge over
HTTP, so the harness fell back to OS RSS polling alone (the
`ContenderAdapter.read_memory` default in bench/contenders/base.py). A
separate design requirement calls for "incremental observed peak" memory
accounting with both plan-time and runtime high-water enforcement for the
two-model (drafter+verifier) speculative-decoding work -- this module is the
observability primitive that requirement needs. It does not itself implement
a kill/circuit-breaker; that is future work layered on top of this snapshot.

MLX API surface used here (verified against the pinned version -- mlx==0.32.0
/ mlx-metal==0.32.0 per pyproject.toml, confirmed by reading
.venv/lib/python*/site-packages/mlx-0.32.0.dist-info/METADATA and by
introspecting the installed package directly): the top-level functions
`mlx.core.get_active_memory()`, `get_peak_memory()`, and `get_cache_memory()`.
`mx.metal.device_info()` and the `mx.metal.*` mirrors of these three exist in
this build too, but each prints "... is deprecated and will be removed in a
future version. Use mx.<name> instead." on first call, so the non-deprecated
top-level names are used here instead of `mx.metal.*`.
"""

from __future__ import annotations

import os
import resource
import sys
from ctypes import CDLL, POINTER, Structure, byref, c_int, c_uint8, c_uint64
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable


@dataclass(frozen=True, slots=True)
class MlxMemoryStats:
    active_bytes: int | None
    peak_bytes: int | None
    cache_bytes: int | None
    source: str | None
    # mlx#3896 established that get_peak_memory() is a high-water mark of
    # ACTIVE allocations only. Freed buffers retained by MLX's Metal pool
    # remain resident and appear in get_cache_memory(), so active+cache is
    # the allocator-residency number MLX itself uses for its limit check.
    active_plus_cache_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class ProcessMemoryStats:
    peak_rss_bytes: int | None
    source: str
    # macOS proc_pid_rusage counters. phys_footprint is the current ledger
    # Activity Monitor/footprint use for dirty GPU-backed allocations; it is
    # a materially better safety signal than RSS for unified-memory MLX work.
    phys_footprint_bytes: int | None = None
    lifetime_max_phys_footprint_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class KvPoolStats:
    entries: int
    allocated_bytes: int
    source: str | None


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    mlx: MlxMemoryStats
    process: ProcessMemoryStats
    kv_pool: KvPoolStats
    high_water_bytes: int
    high_water_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mlx_memory_stats() -> MlxMemoryStats:
    try:
        import mlx.core as mx

        active = mx.get_active_memory()
        cache = mx.get_cache_memory()
        return MlxMemoryStats(
            active_bytes=active,
            peak_bytes=mx.get_peak_memory(),
            cache_bytes=cache,
            source="mlx.core.get_active_memory/get_peak_memory/get_cache_memory",
            active_plus_cache_bytes=active + cache,
        )
    except ImportError:
        return MlxMemoryStats(
            active_bytes=None,
            peak_bytes=None,
            cache_bytes=None,
            source=None,
            active_plus_cache_bytes=None,
        )


_RUSAGE_INFO_V4 = 4


class _RUsageInfoV4(Structure):
    """Darwin's rusage_info_v4 layout from <libproc.h>.

    Keep the full field order even though only the two footprint fields are
    consumed: proc_pid_rusage writes the whole C struct.
    """

    _fields_ = [("ri_uuid", c_uint8 * 16)] + [
        (name, c_uint64)
        for name in (
            "ri_user_time",
            "ri_system_time",
            "ri_pkg_idle_wkups",
            "ri_interrupt_wkups",
            "ri_pageins",
            "ri_wired_size",
            "ri_resident_size",
            "ri_phys_footprint",
            "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
            "ri_child_user_time",
            "ri_child_system_time",
            "ri_child_pkg_idle_wkups",
            "ri_child_interrupt_wkups",
            "ri_child_pageins",
            "ri_child_elapsed_abstime",
            "ri_diskio_bytesread",
            "ri_diskio_byteswritten",
            "ri_cpu_time_qos_default",
            "ri_cpu_time_qos_maintenance",
            "ri_cpu_time_qos_background",
            "ri_cpu_time_qos_utility",
            "ri_cpu_time_qos_legacy",
            "ri_cpu_time_qos_user_initiated",
            "ri_cpu_time_qos_user_interactive",
            "ri_billed_system_time",
            "ri_serviced_system_time",
            "ri_logical_writes",
            "ri_lifetime_max_phys_footprint",
            "ri_instructions",
            "ri_cycles",
            "ri_billed_energy",
            "ri_serviced_energy",
            "ri_interval_max_phys_footprint",
            "ri_runnable_time",
        )
    ]


def _darwin_footprint_stats() -> tuple[int | None, int | None]:
    if sys.platform != "darwin":
        return None, None
    try:
        libc = CDLL("/usr/lib/libSystem.dylib")
        proc_pid_rusage = libc.proc_pid_rusage
        proc_pid_rusage.argtypes = [c_int, c_int, POINTER(_RUsageInfoV4)]
        proc_pid_rusage.restype = c_int
        info = _RUsageInfoV4()
        if proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, byref(info)) != 0:
            return None, None
        return int(info.ri_phys_footprint), int(info.ri_lifetime_max_phys_footprint)
    except (AttributeError, OSError, ValueError):
        return None, None


def _process_memory_stats() -> ProcessMemoryStats:
    # stdlib `resource`, not psutil: this project has no psutil dependency
    # (pyproject.toml) and none is added here. `resource` has no "current
    # RSS" accessor -- only `ru_maxrss`, the process's own peak resident-set
    # size since it started -- reported honestly below as a peak, not
    # mislabeled as a live reading. The bench harness's separate `ps -o rss=`
    # poll (bench/util.py's read_rss_bytes) already covers current RSS from
    # outside the process, so this is additive, not a replacement.
    source = (
        "resource.getrusage(RUSAGE_SELF).ru_maxrss + proc_pid_rusage(RUSAGE_INFO_V4).phys_footprint"
    )
    footprint, lifetime_footprint = _darwin_footprint_stats()
    try:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (OSError, ValueError):
        return ProcessMemoryStats(
            peak_rss_bytes=None,
            source=source,
            phys_footprint_bytes=footprint,
            lifetime_max_phys_footprint_bytes=lifetime_footprint,
        )
    # macOS (this engine's only supported platform -- hardware.py requires
    # Darwin) reports ru_maxrss in bytes. Linux reports KiB; scaled here only
    # so this module does not silently misreport by 1024x if it is ever
    # imported under a non-macOS test runner.
    if sys.platform != "darwin":
        peak_rss *= 1024
    return ProcessMemoryStats(
        peak_rss_bytes=peak_rss,
        source=source,
        phys_footprint_bytes=footprint,
        lifetime_max_phys_footprint_bytes=lifetime_footprint,
    )


def _kv_pool_stats(cache_entries: Iterable[Any] | None) -> KvPoolStats:
    """Sum the KV pool's already-existing per-entry byte accounting.

    `mlx_engine.models.qwen3.KVCache` already exposes an `.nbytes` property
    per per-layer cache entry (allocated keys+values array bytes); this just
    wires that up across `InferenceEngine._cache` (the list of those entries,
    one per decoder layer -- the "KV pool"). Nothing new is added to the
    cache class itself.

    What this counts: allocated capacity (rounded up to the cache's own
    `allocation_step`), summed across every layer -- the same number that
    never shrinks for the life of the process (qwen3.py's KVCache never
    frees, only grows).

    What this cannot see: the logical (offset-based) count of tokens
    actually written versus merely allocated headroom; MLX allocator/graph
    overhead outside these specific arrays; and any non-KV engine memory
    (model weights, activations) -- those are covered by the `mlx` gauges
    in `MemorySnapshot` instead.
    """
    if cache_entries is None:
        return KvPoolStats(entries=0, allocated_bytes=0, source=None)
    entries = list(cache_entries)
    allocated_bytes = 0
    sized_entries = 0
    for entry in entries:
        nbytes = getattr(entry, "nbytes", None)
        if not isinstance(nbytes, int):
            continue
        allocated_bytes += nbytes
        sized_entries += 1
    source = (
        "KVCache.nbytes (mlx_engine.models.qwen3): sum of per-layer allocated "
        "keys+values array bytes"
        if sized_entries
        else None
    )
    return KvPoolStats(entries=len(entries), allocated_bytes=allocated_bytes, source=source)


class MemoryTelemetry:
    """Builds memory snapshots and keeps a monotonic (never-decreasing)
    high-water mark across every snapshot this instance takes.

    One instance is meant to live for the lifetime of one server process
    (server.py's `make_handler` builds exactly one, alongside its other
    per-process shared state such as `generation_lock`), so the high-water
    mark reflects the whole run rather than resetting per request.

    `mlx_reader`/`process_reader` are constructor-injectable purely so unit
    tests can drive the monotonic-max logic with controlled values;
    production call sites should never need to pass them.
    """

    def __init__(
        self,
        *,
        mlx_reader: Callable[[], MlxMemoryStats] = _mlx_memory_stats,
        process_reader: Callable[[], ProcessMemoryStats] = _process_memory_stats,
    ) -> None:
        self._mlx_reader = mlx_reader
        self._process_reader = process_reader
        self._high_water_bytes = 0

    def snapshot(self, cache_entries: Iterable[Any] | None = None) -> MemorySnapshot:
        mlx_stats = self._mlx_reader()
        process_stats = self._process_reader()
        pool_stats = _kv_pool_stats(cache_entries)
        active_plus_cache = mlx_stats.active_plus_cache_bytes
        if (
            active_plus_cache is None
            and isinstance(mlx_stats.active_bytes, int)
            and isinstance(mlx_stats.cache_bytes, int)
        ):
            # Constructor-injected tests and older adapters may not populate
            # the additive field yet. Derive it rather than silently dropping
            # the safest MLX-side counter.
            active_plus_cache = mlx_stats.active_bytes + mlx_stats.cache_bytes
        candidates = (
            mlx_stats.active_bytes,
            mlx_stats.peak_bytes,
            active_plus_cache,
            process_stats.peak_rss_bytes,
            process_stats.phys_footprint_bytes,
            process_stats.lifetime_max_phys_footprint_bytes,
        )
        observed = [value for value in candidates if isinstance(value, int)]
        if observed:
            self._high_water_bytes = max(self._high_water_bytes, *observed)
        return MemorySnapshot(
            mlx=mlx_stats,
            process=process_stats,
            kv_pool=pool_stats,
            high_water_bytes=self._high_water_bytes,
            high_water_source=(
                "monotonic max, across every snapshot this process instance has taken, of mlx "
                "active/peak/active+cache bytes, process peak RSS, and macOS current/lifetime "
                "physical footprint. This remains deliberately independent of "
                "mx.reset_peak_memory() (InferenceEngine.generate_with_stats calls it before "
                "every request for its own per-request GenerationStats.peak_memory_bytes, which "
                "would otherwise make a bare read of mx.get_peak_memory() alone understate the "
                "process's true historical peak)"
            ),
        )
