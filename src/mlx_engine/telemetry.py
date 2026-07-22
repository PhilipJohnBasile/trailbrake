"""Native memory telemetry: MLX allocator counters, process RSS, and KV-pool
byte accounting folded into one snapshot dict.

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

import resource
import sys
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable


@dataclass(frozen=True, slots=True)
class MlxMemoryStats:
    active_bytes: int | None
    peak_bytes: int | None
    cache_bytes: int | None
    source: str | None


@dataclass(frozen=True, slots=True)
class ProcessMemoryStats:
    peak_rss_bytes: int | None
    source: str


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

        return MlxMemoryStats(
            active_bytes=mx.get_active_memory(),
            peak_bytes=mx.get_peak_memory(),
            cache_bytes=mx.get_cache_memory(),
            source="mlx.core.get_active_memory/get_peak_memory/get_cache_memory",
        )
    except ImportError:
        return MlxMemoryStats(active_bytes=None, peak_bytes=None, cache_bytes=None, source=None)


def _process_memory_stats() -> ProcessMemoryStats:
    # stdlib `resource`, not psutil: this project has no psutil dependency
    # (pyproject.toml) and none is added here. `resource` has no "current
    # RSS" accessor -- only `ru_maxrss`, the process's own peak resident-set
    # size since it started -- reported honestly below as a peak, not
    # mislabeled as a live reading. The bench harness's separate `ps -o rss=`
    # poll (bench/util.py's read_rss_bytes) already covers current RSS from
    # outside the process, so this is additive, not a replacement.
    source = "resource.getrusage(RUSAGE_SELF).ru_maxrss"
    try:
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (OSError, ValueError):
        return ProcessMemoryStats(peak_rss_bytes=None, source=source)
    # macOS (this engine's only supported platform -- hardware.py requires
    # Darwin) reports ru_maxrss in bytes. Linux reports KiB; scaled here only
    # so this module does not silently misreport by 1024x if it is ever
    # imported under a non-macOS test runner.
    if sys.platform != "darwin":
        peak_rss *= 1024
    return ProcessMemoryStats(peak_rss_bytes=peak_rss, source=source)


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
        candidates = (mlx_stats.active_bytes, mlx_stats.peak_bytes, process_stats.peak_rss_bytes)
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
                "active/peak bytes and process peak RSS -- deliberately independent of "
                "mx.reset_peak_memory() (InferenceEngine.generate_with_stats calls it before "
                "every request for its own per-request GenerationStats.peak_memory_bytes, which "
                "would otherwise make a bare read of mx.get_peak_memory() alone understate the "
                "process's true historical peak)"
            ),
        )
