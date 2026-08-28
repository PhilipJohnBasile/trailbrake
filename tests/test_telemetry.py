from __future__ import annotations

import unittest
from types import SimpleNamespace

from mlx_engine.cli import _memory_summary
from mlx_engine.telemetry import (
    MemoryTelemetry,
    MlxMemoryStats,
    ProcessMemoryStats,
    _kv_pool_stats,
    _mlx_memory_stats,
    _process_memory_stats,
)


class CliMemorySummaryTests(unittest.TestCase):
    def test_reports_current_and_lifetime_process_footprint_separately(self):
        summary = _memory_summary(
            [
                {
                    "mlx_active_plus_cache_bytes": 400,
                    "process_phys_footprint_bytes": 500,
                    "process_lifetime_max_phys_footprint_bytes": 900,
                },
                {
                    "mlx_active_plus_cache_bytes": 600,
                    "process_phys_footprint_bytes": 450,
                    "process_lifetime_max_phys_footprint_bytes": 900,
                },
            ]
        )

        self.assertEqual(summary["max_mlx_active_plus_cache_bytes"], 600)
        self.assertEqual(summary["max_process_phys_footprint_bytes"], 500)
        self.assertEqual(summary["max_process_lifetime_max_phys_footprint_bytes"], 900)


class KvPoolStatsTests(unittest.TestCase):
    def test_none_reports_an_empty_pool(self):
        stats = _kv_pool_stats(None)
        self.assertEqual(stats.entries, 0)
        self.assertEqual(stats.allocated_bytes, 0)
        self.assertIsNone(stats.source)

    def test_sums_nbytes_across_entries_and_names_the_source(self):
        entries = [
            SimpleNamespace(nbytes=1024),
            SimpleNamespace(nbytes=2048),
            SimpleNamespace(nbytes=0),
        ]
        stats = _kv_pool_stats(entries)
        self.assertEqual(stats.entries, 3)
        self.assertEqual(stats.allocated_bytes, 3072)
        self.assertIn("KVCache.nbytes", stats.source)

    def test_entries_without_an_integer_nbytes_are_counted_but_not_sized(self):
        # A pool entry missing/mis-typed `.nbytes` must not crash accounting
        # for the rest of the pool -- it is simply excluded from the byte sum.
        entries = [SimpleNamespace(nbytes=512), SimpleNamespace(), SimpleNamespace(nbytes="bogus")]
        stats = _kv_pool_stats(entries)
        self.assertEqual(stats.entries, 3)
        self.assertEqual(stats.allocated_bytes, 512)
        self.assertIn("KVCache.nbytes", stats.source)

    def test_empty_iterable_has_no_source(self):
        stats = _kv_pool_stats([])
        self.assertEqual(stats.entries, 0)
        self.assertEqual(stats.allocated_bytes, 0)
        self.assertIsNone(stats.source)


class DefaultReaderTests(unittest.TestCase):
    """The real (non-injected) readers, exercised the same way
    tests/test_mlx_smoke.py exercises real-but-tiny MLX calls: asserting
    type/shape invariants rather than exact machine-dependent numbers."""

    def test_mlx_memory_stats_reads_the_installed_mlx_allocator_counters(self):
        stats = _mlx_memory_stats()
        for value in (stats.active_bytes, stats.peak_bytes, stats.cache_bytes):
            self.assertIsInstance(value, int)
            self.assertGreaterEqual(value, 0)
        self.assertIsInstance(stats.active_plus_cache_bytes, int)
        self.assertGreaterEqual(stats.active_plus_cache_bytes, 0)
        self.assertEqual(
            stats.active_plus_cache_bytes,
            stats.active_bytes + stats.cache_bytes,
        )
        self.assertIn("get_active_memory", stats.source)
        self.assertIn("get_peak_memory", stats.source)
        self.assertIn("get_cache_memory", stats.source)

    def test_process_memory_stats_reads_a_positive_peak_rss(self):
        stats = _process_memory_stats()
        self.assertIsInstance(stats.peak_rss_bytes, int)
        self.assertGreater(stats.peak_rss_bytes, 0)
        self.assertIn("resource.getrusage(RUSAGE_SELF).ru_maxrss", stats.source)
        self.assertIsInstance(stats.phys_footprint_bytes, int)
        self.assertGreater(stats.phys_footprint_bytes, 0)
        self.assertIsInstance(stats.lifetime_max_phys_footprint_bytes, int)
        self.assertGreaterEqual(
            stats.lifetime_max_phys_footprint_bytes,
            stats.phys_footprint_bytes,
        )


class MemoryTelemetrySnapshotTests(unittest.TestCase):
    def test_snapshot_wires_pool_stats_from_cache_entries(self):
        telemetry = MemoryTelemetry()
        snapshot = telemetry.snapshot([SimpleNamespace(nbytes=4096)])
        self.assertEqual(snapshot.kv_pool.entries, 1)
        self.assertEqual(snapshot.kv_pool.allocated_bytes, 4096)

    def test_snapshot_defaults_to_an_empty_pool_when_no_cache_is_passed(self):
        telemetry = MemoryTelemetry()
        snapshot = telemetry.snapshot()
        self.assertEqual(snapshot.kv_pool.entries, 0)
        self.assertEqual(snapshot.kv_pool.allocated_bytes, 0)

    def test_high_water_is_monotonic_even_when_a_later_reading_is_lower(self):
        readings = [
            MlxMemoryStats(active_bytes=100, peak_bytes=150, cache_bytes=10, source="fake"),
            MlxMemoryStats(active_bytes=10, peak_bytes=20, cache_bytes=5, source="fake"),
            MlxMemoryStats(active_bytes=500, peak_bytes=500, cache_bytes=5, source="fake"),
            MlxMemoryStats(active_bytes=1, peak_bytes=1, cache_bytes=0, source="fake"),
        ]
        telemetry = MemoryTelemetry(
            mlx_reader=lambda: readings.pop(0),
            process_reader=lambda: ProcessMemoryStats(peak_rss_bytes=0, source="fake"),
        )

        observed_high_water = [telemetry.snapshot().high_water_bytes for _ in range(4)]

        self.assertEqual(observed_high_water, [150, 150, 505, 505])

    def test_high_water_also_tracks_process_peak_rss(self):
        rss_readings = [1_000, 5_000, 2_000]
        zero_mlx_stats = MlxMemoryStats(active_bytes=0, peak_bytes=0, cache_bytes=0, source="fake")
        telemetry = MemoryTelemetry(
            mlx_reader=lambda: zero_mlx_stats,
            process_reader=lambda: ProcessMemoryStats(
                peak_rss_bytes=rss_readings.pop(0), source="fake"
            ),
        )

        observed_high_water = [telemetry.snapshot().high_water_bytes for _ in range(3)]

        self.assertEqual(observed_high_water, [1_000, 5_000, 5_000])

    def test_high_water_includes_mlx_active_plus_cache(self):
        telemetry = MemoryTelemetry(
            mlx_reader=lambda: MlxMemoryStats(
                active_bytes=400,
                peak_bytes=450,
                cache_bytes=700,
                active_plus_cache_bytes=1_100,
                source="fake",
            ),
            process_reader=lambda: ProcessMemoryStats(peak_rss_bytes=0, source="fake"),
        )

        self.assertEqual(telemetry.snapshot().high_water_bytes, 1_100)

    def test_high_water_includes_process_physical_footprint(self):
        telemetry = MemoryTelemetry(
            mlx_reader=lambda: MlxMemoryStats(
                active_bytes=0, peak_bytes=0, cache_bytes=0, source="fake"
            ),
            process_reader=lambda: ProcessMemoryStats(
                peak_rss_bytes=100,
                source="fake",
                phys_footprint_bytes=2_000,
                lifetime_max_phys_footprint_bytes=3_000,
            ),
        )

        self.assertEqual(telemetry.snapshot().high_water_bytes, 3_000)

    def test_two_independent_instances_do_not_share_high_water_state(self):
        first = MemoryTelemetry(
            mlx_reader=lambda: MlxMemoryStats(
                active_bytes=999, peak_bytes=999, cache_bytes=0, source="f"
            ),
            process_reader=lambda: ProcessMemoryStats(peak_rss_bytes=0, source="f"),
        )
        second = MemoryTelemetry(
            mlx_reader=lambda: MlxMemoryStats(
                active_bytes=1, peak_bytes=1, cache_bytes=0, source="f"
            ),
            process_reader=lambda: ProcessMemoryStats(peak_rss_bytes=0, source="f"),
        )

        self.assertEqual(first.snapshot().high_water_bytes, 999)
        self.assertEqual(second.snapshot().high_water_bytes, 1)

    def test_to_dict_is_json_shaped(self):
        telemetry = MemoryTelemetry()
        payload = telemetry.snapshot([SimpleNamespace(nbytes=8)]).to_dict()
        self.assertEqual(
            set(payload.keys()),
            {"mlx", "process", "kv_pool", "high_water_bytes", "high_water_source"},
        )
        self.assertEqual(
            set(payload["mlx"].keys()),
            {
                "active_bytes",
                "peak_bytes",
                "cache_bytes",
                "source",
                "active_plus_cache_bytes",
            },
        )
        self.assertEqual(
            set(payload["process"].keys()),
            {
                "peak_rss_bytes",
                "source",
                "phys_footprint_bytes",
                "lifetime_max_phys_footprint_bytes",
            },
        )
        self.assertEqual(set(payload["kv_pool"].keys()), {"entries", "allocated_bytes", "source"})


if __name__ == "__main__":
    unittest.main()
