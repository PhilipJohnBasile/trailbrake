"""Unit tests for bench/contenders/trailbrake.py's TrailbrakeAdapter.read_memory,
run against a mocked HTTP layer -- no subprocess server, no model, no network.

`bench.util.get_json` and `bench.util.read_rss_bytes` are monkeypatched so
this exercises only the new GET /v1/telemetry/memory wiring (added alongside
src/mlx_engine/telemetry.py) and its graceful fallback for servers that
predate it, matching the "extend the SimpleNamespace stub pattern" approach
already used in tests/test_server.py.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from bench.contenders import trailbrake
from bench.contenders.base import ServerInstance


def _instance() -> ServerInstance:
    # `managed` only needs a `.pid` for the base class's `util.read_rss_bytes`
    # call, which is itself mocked below -- a SimpleNamespace stub is enough,
    # matching test_server.py's own stub-engine convention.
    return ServerInstance(
        adapter_name="trailbrake",
        managed=SimpleNamespace(pid=12345),
        base_url="http://127.0.0.1:54321",
        model_field="default",
        mode="cold",
        server_start_s=0.1,
        baseline_rss_bytes=1_000_000,
    )


class TrailbrakeReadMemoryTests(unittest.TestCase):
    def test_populates_native_fields_when_the_telemetry_endpoint_answers(self):
        adapter = trailbrake.TrailbrakeAdapter()
        payload = {
            "object": "telemetry.memory",
            "engine_version": "0.2.2",
            "mlx": {
                "active_bytes": 111,
                "peak_bytes": 222,
                "cache_bytes": 33,
                "active_plus_cache_bytes": 144,
                "source": "mlx.core.get_active_memory/get_peak_memory/get_cache_memory",
            },
            "process": {
                "peak_rss_bytes": 999,
                "phys_footprint_bytes": 888,
                "lifetime_max_phys_footprint_bytes": 999,
                "source": (
                    "resource.getrusage(RUSAGE_SELF).ru_maxrss + "
                    "proc_pid_rusage(RUSAGE_INFO_V4).phys_footprint"
                ),
            },
            "kv_pool": {"entries": 2, "allocated_bytes": 4096, "source": "KVCache.nbytes (...)"},
            "high_water_bytes": 999,
            "high_water_source": "monotonic max (...)",
        }
        with (
            mock.patch.object(trailbrake.util, "get_json", return_value=(200, payload, None)),
            mock.patch.object(trailbrake.util, "read_rss_bytes", return_value=2_000_000),
        ):
            reading = adapter.read_memory(_instance())

        self.assertEqual(reading.native_active_bytes, 111)
        self.assertEqual(reading.native_peak_bytes, 999)
        self.assertIn("telemetry high_water_bytes", reading.native_source)
        self.assertIn("mlx.core.get_active_memory", reading.native_source)
        # The OS-RSS reading (from the always-run base-class path) is
        # untouched by the new native fields being populated.
        self.assertEqual(reading.os_rss_bytes, 2_000_000)
        self.assertEqual(reading.os_rss_delta_bytes, 1_000_000)

    def test_uses_legacy_mlx_peak_when_high_water_is_absent(self):
        adapter = trailbrake.TrailbrakeAdapter()
        payload = {
            "mlx": {
                "active_bytes": 111,
                "peak_bytes": 222,
                "cache_bytes": 33,
                "source": "legacy mlx counters",
            }
        }
        with (
            mock.patch.object(trailbrake.util, "get_json", return_value=(200, payload, None)),
            mock.patch.object(trailbrake.util, "read_rss_bytes", return_value=2_000_000),
        ):
            reading = adapter.read_memory(_instance())

        self.assertEqual(reading.native_peak_bytes, 222)
        self.assertIn("legacy mlx counters", reading.native_source)

    def test_falls_back_gracefully_when_the_server_predates_the_endpoint(self):
        adapter = trailbrake.TrailbrakeAdapter()
        with (
            mock.patch.object(trailbrake.util, "get_json", return_value=(404, None, "Not found")),
            mock.patch.object(trailbrake.util, "read_rss_bytes", return_value=2_000_000),
        ):
            reading = adapter.read_memory(_instance())

        self.assertIsNone(reading.native_active_bytes)
        self.assertIsNone(reading.native_peak_bytes)
        self.assertIsNone(reading.native_source)
        # The OS-RSS fallback the harness relied on before this patch (and
        # still relies on for any pre-0.2.2 server) keeps working unchanged.
        self.assertEqual(reading.os_rss_bytes, 2_000_000)
        self.assertEqual(reading.os_rss_delta_bytes, 1_000_000)

    def test_falls_back_when_the_endpoint_answers_but_the_shape_is_unexpected(self):
        adapter = trailbrake.TrailbrakeAdapter()
        malformed_payloads = [
            {"object": "telemetry.memory"},  # missing "mlx" entirely
            {"mlx": "not-a-dict"},
            {"mlx": {"active_bytes": "not-an-int", "peak_bytes": 1, "source": "x"}},
        ]
        for payload in malformed_payloads:
            with self.subTest(payload=payload):
                get_json_patch = mock.patch.object(
                    trailbrake.util, "get_json", return_value=(200, payload, None)
                )
                read_rss_patch = mock.patch.object(
                    trailbrake.util, "read_rss_bytes", return_value=2_000_000
                )
                with get_json_patch, read_rss_patch:
                    reading = adapter.read_memory(_instance())
                self.assertIsNone(reading.native_active_bytes)
                self.assertIsNone(reading.native_peak_bytes)
                self.assertIsNone(reading.native_source)


if __name__ == "__main__":
    unittest.main()
