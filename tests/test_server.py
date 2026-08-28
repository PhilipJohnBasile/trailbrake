from __future__ import annotations

import http.client
import json
import math
import os
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from mlx_engine.server import _load_chat_template, _render_qwen3_chat, make_handler


_MISSING = object()


def _find_local_snapshot(repo_id: str) -> "Path | None":
    """Locate a model's snapshot directory in the local Hugging Face hub
    cache, if one is present -- used only by ChatTemplateRealTokenizerTests
    below to load a real checkpoint's tokenizer_config.json (a small JSON
    file; no tokenizer.json, no weights, no MLX/GPU involved) so that class
    can be skipped cleanly on a machine that hasn't downloaded the model,
    rather than failing.
    """
    cache_override = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if cache_override:
        cache_dir = Path(cache_override).expanduser()
    else:
        hf_home = os.environ.get("HF_HOME")
        home = Path(hf_home).expanduser() if hf_home else Path("~/.cache/huggingface").expanduser()
        cache_dir = home / "hub"
    snapshots_dir = cache_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    for candidate in sorted(snapshots_dir.iterdir()):
        if (candidate / "tokenizer_config.json").is_file():
            return candidate
    return None


_QWEN3_32B_SNAPSHOT = _find_local_snapshot("mlx-community/Qwen3-32B-4bit")


class _FakeEngine:
    """Small behavioral stand-in for InferenceEngine used by the HTTP tests."""

    def __init__(self) -> None:
        self.model_config = SimpleNamespace(model_path=Path("/models/test-qwen3"))
        self.hardware = SimpleNamespace(chip_name="Apple M5 Max")
        self.engine_config = SimpleNamespace(enable_prompt_cache=True)
        self.response_text = "fake response"
        self.prompt_tokens = 7
        self.generated_tokens = 3
        self.finish_reason = "length"
        self.prompt_cache_hit = False
        self._last_prompt_cache_hit = False
        # Additive telemetry (multi-slot prompt cache -- see engine.py's
        # InferenceEngine._prefill / _PromptCacheSlot): how many prompt
        # tokens were served from cache. 0 by default (matching a fresh
        # engine's first request); tests that want to exercise a hit set it
        # directly, same convention as prompt_cache_hit above.
        self.matched_prefix_tokens = 0
        self._last_matched_prefix_tokens = 0
        # Additive telemetry (the external reviewer D+A control-plane push) -- see
        # GenerationStats.draft_acceptance_rate / server.py's usage-dict and
        # X-trailbrake-* header wiring. draft_acceptance_rate defaults to None
        # (matching a non-speculative InferenceEngine, which never sets it);
        # tests that want to exercise the drafter-active case set it directly.
        self.decode_tokens_per_second = 12.5
        self.time_to_first_token_seconds = 0.01
        self.draft_acceptance_rate = None
        self._last_draft_acceptance_rate = None
        # Minimal stand-in for InferenceEngine.cache_entries: a list of
        # per-layer KV pool entries, each exposing the same `.nbytes`
        # property mlx_engine.models.qwen3.KVCache already has.
        self.cache_entries = [SimpleNamespace(nbytes=1024), SimpleNamespace(nbytes=2048)]
        self.stream_chunks = [("fake", 101), (" response", 102)]
        self.calls: list[tuple[str, str, dict]] = []
        self._last_prompt_tokens = 0
        self._last_finish_reason = "length"
        self.generation_delay_seconds = 0.0
        self.active_generations = 0
        self.max_active_generations = 0
        self.activity_lock = threading.Lock()

    @staticmethod
    def _validate_generation_args(generation_args: dict) -> None:
        max_tokens = generation_args["max_tokens"]
        min_tokens = generation_args["min_tokens"]
        temperature = generation_args["temperature"]
        top_p = generation_args["top_p"]
        if max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        if min_tokens < 0 or min_tokens > max_tokens:
            raise ValueError("min_tokens must be between 0 and max_tokens")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be finite and in the interval (0, 1]")

    def generate_with_stats(self, prompt: str, **generation_args):
        self._validate_generation_args(generation_args)
        with self.activity_lock:
            self.active_generations += 1
            self.max_active_generations = max(self.max_active_generations, self.active_generations)
        try:
            time.sleep(self.generation_delay_seconds)
            self.calls.append(("generate", prompt, generation_args))
            stats = SimpleNamespace(
                prompt_tokens=self.prompt_tokens,
                generated_tokens=self.generated_tokens,
                finish_reason=self.finish_reason,
                prompt_cache_hit=self.prompt_cache_hit,
                decode_tokens_per_second=self.decode_tokens_per_second,
                time_to_first_token_seconds=self.time_to_first_token_seconds,
                matched_prefix_tokens=self.matched_prefix_tokens,
                draft_acceptance_rate=self.draft_acceptance_rate,
            )
            return self.response_text, stats
        finally:
            with self.activity_lock:
                self.active_generations -= 1

    def stream_generate(self, prompt: str, **generation_args):
        # This intentionally remains a generator, like the production method. Validation
        # therefore happens on first iteration and catches handlers that commit a 200 too soon.
        self._validate_generation_args(generation_args)
        self.calls.append(("stream", prompt, generation_args))
        self._last_prompt_tokens = self.prompt_tokens
        self._last_prompt_cache_hit = self.prompt_cache_hit
        self._last_matched_prefix_tokens = self.matched_prefix_tokens
        for chunk in self.stream_chunks:
            yield chunk
        self._last_finish_reason = self.finish_reason
        self._last_draft_acceptance_rate = self.draft_acceptance_rate


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        # A malformed streaming response is asserted through the client result, without also
        # printing the request-handler traceback into the test runner's stderr.
        return


class _HandlerHTTPTestCase(unittest.TestCase):
    """Shared HTTP-client scaffolding for a test case that spins up
    `make_handler(some_engine)` on a loopback socket. Subclasses provide
    their own `setUp`/`tearDown` (they construct different fake engines --
    see ServerTests vs. ToolCallResponseTests below, the latter needing a
    fake model_path with an actual tool-capable chat_template on disk,
    which ServerTests' plain `_FakeEngine()` deliberately does not have).
    """

    @property
    def port(self) -> int:
        return self.server.server_address[1]

    def request(
        self,
        method: str,
        path: str,
        payload=_MISSING,
        *,
        raw_body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        if payload is not _MISSING and raw_body is not None:
            raise AssertionError("pass payload or raw_body, not both")
        request_headers = dict(headers or {})
        body = raw_body
        if payload is not _MISSING:
            body = json.dumps(payload).encode("utf-8")
            request_headers.setdefault("Content-Type", "application/json")
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            connection.request(method, path, body=body, headers=request_headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def json_request(self, method: str, path: str, payload=_MISSING):
        status, headers, body = self.request(method, path, payload)
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(int(headers["Content-Length"]), len(body))
        return status, json.loads(body)

    def assert_error(
        self,
        status: int,
        body: dict,
        *,
        expected_status: int,
        error_type: str = "invalid_request_error",
        message: str | None = None,
    ) -> None:
        self.assertEqual(status, expected_status)
        self.assertEqual(body["error"]["type"], error_type)
        self.assertIsInstance(body["error"]["message"], str)
        if message is not None:
            self.assertIn(message, body["error"]["message"])

    def assert_unsupported_field_error(
        self,
        status: int,
        body: dict,
        expected_param: str,
        *,
        message: str,
    ) -> None:
        self.assert_error(status, body, expected_status=400, error_type="invalid_request_error")
        self.assertEqual(body["error"]["code"], "unsupported_option")
        self.assertEqual(body["error"]["param"], expected_param)
        self.assertIn(message, body["error"]["message"])

    @staticmethod
    def parse_sse(body: bytes) -> tuple[list[dict], bool]:
        text = body.decode("utf-8")
        blocks = [block for block in text.split("\n\n") if block]
        events: list[dict] = []
        done = False
        for block in blocks:
            if not block.startswith("data: "):
                raise AssertionError(f"invalid SSE block: {block!r}")
            data = block.removeprefix("data: ")
            if data == "[DONE]":
                done = True
            else:
                events.append(json.loads(data))
        return events, done


class ServerTests(_HandlerHTTPTestCase):
    def setUp(self) -> None:
        self.engine = _FakeEngine()
        self.server = _QuietThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.engine))
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_health_and_models_describe_the_fake_engine(self):
        status, health = self.json_request("GET", "/health?probe=1")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["chip"], "Apple M5 Max")
        self.assertTrue(health["prompt_cache"])
        self.assertRegex(health["version"], r"^\d+\.\d+\.\d+")

        status, models = self.json_request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(models["object"], "list")
        self.assertEqual(models["engine_version"], health["version"])
        self.assertEqual(
            models["data"],
            [
                {
                    "id": "test-qwen3",
                    "object": "model",
                    "owned_by": "local",
                    "format": "safetensors",
                }
            ],
        )

    def test_capabilities_endpoint_reports_supported_params_features_limits(self):
        status, capabilities = self.json_request("GET", "/v1/capabilities")
        self.assertEqual(status, 200)
        self.assertEqual(
            capabilities["endpoints"],
            {
                "/v1/completions": {
                    "supported_params": [
                        "model",
                        "prompt",
                        "max_tokens",
                        "min_tokens",
                        "temperature",
                        "top_p",
                        "stream",
                        "stop",
                        "n",
                        "stream_options.include_usage",
                    ]
                },
                "/v1/chat/completions": {
                    "supported_params": [
                        "model",
                        "messages",
                        "max_tokens",
                        "min_tokens",
                        "temperature",
                        "top_p",
                        "stream",
                        "stop",
                        "n",
                        "stream_options.include_usage",
                        "tools",
                        "tool_choice",
                    ]
                },
            },
        )
        self.assertEqual(
            capabilities["features"],
            {
                "tools": False,
                "streaming": True,
                "prompt_cache": True,
                "speculative": False,
            },
        )
        self.assertEqual(
            capabilities["limits"],
            {"context_length": 32768, "concurrency": 1},
        )
        self.assertEqual(capabilities["cert_metadata"], {})

    def _assert_memory_snapshot_shape(self, memory: dict) -> None:
        self.assertEqual(
            memory["kv_pool"],
            {
                "entries": 2,
                "allocated_bytes": 3072,
                "source": (
                    "KVCache.nbytes (mlx_engine.models.qwen3): sum of per-layer allocated "
                    "keys+values array bytes"
                ),
            },
        )
        mlx_stats = memory["mlx"]
        for key in ("active_bytes", "peak_bytes", "cache_bytes", "active_plus_cache_bytes"):
            self.assertIsInstance(mlx_stats[key], int)
            self.assertGreaterEqual(mlx_stats[key], 0)
        self.assertEqual(
            mlx_stats["active_plus_cache_bytes"],
            mlx_stats["active_bytes"] + mlx_stats["cache_bytes"],
        )
        self.assertIn("get_active_memory", mlx_stats["source"])
        process_stats = memory["process"]
        self.assertIsInstance(process_stats["peak_rss_bytes"], int)
        self.assertGreater(process_stats["peak_rss_bytes"], 0)
        self.assertIsInstance(process_stats["phys_footprint_bytes"], int)
        self.assertGreater(process_stats["phys_footprint_bytes"], 0)
        self.assertIsInstance(process_stats["lifetime_max_phys_footprint_bytes"], int)
        self.assertGreaterEqual(
            process_stats["lifetime_max_phys_footprint_bytes"],
            process_stats["phys_footprint_bytes"],
        )
        self.assertIn("resource.getrusage(RUSAGE_SELF).ru_maxrss", process_stats["source"])
        self.assertIn("proc_pid_rusage", process_stats["source"])
        self.assertIsInstance(memory["high_water_bytes"], int)
        self.assertGreater(memory["high_water_bytes"], 0)
        self.assertIsInstance(memory["high_water_source"], str)

    def test_telemetry_memory_endpoint_reports_mlx_process_and_pool_stats(self):
        status, body = self.json_request("GET", "/v1/telemetry/memory")
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "telemetry.memory")
        self.assertRegex(body["engine_version"], r"^\d+\.\d+\.\d+")
        self._assert_memory_snapshot_shape(body)

    def test_telemetry_memory_high_water_is_monotonic_across_requests(self):
        _, first = self.json_request("GET", "/v1/telemetry/memory")
        _, second = self.json_request("GET", "/v1/telemetry/memory")
        self.assertGreaterEqual(second["high_water_bytes"], first["high_water_bytes"])

    def test_models_endpoint_folds_in_memory_telemetry_additively(self):
        status, models = self.json_request("GET", "/v1/models")
        self.assertEqual(status, 200)
        # The original shape (object/engine_version/data) is unchanged --
        # "memory" is purely additive, so it must not disturb any of it.
        self.assertEqual(models["object"], "list")
        self.assertEqual(
            models["data"],
            [{"id": "test-qwen3", "object": "model", "owned_by": "local", "format": "safetensors"}],
        )
        self._assert_memory_snapshot_shape(models["memory"])

    def test_idle_keep_alive_client_does_not_block_another_client(self):
        first = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1)
        second = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1)
        try:
            first.request("GET", "/health")
            first_response = first.getresponse()
            self.assertEqual(first_response.status, 200)
            first_response.read()

            # Keep the first HTTP/1.1 socket open and idle. A second client
            # must still be accepted rather than waiting for that socket.
            second.request("GET", "/health")
            second_response = second.getresponse()
            self.assertEqual(second_response.status, 200)
            second_response.read()
        finally:
            first.close()
            second.close()

    def test_threaded_connections_still_serialize_generation(self):
        self.engine.generation_delay_seconds = 0.05
        barrier = threading.Barrier(3)
        results: list[int] = []
        errors: list[BaseException] = []

        def generate() -> None:
            try:
                barrier.wait(timeout=1)
                status, _, _ = self.request(
                    "POST",
                    "/v1/completions",
                    {"prompt": "concurrent", "max_tokens": 1},
                )
                results.append(status)
            except BaseException as error:  # pragma: no cover - surfaced below
                errors.append(error)

        workers = [threading.Thread(target=generate) for _ in range(2)]
        for worker in workers:
            worker.start()
        barrier.wait(timeout=1)
        for worker in workers:
            worker.join(timeout=2)

        self.assertEqual(errors, [])
        self.assertEqual(sorted(results), [200, 200])
        self.assertEqual(self.engine.max_active_generations, 1)

    def test_unread_error_and_get_bodies_close_without_poisoning_next_request(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1)
        try:
            connection.request(
                "POST",
                "/v1/missing",
                body=b"{}",
                headers={"Content-Type": "application/json"},
            )
            missing = connection.getresponse()
            self.assertEqual(missing.status, 404)
            self.assertEqual(missing.getheader("Connection"), "close")
            missing.read()

            # http.client reconnects after the advertised close. The unread
            # JSON bytes must never become a malformed "{}GET" method.
            connection.request("GET", "/health")
            health = connection.getresponse()
            self.assertEqual(health.status, 200)
            health.read()

            connection.request("GET", "/health", body=b"unexpected")
            get_with_body = connection.getresponse()
            self.assertEqual(get_with_body.status, 200)
            self.assertEqual(get_with_body.getheader("Connection"), "close")
            get_with_body.read()

            connection.request("GET", "/health")
            final_health = connection.getresponse()
            self.assertEqual(final_health.status, 200)
            final_health.read()
        finally:
            connection.close()

    def test_non_stream_completion_reports_usage_and_finish_reason(self):
        self.engine.response_text = "completed text"
        self.engine.prompt_tokens = 4
        self.engine.generated_tokens = 2
        self.engine.finish_reason = "stop"
        payload = {
            "model": "test-qwen3",
            "prompt": "Complete me",
            "max_tokens": 12,
            "min_tokens": 2,
            "temperature": 0.25,
            "top_p": 0.9,
        }

        status, headers, raw_body = self.request("POST", "/v1/completions", payload)
        body = json.loads(raw_body)

        self.assertEqual(status, 200)
        self.assertRegex(body["id"], r"^cmpl-[0-9a-f]{32}$")
        self.assertEqual(body["object"], "text_completion")
        self.assertIsInstance(body["created"], int)
        self.assertEqual(body["model"], "test-qwen3")
        self.assertEqual(
            body["choices"],
            [{"index": 0, "text": "completed text", "finish_reason": "stop"}],
        )
        self.assertEqual(
            body["usage"],
            {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
                "prompt_cache_hit": False,
                "decode_tokens_per_second": 12.5,
                "time_to_first_token_seconds": 0.01,
                "prompt_cached_tokens": 0,
                "draft_acceptance_rate": None,
            },
        )
        # The same telemetry also reaches a proxy as
        # response headers -- see server.py's _telemetry_response_headers.
        # draft_acceptance_rate is None here (no drafter active this
        # request), so its header must be omitted entirely, not sent empty.
        self.assertEqual(headers["X-trailbrake-Decode-Tokens-Per-Second"], "12.5000")
        self.assertEqual(headers["X-trailbrake-Ttft-Seconds"], "0.010000")
        self.assertNotIn("X-trailbrake-Draft-Acceptance-Rate", headers)
        self.assertEqual(
            self.engine.calls,
            [
                (
                    "generate",
                    "Complete me",
                    {
                        "max_tokens": 12,
                        "min_tokens": 2,
                        "temperature": 0.25,
                        "top_p": 0.9,
                    },
                )
            ],
        )

    def test_non_stream_completion_surfaces_draft_acceptance_rate_when_active(self):
        self.engine.draft_acceptance_rate = 0.733
        status, headers, raw_body = self.request(
            "POST", "/v1/completions", {"prompt": "hello", "max_tokens": 1}
        )
        body = json.loads(raw_body)
        self.assertEqual(status, 200)
        self.assertEqual(body["usage"]["draft_acceptance_rate"], 0.733)
        self.assertEqual(headers["X-trailbrake-Draft-Acceptance-Rate"], "0.7330")

    def test_non_stream_chat_renders_qwen_prompt_and_response_shape(self):
        self.engine.response_text = "Hello!"
        self.engine.prompt_tokens = 11
        self.engine.generated_tokens = 1
        self.engine.finish_reason = "length"
        messages = [
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": "Say hello."},
        ]

        status, body = self.json_request(
            "POST",
            "/v1/chat/completions",
            {"model": "default", "messages": messages, "max_tokens": 1},
        )

        self.assertEqual(status, 200)
        self.assertRegex(body["id"], r"^chatcmpl-[0-9a-f]{32}$")
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["model"], "test-qwen3")
        self.assertEqual(
            body["choices"],
            [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "length",
                }
            ],
        )
        self.assertEqual(
            body["usage"],
            {
                "prompt_tokens": 11,
                "completion_tokens": 1,
                "total_tokens": 12,
                "prompt_cache_hit": False,
                "decode_tokens_per_second": 12.5,
                "time_to_first_token_seconds": 0.01,
                "prompt_cached_tokens": 0,
                "draft_acceptance_rate": None,
            },
        )
        self.assertEqual(
            self.engine.calls[0][1],
            "<|im_start|>system\nBe concise.<|im_end|>\n"
            "<|im_start|>user\nSay hello.<|im_end|>\n"
            "<|im_start|>assistant\n",
        )

    def test_completion_stream_is_chunked_sse_with_final_and_usage_events(self):
        self.engine.stream_chunks = [("one", 1), ("", 2), (" two", 3)]
        self.engine.prompt_tokens = 5
        self.engine.finish_reason = "stop"

        status, headers, raw_body = self.request(
            "POST",
            "/v1/completions",
            {
                "prompt": "count",
                "stream": True,
                "max_tokens": 3,
                "stream_options": {"include_usage": True},
            },
        )

        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "text/event-stream; charset=utf-8")
        self.assertEqual(headers["Cache-Control"], "no-cache")
        self.assertEqual(headers["Transfer-Encoding"], "chunked")
        self.assertNotIn("Content-Length", headers)
        events, done = self.parse_sse(raw_body)
        self.assertTrue(done)
        self.assertEqual(len(events), 4)
        request_ids = {event["id"] for event in events}
        self.assertEqual(len(request_ids), 1)
        self.assertRegex(request_ids.pop(), r"^cmpl-[0-9a-f]{32}$")
        self.assertTrue(all(event["object"] == "text_completion" for event in events))
        self.assertTrue(all(event["model"] == "test-qwen3" for event in events))
        self.assertEqual(
            [event["choices"] for event in events[:2]],
            [
                [{"index": 0, "text": "one", "finish_reason": None}],
                [{"index": 0, "text": " two", "finish_reason": None}],
            ],
        )
        self.assertEqual(
            events[2]["choices"],
            [{"index": 0, "text": "", "finish_reason": "stop"}],
        )
        self.assertEqual(events[3]["choices"], [])
        usage = events[3]["usage"]
        self.assertEqual(usage["prompt_tokens"], 5)
        self.assertEqual(usage["completion_tokens"], 3)
        self.assertEqual(usage["total_tokens"], 8)
        self.assertFalse(usage["prompt_cache_hit"])
        # decode_tokens_per_second/time_to_first_token_seconds are real
        # wall-clock measurements taken by the handler itself for a streamed
        # request (see server.py's _stream_completion) -- not fixed fake
        # values -- so only their type/sign is checked, not an exact number.
        self.assertIsInstance(usage["decode_tokens_per_second"], float)
        self.assertGreaterEqual(usage["decode_tokens_per_second"], 0.0)
        self.assertIsInstance(usage["time_to_first_token_seconds"], float)
        self.assertGreaterEqual(usage["time_to_first_token_seconds"], 0.0)
        self.assertIsNone(usage["draft_acceptance_rate"])
        # A streamed response's headers are sent before any token is
        # generated, so it can never carry the X-trailbrake-* telemetry headers
        # the non-stream path does (see server.py's
        # _telemetry_response_headers docstring) -- this is a deliberate
        # HTTP-semantics limitation, not an oversight, and this assertion
        # locks it in.
        self.assertNotIn("X-trailbrake-Decode-Tokens-Per-Second", headers)
        self.assertNotIn("X-trailbrake-Draft-Acceptance-Rate", headers)

    def test_completion_stream_surfaces_draft_acceptance_rate_when_active(self):
        self.engine.stream_chunks = [("one", 1), (" two", 2)]
        self.engine.draft_acceptance_rate = 0.733

        _, _, raw_body = self.request(
            "POST",
            "/v1/completions",
            {
                "prompt": "count",
                "stream": True,
                "max_tokens": 2,
                "stream_options": {"include_usage": True},
            },
        )
        events, _ = self.parse_sse(raw_body)
        self.assertEqual(events[-1]["usage"]["draft_acceptance_rate"], 0.733)

    def test_chat_stream_is_chunked_sse_with_delta_and_finish_reason(self):
        self.engine.stream_chunks = [("Hi", 1), ("!", 2)]
        self.engine.prompt_tokens = 9
        self.engine.finish_reason = "length"

        status, headers, raw_body = self.request(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
                "max_tokens": 2,
            },
        )

        self.assertEqual(status, 200)
        self.assertEqual(headers["Transfer-Encoding"], "chunked")
        events, done = self.parse_sse(raw_body)
        self.assertTrue(done)
        self.assertEqual(len(events), 3)
        self.assertTrue(all(event["object"] == "chat.completion.chunk" for event in events))
        self.assertRegex(events[0]["id"], r"^chatcmpl-[0-9a-f]{32}$")
        self.assertTrue(all(event["id"] == events[0]["id"] for event in events))
        self.assertEqual(
            [event["choices"] for event in events],
            [
                [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}],
                [{"index": 0, "delta": {"content": "!"}, "finish_reason": None}],
                [{"index": 0, "delta": {}, "finish_reason": "length"}],
            ],
        )
        self.assertTrue(all("usage" not in event for event in events))
        self.assertEqual(
            self.engine.calls[0][1],
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
        )

    def test_malformed_and_non_object_json_are_bad_requests(self):
        cases = [
            (b'{"prompt":', "Expecting value"),
            (b"\xff", "utf-8"),
            (b"[]", "must be an object"),
            (b"null", "must be an object"),
            (b'"prompt"', "must be an object"),
        ]
        for raw_body, message in cases:
            with self.subTest(raw_body=raw_body):
                status, headers, response_body = self.request(
                    "POST",
                    "/v1/completions",
                    raw_body=raw_body,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(headers["Content-Type"], "application/json")
                self.assert_error(
                    status,
                    json.loads(response_body),
                    expected_status=400,
                    message=message,
                )

    def test_empty_body_is_a_bad_request(self):
        status, body = self.json_request("POST", "/v1/completions")
        self.assert_error(status, body, expected_status=400, message="must not be empty")

    def test_unknown_model_and_paths_are_not_found(self):
        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {"model": "missing-model", "prompt": "hello"},
        )
        self.assert_error(
            status,
            body,
            expected_status=404,
            error_type="not_found",
            message="Unknown model",
        )
        self.assertEqual(self.engine.calls, [])

        for method, path in [
            ("GET", "/missing"),
            ("GET", "/v1/models/missing"),
            ("POST", "/v1/missing"),
        ]:
            with self.subTest(method=method, path=path):
                status, body = self.json_request(method, path, {})
                self.assert_error(
                    status,
                    body,
                    expected_status=404,
                    error_type="not_found",
                    message="Not found",
                )

    def test_invalid_sampling_and_token_limits_are_bad_requests(self):
        cases = [
            ({"max_tokens": -1}, "max_tokens must be non-negative"),
            ({"max_tokens": True}, "max_tokens must be an integer"),
            ({"max_tokens": 1.5}, "max_tokens must be an integer"),
            ({"min_tokens": -1}, "min_tokens must be between"),
            ({"max_tokens": 2, "min_tokens": 3}, "min_tokens must be between"),
            ({"temperature": -0.1}, "temperature must be finite and non-negative"),
            ({"temperature": "cold"}, "could not convert string to float"),
            ({"top_p": 0}, "top_p must be finite and in the interval"),
            ({"top_p": 1.1}, "top_p must be finite and in the interval"),
        ]
        for invalid, message in cases:
            with self.subTest(invalid=invalid):
                payload = {"prompt": "hello", **invalid}
                status, body = self.json_request("POST", "/v1/completions", payload)
                self.assert_error(status, body, expected_status=400, message=message)

    def test_streaming_invalid_sampling_is_rejected_before_sse_starts(self):
        for invalid in [
            {"max_tokens": -1},
            {"min_tokens": -1},
            {"top_p": 0},
            {"temperature": -0.1},
        ]:
            with self.subTest(invalid=invalid):
                status, headers, raw_body = self.request(
                    "POST",
                    "/v1/completions",
                    {"prompt": "hello", "stream": True, **invalid},
                )
                self.assertEqual(headers["Content-Type"], "application/json")
                body = json.loads(raw_body)
                self.assert_error(status, body, expected_status=400)

    def test_chat_message_validation_is_reported_as_bad_request(self):
        cases = [
            (None, "non-empty array"),
            ([], "non-empty array"),
            (["hello"], "messages[0] must be an object"),
            ([{"role": "unknown", "content": "hello"}], "role is not supported"),
            ([{"role": "user", "content": ["hello"]}], "content must be a string"),
        ]
        for messages, message in cases:
            with self.subTest(messages=messages):
                status, body = self.json_request(
                    "POST", "/v1/chat/completions", {"messages": messages}
                )
                self.assert_error(status, body, expected_status=400, message=message)

    def test_render_chat_supports_all_roles_and_maps_developer_to_system(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "developer", "content": "developer"},
            {"role": "user", "content": "user"},
            {"role": "assistant", "content": "assistant"},
            {"role": "tool", "content": "tool"},
        ]
        rendered = _render_qwen3_chat(messages)
        self.assertEqual(
            rendered,
            "<|im_start|>system\nsystem<|im_end|>\n"
            "<|im_start|>system\ndeveloper<|im_end|>\n"
            "<|im_start|>user\nuser<|im_end|>\n"
            "<|im_start|>assistant\nassistant<|im_end|>\n"
            "<|im_start|>tool\ntool<|im_end|>\n"
            "<|im_start|>assistant\n",
        )

    def test_render_chat_normalizes_null_content_on_assistant_tool_call_messages(self):
        # Locks in message NORMALIZATION alone (content=None -> "" whenever
        # tool_calls is present) independent of which template renders it --
        # see ChatTemplateRealTokenizerTests below for proof against the
        # ACTUAL checkpoint template, which is what originally caught this
        # (a raw TypeError, not a friendly jinja2.TemplateError, from
        # `'</think>' in message.content` when content is None).
        messages = [
            {"role": "user", "content": "weather in NYC?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "72F and sunny"},
        ]
        rendered = _render_qwen3_chat(messages)
        self.assertEqual(
            rendered,
            "<|im_start|>user\nweather in NYC?<|im_end|>\n"
            "<|im_start|>assistant\n<|im_end|>\n"
            "<|im_start|>tool\n72F and sunny<|im_end|>\n"
            "<|im_start|>assistant\n",
        )

    def test_chat_stream_without_tools_never_buffers_or_touches_finish_reason(self):
        # A literal "<tool_call>" substring with no `tools` in the request
        # (tools_enabled=False) must stream through as ordinary content --
        # the buffering path in _stream_completion is never engaged.
        self.engine.stream_chunks = [("<tool_call>", 1), ("not real", 2)]
        self.engine.finish_reason = "length"
        status, headers, raw_body = self.request(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 2},
        )
        self.assertEqual(status, 200)
        events, done = self.parse_sse(raw_body)
        self.assertTrue(done)
        self.assertEqual(
            [event["choices"][0]["delta"] for event in events],
            [{"content": "<tool_call>"}, {"content": "not real"}, {}],
        )
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "length")

    def test_chat_round_trip_with_tool_calls_and_tool_role_messages_returns_200(self):
        # A later turn in an agent loop replaying its own prior tool_calls
        # message (content: null) and a tool-role result must not 400.
        self.engine.response_text = "It's a nice day."
        messages = [
            {"role": "user", "content": "weather in NYC?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "72F and sunny"},
            {"role": "user", "content": "thanks, is that warm?"},
        ]
        status, body = self.json_request(
            "POST", "/v1/chat/completions", {"messages": messages, "max_tokens": 8}
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "It's a nice day.")
        prompt_sent = self.engine.calls[0][1]
        self.assertIn("<|im_start|>tool\n72F and sunny<|im_end|>\n", prompt_sent)
        self.assertIn("<|im_start|>assistant\n<|im_end|>\n", prompt_sent)

    def test_tool_choice_none_suppresses_tool_rendering_and_response_parsing(self):
        self.engine.response_text = "just a plain answer"
        status, body = self.json_request(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "weather in NYC?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": "none",
                "max_tokens": 8,
            },
        )
        # The fake engine's model_path has no real chat_template, so
        # _render_qwen3_chat's template-less fallback raises outright if a
        # non-empty `tools` list reaches it ("does not provide a chat
        # template with tool support") -- a 200 here is therefore direct
        # proof tool_choice="none" suppressed `tools` before it ever reached
        # prompt building, not merely an inference from the response shape.
        self.assertEqual(status, 200)
        self.assertEqual(
            body["choices"][0]["message"],
            {"role": "assistant", "content": "just a plain answer"},
        )
        self.assertEqual(body["choices"][0]["finish_reason"], self.engine.finish_reason)

    def test_unsupported_tool_choice_value_is_a_bad_request(self):
        status, body = self.json_request(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "tool_choice": "bogus"},
        )
        self.assert_error(status, body, expected_status=400, message="Unsupported tool_choice")

    def test_strict_mode_rejects_unsupported_completion_options(self):
        original_lenient = os.environ.pop("TB_COMPAT_LENIENT", None)
        if original_lenient is not None:
            self.addCleanup(os.environ.__setitem__, "TB_COMPAT_LENIENT", original_lenient)
        else:
            self.addCleanup(lambda: os.environ.pop("TB_COMPAT_LENIENT", None))
        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {"prompt": "hello", "n": 2},
        )
        self.assert_unsupported_field_error(
            status, body, expected_param="n", message="supported request params"
        )

        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {"prompt": "hello", "logit_bias": {"0": 5}},
        )
        self.assert_unsupported_field_error(
            status,
            body,
            expected_param="logit_bias",
            message="supported request params",
        )

        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {"prompt": "hello", "logprobs": 5},
        )
        self.assert_unsupported_field_error(
            status,
            body,
            expected_param="logprobs",
            message="supported request params",
        )

        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {"prompt": "hello", "top_logprobs": 5},
        )
        self.assert_unsupported_field_error(
            status,
            body,
            expected_param="top_logprobs",
            message="supported request params",
        )

        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {"prompt": "hello", "presence_penalty": 0.3},
        )
        self.assert_unsupported_field_error(
            status,
            body,
            expected_param="presence_penalty",
            message="supported request params",
        )

        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {"prompt": "hello", "frequency_penalty": 0.3},
        )
        self.assert_unsupported_field_error(
            status,
            body,
            expected_param="frequency_penalty",
            message="supported request params",
        )

        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {"prompt": "hello", "stop": "END"},
        )
        self.assert_unsupported_field_error(
            status, body, expected_param="stop", message="supported request params"
        )

        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {
                "prompt": "hello",
                "stream": True,
                "stream_options": [],
            },
        )
        self.assert_unsupported_field_error(
            status,
            body,
            expected_param="stream_options",
            message="not an object",
        )

        status, body = self.json_request(
            "POST",
            "/v1/completions",
            {
                "prompt": "hello",
                "stream": True,
                "stream_options": {"include_usage": "true"},
            },
        )
        self.assert_unsupported_field_error(
            status,
            body,
            expected_param="stream_options.include_usage",
            message="must be a boolean",
        )

    def test_strict_mode_rejects_unsupported_chat_options(self):
        original_lenient = os.environ.pop("TB_COMPAT_LENIENT", None)
        if original_lenient is not None:
            self.addCleanup(os.environ.__setitem__, "TB_COMPAT_LENIENT", original_lenient)
        else:
            self.addCleanup(lambda: os.environ.pop("TB_COMPAT_LENIENT", None))
        cases = [
            ({"n": 2}, "n"),
            ({"logit_bias": {"0": 5}}, "logit_bias"),
            ({"logprobs": True}, "logprobs"),
            ({"top_logprobs": 3}, "top_logprobs"),
            ({"presence_penalty": 0.3}, "presence_penalty"),
            ({"frequency_penalty": 0.3}, "frequency_penalty"),
            ({"stop": "END"}, "stop"),
            ({"stream_options": []}, "stream_options"),
        ]
        for extra, param in cases:
            payload = {"messages": [{"role": "user", "content": "hello"}], **extra}
            with self.subTest(param=param):
                status, body = self.json_request("POST", "/v1/chat/completions", payload)
                self.assert_unsupported_field_error(
                    status,
                    body,
                    expected_param=param,
                    message="supported request params",
                )

    def test_stream_value_is_validated_in_strict_mode(self):
        original_lenient = os.environ.pop("TB_COMPAT_LENIENT", None)
        if original_lenient is not None:
            self.addCleanup(os.environ.__setitem__, "TB_COMPAT_LENIENT", original_lenient)
        else:
            self.addCleanup(lambda: os.environ.pop("TB_COMPAT_LENIENT", None))

        status, headers, raw_body = self.request(
            "POST",
            "/v1/completions",
            {"prompt": "hello", "stream": "false"},
        )
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assert_error(status, json.loads(raw_body), expected_status=400, message="stream must be a boolean")


    def test_lenient_mode_records_ignored_fields_in_non_stream_usage(self):
        original_lenient = os.environ.get("TB_COMPAT_LENIENT")
        os.environ["TB_COMPAT_LENIENT"] = "1"
        if original_lenient is None:
            self.addCleanup(lambda: os.environ.pop("TB_COMPAT_LENIENT", None))
        else:
            self.addCleanup(os.environ.__setitem__, "TB_COMPAT_LENIENT", original_lenient)

        status, headers, raw_body = self.request(
            "POST",
            "/v1/completions",
            {
                "prompt": "hello",
                "logit_bias": {"0": 1},
                "presence_penalty": 0.4,
                "stop": "END",
            },
        )
        body = json.loads(raw_body)
        self.assertEqual(status, 200)
        self.assertEqual(headers["X-trailbrake-Ignored-Fields"], "logit_bias,presence_penalty,stop")
        self.assertEqual(
            body["usage"]["trailbrake_ignored_fields"],
            ["logit_bias", "presence_penalty", "stop"],
        )
        # Standard telemetry headers legitimately coexist with the
        # lenient-mode ignored-fields header; assert presence, not absence.
        self.assertIn("X-trailbrake-Decode-Tokens-Per-Second", headers)

    def test_lenient_mode_records_ignored_fields_in_streamed_usage_event(self):
        original_lenient = os.environ.get("TB_COMPAT_LENIENT")
        os.environ["TB_COMPAT_LENIENT"] = "1"
        if original_lenient is None:
            self.addCleanup(lambda: os.environ.pop("TB_COMPAT_LENIENT", None))
        else:
            self.addCleanup(os.environ.__setitem__, "TB_COMPAT_LENIENT", original_lenient)

        self.engine.stream_chunks = [("one", 1), (" two", 2)]
        status, headers, raw_body = self.request(
            "POST",
            "/v1/completions",
            {
                "prompt": "hello",
                "stream": True,
                "stream_options": {"include_usage": True},
                "stop": "END",
            },
        )
        self.assertEqual(status, 200)
        self.assertIn("X-trailbrake-Ignored-Fields", headers)
        self.assertEqual(headers["X-trailbrake-Ignored-Fields"], "stop")
        events, done = self.parse_sse(raw_body)
        self.assertTrue(done)
        usage_events = [event for event in events if "usage" in event]
        self.assertEqual(len(usage_events), 1)
        self.assertEqual(usage_events[0]["usage"]["trailbrake_ignored_fields"], ["stop"])


class CapabilityMetadataTests(_HandlerHTTPTestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        model_path = Path(self._tmpdir.name)
        (model_path / "capabilities.json").write_text(
            json.dumps(
                {
                    "chat_template": True,
                    "cert_metadata": {"vendor": "acme", "issued_at": None},
                }
            )
        )
        self.engine = _FakeEngine()
        self.engine.model_config.model_path = model_path
        self.server = _QuietThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.engine))
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_capabilities_reads_model_metadata_and_sets_tools_flag(self):
        status, body = self.json_request("GET", "/v1/capabilities")
        self.assertEqual(status, 200)
        self.assertEqual(body["features"]["tools"], True)
        self.assertEqual(
            body["cert_metadata"],
            {"vendor": "acme", "issued_at": None},
        )
        self.assertEqual(body["limits"]["concurrency"], 1)


# A small hand-written stand-in chat_template -- NOT the real Qwen3 one (see
# ChatTemplateRealTokenizerTests below for that) -- just enough to render
# `tools`/`tool_calls`/tool-role messages without raising, so
# ToolCallResponseTests can exercise server.py's own response-side parsing
# and request handling through _render_qwen3_chat's real (non-fallback)
# template branch. Mirrors the real template's own "wrap a tool call in
# <tool_call>{"name": ..., "arguments": ...}</tool_call>" convention, since
# that's the literal text tool_calls.py's parser looks for.
_MINIMAL_TOOL_CHAT_TEMPLATE = r"""
{%- if tools %}
{{- '<|im_start|>system\nTools available:\n' }}
{%- for tool in tools %}
{{- tool | tojson }}
{{- '\n' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{{- '<|im_start|>' + message.role + '\n' + message.content }}
{%- if message.tool_calls %}
{%- for call in message.tool_calls %}
{%- set fn = call.function if call.function else call %}
{{- '\n<tool_call>\n{"name": "' + fn.name + '", "arguments": ' }}
{%- if fn.arguments is string %}
{{- fn.arguments }}
{%- else %}
{{- fn.arguments | tojson }}
{%- endif %}
{{- '}\n</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- endif %}
"""


class ToolCallResponseTests(_HandlerHTTPTestCase):
    """HTTP-level tests for the tool-calling RESPONSE path: parsing
    <tool_call> blocks out of generated text into the OpenAI wire shape
    (message.tool_calls / streamed delta.tool_calls -- see tool_calls.py).

    Needs an engine whose model_path actually has a tool-capable
    chat_template on disk -- unlike ServerTests' plain `_FakeEngine()`,
    whose model_path is a nonexistent placeholder, so do_POST's `tools`
    handling would otherwise always hit _render_qwen3_chat's template-less
    fallback, which explicitly refuses a non-empty `tools` list outright
    ("This checkpoint does not provide a chat template with tool support").
    """

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        model_path = Path(self._tmpdir.name)
        (model_path / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": _MINIMAL_TOOL_CHAT_TEMPLATE})
        )
        self.engine = _FakeEngine()
        self.engine.model_config.model_path = model_path
        self.server = _QuietThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.engine))
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_non_stream_chat_parses_single_tool_call(self):
        self.engine.response_text = (
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>'
        )
        self.engine.finish_reason = "stop"
        status, body = self.json_request(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "weather in NYC?"}],
                "tools": [
                    {"type": "function", "function": {"name": "get_weather"}},
                ],
                "max_tokens": 32,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        message = body["choices"][0]["message"]
        self.assertEqual(message["role"], "assistant")
        self.assertIsNone(message["content"])
        self.assertEqual(len(message["tool_calls"]), 1)
        call = message["tool_calls"][0]
        self.assertRegex(call["id"], r"^call_[0-9a-f]+$")
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "get_weather")
        self.assertIsInstance(call["function"]["arguments"], str)
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "NYC"})

    def test_non_stream_chat_parses_mixed_text_and_tool_call(self):
        self.engine.response_text = (
            "Let me check that.\n"
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>'
        )
        status, body = self.json_request(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "weather in NYC?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            },
        )
        self.assertEqual(status, 200)
        message = body["choices"][0]["message"]
        self.assertEqual(message["content"], "Let me check that.")
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(message["tool_calls"]), 1)
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "get_weather")

    def test_non_stream_chat_multiple_sequential_tool_calls(self):
        self.engine.response_text = (
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "SF"}}\n</tool_call>'
        )
        status, body = self.json_request(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "weather in NYC and SF?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            },
        )
        self.assertEqual(status, 200)
        message = body["choices"][0]["message"]
        self.assertIsNone(message["content"])
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(
            [json.loads(call["function"]["arguments"])["city"] for call in message["tool_calls"]],
            ["NYC", "SF"],
        )
        self.assertNotEqual(message["tool_calls"][0]["id"], message["tool_calls"][1]["id"])

    def test_non_stream_chat_malformed_tool_call_falls_open_to_text(self):
        self.engine.response_text = "<tool_call>\nnot valid json\n</tool_call>"
        self.engine.finish_reason = "stop"
        with self.assertLogs("mlx_engine.tool_calls", level="WARNING"):
            status, body = self.json_request(
                "POST",
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                },
            )
        self.assertEqual(status, 200)
        message = body["choices"][0]["message"]
        self.assertEqual(message["content"], "<tool_call>\nnot valid json\n</tool_call>")
        self.assertNotIn("tool_calls", message)
        # A block that fails to parse never counts as a tool call -- the
        # engine's own finish_reason (e.g. a real "stop"/"length") is
        # reported unchanged, not "tool_calls".
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")

    def test_chat_stream_text_then_tool_call_emits_tool_call_delta_and_usage(self):
        self.engine.stream_chunks = [
            ("Let me check.", 1),
            ("\n<tool_call>\n", 2),
            ('{"name": "get_weather", ', 3),
            ('"arguments": {"city": "NYC"}}\n', 4),
            ("</tool_call>", 5),
        ]
        self.engine.prompt_tokens = 9
        self.engine.finish_reason = "stop"

        status, headers, raw_body = self.request(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "weather in NYC?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "stream": True,
                "max_tokens": 5,
                "stream_options": {"include_usage": True},
            },
        )

        self.assertEqual(status, 200)
        events, done = self.parse_sse(raw_body)
        self.assertTrue(done)

        content_deltas = [
            event["choices"][0]["delta"]["content"]
            for event in events
            if event["choices"] and "content" in event["choices"][0]["delta"]
        ]
        tool_call_deltas = [
            event["choices"][0]["delta"]["tool_calls"]
            for event in events
            if event["choices"] and "tool_calls" in event["choices"][0]["delta"]
        ]
        self.assertEqual("".join(content_deltas), "Let me check.\n")
        self.assertEqual(len(tool_call_deltas), 1)
        call_delta = tool_call_deltas[0][0]
        self.assertEqual(call_delta["index"], 0)
        self.assertRegex(call_delta["id"], r"^call_[0-9a-f]+$")
        self.assertEqual(call_delta["type"], "function")
        self.assertEqual(call_delta["function"]["name"], "get_weather")
        self.assertIsInstance(call_delta["function"]["arguments"], str)
        self.assertEqual(json.loads(call_delta["function"]["arguments"]), {"city": "NYC"})

        finish_reasons = [
            event["choices"][0]["finish_reason"]
            for event in events
            if event["choices"] and event["choices"][0].get("finish_reason")
        ]
        self.assertEqual(finish_reasons, ["tool_calls"])

        # stream_options.include_usage's closing usage event is untouched by
        # tool-call buffering -- the router's telemetry depends on it firing
        # exactly as it does for a plain-text stream.
        usage_events = [event for event in events if "usage" in event]
        self.assertEqual(len(usage_events), 1)
        self.assertEqual(usage_events[0]["choices"], [])
        self.assertEqual(usage_events[0]["usage"]["prompt_tokens"], 9)
        self.assertEqual(usage_events[0]["usage"]["completion_tokens"], 5)
        self.assertEqual(usage_events[0]["usage"]["total_tokens"], 14)

    def test_tool_choice_forced_function_is_treated_as_auto_with_a_warning(self):
        self.engine.response_text = (
            '<tool_call>\n{"name": "get_weather", "arguments": {}}\n</tool_call>'
        )
        with self.assertLogs("mlx_engine.server", level="WARNING") as logs:
            status, body = self.json_request(
                "POST",
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "weather?"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                    "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                },
            )
        self.assertEqual(status, 200)
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertTrue(any("tool_choice" in message for message in logs.output))


@unittest.skipUnless(
    _QWEN3_32B_SNAPSHOT is not None,
    "mlx-community/Qwen3-32B-4bit not found in the local Hugging Face cache",
)
class ChatTemplateRealTokenizerTests(unittest.TestCase):
    """Renders real multi-turn tool-calling conversations through the ACTUAL
    mlx-community/Qwen3-32B-4bit chat_template -- this is the checkpoint
    trailbrake actually serves, and its real template is stricter
    than it looks: it runs `'</think>' in message.content` and
    `message.content.lstrip(...)` unconditionally for every assistant
    message, and raises on anything but a string there. A None content on a
    pure tool_calls turn (the standard OpenAI shape) crashes it with a raw
    TypeError; an absent `content` key crashes it with a jinja2
    UndefinedError -- confirmed directly against this exact file, not
    assumed. Only tokenizer_config.json (a small JSON file: no
    tokenizer.json, no weights, no MLX/GPU) is read; _load_chat_template
    below only ever parses that one field out of it.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.template = _load_chat_template(_QWEN3_32B_SNAPSHOT)
        if not cls.template:
            raise AssertionError("expected a non-empty chat_template in tokenizer_config.json")
        cls.tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]

    def test_pure_tool_call_turn_with_null_content_renders_without_error(self):
        messages = [
            {"role": "user", "content": "What is the weather in NYC?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "72F and sunny"},
        ]
        rendered = _render_qwen3_chat(
            messages, template=self.template, tools=self.tools, enable_thinking=False
        )
        self.assertIn(
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}', rendered
        )
        self.assertIn("<tool_response>\n72F and sunny\n</tool_response>", rendered)
        # add_generation_prompt=True, enable_thinking=False -- the new
        # assistant turn about to be generated ends the render exactly here.
        self.assertTrue(rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_assistant_message_with_content_key_entirely_absent_renders_identically(self):
        # Some client SDKs omit "content" entirely on a pure tool_calls turn
        # rather than sending an explicit null -- both must normalize the
        # same way.
        with_null = [
            {"role": "user", "content": "What is the weather in NYC?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "72F and sunny"},
        ]
        content_absent = [dict(message) for message in with_null]
        del content_absent[1]["content"]

        rendered_with_null = _render_qwen3_chat(
            with_null, template=self.template, tools=self.tools, enable_thinking=False
        )
        rendered_content_absent = _render_qwen3_chat(
            content_absent, template=self.template, tools=self.tools, enable_thinking=False
        )
        self.assertEqual(rendered_with_null, rendered_content_absent)

    def test_multiple_tool_results_in_one_turn_render_as_grouped_response_block(self):
        messages = [
            {"role": "user", "content": "weather in NYC and SF?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "72F and sunny"},
            {"role": "tool", "tool_call_id": "call_2", "content": "60F and foggy"},
            {"role": "user", "content": "which is nicer?"},
        ]
        rendered = _render_qwen3_chat(
            messages, template=self.template, tools=self.tools, enable_thinking=False
        )
        self.assertEqual(rendered.count("<tool_response>"), 2)
        self.assertIn("<tool_response>\n72F and sunny\n</tool_response>", rendered)
        self.assertIn("<tool_response>\n60F and foggy\n</tool_response>", rendered)
        self.assertIn("<|im_start|>user\nwhich is nicer?<|im_end|>\n", rendered)
        self.assertTrue(rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))


if __name__ == "__main__":
    unittest.main()
