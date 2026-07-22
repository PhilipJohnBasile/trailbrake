from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from pathlib import Path
from urllib.parse import urlsplit

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from . import __version__
from .engine import InferenceEngine
from .telemetry import MemoryTelemetry
from .tool_calls import StreamToolCallBuffer, parse_tool_calls

logger = logging.getLogger(__name__)

_MAX_REQUEST_BYTES = 8 * 2**20
# No timeout was previously set anywhere in this stack (BaseHTTPRequestHandler
# defaults `timeout` to None -- confirmed directly against the stdlib), so a
# client that stops reading a streaming response mid-generation (a stalled
# connection, a sleeping laptop, a non-draining proxy) could block a
# `self.wfile.write()` forever. Since that write happens while `generation_lock`
# (below) is held for the whole request, an indefinitely-blocked write meant an
# indefinitely-wedged server: every other client, streaming or not, would then
# block forever trying to acquire the same lock. `Handler.timeout` (honored by
# `BaseHTTPRequestHandler`/`socketserver.StreamRequestHandler`, which calls
# `socket.settimeout(self.timeout)`) bounds every individual blocking read/write
# on the connection to this many seconds, turning that indefinite hang into a
# `TimeoutError` `_stream_completion` treats as a client-abort (see its except
# clause) so the lock is always released via `do_POST`'s `finally`.
# `_GENERATION_LOCK_TIMEOUT_SECONDS` bounds a *different* wait -- how long an
# incoming request will queue for `generation_lock` before giving up with a
# clean 503 instead of also blocking silently for up to this same duration.
_SOCKET_TIMEOUT_SECONDS = 120
_GENERATION_LOCK_TIMEOUT_SECONDS = 120
_CHAT_ROLES = {"system", "developer", "user", "assistant", "tool"}
_COMPLETE_SUPPORTED_PARAMS = (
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
)
_CHAT_SUPPORTED_PARAMS = (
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
)


def _is_lenient_mode() -> bool:
    return _env_flag("TB_COMPAT_LENIENT", False)


class _UnsupportedOptionError(ValueError):
    """Raised in strict mode when a request uses unsupported OpenAI options."""

    def __init__(self, message: str, param: str, code: str = "unsupported_option") -> None:
        super().__init__(message)
        self.param = param
        self.code = code


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# trailbrake is a coding specialist: thinking is OFF by default. The campaign2 think
# ablation showed identical pass rates (11/12 both) at ~24x fewer tokens and
# ~22x lower wall-clock with thinking disabled, so no-think is the right default
# for this engine. Reversible at runtime via TB_ENABLE_THINKING=1. An explicit
# per-request "enable_thinking" (True or False) always overrides this default.
_DEFAULT_ENABLE_THINKING = _env_flag("TB_ENABLE_THINKING", False)


def _json_bytes(value) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


def _telemetry_response_headers(usage: dict) -> dict[str, str]:
    """Turn a completion's additive usage-telemetry fields (decode tok/s,
    TTFT, prompt-cache reuse count, drafter acceptance rate -- see do_POST's
    non-stream branch) into optional `X-trailbrake-*` response headers, so a
    proxy or router in front of this server can capture them into its own
    decision log without parsing the JSON body.

    Non-stream responses ONLY: HTTP headers must precede the body, but these
    values are only known once generation has finished. A streamed response
    (`_stream_completion`) sends its headers before any token exists, so it
    cannot report them this way -- they land in the final SSE `usage` event
    instead (client-visible, opt-in via `stream_options.include_usage`, same
    as `prompt_cache_hit` already is). A fronting proxy that wants streamed
    telemetry therefore has to request `include_usage` on its upstream stream
    and parse it back out of the relayed SSE body, rather than reading the
    headers this function builds for buffered requests.
    """
    headers: dict[str, str] = {}
    decode_tps = usage.get("decode_tokens_per_second")
    if decode_tps is not None:
        headers["X-trailbrake-Decode-Tokens-Per-Second"] = f"{decode_tps:.4f}"
    ttft = usage.get("time_to_first_token_seconds")
    if ttft is not None:
        headers["X-trailbrake-Ttft-Seconds"] = f"{ttft:.6f}"
    prompt_cached_tokens = usage.get("prompt_cached_tokens")
    if prompt_cached_tokens is not None:
        headers["X-trailbrake-Prompt-Cached-Tokens"] = str(prompt_cached_tokens)
    acceptance_rate = usage.get("draft_acceptance_rate")
    if acceptance_rate is not None:
        headers["X-trailbrake-Draft-Acceptance-Rate"] = f"{acceptance_rate:.4f}"
    return headers


def _render_qwen3_chat(
    messages,
    *,
    template: str | None = None,
    tools=None,
    enable_thinking: bool | None = None,
) -> str:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    normalized_messages: list[dict] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"messages[{index}] must be an object")
        role = message.get("role")
        if role not in _CHAT_ROLES:
            raise ValueError(f"messages[{index}].role is not supported: {role!r}")
        content = message.get("content")
        tool_calls = message.get("tool_calls")
        if role == "assistant" and tool_calls:
            if not isinstance(tool_calls, list):
                raise ValueError(f"messages[{index}].tool_calls must be an array")
            for call_index, call in enumerate(tool_calls):
                if not isinstance(call, dict):
                    raise ValueError(
                        f"messages[{index}].tool_calls[{call_index}] must be an object"
                    )
            # OpenAI's own wire shape leaves `content` null (or omits it) on an
            # assistant turn that is pure tool_calls -- but the checkpoint's
            # real chat_template runs `'</think>' in message.content` and
            # `message.content.lstrip(...)` unconditionally for every
            # assistant message, and raises (TypeError/UndefinedError) on
            # anything but a string there. Confirmed directly against the
            # actual mlx-community/Qwen3-32B-4bit tokenizer_config.json
            # template, not assumed. An empty string satisfies every one of
            # the template's string operations and renders byte-identical to
            # how Qwen3 itself emits a tool-call-only turn.
            if content is None:
                content = ""
        if not isinstance(content, str):
            raise ValueError(f"messages[{index}].content must be a string")
        normalized = dict(message)
        normalized["role"] = "system" if role == "developer" else role
        normalized["content"] = content
        normalized_messages.append(normalized)

    if tools is not None and not isinstance(tools, list):
        raise ValueError("tools must be an array")
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError("enable_thinking must be a boolean")
    if template is not None:
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        try:
            return environment.from_string(template).render(
                messages=normalized_messages,
                tools=tools,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TemplateError as error:
            raise ValueError(f"Could not render the checkpoint chat template: {error}") from error
    if tools:
        raise ValueError("This checkpoint does not provide a chat template with tool support")

    parts: list[str] = []
    for message in normalized_messages:
        parts.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _resolve_tool_choice(payload: dict) -> str:
    """Normalize `payload["tool_choice"]` to "none" or "auto".

    - Absent/None and the literal "auto" are both the default: tools (if any
      were sent) are rendered into the prompt and the response is scanned
      for <tool_call> blocks (see tool_calls.py).
    - "none" suppresses tool rendering entirely: the prompt is built as if
      `tools` were never sent, so the model is never taught the <tool_call>
      syntax this turn, and the response is never scanned for it either.
    - "required" and a forced `{"type": "function", "function": {...}}` both
      ask for a guaranteed tool call, which this server has no
      constrained-decoding path to actually guarantee -- there is no
      grammar-constrained generation here, only a plain-text convention the
      model may or may not follow. Treated as "auto" with a logged warning
      rather than rejected outright, so a client that sends one still gets a
      usable (if not strictly guaranteed) response instead of a 400.
    """
    tool_choice = payload.get("tool_choice", "auto")
    if tool_choice is None:
        tool_choice = "auto"
    if tool_choice in ("none", "auto"):
        return tool_choice
    if tool_choice == "required" or (
        isinstance(tool_choice, dict) and tool_choice.get("type") == "function"
    ):
        logger.warning(
            "tool_choice=%r asks for a guaranteed tool call; trailbrake has no "
            "constrained-decoding path to guarantee one, so this is treated as 'auto' "
            "(the model may or may not call a tool).",
            tool_choice,
        )
        return "auto"
    raise ValueError(f"Unsupported tool_choice: {tool_choice!r}")


def _load_chat_template(model_path: Path) -> str | None:
    config_path = model_path / "tokenizer_config.json"
    if not config_path.is_file():
        return None
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {config_path}: {error}") from error
    template = payload.get("chat_template") if isinstance(payload, dict) else None
    return template if isinstance(template, str) and template else None


def _load_model_capabilities(model_path: Path) -> dict[str, object]:
    path = model_path / "capabilities.json"
    if not path.is_file():
        return {"chat_template": False, "cert_metadata": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Could not read %s: %s", path, error)
        return {"chat_template": False, "cert_metadata": {}}
    if not isinstance(payload, dict):
        logger.warning("Ignoring non-object capabilities metadata in %s", path)
        return {"chat_template": False, "cert_metadata": {}}
    return {
        "chat_template": bool(payload.get("chat_template")),
        "cert_metadata": payload.get("cert_metadata", {}),
    }


def _unsupported_request_option_message(name: str, for_chat: bool) -> str:
    supported = _CHAT_SUPPORTED_PARAMS if for_chat else _COMPLETE_SUPPORTED_PARAMS
    return (
        f"{name} is not supported by this endpoint; supported request params are "
        f"{', '.join(supported)}"
    )


def _check_unsupported_request_options(
    payload: dict, *, strict: bool, for_chat: bool, stream: bool
) -> list[str]:
    unsupported: list[str] = []

    def _mark(name: str, message: str) -> None:
        if strict:
            raise _UnsupportedOptionError(message, name)
        unsupported.append(name)

    if payload.get("n") is not None and payload["n"] != 1:
        _mark("n", _unsupported_request_option_message("n", for_chat))

    if payload.get("logit_bias"):
        _mark("logit_bias", _unsupported_request_option_message("logit_bias", for_chat))

    logprobs = payload.get("logprobs")
    if logprobs not in (None, False):
        _mark("logprobs", _unsupported_request_option_message("logprobs", for_chat))

    if payload.get("top_logprobs") is not None:
        _mark("top_logprobs", _unsupported_request_option_message("top_logprobs", for_chat))

    if payload.get("presence_penalty") not in (None, 0):
        _mark(
            "presence_penalty",
            _unsupported_request_option_message("presence_penalty", for_chat),
        )

    if payload.get("frequency_penalty") not in (None, 0):
        _mark(
            "frequency_penalty",
            _unsupported_request_option_message("frequency_penalty", for_chat),
        )

    stop = payload.get("stop")
    if stop is not None and stop != []:
        _mark("stop", _unsupported_request_option_message("stop", for_chat))

    stream_options = payload.get("stream_options")
    if stream_options is not None:
        if not stream:
            _mark(
                "stream_options",
                _unsupported_request_option_message("stream_options", for_chat),
            )
        elif not isinstance(stream_options, dict):
            _mark("stream_options", "stream_options is not an object")
        else:
            unknown_stream_option_keys = set(stream_options) - {"include_usage"}
            if unknown_stream_option_keys:
                _mark(
                    "stream_options",
                    (
                        "stream_options has unsupported keys: "
                        f"{', '.join(sorted(str(key) for key in unknown_stream_option_keys))}"
                    ),
                )
            include_usage = stream_options.get("include_usage")
            if include_usage is not None and not isinstance(include_usage, bool):
                _mark(
                    "stream_options.include_usage",
                    "stream_options.include_usage must be a boolean",
                )

    return unsupported


def _public_model_id(model_path: Path) -> str:
    cache_directory = model_path.parent.parent.name if model_path.parent.name == "snapshots" else ""
    if cache_directory.startswith("models--"):
        return cache_directory.removeprefix("models--").replace("--", "/")
    return model_path.name


def make_handler(engine: InferenceEngine):
    model_id = _public_model_id(engine.model_config.model_path)
    model_aliases = {model_id, engine.model_config.model_path.name, "default"}
    chat_template = _load_chat_template(engine.model_config.model_path)
    model_capabilities = _load_model_capabilities(engine.model_config.model_path)
    if chat_template is not None:
        model_capabilities["chat_template"] = True
    generation_lock = threading.Lock()
    # One tracker per server process (not per request) so its high-water
    # field reflects the whole run -- see telemetry.py's own docstring for
    # why that must be independent of engine.py's per-request
    # mx.reset_peak_memory() calls.
    memory_telemetry = MemoryTelemetry()

    class Handler(BaseHTTPRequestHandler):
        server_version = f"TrailbrakeEngine/{__version__}"
        protocol_version = "HTTP/1.1"
        # Bounds every blocking socket read/write (request line, headers,
        # body, and every SSE chunk write) -- see _SOCKET_TIMEOUT_SECONDS'
        # docstring above for why this is required, not just a hardening nicety.
        timeout = _SOCKET_TIMEOUT_SECONDS

        def _send(
            self, status: int, payload, *, extra_headers: "dict[str, str] | None" = None
        ) -> None:
            body = _json_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _error(
            self,
            status: int,
            message: str,
            *,
            error_type: str = "invalid_request_error",
            param: str | None = None,
            code: str | None = None,
            close_connection: bool = False,
            extra_headers: "dict[str, str] | None" = None,
        ) -> None:
            if close_connection:
                self.close_connection = True
            payload: dict[str, dict[str, str | None]] = {
                "error": {"message": message, "type": error_type}
            }
            if param is not None:
                payload["error"]["param"] = param
            if code is not None:
                payload["error"]["code"] = code
            self._send(status, payload, extra_headers=extra_headers)

        def _acquire_generation_lock(self) -> bool:
            """Bounded wait for the shared `generation_lock` so one
            busy/wedged request can never starve every other client
            indefinitely (paired with `Handler.timeout` above, which bounds
            how long the *holder* of the lock can itself block on a stalled
            socket read/write). Sends a clean 503 with `Retry-After` and
            returns False if the lock isn't free within
            `_GENERATION_LOCK_TIMEOUT_SECONDS`; the caller must not proceed
            with generation in that case. On True, the caller owns the lock
            and MUST release it (use `try/finally`).
            """
            if generation_lock.acquire(timeout=_GENERATION_LOCK_TIMEOUT_SECONDS):
                return True
            self._error(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "Server is busy with another generation; please retry.",
                error_type="server_busy",
                code="lock_timeout",
                extra_headers={"Retry-After": str(_GENERATION_LOCK_TIMEOUT_SECONDS)},
            )
            return False

        def _close_if_request_body_is_unread(self) -> None:
            raw_length = self.headers.get("Content-Length")
            transfer_encoding = self.headers.get("Transfer-Encoding")
            if transfer_encoding:
                self.close_connection = True
                return
            if raw_length is None:
                return
            try:
                self.close_connection = int(raw_length) != 0
            except ValueError:
                self.close_connection = True

        def _read_payload(self) -> dict:
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                raise ValueError("Content-Length is required")
            try:
                length = int(raw_length)
            except ValueError as error:
                raise ValueError("Content-Length must be an integer") from error
            if length <= 0:
                raise ValueError("Request body must not be empty")
            if length > _MAX_REQUEST_BYTES:
                raise OverflowError(f"Request body exceeds {_MAX_REQUEST_BYTES} bytes")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("JSON request body must be an object")
            return payload

        def _validate_model(self, payload: dict) -> None:
            requested = payload.get("model", model_id)
            if requested not in model_aliases:
                raise LookupError(f"Unknown model {requested!r}; available model is {model_id!r}")

        def _generation_args(self, payload: dict) -> dict:
            max_tokens = payload.get("max_tokens", 128)
            min_tokens = payload.get("min_tokens", 0)
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
                raise ValueError("max_tokens must be an integer")
            if isinstance(min_tokens, bool) or not isinstance(min_tokens, int):
                raise ValueError("min_tokens must be an integer")
            return {
                "max_tokens": max_tokens,
                "min_tokens": min_tokens,
                "temperature": float(payload.get("temperature", 0.0)),
                "top_p": float(payload.get("top_p", 1.0)),
            }

        def _start_event_stream(self, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()

        def _write_stream_data(self, data: bytes) -> None:
            self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

        def _send_event(self, payload) -> None:
            self._write_stream_data(b"data: " + _json_bytes(payload) + b"\n\n")

        def _finish_event_stream(self) -> None:
            self._write_stream_data(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def _stream_completion(
            self,
            prompt: str,
            payload: dict,
            *,
            chat: bool,
            tools_enabled: bool = False,
            ignored_fields: list[str] | None = None,
        ) -> None:
            request_id = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}"
            created = int(time.time())
            include_usage = False
            stream_options = payload.get("stream_options")
            if isinstance(stream_options, dict):
                include_usage_value = stream_options.get("include_usage", False)
                if isinstance(include_usage_value, bool):
                    include_usage = include_usage_value
            if ignored_fields is None:
                ignored_fields = []
            generation_args = self._generation_args(payload)
            # Timing mirrors engine.py's InferenceEngine.generate_with_stats
            # EXACTLY (started -> first yielded item -> last yielded item),
            # computed here (rather than inside the engine) because this
            # handler, not generate_with_stats, is what drives the generator
            # for a streamed request. See _telemetry_response_headers'
            # docstring for why these values can only reach the client via
            # the final usage event below, never as response headers.
            started = time.perf_counter()
            first_at: float | None = None
            token_stream = engine.stream_generate(prompt, **generation_args)
            try:
                first_item = next(token_stream)
            except StopIteration:
                initial_items = ()
            else:
                first_at = time.perf_counter()
                initial_items = (first_item,)
            extra_headers = (
                {"X-trailbrake-Ignored-Fields": ",".join(ignored_fields)}
                if ignored_fields
                else None
            )
            self._start_event_stream(extra_headers=extra_headers)
            generated_tokens = 0
            # Buffered <tool_call> detection (see tool_calls.py's module
            # docstring): only engaged when do_POST determined this chat
            # request actually rendered tools into the prompt this turn
            # (tools_enabled). Every other request -- plain chat, or the
            # tools-free /v1/completions path, where tools_enabled is always
            # False -- leaves tool_buffer as None and keeps sending a single
            # content/text delta per non-empty chunk exactly as before.
            tool_buffer = StreamToolCallBuffer() if tools_enabled else None
            used_tool_calls = False
            try:
                for text, _ in chain(initial_items, token_stream):
                    generated_tokens += 1
                    if not text:
                        continue
                    if tool_buffer is not None:
                        events = tool_buffer.feed(text)
                    else:
                        events = [("content", text)]
                    for kind, value in events:
                        if kind == "tool_call":
                            used_tool_calls = True
                            choice = {
                                "index": 0,
                                "delta": {"tool_calls": [value]},
                                "finish_reason": None,
                            }
                        elif value:
                            choice = (
                                {"index": 0, "delta": {"content": value}, "finish_reason": None}
                                if chat
                                else {"index": 0, "text": value, "finish_reason": None}
                            )
                        else:
                            continue
                        self._send_event(
                            {
                                "id": request_id,
                                "object": ("chat.completion.chunk" if chat else "text_completion"),
                                "created": created,
                                "model": model_id,
                                "choices": [choice],
                            }
                        )
                # A <tool_call> that never closed (or a held-back partial-tag
                # suffix that never resolved), most likely because max_tokens
                # cut generation short -- fail open back to a trailing
                # content delta, mirroring parse_tool_calls' own behavior for
                # the same situation in the non-stream path.
                if tool_buffer is not None:
                    for _, value in tool_buffer.flush():
                        if not value:
                            continue
                        self._send_event(
                            {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": value},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                final_finish_reason = (
                    "tool_calls" if used_tool_calls else engine._last_finish_reason
                )
                final_choice = (
                    {"index": 0, "delta": {}, "finish_reason": final_finish_reason}
                    if chat
                    else {"index": 0, "text": "", "finish_reason": final_finish_reason}
                )
                self._send_event(
                    {
                        "id": request_id,
                        "object": "chat.completion.chunk" if chat else "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [final_choice],
                    }
                )
                if include_usage:
                    finished = time.perf_counter()
                    ttft = (first_at - started) if first_at is not None else None
                    decode_seconds = max(0.0, finished - first_at) if first_at is not None else 0.0
                    measured_decode_tokens = max(0, generated_tokens - 1)
                    self._send_event(
                        {
                            "id": request_id,
                            "object": "chat.completion.chunk" if chat else "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": engine._last_prompt_tokens,
                                "completion_tokens": generated_tokens,
                                "total_tokens": engine._last_prompt_tokens + generated_tokens,
                                "trailbrake_ignored_fields": ignored_fields or [],
                                # Non-standard extension (clients ignore unknown
                                # usage fields): serialized so external harnesses
                                # can prove cache behavior instead of inferring
                                # it from TTFT ratios.
                                "prompt_cache_hit": engine._last_prompt_cache_hit,
                                # Additive telemetry (decode speed / TTFT / prompt-
                                # cache reuse count / opt-in drafter acceptance rate)
                                # -- see _telemetry_response_headers' docstring for
                                # why the streaming path can only report these here,
                                # in the final usage event, never as response headers.
                                "decode_tokens_per_second": (
                                    measured_decode_tokens / decode_seconds if decode_seconds > 0 else 0.0
                                ),
                                "time_to_first_token_seconds": ttft,
                                # How many prompt tokens were served from the
                                # multi-slot prompt cache instead of re-prefilled
                                # (engine.py's InferenceEngine._prefill /
                                # _PromptCacheSlot) -- getattr defaults to None for
                                # any duck-typed engine that doesn't track this
                                # (e.g. SpeculativeEngine, which has no prompt
                                # cache -- see speculative.py's module docstring).
                                "prompt_cached_tokens": getattr(
                                    engine, "_last_matched_prefix_tokens", None
                                ),
                                "draft_acceptance_rate": getattr(
                                    engine, "_last_draft_acceptance_rate", None
                                ),
                            },
                        }
                    )
                self._finish_event_stream()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                # A dead/stalled client mid-stream -- either the peer closed
                # the connection (BrokenPipeError/ConnectionResetError) or a
                # write blocked past `Handler.timeout` because the peer
                # stopped reading (TimeoutError -- see _SOCKET_TIMEOUT_SECONDS'
                # docstring). Stop driving the generator and let the
                # connection close instead of leaving the worker thread
                # wedged or propagating an exception past `do_POST` (whose
                # `finally` still releases `generation_lock` either way).
                self.close_connection = True

        def do_GET(self) -> None:  # noqa: N802
            # GET bodies are not consumed. Close after the response so bytes
            # cannot be parsed as the next request on a persistent socket.
            self._close_if_request_body_is_unread()
            path = urlsplit(self.path).path
            if path == "/health":
                self._send(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "chip": engine.hardware.chip_name,
                        "version": __version__,
                        "prompt_cache": engine.engine_config.enable_prompt_cache,
                    },
                )
                return
            if path == "/v1/capabilities":
                self._send(
                    HTTPStatus.OK,
                    {
                        "endpoints": {
                            "/v1/completions": {
                                "supported_params": list(_COMPLETE_SUPPORTED_PARAMS),
                            },
                            "/v1/chat/completions": {
                                "supported_params": list(_CHAT_SUPPORTED_PARAMS),
                            },
                        },
                        "features": {
                            "tools": bool(model_capabilities["chat_template"]),
                            "streaming": True,
                            "prompt_cache": engine.engine_config.enable_prompt_cache,
                            "speculative": hasattr(engine, "spec_config"),
                        },
                        "limits": {
                            "context_length": getattr(
                                engine.engine_config, "context_length", 32768
                            ),
                            "concurrency": 1,
                        },
                        "cert_metadata": model_capabilities["cert_metadata"],
                    },
                )
                return
            if path == "/v1/models":
                self._send(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "engine_version": __version__,
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "owned_by": "local",
                                "format": "safetensors",
                            }
                        ],
                        # Additive: folded in here as a convenience alongside the
                        # dedicated /v1/telemetry/memory endpoint below, which is the
                        # authoritative source for this same snapshot.
                        "memory": memory_telemetry.snapshot(engine.cache_entries).to_dict(),
                    },
                )
                return
            if path == "/v1/telemetry/memory":
                self._send(
                    HTTPStatus.OK,
                    {
                        "object": "telemetry.memory",
                        "engine_version": __version__,
                        **memory_telemetry.snapshot(engine.cache_entries).to_dict(),
                    },
                )
                return
            self._error(HTTPStatus.NOT_FOUND, "Not found", error_type="not_found")

        def do_POST(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            if path not in {"/v1/completions", "/v1/chat/completions"}:
                self._error(
                    HTTPStatus.NOT_FOUND,
                    "Not found",
                    error_type="not_found",
                    close_connection=True,
                )
                return
            try:
                payload = self._read_payload()
                self._validate_model(payload)
                stream = payload.get("stream", False)
                if not isinstance(stream, bool):
                    raise ValueError("stream must be a boolean")
                chat = path == "/v1/chat/completions"
                ignored_fields = _check_unsupported_request_options(
                    payload,
                    strict=not _is_lenient_mode(),
                    for_chat=chat,
                    stream=stream,
                )
                if chat:
                    # tool_choice="none" suppresses tool rendering entirely --
                    # both here (the prompt never teaches the model the
                    # <tool_call> syntax this turn) and below (a response is
                    # never scanned for it either, so tools_enabled mirrors
                    # exactly what was actually rendered into the prompt).
                    tool_choice_mode = _resolve_tool_choice(payload)
                    requested_tools = payload.get("tools") if tool_choice_mode == "auto" else None
                    prompt = _render_qwen3_chat(
                        payload.get("messages"),
                        template=chat_template,
                        tools=requested_tools,
                        enable_thinking=payload.get("enable_thinking", _DEFAULT_ENABLE_THINKING),
                    )
                    tools_enabled = bool(requested_tools)
                else:
                    prompt = payload.get("prompt", "")
                    if not isinstance(prompt, str):
                        raise ValueError("prompt must be a string")
                    tools_enabled = False

                if stream:
                    if not self._acquire_generation_lock():
                        return
                    try:
                        self._stream_completion(
                            prompt,
                            payload,
                            chat=chat,
                            tools_enabled=tools_enabled,
                            ignored_fields=ignored_fields,
                        )
                    finally:
                        generation_lock.release()
                    return

                if not self._acquire_generation_lock():
                    return
                try:
                    text, stats = engine.generate_with_stats(
                        prompt,
                        **self._generation_args(payload),
                    )
                finally:
                    generation_lock.release()
                if chat:
                    finish_reason = stats.finish_reason
                    message = {"role": "assistant", "content": text}
                    if tools_enabled:
                        content, tool_calls = parse_tool_calls(text)
                        message = {"role": "assistant", "content": content}
                        if tool_calls:
                            message["tool_calls"] = tool_calls
                            finish_reason = "tool_calls"
                    choice = {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                    object_name = "chat.completion"
                    request_prefix = "chatcmpl"
                else:
                    choice = {
                        "index": 0,
                        "text": text,
                        "finish_reason": stats.finish_reason,
                    }
                    object_name = "text_completion"
                    request_prefix = "cmpl"
                usage = {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.generated_tokens,
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    "prompt_cache_hit": stats.prompt_cache_hit,
                    # Additive telemetry (the external reviewer D+A control-plane push): per-request
                    # decode speed / TTFT for every engine, plus the opt-in
                    # drafter's acceptance rate (None when the drafter is not
                    # active this request). Non-standard extension -- clients
                    # ignore unknown usage fields, same precedent as
                    # prompt_cache_hit above. Read via getattr so any duck-typed
                    # `stats`-like object that omits a field degrades to None
                    # rather than raising.
                    "decode_tokens_per_second": getattr(stats, "decode_tokens_per_second", None),
                    "time_to_first_token_seconds": getattr(
                        stats, "time_to_first_token_seconds", None
                    ),
                    # How many prompt tokens the multi-slot prompt cache reused
                    # instead of re-prefilling (GenerationStats.matched_prefix_tokens
                    # -- engine.py's InferenceEngine._prefill / _PromptCacheSlot;
                    # renamed here, not duplicated, since matched_prefix_tokens
                    # already means exactly "tokens served from cache").
                    "prompt_cached_tokens": getattr(stats, "matched_prefix_tokens", None),
                    "draft_acceptance_rate": getattr(stats, "draft_acceptance_rate", None),
                }
                extra_headers: dict[str, str] = _telemetry_response_headers(usage)
                if ignored_fields:
                    usage["trailbrake_ignored_fields"] = ignored_fields
                    extra_headers["X-trailbrake-Ignored-Fields"] = ",".join(ignored_fields)
                self._send(
                    HTTPStatus.OK,
                    {
                        "id": f"{request_prefix}-{uuid.uuid4().hex}",
                        "object": object_name,
                        "created": int(time.time()),
                        "model": model_id,
                        "choices": [choice],
                        "usage": usage,
                    },
                    extra_headers=extra_headers,
                )
            except LookupError as error:
                self._error(
                    HTTPStatus.NOT_FOUND,
                    str(error),
                    error_type="not_found",
                    close_connection=True,
                )
            except _UnsupportedOptionError as error:
                self._error(
                    HTTPStatus.BAD_REQUEST,
                    str(error),
                    error_type="invalid_request_error",
                    param=error.param,
                    code=error.code,
                    close_connection=True,
                )
            except OverflowError as error:
                self._error(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    str(error),
                    close_connection=True,
                )
            except (ValueError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as error:
                self._error(HTTPStatus.BAD_REQUEST, str(error), close_connection=True)

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def serve(engine: InferenceEngine, host: str, port: int) -> None:
    # One engine owns one mutable KV-cache lifecycle. Serialize requests until
    # continuous batching has an explicit request scheduler.
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    print(f"Listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()
