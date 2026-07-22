"""Shared, runtime-agnostic helpers for campaign 1.

Every contender is driven strictly as a black box over its OpenAI-compatible
HTTP surface (spawn subprocess -> poll for readiness -> POST /v1/completions
-> tear down). Nothing here imports rapid-mlx, mlx-lm, or omlx as a library;
that keeps the harness a fair, uniform client of all four servers instead of
special-casing any one of them via direct Python calls.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def sha256_token_ids(token_ids) -> str:
    canonical = json.dumps(list(token_ids), separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canonical)


def normalize_completion_text_for_parity(text: str) -> str:
    """Strip exactly one leading space before hashing a completion for
    cross-contender parity comparison.

    Root cause (Division-A smoke `smoke-divisionA-20260718-142245`, the
    2x2 output-hash split between {trailbrake, rapid-mlx} and {mlx-lm,
    omlx}): the generated TOKEN STREAM is byte-identical across all four
    contenders at every position for the shared Qwen3-0.6B-4bit checkpoint
    at greedy/temp=0 -- confirmed both via each server's own /v1/completions
    `logprobs` (mlx-lm and rapid-mlx each report the identical top-1 token
    id with logprob 0.0 at all 256 positions) and via direct text diff
    after this exact normalization (zero remaining differences). Varying
    temperature (int 0 vs float 0.0), top_k (unset/1/huge), top_p (int 1
    vs float 1.0), seed (unset/0/42), and logit_bias/min_tokens EOS
    suppression (present/absent) on live servers changes nothing on any of
    the four -- this is not a sampling-parameter effect.

    The sole difference is whether a contender's response-text assembly
    preserves or trims the leading space of the very first generated BPE
    token, when the prompt does not itself end in whitespace (Qwen3 is a
    GPT-2-style byte-BPE tokenizer, so a new word is marked with a leading
    "Ġ" -> a literal leading space once decoded). mlx-lm's
    `mlx_lm.tokenizer_utils.BPEStreamingDetokenizer._maybe_trim_space`
    deliberately drops that leading space iff it is the very first
    non-empty text the detokenizer has produced (`if not self.text:
    return current_text[1:]`) -- an intentional mlx-lm convention, not a
    bug. omlx imports and reuses that exact class for BPE tokenizers
    (`omlx/utils/tokenizer.py`), so it inherits the same trim. trailbrake
    and rapid-mlx each assemble completion text without that special case
    and keep the raw leading space. This is a text-serialization
    convention of each runtime's own detokenizer, entirely independent of
    the request, so the campaign's own parity check normalizes it away
    here (mirroring the exact "drop at most one leading space" rule)
    rather than papering over it inside any contender's vendored code.
    """
    if text.startswith(" "):
        return text[1:]
    return text


# --------------------------------------------------------------------------
# Environment / machine-discipline capture
# --------------------------------------------------------------------------


def _run_text(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        completed = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def capture_environment() -> dict:
    """Thermal state + power mode snapshot, per amendment #6."""
    therm = _run_text(["pmset", "-g", "therm"])
    power = _run_text(["pmset", "-g"])
    low_power_mode = None
    if power:
        for line in power.splitlines():
            if "lowpowermode" in line.lower():
                low_power_mode = line.strip()
                break
    power_source = None
    if power:
        for line in power.splitlines():
            if line.strip().startswith("Now drawing from"):
                power_source = line.strip()
                break
    return {
        "captured_at": now_iso(),
        "pmset_therm_raw": therm,
        "pmset_g_raw": power,
        "power_source": power_source,
        "low_power_mode_raw": low_power_mode,
    }


def read_rss_bytes(pid: int) -> int | None:
    """OS-reported resident set size for `pid`, in bytes. None if the process is gone."""
    out = _run_text(["ps", "-o", "rss=", "-p", str(pid)])
    if not out:
        return None
    try:
        return int(out.strip()) * 1024  # ps reports KiB on macOS
    except ValueError:
        return None


# --------------------------------------------------------------------------
# Process lifecycle
# --------------------------------------------------------------------------


@dataclass
class ManagedProcess:
    process: subprocess.Popen
    command: list[str]
    log_path: Path
    spawned_at: float

    @property
    def pid(self) -> int:
        return self.process.pid


def spawn(command: list[str], *, log_path: Path, env: dict | None = None) -> ManagedProcess:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "wb")
    spawned_at = time.perf_counter()
    process = subprocess.Popen(
        command,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env={**os.environ, **(env or {})},
        start_new_session=True,  # own process group so we can kill children too
    )
    return ManagedProcess(process=process, command=command, log_path=log_path, spawned_at=spawned_at)


def terminate(managed: ManagedProcess, *, timeout_s: float = 20.0) -> None:
    process = managed.process
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=timeout_s)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


class ServerDiedError(RuntimeError):
    pass


def wait_for_http_ready(
    managed: ManagedProcess,
    url: str,
    *,
    timeout_s: float = 600.0,
    poll_interval_s: float = 0.2,
) -> float:
    """Poll `url` until it answers with any HTTP status, or the process dies.

    Returns elapsed wall-clock seconds from `managed.spawned_at` to first
    successful response -- this is `server_start_s` in the record schema.
    """
    parsed = urlsplit(url)
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if managed.process.poll() is not None:
            raise ServerDiedError(
                f"process exited with code {managed.process.returncode} before "
                f"answering {url}; see {managed.log_path}"
            )
        try:
            connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=2)
            connection.request("GET", parsed.path or "/")
            connection.getresponse().read()
            connection.close()
            return time.perf_counter() - managed.spawned_at
        except (OSError, http.client.HTTPException):
            time.sleep(poll_interval_s)
    raise TimeoutError(f"{url} did not answer within {timeout_s}s; see {managed.log_path}")


# --------------------------------------------------------------------------
# HTTP streaming completion client (shared boundary for TTFT across all
# four contenders: request-send -> first streamed content token)
# --------------------------------------------------------------------------


@dataclass
class StreamResult:
    ok: bool
    status: int
    sent_at: float
    first_token_at: float | None
    done_at: float | None
    text: str
    completion_tokens: int | None
    usage: dict
    error: str | None = None
    raw_events: list[dict] = field(default_factory=list)

    @property
    def ttft_seconds(self) -> float | None:
        if self.first_token_at is None:
            return None
        return self.first_token_at - self.sent_at

    @property
    def decode_seconds(self) -> float | None:
        if self.first_token_at is None or self.done_at is None:
            return None
        return max(0.0, self.done_at - self.first_token_at)

    @property
    def end_to_end_seconds(self) -> float | None:
        if self.done_at is None:
            return None
        return self.done_at - self.sent_at


def post_stream_completion(
    base_url: str,
    path: str,
    payload: dict,
    *,
    timeout_s: float = 600.0,
    headers: dict | None = None,
) -> StreamResult:
    parsed = urlsplit(base_url)
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    connection = cls(parsed.hostname, port, timeout=timeout_s)
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sent_at = time.perf_counter()
    try:
        connection.request(
            "POST",
            path,
            body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
                **(headers or {}),
            },
        )
        response = connection.getresponse()
        if response.status != 200:
            error_body = response.read().decode("utf-8", errors="replace")
            return StreamResult(
                ok=False,
                status=response.status,
                sent_at=sent_at,
                first_token_at=None,
                done_at=None,
                text="",
                completion_tokens=None,
                usage={},
                error=error_body[:2000],
            )
        first_token_at = None
        done_at = None
        completion_tokens = None
        parts: list[str] = []
        usage: dict = {}
        raw_events: list[dict] = []
        while True:
            line = response.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            raw = line.removeprefix(b"data:").strip()
            if raw == b"[DONE]":
                done_at = time.perf_counter()
                response.read()
                break
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            raw_events.append(event)
            event_usage = event.get("usage")
            if isinstance(event_usage, dict):
                usage = event_usage
                if isinstance(event_usage.get("completion_tokens"), int):
                    completion_tokens = event_usage["completion_tokens"]
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            text = choice.get("text")
            if not isinstance(text, str):
                delta = choice.get("delta") or {}
                text = delta.get("content", "") if isinstance(delta, dict) else ""
            if text:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                parts.append(text)
        return StreamResult(
            ok=True,
            status=200,
            sent_at=sent_at,
            first_token_at=first_token_at,
            done_at=done_at or time.perf_counter(),
            text="".join(parts),
            completion_tokens=completion_tokens,
            usage=usage,
            raw_events=raw_events,
        )
    except (OSError, http.client.HTTPException) as error:
        return StreamResult(
            ok=False,
            status=-1,
            sent_at=sent_at,
            first_token_at=None,
            done_at=None,
            text="",
            completion_tokens=None,
            usage={},
            error=str(error),
        )
    finally:
        connection.close()


def post_json_completion(
    base_url: str,
    path: str,
    payload: dict,
    *,
    timeout_s: float = 600.0,
    headers: dict | None = None,
) -> tuple[int, dict | None, str]:
    """Non-streaming POST, used only as an out-of-band cache-hit proof probe.

    Never used for timed measurements -- TTFT/decode numbers always come from
    `post_stream_completion` so every contender is timed on the same
    request-send -> first-streamed-token boundary. This helper exists solely
    because some runtimes (mlx-lm) only attach cache-hit evidence
    (`usage.prompt_tokens_details.cached_tokens`) to non-streaming responses.
    """
    parsed = urlsplit(base_url)
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    connection = cls(parsed.hostname, port, timeout=timeout_s)
    body = json.dumps({**payload, "stream": False}, separators=(",", ":")).encode("utf-8")
    try:
        connection.request(
            "POST",
            path,
            body=body,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
                **(headers or {}),
            },
        )
        response = connection.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        try:
            return response.status, json.loads(raw), raw
        except json.JSONDecodeError:
            return response.status, None, raw
    except (OSError, http.client.HTTPException) as error:
        return -1, None, str(error)
    finally:
        connection.close()


def get_json(base_url: str, path: str, *, timeout_s: float = 10.0) -> tuple[int, dict | None, str | None]:
    """Best-effort GET returning (status, parsed_json_or_None, raw_text)."""
    parsed = urlsplit(base_url)
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        connection = cls(parsed.hostname, port, timeout=timeout_s)
        connection.request("GET", path)
        response = connection.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        connection.close()
        try:
            return response.status, json.loads(raw), raw
        except json.JSONDecodeError:
            return response.status, None, raw
    except (OSError, http.client.HTTPException) as error:
        return -1, None, str(error)


def free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
