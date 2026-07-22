#!/usr/bin/env python3
"""Run one strict, client-observed OpenAI streaming benchmark target."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import statistics
import time
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit


@dataclass(frozen=True, slots=True)
class Measurement:
    run: int
    completion_tokens: int
    time_to_first_token_seconds: float
    decode_seconds: float
    decode_tokens_per_second: float
    end_to_end_seconds: float
    request_tokens_per_second: float
    output_sha256: str


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _connection(base_url: str, timeout: float):
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("base URL must be an absolute http(s) URL")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    return cls(parsed.hostname, port, timeout=timeout), parsed.path.rstrip("/")


def _measure(connection, path: str, payload: dict, run: int) -> Measurement:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    started = time.perf_counter()
    connection.request(
        "POST",
        path,
        body=body,
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
    )
    response = connection.getresponse()
    if response.status != 200:
        error = response.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {response.status}: {error[:1000]}")

    first_at = None
    finished_at = None
    completion_tokens = None
    parts: list[str] = []
    while True:
        line = response.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        raw = line.removeprefix(b"data:").strip()
        if raw == b"[DONE]":
            finished_at = time.perf_counter()
            # Drain the terminating chunk so http.client can safely reuse the
            # persistent connection for the next measured request.
            response.read()
            break
        if not raw:
            continue
        event = json.loads(raw)
        usage = event.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
            completion_tokens = usage["completion_tokens"]
        choices = event.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        text = choice.get("text")
        if not isinstance(text, str):
            delta = choice.get("delta") or {}
            text = delta.get("content", "") if isinstance(delta, dict) else ""
        if text:
            if first_at is None:
                first_at = time.perf_counter()
            parts.append(text)

    if first_at is None or finished_at is None:
        raise RuntimeError("stream ended without both content and [DONE]")
    if completion_tokens is None:
        raise RuntimeError("stream did not report usage.completion_tokens")
    expected = int(payload["max_tokens"])
    if completion_tokens != expected:
        raise RuntimeError(f"server emitted {completion_tokens} tokens; expected {expected}")

    decode_seconds = finished_at - first_at
    end_to_end = finished_at - started
    output = "".join(parts).encode("utf-8")
    return Measurement(
        run=run,
        completion_tokens=completion_tokens,
        time_to_first_token_seconds=first_at - started,
        decode_seconds=decode_seconds,
        decode_tokens_per_second=(completion_tokens - 1) / decode_seconds,
        end_to_end_seconds=end_to_end,
        request_tokens_per_second=completion_tokens / end_to_end,
        output_sha256=hashlib.sha256(output).hexdigest(),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Implement an LRU cache in Python")
    parser.add_argument("--tokens", type=_positive, default=112)
    parser.add_argument("--warmups", type=_non_negative, default=2)
    parser.add_argument("--runs", type=_positive, default=5)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    connection, prefix = _connection(args.base_url, args.timeout)
    path = f"{prefix}/v1/completions"
    payload = {
        "model": args.model,
        "prompt": args.prompt,
        "max_tokens": args.tokens,
        "min_tokens": args.tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        for index in range(args.warmups):
            _measure(connection, path, payload, -(index + 1))
        rows = [_measure(connection, path, payload, index + 1) for index in range(args.runs)]
    finally:
        connection.close()

    for row in rows:
        print(json.dumps(asdict(row), separators=(",", ":")))
    hashes = {row.output_sha256 for row in rows}
    decode = [row.decode_tokens_per_second for row in rows]
    e2e = [row.request_tokens_per_second for row in rows]
    ttft = [row.time_to_first_token_seconds for row in rows]
    summary = {
        "runs": args.runs,
        "tokens_per_run": args.tokens,
        "output_hash_stable": len(hashes) == 1,
        "output_sha256": next(iter(hashes)) if len(hashes) == 1 else sorted(hashes),
        "median_decode_tokens_per_second": statistics.median(decode),
        "min_decode_tokens_per_second": min(decode),
        "max_decode_tokens_per_second": max(decode),
        "decode_coefficient_of_variation": statistics.pstdev(decode) / statistics.mean(decode),
        "median_request_tokens_per_second": statistics.median(e2e),
        "median_ttft_seconds": statistics.median(ttft),
    }
    print(json.dumps({"summary": summary}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
