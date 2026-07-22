"""Wall-clock-budgeted SSE streaming clients.

Campaign 1's `bench.util.post_stream_completion` waits for a request to
finish (up to a generous static ceiling, default 600s) -- exactly right for
a speed-parity ladder with a forced, small, exact token count. Campaign 2's
registered protocol needs the harness itself to enforce a wall-clock cutoff
by abandoning the HTTP request client-side, not by hoping `max_tokens` lines
up with a time budget.

Two public functions, two protocols (see run_campaign2.py's `--protocol`):

- `stream_chat_with_checkpoints` (default protocol, "checkpointed"): ONE
  15-minute, budget-blind trajectory per (engine, task); the outcomes at
  1/5/15 minutes are CHECKPOINTS on that single stream, not independent
  replays. the review ruling, 2026-07-19: "the three budgets are cutoffs of the
  same trajectory, and success is absorbing" -- this is what eliminates the
  cache/session-warmth confound entirely (there is no replay to warm up
  from). See the campaign-2 pre-registration's
  corresponding amendment.
- `stream_chat_until_budget` (legacy protocol, "tiered", `--protocol
  tiered`): a single hard cutoff at one budget -- kept only for a possible
  future MULTI-ATTEMPT arm (e.g. trailbrake self-review at larger budgets),
  which needs its own separate registration and validated symmetric
  cache-clearing across both engines before it can run at all (the external reviewer's
  validity condition (c); run_campaign2.py enforces this as a hard guard,
  not just documentation).

Both functions share the same underlying worker: a background thread runs
the blocking http.client SSE read loop while the caller's thread polls a
deadline (or a series of deadlines) and can snapshot the accumulated text
under a lock at any point without disturbing the worker. Neither engine's
SSE stream attaches a `usage` object to anything but its FINAL event
(confirmed by reading both c/openai_server.py's `event()`/`usage_marker`
handling and trailbrake's src/mlx_engine/server.py's `_stream_completion`),
so a snapshot taken before natural completion never has a server-reported
completion-token count -- recorded as `None`, never estimated.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit


def _new_state() -> dict:
    return {
        "status": None,
        "first_token_at": None,
        "natural_done_at": None,
        "text_parts": [],
        "completion_tokens": None,
        "usage": {},
        "finish_reason": None,
        "error": None,
        "raw_event_count": 0,
        "thread_done": False,
    }


def _start_worker(base_url: str, path: str, payload: dict, headers: dict | None, connect_timeout_s: float):
    """Spawn the shared SSE-reading worker thread. Returns (connection,
    state, lock, thread, sent_at). The worker only ever APPENDS to `state`
    under `lock`; callers snapshot whatever they need under the same lock
    without ever stopping or slowing the worker down."""
    parsed = urlsplit(base_url)
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=connect_timeout_s)
    state = _new_state()
    lock = threading.Lock()
    sent_at = time.monotonic()

    def worker() -> None:
        try:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            connection.request(
                "POST", path, body=body,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                    **(headers or {}),
                },
            )
            response = connection.getresponse()
            with lock:
                state["status"] = response.status
            if response.status != 200:
                error_body = response.read().decode("utf-8", errors="replace")
                with lock:
                    state["error"] = error_body[:2000]
                return
            while True:
                line = response.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                raw = line.removeprefix(b"data:").strip()
                if raw == b"[DONE]":
                    with lock:
                        state["natural_done_at"] = time.monotonic()
                    break
                if not raw:
                    continue
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                with lock:
                    state["raw_event_count"] += 1
                event_usage = event.get("usage")
                if isinstance(event_usage, dict):
                    with lock:
                        state["usage"] = event_usage
                        if isinstance(event_usage.get("completion_tokens"), int):
                            state["completion_tokens"] = event_usage["completion_tokens"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    with lock:
                        state["finish_reason"] = choice["finish_reason"]
                text = choice.get("text")
                if not isinstance(text, str):
                    delta = choice.get("delta") or {}
                    # Only `content` counts as real answer text. iliria's
                    # keepalive pump (openai_server.py's `_keepalive`) emits
                    # delta={"reasoning_content": "."} pings during long
                    # silent stretches (e.g. cold prefill) specifically so
                    # they do NOT land here and pollute the accumulated
                    # answer.
                    text = delta.get("content", "") if isinstance(delta, dict) else ""
                if text:
                    with lock:
                        if state["first_token_at"] is None:
                            state["first_token_at"] = time.monotonic()
                        state["text_parts"].append(text)
        except Exception as error:  # noqa: BLE001 -- this thread must never
            # propagate into the interpreter's default unhandled-exception
            # path; every failure, INCLUDING a deliberate connection.close()
            # a caller uses to unblock a truncated read, is recorded here
            # and the thread exits normally either way.
            with lock:
                if state["error"] is None:
                    state["error"] = f"{type(error).__name__}: {error}"
        finally:
            with lock:
                state["thread_done"] = True

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return connection, state, lock, thread, sent_at


def _snapshot(state: dict, lock: threading.Lock) -> dict:
    with lock:
        return {
            "text": "".join(state["text_parts"]),
            "status": state["status"],
            "first_token_at": state["first_token_at"],
            "completion_tokens": state["completion_tokens"],
            "usage": dict(state["usage"]),
            "finish_reason": state["finish_reason"],
            "error": state["error"],
            "raw_event_count": state["raw_event_count"],
            "natural_done_at": state["natural_done_at"],
            "thread_done": state["thread_done"],
        }


def _force_close_without_waiting(connection) -> None:
    """Best-effort: closes the local socket immediately (a FIN reaches the
    server promptly at the TCP level either way, which is what actually
    matters -- both engines check for a disconnected client mid-stream, so a
    prompt close is what stops the SERVER from burning real wall-clock/
    energy generating into a socket nobody is reading anymore). Deliberately
    never joins the worker thread afterward: its blocked socket read is not
    guaranteed to unblock immediately just because another thread closed the
    connection object (observed empirically: on this platform it can take
    several seconds). The worker is always a daemon thread, so it can never
    block process exit; whatever text was already snapshotted before this
    call is unaffected either way."""
    try:
        connection.close()
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------
# Legacy "tiered" protocol: one hard cutoff at one budget.
# --------------------------------------------------------------------------


@dataclass
class BudgetedStreamResult:
    ok: bool
    status: int | None
    sent_at: float  # time.monotonic() at request send
    first_token_at: float | None
    done_at: float  # time.monotonic() when this result was finalized (natural end OR truncation)
    text: str
    text_length_chars: int
    completion_tokens: int | None
    usage: dict
    finish_reason: str | None
    truncated_by_budget: bool
    error: str | None = None
    raw_event_count: int = 0

    @property
    def ttft_seconds(self) -> float | None:
        if self.first_token_at is None:
            return None
        return self.first_token_at - self.sent_at

    @property
    def decode_seconds(self) -> float | None:
        if self.first_token_at is None:
            return None
        return max(0.0, self.done_at - self.first_token_at)

    @property
    def end_to_end_seconds(self) -> float:
        return self.done_at - self.sent_at


def stream_chat_until_budget(
    base_url: str,
    path: str,
    payload: dict,
    *,
    budget_seconds: float,
    headers: dict | None = None,
    connect_timeout_s: float = 30.0,
    join_poll_interval_s: float = 0.25,
) -> BudgetedStreamResult:
    """LEGACY ("tiered" protocol only -- see module docstring). POST
    `payload` and stream an SSE response, accumulating `delta.content` /
    `text` chunks, until EITHER the server naturally finishes (`data:
    [DONE]`) OR `budget_seconds` of wall-clock time elapses -- whichever
    comes first. Never raises for ordinary network/HTTP failures; those come
    back as `ok=False` with `.error` set."""
    connection, state, lock, thread, sent_at = _start_worker(base_url, path, payload, headers, connect_timeout_s)
    deadline = sent_at + budget_seconds

    truncated = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            snap = _snapshot(state, lock)
            if not (snap["thread_done"] or snap["natural_done_at"] is not None):
                truncated = True
            break
        thread.join(timeout=min(join_poll_interval_s, remaining))
        snap = _snapshot(state, lock)
        if snap["thread_done"] or snap["natural_done_at"] is not None:
            break

    done_at = snap["natural_done_at"] if snap["natural_done_at"] is not None else time.monotonic()
    finish_reason = snap["finish_reason"]
    if truncated:
        finish_reason = "budget_truncated"
        _force_close_without_waiting(connection)

    ok = (snap["status"] == 200) and (snap["error"] is None or truncated)
    return BudgetedStreamResult(
        ok=ok,
        status=snap["status"],
        sent_at=sent_at,
        first_token_at=snap["first_token_at"],
        done_at=done_at,
        text=snap["text"],
        text_length_chars=len(snap["text"]),
        completion_tokens=snap["completion_tokens"],
        usage=snap["usage"],
        finish_reason=finish_reason,
        truncated_by_budget=truncated,
        error=snap["error"] if not truncated else None,
        raw_event_count=snap["raw_event_count"],
    )


# --------------------------------------------------------------------------
# Default "checkpointed" protocol: one trajectory, several checkpoints.
# --------------------------------------------------------------------------


@dataclass
class Checkpoint:
    checkpoint_seconds: float          # the nominal budget boundary (e.g. 60, 300, 900)
    snapshot_at_seconds: float         # ACTUAL elapsed time the snapshot reflects: equals
                                       # checkpoint_seconds if still running then, or the
                                       # earlier natural-completion time if it already finished
    text: str
    completion_tokens: int | None      # only non-None if this snapshot coincides with natural
                                       # completion (usage is only ever sent on the final event)
    natural_completion: bool           # True: the stream had already reached `[DONE]` by this point
    truncated: bool                    # True: this was the LAST checkpoint and the stream was
                                       # force-stopped here (still running, budget exhausted)


@dataclass
class CheckpointedStreamResult:
    ok: bool
    status: int | None
    sent_at: float
    checkpoints: list[Checkpoint]
    final_usage: dict
    finish_reason: str | None
    error: str | None = None
    raw_event_count: int = 0


def stream_chat_with_checkpoints(
    base_url: str,
    path: str,
    payload: dict,
    *,
    checkpoint_seconds: list[float],
    headers: dict | None = None,
    connect_timeout_s: float = 30.0,
    join_poll_interval_s: float = 0.25,
) -> CheckpointedStreamResult:
    """Default ("checkpointed") protocol. Sends ONE request and streams ONE
    continuous trajectory up to `max(checkpoint_seconds)` of wall-clock time
    (or natural completion, whichever comes first) -- NOT a series of
    separate requests. Along the way, takes a text snapshot at each
    ascending checkpoint boundary; once natural completion is observed, all
    REMAINING checkpoints reuse that same final snapshot (no more waiting is
    needed once the model is done talking). This is what makes "success is
    absorbing" mechanical rather than assumed: run_campaign2.py's
    `derive_budget_outcomes` scores each DISTINCT snapshot once and combines
    them, rather than re-running three independent trials."""
    connection, state, lock, thread, sent_at = _start_worker(base_url, path, payload, headers, connect_timeout_s)
    ordered = sorted(checkpoint_seconds)
    checkpoints: list[Checkpoint] = []
    finished_early = False
    last_snap = None

    for index, cp_seconds in enumerate(ordered):
        deadline = sent_at + cp_seconds
        while True:
            snap = _snapshot(state, lock)
            if snap["thread_done"] or snap["natural_done_at"] is not None:
                finished_early = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(timeout=min(join_poll_interval_s, remaining))
        last_snap = snap

        if finished_early:
            natural_at = (
                (snap["natural_done_at"] - sent_at) if snap["natural_done_at"] is not None else cp_seconds
            )
            final_text = snap["text"]
            final_tokens = snap["completion_tokens"]
            # This checkpoint, and every LARGER one, share the identical
            # final snapshot -- the model is done; nothing more will arrive.
            for remaining_cp in ordered[index:]:
                checkpoints.append(Checkpoint(
                    checkpoint_seconds=remaining_cp, snapshot_at_seconds=natural_at, text=final_text,
                    completion_tokens=final_tokens, natural_completion=True, truncated=False,
                ))
            break
        else:
            # Still running at this checkpoint boundary: snapshot the
            # partial text and move on to the NEXT checkpoint (the worker
            # keeps running uninterrupted).
            is_last = index == len(ordered) - 1
            checkpoints.append(Checkpoint(
                checkpoint_seconds=cp_seconds, snapshot_at_seconds=cp_seconds, text=snap["text"],
                completion_tokens=None, natural_completion=False, truncated=is_last,
            ))
            if is_last:
                _force_close_without_waiting(connection)

    finish_reason = last_snap["finish_reason"] if last_snap else None
    if checkpoints and checkpoints[-1].truncated:
        finish_reason = "budget_truncated"

    ok = (last_snap["status"] == 200) and (last_snap["error"] is None or (checkpoints and checkpoints[-1].truncated)) if last_snap else False
    return CheckpointedStreamResult(
        ok=ok,
        status=last_snap["status"] if last_snap else None,
        sent_at=sent_at,
        checkpoints=checkpoints,
        final_usage=last_snap["usage"] if last_snap and last_snap["natural_done_at"] is not None else {},
        finish_reason=finish_reason,
        error=(last_snap["error"] if last_snap and not (checkpoints and checkpoints[-1].truncated) else None),
        raw_event_count=last_snap["raw_event_count"] if last_snap else 0,
    )
