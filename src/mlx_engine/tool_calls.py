"""Qwen3-style ``<tool_call>`` block detection for the OpenAI-compatible chat
response path (see server.py's ``do_POST`` / ``_stream_completion``).

Qwen3's own chat template (see ``server._render_qwen3_chat``) teaches the
model to emit a tool call as plain generated text, e.g.::

    <tool_call>
    {"name": "get_weather", "arguments": {"city": "NYC"}}
    </tool_call>

one block per call, back-to-back with no separator other than whatever
whitespace the model itself generates between them. This module turns that
plain-text convention back into the OpenAI wire shape
(``message.tool_calls[]`` / streamed ``delta.tool_calls[]``) for both
response paths:

- `parse_tool_calls` -- the whole completion text is already in hand
  (non-stream ``/v1/chat/completions``).
- `StreamToolCallBuffer` -- text arrives one small delta at a time and a
  ``<tool_call>`` open tag can straddle two (or many) deltas; plain content
  must still stream token-by-token right up until the first tag appears
  (see server.py's ``_stream_completion``), so this cannot simply buffer
  the entire response before deciding anything.

Both fail OPEN on a malformed block: a ``<tool_call>`` whose inner text
isn't valid ``{"name": ..., "arguments": ...}`` JSON is left in `content`
verbatim (tags included) rather than raising or dropping it. By the time
either of these run, tokens have already been spent generating the
response -- request-shape problems are rejected up front, before
generation, elsewhere in server.py -- so refusing a whole response over one
bad block would waste that generation for nothing a client couldn't just as
well recover from by reading `content` itself.
"""

from __future__ import annotations

import json
import logging
import uuid

logger = logging.getLogger(__name__)

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"


def _new_call_id() -> str:
    # Mirrors do_POST's own request-id shape (short hex, not a full UUID
    # string) -- OpenAI's own call ids are similarly short opaque tokens,
    # not full UUIDs either.
    return f"call_{uuid.uuid4().hex[:24]}"


def _parse_one_tool_call(raw: str) -> dict | None:
    """Parse one ``<tool_call>`` block's inner text into an OpenAI
    ``tool_calls[]`` entry (sans the streaming-only ``index`` field). Returns
    None when `raw` is not a well-formed ``{"name": ..., "arguments": ...}``
    object -- the caller fails open by keeping the original block as literal
    text instead.
    """
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    name = payload.get("name")
    if not isinstance(name, str) or not name:
        return None
    # Qwen3's own template embeds `arguments` as raw JSON when the model (or
    # a replayed history message -- see server._render_qwen3_chat) already
    # supplies it as a string, and re-serializes it otherwise (see the
    # `{%- if tool_call.arguments is string %}` branch in the checkpoint's
    # tokenizer_config.json chat_template). Mirror that here so a dict
    # `arguments` (this parser's normal case: json.loads decoded the whole
    # block, so `arguments` is already a Python object) is turned into the
    # OpenAI wire shape -- arguments is ALWAYS a JSON string on the
    # response, never a nested object -- while a string `arguments` (the
    # model quoting an already-encoded blob) is passed through unchanged
    # rather than double-encoded.
    arguments = payload.get("arguments", {})
    arguments_json = (
        arguments if isinstance(arguments, str) else json.dumps(arguments, separators=(",", ":"))
    )
    return {
        "id": _new_call_id(),
        "type": "function",
        "function": {"name": name, "arguments": arguments_json},
    }


def parse_tool_calls(text: str) -> tuple[str | None, list[dict] | None]:
    """Split a complete (non-streamed) assistant completion into
    ``(content, tool_calls)``.

    `tool_calls` is None when no valid ``<tool_call>`` block is present, in
    which case `content` is `text` completely unchanged (the overwhelmingly
    common plain-chat case takes zero-copy fast path). When at least one
    block parses, `content` is every remaining span of text (verbatim,
    including any malformed block left in place -- see module docstring)
    joined back together and stripped of leading/trailing whitespace, or
    None if that leaves nothing (the pure-tool-call-turn case).
    """
    calls: list[dict] = []
    segments: list[str] = []
    cursor = 0
    while True:
        open_at = text.find(TOOL_CALL_OPEN, cursor)
        if open_at == -1:
            break
        close_at = text.find(TOOL_CALL_CLOSE, open_at)
        if close_at == -1:
            # An opener with no matching closer -- most likely max_tokens cut
            # generation off mid-block. Nothing more to scan for; the
            # trailing text[cursor:] appended below already covers it.
            break
        block_end = close_at + len(TOOL_CALL_CLOSE)
        inner = text[open_at + len(TOOL_CALL_OPEN) : close_at].strip()
        call = _parse_one_tool_call(inner)
        segments.append(text[cursor:open_at])
        if call is None:
            logger.warning(
                "Discarding malformed <tool_call> block (invalid JSON); falling open to "
                "plain text: %r",
                inner[:200],
            )
            segments.append(text[open_at:block_end])
        else:
            calls.append(call)
        cursor = block_end
    segments.append(text[cursor:])
    if not calls:
        return text, None
    content = "".join(segments).strip()
    return (content or None), calls


def _flushable_prefix_length(buffer: str, tag: str) -> int:
    """The largest `n` such that `buffer[n:]` cannot yet be ruled out as a
    growing prefix of `tag` -- i.e. it is safe to emit `buffer[:n]` as real
    content right now, holding back `buffer[n:]` (always shorter than `tag`)
    in case the next delta continues the tag.
    """
    limit = min(len(buffer), len(tag) - 1)
    for length in range(limit, 0, -1):
        if tag.startswith(buffer[-length:]):
            return len(buffer) - length
    return len(buffer)


class StreamToolCallBuffer:
    """Streaming counterpart to `parse_tool_calls` (see module docstring).

    Feed it each raw text delta as the underlying token stream produces it;
    it returns a list of ``(kind, value)`` events to actually send, in
    order, where `kind` is:

    - ``"content"``: `value` is a `str` plain-text delta -- possibly shorter
      than what was just fed, since a trailing suffix that might still grow
      into ``"<tool_call>"`` is held back for the next `feed` call (a
      one-token latency blip on literal ``<`` characters that never turn
      into a real tag, e.g. code containing ``x < 5`` -- an unavoidable cost
      of detecting a tag that can straddle delta boundaries, and never loses
      or reorders any text).
    - ``"tool_call"``: `value` is an OpenAI ``tool_calls[]`` entry dict,
      already carrying a freshly assigned ``"index"``.

    Call `flush()` once after the underlying stream ends to fail-open
    whatever is still buffered (a ``<tool_call>`` that never closed, or a
    held-back partial-tag suffix that never resolved -- both most likely
    from `max_tokens` cutting generation short) back to plain content,
    mirroring `parse_tool_calls`' own fail-open behavior for the same
    situation in the non-stream path.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._in_tool_call = False
        self._next_index = 0

    def feed(self, text: str) -> list[tuple[str, object]]:
        self._buffer += text
        events: list[tuple[str, object]] = []
        while True:
            if not self._in_tool_call:
                open_at = self._buffer.find(TOOL_CALL_OPEN)
                if open_at == -1:
                    safe_end = _flushable_prefix_length(self._buffer, TOOL_CALL_OPEN)
                    if safe_end:
                        events.append(("content", self._buffer[:safe_end]))
                    self._buffer = self._buffer[safe_end:]
                    return events
                if open_at:
                    events.append(("content", self._buffer[:open_at]))
                self._buffer = self._buffer[open_at:]
                self._in_tool_call = True
                continue
            close_at = self._buffer.find(TOOL_CALL_CLOSE)
            if close_at == -1:
                return events
            block_end = close_at + len(TOOL_CALL_CLOSE)
            inner = self._buffer[len(TOOL_CALL_OPEN) : close_at].strip()
            block = self._buffer[:block_end]
            self._buffer = self._buffer[block_end:]
            self._in_tool_call = False
            call = _parse_one_tool_call(inner)
            if call is None:
                logger.warning(
                    "Discarding malformed <tool_call> block (invalid JSON); falling open to "
                    "plain text: %r",
                    inner[:200],
                )
                events.append(("content", block))
            else:
                events.append(("tool_call", {"index": self._next_index, **call}))
                self._next_index += 1
            continue

    def flush(self) -> list[tuple[str, object]]:
        if not self._buffer:
            return []
        remaining = self._buffer
        self._buffer = ""
        self._in_tool_call = False
        return [("content", remaining)]
