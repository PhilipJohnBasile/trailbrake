"""Dimension (c): TOOL-CALL / FORMAT adherence.

Tool-calling is scored against the checkpoint's OWN native convention, not a
generic/assumed one: this checkpoint's `tokenizer_config.json` chat template
was read directly (not recalled from memory) and renders a `tools=[...]`
list into a `<tools>...</tools>` system block, instructing the model to
reply with `<tool_call>\\n{"name": <fn>, "arguments": <json>}\\n</tool_call>`
(the standard Hermes/Qwen function-calling convention -- confirmed on THIS
repo's actual trailbrake checkpoint, not assumed). `bench.quality_floor.common
.render_chat_prompt` passes `tools=` straight through to that same template
via `mlx_engine.server._render_qwen3_chat`, so a tool-calling task here
exercises the exact code path a real tool-using request would.

Plain JSON-format tasks are a second, simpler instruction-following check:
respond with strict, schema-conformant (sometimes exactly-value-checkable)
JSON and nothing else -- no tool-calling machinery involved, just "can this
model still follow a rigid output-format instruction after pruning."

Every verifier here is a mechanical parse + structural/value check (json.loads
plus dict/list comparisons) -- no judgment call, no LLM grading, matching
this repo's campaign2 scoring discipline exactly.
"""

from __future__ import annotations

import json
import re

from .common import strip_think_blocks

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TOOL_CALL_TASKS: list[dict] = [
    {
        "id": "qf-tool-weather",
        "prompt": "What's the current weather in Boston, in Fahrenheit? Use the get_weather tool to find out -- do not guess.",
        "tool_schema": {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City and state, e.g. 'Boston, MA'"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location", "unit"],
                },
            },
        },
        "expected_name": "get_weather",
        "required_arg_keys": ["location", "unit"],
    },
    {
        "id": "qf-tool-flights",
        "prompt": "Find flights from JFK to LAX departing on 2026-08-01. Use the search_flights tool.",
        "tool_schema": {
            "type": "function",
            "function": {
                "name": "search_flights",
                "description": "Search for flights between two airports on a given date.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {"type": "string", "description": "Origin airport code"},
                        "destination": {"type": "string", "description": "Destination airport code"},
                        "date": {"type": "string", "description": "Departure date, YYYY-MM-DD"},
                    },
                    "required": ["origin", "destination", "date"],
                },
            },
        },
        "expected_name": "search_flights",
        "required_arg_keys": ["origin", "destination", "date"],
    },
    {
        "id": "qf-tool-calendar",
        "prompt": "Schedule a 'Team Sync' meeting starting at 2026-08-01T15:00:00 for 30 minutes. Use the create_calendar_event tool.",
        "tool_schema": {
            "type": "function",
            "function": {
                "name": "create_calendar_event",
                "description": "Create a calendar event.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "start_time": {"type": "string", "description": "ISO-8601 timestamp"},
                        "duration_minutes": {"type": "integer"},
                    },
                    "required": ["title", "start_time", "duration_minutes"],
                },
            },
        },
        "expected_name": "create_calendar_event",
        "required_arg_keys": ["title", "start_time", "duration_minutes"],
    },
    {
        "id": "qf-tool-shell",
        "prompt": "List the files in the current directory. Use the run_shell_command tool.",
        "tool_schema": {
            "type": "function",
            "function": {
                "name": "run_shell_command",
                "description": "Run a shell command and return its output.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
        "expected_name": "run_shell_command",
        "required_arg_keys": ["command"],
    },
]

JSON_FORMAT_TASKS: list[dict] = [
    {
        "id": "qf-json-incident",
        "prompt": (
            "Summarize the following incident in a JSON object with exactly two keys: "
            '"summary" (a one-sentence string) and "severity" (one of "low", "medium", "high"). '
            "Incident: 'The staging database ran out of disk space at 3am and the nightly backup "
            "job failed silently.' Respond with ONLY the JSON object, no other text."
        ),
        "validator": {
            "kind": "object_keys_with_enum",
            "required_keys": ["summary", "severity"],
            "enum_field": "severity",
            "enum_values": ["low", "medium", "high"],
        },
    },
    {
        "id": "qf-json-arithmetic",
        "prompt": (
            "Given the two numbers 47 and 81, respond with ONLY a JSON object with exactly two "
            'keys: "sum" (integer) and "product" (integer). No other text.'
        ),
        "validator": {"kind": "object_exact_values", "expected": {"sum": 128, "product": 3807}},
    },
    {
        "id": "qf-json-primes",
        "prompt": "List the first 5 prime numbers as a JSON array of integers. Respond with ONLY the JSON array, no other text.",
        "validator": {"kind": "array_exact_values", "expected": [2, 3, 5, 7, 11]},
    },
    {
        "id": "qf-json-status",
        "prompt": (
            'Respond with ONLY a JSON object with exactly one key, "status", whose value must be '
            'the literal string "ok". No other text.'
        ),
        "validator": {"kind": "object_exact_values", "expected": {"status": "ok"}},
    },
]

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_tool_calls(text: str) -> list[dict]:
    """Every well-formed `<tool_call>{...}</tool_call>` block, in document
    order, each parsed as JSON. Malformed JSON inside a tag is silently
    dropped from the returned list (not raised) -- `score_tool_call_task`
    treats zero extracted calls the same as a missing tag: FAIL with a
    stated reason, never a crash."""
    cleaned = strip_think_blocks(text)
    calls = []
    for match in _TOOL_CALL_RE.finditer(cleaned):
        try:
            parsed = json.loads(match.group(1).strip())
        except (ValueError, TypeError):
            continue
        if isinstance(parsed, dict):
            calls.append(parsed)
    return calls


def extract_json(text: str):
    """Best-effort JSON extraction: try the cleaned response verbatim first
    (the fixtures all ask for "ONLY the JSON, no other text"), then a fenced
    ```json block if present, then the outermost {...}/[...] span as a last
    resort. Returns None if nothing parses -- deliberately not a lenient/
    fuzzy JSON5-style parser, since this dimension exists specifically to
    check STRICT format adherence."""
    cleaned = strip_think_blocks(text).strip()
    attempts = [cleaned]
    fence_matches = _FENCE_RE.findall(cleaned)
    if fence_matches:
        attempts.append(fence_matches[-1].strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = cleaned.find(opener), cleaned.rfind(closer)
        if start != -1 and end != -1 and end > start:
            attempts.append(cleaned[start : end + 1].strip())
    for attempt in attempts:
        try:
            return json.loads(attempt)
        except (ValueError, TypeError):
            continue
    return None


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_tool_call_task(task: dict, response_text: str) -> dict:
    calls = extract_tool_calls(response_text)
    base = {"task_id": task["id"], "calls_found": len(calls)}
    if not calls:
        return {**base, "passed": False, "reason": "no well-formed <tool_call>{...}</tool_call> block found"}
    call = calls[-1]  # last occurrence -- tolerant of a model that revises itself mid-response
    name = call.get("name")
    arguments = call.get("arguments")
    if name != task["expected_name"]:
        return {**base, "passed": False, "reason": f"tool_call name {name!r} != expected {task['expected_name']!r}"}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, TypeError):
            return {**base, "passed": False, "reason": "arguments was a string that did not parse as JSON"}
    if not isinstance(arguments, dict):
        return {**base, "passed": False, "reason": f"arguments was not a JSON object (got {type(arguments).__name__})"}
    missing = [key for key in task["required_arg_keys"] if key not in arguments]
    if missing:
        return {**base, "passed": False, "reason": f"missing required argument keys: {missing}", "arguments": arguments}
    return {**base, "passed": True, "reason": "ok", "name": name, "arguments": arguments}


def _validate_json_format(task: dict, parsed) -> tuple[bool, str]:
    validator = task["validator"]
    kind = validator["kind"]
    if kind == "object_keys_with_enum":
        if not isinstance(parsed, dict):
            return False, f"expected a JSON object, got {type(parsed).__name__}"
        missing = [key for key in validator["required_keys"] if key not in parsed]
        if missing:
            return False, f"missing keys: {missing}"
        extra = [key for key in parsed if key not in validator["required_keys"]]
        if extra:
            return False, f"unexpected extra keys: {extra}"
        enum_field = validator.get("enum_field")
        if enum_field and parsed.get(enum_field) not in validator["enum_values"]:
            return False, f"{enum_field}={parsed.get(enum_field)!r} not in {validator['enum_values']}"
        return True, "ok"
    if kind == "object_exact_values":
        if not isinstance(parsed, dict):
            return False, f"expected a JSON object, got {type(parsed).__name__}"
        if parsed != validator["expected"]:
            return False, f"expected {validator['expected']!r}, got {parsed!r}"
        return True, "ok"
    if kind == "array_exact_values":
        if not isinstance(parsed, list):
            return False, f"expected a JSON array, got {type(parsed).__name__}"
        if parsed != validator["expected"]:
            return False, f"expected {validator['expected']!r}, got {parsed!r}"
        return True, "ok"
    raise ValueError(f"unknown json-format validator kind: {kind!r}")


def score_json_format_task(task: dict, response_text: str) -> dict:
    parsed = extract_json(response_text)
    if parsed is None:
        return {"task_id": task["id"], "passed": False, "reason": "response did not contain parseable JSON"}
    ok, reason = _validate_json_format(task, parsed)
    return {"task_id": task["id"], "passed": ok, "reason": reason, "parsed": parsed}


def score_tool_format_dimension(engine, render_prompt, *, max_tokens: int = 300) -> dict:
    """`render_prompt` is a bench.quality_floor.common.ChatRenderer. Tool-call
    tasks pass `tools=[task["tool_schema"]]` through to it; JSON-format tasks
    do not use tool-calling at all (plain instruction-following)."""
    tool_results = []
    for task in TOOL_CALL_TASKS:
        prompt_text = render_prompt(task["prompt"], tools=[task["tool_schema"]])
        response_text, stats = engine.generate_with_stats(
            prompt_text, max_tokens=max_tokens, temperature=0.0, top_p=1.0, stop_on_eos=True
        )
        result = score_tool_call_task(task, response_text)
        result["generated_tokens"] = stats.generated_tokens
        tool_results.append(result)

    format_results = []
    for task in JSON_FORMAT_TASKS:
        prompt_text = render_prompt(task["prompt"])
        response_text, stats = engine.generate_with_stats(
            prompt_text, max_tokens=max_tokens, temperature=0.0, top_p=1.0, stop_on_eos=True
        )
        result = score_json_format_task(task, response_text)
        result["generated_tokens"] = stats.generated_tokens
        format_results.append(result)

    n_tool, n_format = len(tool_results), len(format_results)
    return {
        "tool_call_adherence_rate": sum(1 for r in tool_results if r["passed"]) / n_tool if n_tool else float("nan"),
        "json_format_adherence_rate": sum(1 for r in format_results if r["passed"]) / n_format if n_format else float("nan"),
        "tool_call_results": tool_results,
        "json_format_results": format_results,
    }
