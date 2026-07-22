"""macOS thermal-pressure signal for the certification run's per-block
thermal trace (the WOUNDED sweep's confound #1, "was a monotonic thermal
drift falling on one arm," is only checkable at all if SOMETHING records
thermal state alongside each block).

Signal chosen: ``pmset -g therm``, ONLY. Every alternative below was
verified directly on the development box (an Apple M5 Max, arm64) before
being ruled out -- not assumed from memory:

  - ``pmset -g thermlog`` -- HANGS. A live invocation during this harness's
    own development did not return and had to be killed by the caller's
    2-minute timeout. Never call it from an unattended multi-hour
    certification run.
  - ``sysctl machdep.xcpm.cpu_thermal_level`` -- Intel-only. Confirmed
    ``sysctl: unknown oid`` on this box; ``xcpm`` is the Intel X86 Power
    Management subsystem and does not exist on Apple Silicon.
  - ``sysctl -a | grep -i thermal`` -- confirmed EMPTY (zero matching keys
    anywhere in the arm64 sysctl tree on this box).
  - ``powermetrics --samplers thermal`` -- requires sudo; under a normal
    (non-root) harness invocation this either fails outright or blocks on
    an interactive password prompt. A protocol that must run unattended for
    hours cannot risk blocking on stdin, so this is excluded even though it
    would otherwise be a richer signal.

``pmset -g therm`` needs no privilege escalation and returned in ~7ms
averaged over 5 back-to-back calls measured directly on this box -- cheap
enough to call before AND after every single block. Its output has two
possible shapes, both handled by `parse_thermal_text` below (and both
exercised by --self-test on mock text, never by mutating the real machine's
thermal state):

  1. ``Note: No <thing> has been recorded`` -- the NOMINAL / never-triggered
     state. This is the ACTUAL live output captured on this development box
     while this harness was being built (no thermal or performance warning
     had ever been recorded there) -- reproduced verbatim as --self-test's
     first fixture, not invented.
  2. ``<Key_Name>	= <value>`` -- the populated state once a warning HAS
     been recorded (Apple's documented pmset(1) therm fields, e.g.
     CPU_Speed_Limit, CPU_Scheduler_Limit, CPU_Available_CPUs). NOT observed
     live on this box (nothing had thermally throttled at build time), so
     this path is exercised only by --self-test's synthetic fixture -- see
     that fixture for this honesty caveat repeated at the point of use.
"""

from __future__ import annotations

import re
import subprocess
import time
from typing import Any

PMSET_THERM_ARGS: tuple[str, ...] = ("pmset", "-g", "therm")
# Generous vs. the ~7ms observed -- exists purely so a future, unexplained
# hang (like `-g thermlog`'s) degrades to a recorded error instead of
# stalling an hours-long certification run.
PMSET_TIMEOUT_SECONDS = 5.0

_NOTE_RE = re.compile(r"^Note:\s*(.+)$")
_FIELD_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_ ]*?)\s*=\s*(.+)$")


def parse_thermal_text(raw: str) -> dict[str, Any]:
    """Pure parser (no subprocess) -- takes `pmset -g therm`'s stdout text
    and returns a structured snapshot. Never raises on an unrecognized
    line; it is kept verbatim in `unparsed` instead of being silently
    dropped, so a future macOS version changing this output shows up in the
    JSON rather than quietly losing data."""
    notes: list[str] = []
    fields: dict[str, Any] = {}
    unparsed: list[str] = []
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        note_match = _NOTE_RE.match(line)
        if note_match:
            notes.append(note_match.group(1).strip())
            continue
        field_match = _FIELD_RE.match(line)
        if field_match:
            key, value = field_match.group(1).strip(), field_match.group(2).strip()
            fields[key] = _coerce(value)
            continue
        unparsed.append(line)
    return {
        "notes": notes,
        "fields": fields,
        "unparsed": unparsed,
        "any_warning_recorded": len(fields) > 0,
    }


def _coerce(value: str) -> Any:
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def read_thermal_snapshot(*, label: str = "") -> dict[str, Any]:
    """Real invocation: shells out to `pmset -g therm` with a hard timeout
    (see module docstring -- `-g thermlog` hangs, so every call here
    defends against that even though `-g therm` itself has never hung in
    testing) and parses it. `label` is caller-supplied context (e.g.
    "length=512 block=3 arm=dense phase=before") threaded straight into the
    snapshot so a reader of the thermal series never has to cross-reference
    indices against the blocks list."""
    timestamp = time.time()
    raw = ""
    error: str | None = None
    try:
        result = subprocess.run(
            PMSET_THERM_ARGS, capture_output=True, text=True, timeout=PMSET_TIMEOUT_SECONDS
        )
        raw = result.stdout
        if result.returncode != 0:
            error = f"pmset exited {result.returncode}: {result.stderr.strip()}"
    except subprocess.TimeoutExpired:
        error = f"pmset -g therm timed out after {PMSET_TIMEOUT_SECONDS}s"
    except FileNotFoundError:
        error = "pmset not found (not macOS?)"

    snapshot = parse_thermal_text(raw) if raw else {
        "notes": [], "fields": {}, "unparsed": [], "any_warning_recorded": False,
    }
    snapshot["label"] = label
    snapshot["timestamp"] = timestamp
    snapshot["raw"] = raw
    snapshot["error"] = error
    return snapshot
