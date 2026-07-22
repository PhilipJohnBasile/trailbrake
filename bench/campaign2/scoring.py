"""Campaign 2 verifier implementations.

Every task fixture under bench/campaign2/tasks/*.json names exactly one
"scoring.method". This module implements all four permitted methods and
nothing else -- the harness-authoring brief requires every task to carry an
automated verifier (exact-match, unit-test-on-generated-code, regex/numeric
tolerance, or checklist-scored-by-script) and forbids human- or judge-model-
scored tasks. This is a stricter reading than the campaign registration's own
fallback ("otherwise blind rubric by a judge model (Sonnet)") -- see the
registration amendment for the rationale.

Every verifier here is unit-testable without a model: tests/test_campaign2_
scoring.py feeds each method canned response strings (a "correct" one and one
or more "wrong" ones per task) and asserts on the verdict. Nothing in this
module makes a network call, spawns a server, or imports mlx/mlx_engine.

Calibration notes (why each method looks the way it does):

- exact_match / numeric_tolerance both key off a single required marker line,
  "FINAL ANSWER: <value>", pinned in every math/analysis task's own prompt
  text. This is the standard technique automated LLM-eval harnesses use to
  make free-form generation machine-checkable (compare GSM8K's "#### <answer>"
  convention) -- it tolerates any amount of shown work before the marker
  while keeping extraction unambiguous and regex-based, never fuzzy string
  matching against prose. Only the LAST occurrence of the marker is used, in
  case a model restates or revises its answer earlier in the response (this
  also matches the self-review orchestration strategy in run_campaign2.py,
  where a later line is a deliberate revision of an earlier one).
- Both methods strip <think>...</think> spans before searching for the
  marker, defensively, even though every request in run_campaign2.py sends
  `enable_thinking`/`reasoning_effort` unset (thinking OFF by default on both
  engines per their own server code) -- a model that emits a stray think
  block anyway must not have it accidentally swallow or precede the intended
  final marker.
- unit_test runs candidate code in a FRESH SUBPROCESS with a hard wall-clock
  timeout (never in-process `exec`). Model-generated code is untrusted input
  from the harness's point of view -- an infinite loop or runaway allocation
  in a candidate solution must not be able to hang or crash the campaign
  runner itself.
- checklist_script exists for tasks where the "correct" answer is a small set
  of independent facts rather than one scalar (e.g. an ordered list, or a
  short structured summary) -- every check is a plain substring/ordering test
  over the response text, never a semantic or fuzzy judgment call.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class VerifierResult:
    method: str
    passed: bool
    score: float  # 0.0-1.0; 1.0/0.0 for binary methods, fractional for checklist_script
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"method": self.method, "passed": self.passed, "score": self.score, "detail": self.detail}


def strip_think_blocks(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text)


def extract_final_answer(text: str, answer_regex: str) -> str | None:
    """Return the LAST captured group of `answer_regex` found in `text`
    (after stripping <think> blocks), or None if the marker never appears."""
    cleaned = strip_think_blocks(text)
    matches = list(re.finditer(answer_regex, cleaned, re.IGNORECASE))
    if not matches:
        return None
    return matches[-1].group(1)


def extract_code_block(text: str) -> tuple[str, str]:
    """Return (code, source) where source is "fenced_block" if a ```python
    fence was found (the LAST one, in case the model second-guesses itself),
    else "raw_response_fallback" using the entire (think-stripped) text."""
    cleaned = strip_think_blocks(text)
    matches = _CODE_FENCE_RE.findall(cleaned)
    if matches:
        return matches[-1].strip(), "fenced_block"
    return cleaned.strip(), "raw_response_fallback"


# ---------------------------------------------------------------------------
# exact_match / numeric_tolerance
# ---------------------------------------------------------------------------


def _normalize_exact(raw: str, normalize: str) -> str:
    if normalize == "int":
        digits = re.sub(r"[^0-9-]", "", raw)
        return str(int(digits)) if digits not in ("", "-") else raw.strip()
    if normalize == "int_strip_commas":
        digits = re.sub(r"[^0-9-]", "", raw.replace(",", ""))
        return str(int(digits)) if digits not in ("", "-") else raw.strip()
    if normalize == "str_strip":
        return raw.strip()
    return raw.strip()


def score_exact_match(response_text: str, scoring: dict) -> VerifierResult:
    raw = extract_final_answer(response_text, scoring["answer_regex"])
    if raw is None:
        return VerifierResult(
            "exact_match", False, 0.0,
            {"reason": "no FINAL ANSWER marker found matching the expected pattern", "expected": scoring["expected"]},
        )
    normalized = _normalize_exact(raw, scoring.get("normalize", "str_strip"))
    expected = str(scoring["expected"])
    passed = normalized == expected
    return VerifierResult(
        "exact_match", passed, 1.0 if passed else 0.0,
        {"extracted_raw": raw, "extracted_normalized": normalized, "expected": expected},
    )


def score_numeric_tolerance(response_text: str, scoring: dict) -> VerifierResult:
    raw = extract_final_answer(response_text, scoring["answer_regex"])
    if raw is None:
        return VerifierResult(
            "numeric_tolerance", False, 0.0,
            {"reason": "no FINAL ANSWER marker found matching the expected pattern", "expected": scoring["expected"]},
        )
    cleaned_raw = raw.replace(",", "") if scoring.get("normalize") == "strip_commas" else raw
    try:
        value = float(cleaned_raw)
    except ValueError:
        return VerifierResult(
            "numeric_tolerance", False, 0.0,
            {"reason": f"extracted value {raw!r} is not numeric", "expected": scoring["expected"]},
        )
    expected = float(scoring["expected"])
    tolerance = float(scoring["abs_tolerance"])
    diff = abs(value - expected)
    passed = diff <= tolerance
    return VerifierResult(
        "numeric_tolerance", passed, 1.0 if passed else 0.0,
        {"extracted_value": value, "expected": expected, "abs_tolerance": tolerance, "abs_diff": diff},
    )


# ---------------------------------------------------------------------------
# unit_test (subprocess-isolated, hard timeout)
# ---------------------------------------------------------------------------

_DRIVER_TEMPLATE = '''\
import json, sys

_CANDIDATE_NS = {{}}
try:
    exec(compile({candidate!r}, "<candidate>", "exec"), _CANDIDATE_NS)
except Exception as error:
    print(json.dumps({{"__driver_error__": f"candidate code raised at import/definition time: "
                       f"{{type(error).__name__}}: {{error}}"}}))
    sys.exit(0)

_entry = _CANDIDATE_NS.get({entry_point!r})
if _entry is None:
    print(json.dumps({{"__driver_error__": "entry point {entry_point!r} was not defined by the candidate code"}}))
    sys.exit(0)

_TEST_NS = dict(_CANDIDATE_NS)
try:
    exec(compile({test_code!r}, "<test_code>", "exec"), _TEST_NS)
except Exception as error:
    print(json.dumps({{"__driver_error__": f"test_code raised at definition time: "
                       f"{{type(error).__name__}}: {{error}}"}}))
    sys.exit(0)

_run_tests = _TEST_NS.get("run_tests")
if _run_tests is None:
    print(json.dumps({{"__driver_error__": "fixture bug: test_code did not define run_tests()"}}))
    sys.exit(0)

try:
    _result = _run_tests(_entry)
except Exception as error:
    print(json.dumps({{"__driver_error__": f"run_tests() raised: {{type(error).__name__}}: {{error}}"}}))
    sys.exit(0)

print(json.dumps({{"passed": int(_result.get("passed", 0)), "failures": list(_result.get("failures", []))}}))
'''


def _last_json_line(text: str):
    import json as _json

    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return _json.loads(line)
        except ValueError:
            continue
    return None


def score_unit_test(response_text: str, scoring: dict) -> VerifierResult:
    entry_point = scoring["entry_point"]
    test_code = scoring["test_code"]
    timeout_s = float(scoring.get("timeout_s", 5))
    total_cases = int(scoring["total_cases"])

    candidate, code_source = extract_code_block(response_text)
    if not candidate.strip():
        return VerifierResult(
            "unit_test", False, 0.0,
            {"reason": "no code extracted from response", "code_source": code_source, "total": total_cases, "passed": 0},
        )

    driver = _DRIVER_TEMPLATE.format(candidate=candidate, entry_point=entry_point, test_code=test_code)
    with tempfile.TemporaryDirectory(prefix="c2-unit-test-") as tmp_dir:
        driver_path = Path(tmp_dir) / "driver.py"
        driver_path.write_text(driver, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, str(driver_path)],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return VerifierResult(
                "unit_test", False, 0.0,
                {"reason": f"candidate code timed out after {timeout_s}s", "code_source": code_source,
                 "total": total_cases, "passed": 0},
            )

    parsed = _last_json_line(completed.stdout)
    if parsed is None:
        return VerifierResult(
            "unit_test", False, 0.0,
            {
                "reason": "driver produced no parseable result (candidate likely crashed the process)",
                "returncode": completed.returncode,
                "stderr_tail": completed.stderr[-2000:],
                "code_source": code_source,
                "total": total_cases,
                "passed": 0,
            },
        )
    if "__driver_error__" in parsed:
        return VerifierResult(
            "unit_test", False, 0.0,
            {"reason": parsed["__driver_error__"], "code_source": code_source, "total": total_cases, "passed": 0},
        )

    passed_count = int(parsed.get("passed", 0))
    failures = list(parsed.get("failures", []))
    all_passed = passed_count == total_cases and not failures
    return VerifierResult(
        "unit_test", all_passed, passed_count / total_cases if total_cases else 0.0,
        {"passed": passed_count, "total": total_cases, "failures": failures, "code_source": code_source},
    )


# ---------------------------------------------------------------------------
# checklist_script
# ---------------------------------------------------------------------------


def _eval_check(text: str, check: dict) -> tuple[bool, str]:
    kind = check["kind"]
    if kind == "contains":
        ok = check["value"] in text
        return ok, f"contains {check['value']!r}: {ok}"
    if kind == "contains_ci":
        ok = check["value"].lower() in text.lower()
        return ok, f"contains_ci {check['value']!r}: {ok}"
    if kind == "contains_any":
        found = [v for v in check["values"] if v in text]
        return bool(found), f"contains_any {check['values']!r}: matched {found!r}"
    if kind == "contains_all":
        missing = [v for v in check["values"] if v not in text]
        return not missing, f"contains_all {check['values']!r}: missing {missing!r}"
    if kind == "ordered_before":
        first, second = check["first"], check["second"]
        i1, i2 = text.find(first), text.find(second)
        ok = i1 != -1 and i2 != -1 and i1 < i2
        return ok, f"ordered_before({first!r} < {second!r}): first_at={i1}, second_at={i2}"
    raise ValueError(f"unknown checklist check kind: {kind!r}")


def score_checklist_script(response_text: str, scoring: dict) -> VerifierResult:
    cleaned = strip_think_blocks(response_text)
    checks = scoring["checks"]
    min_checks_passed = int(scoring["min_checks_passed"])
    results = []
    passed_count = 0
    for check in checks:
        ok, explanation = _eval_check(cleaned, check)
        passed_count += int(ok)
        results.append({"id": check["id"], "passed": ok, "explanation": explanation})
    total = len(checks)
    passed = passed_count >= min_checks_passed
    return VerifierResult(
        "checklist_script", passed, passed_count / total if total else 0.0,
        {"passed_count": passed_count, "total": total, "min_checks_passed": min_checks_passed, "checks": results},
    )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_SCORERS = {
    "exact_match": score_exact_match,
    "numeric_tolerance": score_numeric_tolerance,
    "unit_test": score_unit_test,
    "checklist_script": score_checklist_script,
}


def score_response(task: dict, response_text: str) -> VerifierResult:
    """Dispatch to the verifier named by task["scoring"]["method"]. Raises
    KeyError for an unrecognized method rather than silently no-op-passing --
    a fixture with a typo'd method name must fail loudly, not score as a
    false negative/positive."""
    method = task["scoring"]["method"]
    if method not in _SCORERS:
        raise KeyError(f"task {task.get('id')!r}: unknown scoring method {method!r}")
    return _SCORERS[method](response_text, task["scoring"])
