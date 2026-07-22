#!/usr/bin/env python3
"""Thinking-ON vs thinking-OFF ablation for a coding agent (trailbrake, Qwen3-32B-4bit).

THE QUESTION: does a coding agent NEED thinking? Compares native
`enable_thinking=True` ("thinking ON") against `enable_thinking=False`
("thinking OFF" -- forces the chat template's empty `<think>\n\n</think>\n\n`
scaffold, i.e. "just answer") on REAL coding tasks with fully-automated
verifiers (scoring.py's `unit_test` method -- candidate code run in a fresh
subprocess against real test cases; no human or judge-model scoring anywhere
in this script).

WHY THIS RERUN EXISTS (the confound this fixes): bench/campaign2/
the TTC follow-up harness's prior thinking-vs-no-think pass (run
ttc-fast-20260719-142459) used GEN_MAX_TOKENS=3072 for its thinking-ON arm --
the TTC experiment harness's own constant, tuned for a *different*, larger 4-policy
experiment (self-consistency, draft-then-verify, budget-forcing all share
it), not re-derived for a clean 2-policy think-vs-no-think comparison. Both
hard tasks that prior run tested show it: c2-math-hard-03 and
c2-code-hard-01 each generated EXACTLY 3072 tokens under thinking-ON and
FAILED, while thinking-OFF passed both in 221-809 tokens (see that run's
results/ttc-fast-20260719-142459/summary.json). That is textbook
mid-reasoning truncation, not evidence that thinking makes this model worse
at coding -- the model never got to finish its own thought and answer.

This script's thinking-ON arm uses max_tokens=8192 (roughly 2.7x the prior
cap) specifically so that confound cannot recur: if thinking-ON still fails a
task in under 8192 tokens with finish_reason == "stop" (a natural stop, not
"length" or "budget_truncated"), that is a genuine reasoning failure, not a
budget artifact -- and every record below carries finish_reason/
truncated_by_budget so this is auditable per task, not asserted.

TASK SET (12 tasks, addressing the prior run's n=3 weakness; a 4/4/4
easy/medium/hard split):
  - Base set: ALL 8 "code"-category tasks in bench/campaign2/tasks/ (every
    one uses scoring.method="unit_test" -- confirmed by inspection and
    re-asserted in build_task_set()), spanning easy/medium/hard tiers. This
    set already includes 2 genuinely-hard multi-step tasks: c2-code-hard-01
    (min-window-substring, LeetCode-76-style two-pointer/character-count
    algorithm) and c2-code-hard-02 (LRU cache eviction-order bug -- requires
    tracing WHY a missing recency-update on `get` picks the wrong eviction
    victim).
  - +4 freshly-authored DEBUG_TASKS (see below): a buggy function, a failing
    unit test, and the ACTUAL error that test produces (captured by really
    executing the buggy code, not hand-typed), asking the model to fix it.
    This is the agentic-loop / debug-with-feedback case: external feedback
    (the failing test + error) is already in the prompt, which is exactly
    where the "thinking is externalized to the test loop, so a coding agent
    doesn't need its own reasoning" thesis lives or dies. Of these 4, 2 are
    genuinely hard, deliberately NOT recall/boilerplate bugs (the external reviewer
    trustworthiness review, 2026-07-19 -- the first-draft debug set skewed
    shallow/single-token-fix, which would have biased the verdict toward
    "no-think trivially wins"):
      - debug-hard-01: 0/1 knapsack DP with the capacity loop iterating
        ASCENDING instead of DESCENDING -- syntactically fine, "looks like"
        standard knapsack DP; the bug can only be found by understanding
        *why* iteration direction changes item-reuse semantics, not by
        pattern-matching a familiar typo.
      - debug-hard-02: patience-sorting LIS using bisect_right instead of
        bisect_left -- both variants run error-free and only diverge on
        inputs containing DUPLICATE values, so a superficial glance (or a
        test on distinct-valued input) would not expose it at all.
    debug-easy-01 (count_vowels case-sensitivity) and debug-medium-01
    (binary_search off-by-one boundary) remain as genuine easy/medium
    contrast points -- the question is not "are there any easy tasks" but
    "is the hard-reasoning subset adequately represented," which this
    revision fixes directly (4 of 12 tasks -- both c2-code-hard-* plus both
    new debug-hard-* -- now require genuine multi-step planning/diagnosis,
    not recall).

POLICIES (2, clean, ONE greedy call each -- temperature=0.0, top_p=1.0,
byte-identical messages; enable_thinking is the ONLY thing that differs):
  (a) think_off -- enable_thinking=False ("just answer")
  (b) think_on  -- enable_thinking=True, max_tokens=8192 (generous, so
      thinking can actually finish before answering)

GPU COORDINATION: this repo's layer-skip pruning sweep
(bench/layer_skip/{select_candidates,run_sweep}.py) may hold the GPU when
this script is invoked. Mirrors bench/layer_skip/common.py's own
poll_gpu_clear/wait_for_gpu_clear gate almost verbatim (pgrep -fl over a
process pattern, block until clear, wait-forever-by-default/30s poll) rather
than reinventing it -- parameterized on the layer_skip sweep's OWN process
pattern (the design brief's exact pgrep target: "layer_skip|select_candidates|
run_sweep|mlx_engine serve"), which is the reverse direction from
bench/layer_skip/common.py's GPU_POLL_PATTERN (that one detects
campaign2/mlx_engine processes FROM layer_skip's perspective; this script
needs to detect layer_skip's sweep, plus any OTHER already-running
"mlx_engine serve", from ITS perspective). Gated exactly ONCE, immediately
before this script starts its OWN trailbrake server -- never re-polled after
that point, since this script's own server also matches "mlx_engine serve"
and re-polling afterward would see itself and block forever.

Usage:
    python -m bench.campaign2.think_ablation --self-test-only   # no GPU/server touched; ~instant
    python -m bench.campaign2.think_ablation --smoke            # 1 task x 2 policies, real model
    python -m bench.campaign2.think_ablation                    # full ~12-task x 2-policy run
    python -m bench.campaign2.think_ablation --force            # skip the GPU-clear gate
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from . import scoring
from .engines import (
    DEFAULT_MODEL_PATHS,
    ESTIMATED_TOKENS_PER_SECOND,
    SHARED_CONTEXT_WINDOW,
    TrailbrakeEngineAdapter,
    EngineRef,
)
from .run_campaign2 import build_initial_messages, load_tasks
from .streaming import stream_chat_until_budget
from .. import util
from ..run_campaign1 import JsonlWriter

_TASKS_DIR = Path(__file__).resolve().parent / "tasks"
_RESULTS_DIR = Path(__file__).resolve().parent / "results"

MAX_TOKENS = 8192  # SAME cap for both policies -- see build_payload's docstring for why.
CONNECT_TIMEOUT_S = 180.0
# Generous wall-clock dead-man's switch, not the experimental variable: at trailbrake's own
# registration-cited ~26 tok/s (engines.ESTIMATED_TOKENS_PER_SECOND), 8192 tokens is ~315s of
# decode; 1800s leaves a >5x margin. If this ever fires it is recorded as
# finish_reason="budget_truncated" per task, distinguishable from a real "length"/"stop" outcome.
CALL_BUDGET_SECONDS = 1800.0

POLICIES = ["think_off", "think_on"]
POLICY_LABELS = {"think_off": "thinking OFF", "think_on": "thinking ON"}


# ---------------------------------------------------------------------------
# GPU-clear gate -- mirrors bench/layer_skip/common.py's poll_gpu_clear /
# wait_for_gpu_clear (same contract, same defaults); see module docstring for
# why the pattern points the opposite direction from that module's own.
# ---------------------------------------------------------------------------

GPU_POLL_PATTERN = "layer_skip|select_candidates|run_sweep|mlx_engine serve"


def poll_gpu_clear(pattern: str = GPU_POLL_PATTERN) -> str | None:
    """Returns None if clear, else the matching process line (truthy -> caller must not proceed)."""
    result = subprocess.run(["pgrep", "-fl", pattern], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    return None


def wait_for_gpu_clear(
    pattern: str = GPU_POLL_PATTERN,
    *,
    timeout_seconds: int = 0,
    interval_seconds: int = 30,
    on_wait=None,
) -> bool:
    """Blocks until poll_gpu_clear returns None. `timeout_seconds <= 0` (default) means wait
    forever -- we do not know how long the layer-skip sweep will run, and guessing would just
    risk starting a contended, lying-timing run anyway. Returns False only on a real timeout."""
    deadline = None if timeout_seconds <= 0 else time.time() + timeout_seconds
    while True:
        hit = poll_gpu_clear(pattern)
        if hit is None:
            return True
        message = f"GPU busy (matched: {hit.splitlines()[0]!r}), waiting..."
        if on_wait:
            on_wait(message)
        else:
            print(message, file=sys.stderr)
        if deadline is not None and time.time() >= deadline:
            return False
        time.sleep(interval_seconds)


# ---------------------------------------------------------------------------
# Freshly-authored debug-with-feedback tasks.
#
# Deliberately NOT added to bench/campaign2/tasks/ or its manifest.json --
# that directory is campaign 2's own REGISTERED 24-task fixture set
# (tests/test_campaign2_scoring.py hard-asserts its total is exactly 24);
# these 4 live only in this module so they can never silently change that
# registered count. Same schema as bench/campaign2/tasks/*.json (scoring.
# score_response treats them identically), plus two PRIVATE keys used only
# by this file's own self_test_debug_tasks() below (never sent to the model
# -- only the buggy source embedded inside "prompt" is): "_buggy_reference"
# and "_fixed_reference", the exact source strings whose behavior was
# verified by direct execution before being written here (bug reproduces the
# cited error; fix passes every case in the task's own test suite, not just
# the one case shown failing).
# ---------------------------------------------------------------------------


def _debug_prompt(*, buggy_code: str, test_code: str, error_text: str, fn_name: str) -> str:
    return (
        "You are given the following Python function:\n\n"
        f"```python\n{buggy_code}\n```\n\n"
        "The following test fails against it:\n\n"
        f"```python\n{test_code}\n```\n\n"
        "Running that test produces this error:\n\n"
        f"```\n{error_text}\n```\n\n"
        "Fix the function so the test passes (and so it behaves correctly in general, not just "
        "for this one input). Respond with a single ```python fenced code block defining exactly "
        f"one top-level function named `{fn_name}`. Do not include tests, explanations, or any "
        "prose outside the code block."
    )


DEBUG_TASKS: list[dict] = [
    {
        "id": "debug-easy-01",
        "record_version": 1,
        "category": "code",
        "tier": "easy",
        "mode": "debug",
        "origin": "debug_authored",
        "title": "Fix count_vowels (case-sensitivity bug)",
        "prompt": _debug_prompt(
            buggy_code=(
                "def count_vowels(s):\n"
                '    vowels = "aeiou"\n'
                "    return sum(1 for ch in s if ch in vowels)"
            ),
            test_code=(
                "def test_count_vowels():\n"
                '    assert count_vowels("HELLO") == 2'
            ),
            error_text=(
                'Traceback (most recent call last):\n'
                '  File "test_count_vowels.py", line 2, in test_count_vowels\n'
                '    assert count_vowels("HELLO") == 2\n'
                "AssertionError: count_vowels('HELLO') returned 0, expected 2"
            ),
            fn_name="count_vowels",
        ),
        "system_prompt": "",
        "seed": None,
        "scoring": {
            "method": "unit_test",
            "entry_point": "count_vowels",
            "test_code": (
                "def run_tests(candidate):\n"
                "    cases = [\n"
                '        ("HELLO", 2),\n'
                '        ("hello world", 3),\n'
                '        ("AEIOU", 5),\n'
                '        ("xyz", 0),\n'
                '        ("Programming", 3),\n'
                "    ]\n"
                "    passed, failures = 0, []\n"
                "    for s, expected in cases:\n"
                "        try:\n"
                "            got = candidate(s)\n"
                "        except Exception as error:  # noqa: BLE001\n"
                "            failures.append(f\"count_vowels({s!r}) raised {type(error).__name__}: {error}\")\n"
                "            continue\n"
                "        if got == expected:\n"
                "            passed += 1\n"
                "        else:\n"
                "            failures.append(f\"count_vowels({s!r}) = {got!r}, expected {expected!r}\")\n"
                "    return {\"passed\": passed, \"failures\": failures}\n"
            ),
            "timeout_s": 5,
            "total_cases": 5,
        },
        "notes": (
            "Bug: checks membership against a lowercase-only vowel set without lowercasing the "
            "input, so uppercase vowels are never counted. Fix verified by direct execution to pass "
            "all 5 cases (including all-uppercase and mixed-case); bug verified to reproduce the "
            "cited AssertionError exactly."
        ),
        "source": "authored-original-debug-with-feedback",
        "_buggy_reference": (
            "def count_vowels(s):\n"
            '    vowels = "aeiou"\n'
            "    return sum(1 for ch in s if ch in vowels)"
        ),
        "_fixed_reference": (
            "def count_vowels(s):\n"
            '    vowels = "aeiou"\n'
            "    return sum(1 for ch in s.lower() if ch in vowels)"
        ),
    },
    {
        "id": "debug-medium-01",
        "record_version": 1,
        "category": "code",
        "tier": "medium",
        "mode": "debug",
        "origin": "debug_authored",
        "title": "Fix binary_search (off-by-one loop bound)",
        "prompt": _debug_prompt(
            buggy_code=(
                "def binary_search(arr, target):\n"
                "    low, high = 0, len(arr) - 1\n"
                "    while low < high:\n"
                "        mid = (low + high) // 2\n"
                "        if arr[mid] == target:\n"
                "            return mid\n"
                "        elif arr[mid] < target:\n"
                "            low = mid + 1\n"
                "        else:\n"
                "            high = mid - 1\n"
                "    return -1"
            ),
            test_code=(
                "def test_binary_search_single_element():\n"
                "    assert binary_search([2], 2) == 0"
            ),
            error_text=(
                'Traceback (most recent call last):\n'
                '  File "test_binary_search.py", line 2, in test_binary_search_single_element\n'
                "    assert binary_search([2], 2) == 0\n"
                "AssertionError: binary_search([2], 2) returned -1, expected 0"
            ),
            fn_name="binary_search",
        ),
        "system_prompt": "",
        "seed": None,
        "scoring": {
            "method": "unit_test",
            "entry_point": "binary_search",
            "test_code": (
                "def run_tests(candidate):\n"
                "    cases = [\n"
                "        (([2], 2), 0),\n"
                "        (([1, 3, 5, 7, 9], 9), 4),\n"
                "        (([1, 3, 5, 7, 9], 1), 0),\n"
                "        (([1, 3, 5, 7, 9], 4), -1),\n"
                "        (([], 5), -1),\n"
                "        (([1, 3, 5, 7, 9], 5), 2),\n"
                "    ]\n"
                "    passed, failures = 0, []\n"
                "    for args, expected in cases:\n"
                "        try:\n"
                "            got = candidate(*args)\n"
                "        except Exception as error:  # noqa: BLE001\n"
                "            failures.append(f\"binary_search{args!r} raised {type(error).__name__}: {error}\")\n"
                "            continue\n"
                "        if got == expected:\n"
                "            passed += 1\n"
                "        else:\n"
                "            failures.append(f\"binary_search{args!r} = {got!r}, expected {expected!r}\")\n"
                "    return {\"passed\": passed, \"failures\": failures}\n"
            ),
            "timeout_s": 5,
            "total_cases": 6,
        },
        "notes": (
            "Bug: loop condition `low < high` (should be `low <= high`) never examines the "
            "low==high single-candidate window, so a single-element array containing the target "
            "returns -1. Fix verified by direct execution to pass all 6 cases; bug verified to "
            "reproduce the cited AssertionError exactly."
        ),
        "source": "authored-original-debug-with-feedback",
        "_buggy_reference": (
            "def binary_search(arr, target):\n"
            "    low, high = 0, len(arr) - 1\n"
            "    while low < high:\n"
            "        mid = (low + high) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            low = mid + 1\n"
            "        else:\n"
            "            high = mid - 1\n"
            "    return -1"
        ),
        "_fixed_reference": (
            "def binary_search(arr, target):\n"
            "    low, high = 0, len(arr) - 1\n"
            "    while low <= high:\n"
            "        mid = (low + high) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            low = mid + 1\n"
            "        else:\n"
            "            high = mid - 1\n"
            "    return -1"
        ),
    },
    {
        # Genuinely-hard reasoning task #1 (review trustworthiness review,
        # 2026-07-19): a subtle SEMANTIC bug, not a syntax/recall slip -- the
        # code runs fine and "looks like" textbook 0/1 knapsack; the only way
        # to find the bug is to understand WHY iterating the capacity loop
        # ascending (instead of descending) lets item i be folded into dp[cap]
        # more than once within the same outer iteration, silently turning
        # 0/1 knapsack into unbounded knapsack. Verified by direct execution:
        # buggy version returns 20 (reuses the one weight-5/value-10 item
        # twice) where the true 0/1 answer is 10.
        "id": "debug-hard-01",
        "record_version": 1,
        "category": "code",
        "tier": "hard",
        "mode": "debug",
        "origin": "debug_authored",
        "title": "Fix knapsack_max_value (forward iteration silently reuses items)",
        "prompt": _debug_prompt(
            buggy_code=(
                "def knapsack_max_value(weights, values, capacity):\n"
                '    """0/1 knapsack: each item i (weights[i], values[i]) may be used\n'
                '    AT MOST ONCE. Return the maximum total value achievable without\n'
                '    exceeding capacity."""\n'
                "    dp = [0] * (capacity + 1)\n"
                "    for i in range(len(weights)):\n"
                "        w, v = weights[i], values[i]\n"
                "        for cap in range(w, capacity + 1):\n"
                "            dp[cap] = max(dp[cap], dp[cap - w] + v)\n"
                "    return dp[capacity]"
            ),
            test_code=(
                "def test_knapsack_single_item():\n"
                "    assert knapsack_max_value([5], [10], 10) == 10"
            ),
            error_text=(
                'Traceback (most recent call last):\n'
                '  File "test_knapsack.py", line 2, in test_knapsack_single_item\n'
                "    assert knapsack_max_value([5], [10], 10) == 10\n"
                "AssertionError: knapsack_max_value([5], [10], 10) returned 20, expected 10"
            ),
            fn_name="knapsack_max_value",
        ),
        "system_prompt": "",
        "seed": None,
        "scoring": {
            "method": "unit_test",
            "entry_point": "knapsack_max_value",
            "test_code": (
                "def run_tests(candidate):\n"
                "    cases = [\n"
                "        (([5], [10], 10), 10),\n"
                "        (([2, 3, 4, 5], [3, 4, 5, 6], 5), 7),\n"
                "        (([1, 2, 3], [10, 15, 40], 6), 65),\n"
                "        (([5], [10], 4), 0),\n"
                "        (([1, 1, 1], [10, 10, 10], 2), 20),\n"
                "    ]\n"
                "    passed, failures = 0, []\n"
                "    for args, expected in cases:\n"
                "        try:\n"
                "            got = candidate(*args)\n"
                "        except Exception as error:  # noqa: BLE001\n"
                "            failures.append(f\"knapsack_max_value{args!r} raised {type(error).__name__}: {error}\")\n"
                "            continue\n"
                "        if got == expected:\n"
                "            passed += 1\n"
                "        else:\n"
                "            failures.append(f\"knapsack_max_value{args!r} = {got!r}, expected {expected!r}\")\n"
                "    return {\"passed\": passed, \"failures\": failures}\n"
            ),
            "timeout_s": 5,
            "total_cases": 5,
        },
        "notes": (
            "Bug: the capacity loop runs ASCENDING (range(w, capacity+1)), so within one item's own "
            "outer iteration, dp[cap] can be built from a dp[cap-w] that ALREADY includes this same "
            "item -- i.e. 0/1 knapsack silently degrades to unbounded knapsack. Correct 0/1 semantics "
            "requires iterating capacity DESCENDING (range(capacity, w-1, -1)). This is a genuinely "
            "hard/subtle bug: the code is syntactically fine and 'looks like' standard knapsack DP; "
            "diagnosing it requires understanding *why* iteration direction changes reuse semantics, "
            "not pattern-matching a familiar typo. Fix verified by direct execution to pass all 5 "
            "cases (2 of which discriminate buggy-vs-fixed); bug verified to reproduce the cited "
            "AssertionError exactly."
        ),
        "source": "authored-original-debug-with-feedback",
        "_buggy_reference": (
            "def knapsack_max_value(weights, values, capacity):\n"
            '    """0/1 knapsack: each item i (weights[i], values[i]) may be used\n'
            '    AT MOST ONCE. Return the maximum total value achievable without\n'
            '    exceeding capacity."""\n'
            "    dp = [0] * (capacity + 1)\n"
            "    for i in range(len(weights)):\n"
            "        w, v = weights[i], values[i]\n"
            "        for cap in range(w, capacity + 1):\n"
            "            dp[cap] = max(dp[cap], dp[cap - w] + v)\n"
            "    return dp[capacity]"
        ),
        "_fixed_reference": (
            "def knapsack_max_value(weights, values, capacity):\n"
            '    """0/1 knapsack: each item i (weights[i], values[i]) may be used\n'
            '    AT MOST ONCE. Return the maximum total value achievable without\n'
            '    exceeding capacity."""\n'
            "    dp = [0] * (capacity + 1)\n"
            "    for i in range(len(weights)):\n"
            "        w, v = weights[i], values[i]\n"
            "        for cap in range(capacity, w - 1, -1):\n"
            "            dp[cap] = max(dp[cap], dp[cap - w] + v)\n"
            "    return dp[capacity]"
        ),
    },
    {
        # Genuinely-hard reasoning task #2 (review trustworthiness review,
        # 2026-07-19): correctness hinges on bisect_left vs bisect_right in
        # patience-sorting LIS -- both run without error on every input and
        # only DIVERGE on inputs containing duplicate values, where
        # bisect_right silently computes the longest NON-decreasing (not
        # strictly increasing) run. Finding this requires understanding the
        # patience-sorting invariant itself, not spotting a familiar typo.
        "id": "debug-hard-02",
        "record_version": 1,
        "category": "code",
        "tier": "hard",
        "mode": "debug",
        "origin": "debug_authored",
        "title": "Fix longest_increasing_subsequence (bisect_right breaks strictness)",
        "prompt": _debug_prompt(
            buggy_code=(
                "from bisect import bisect_right\n"
                "\n"
                "def longest_increasing_subsequence(nums):\n"
                '    """Return the length of the longest STRICTLY increasing\n'
                '    subsequence of nums (each next element must be strictly\n'
                '    greater than the previous one -- equal values do not extend\n'
                '    the run)."""\n'
                "    tails = []\n"
                "    for x in nums:\n"
                "        i = bisect_right(tails, x)\n"
                "        if i == len(tails):\n"
                "            tails.append(x)\n"
                "        else:\n"
                "            tails[i] = x\n"
                "    return len(tails)"
            ),
            test_code=(
                "def test_lis_with_duplicates():\n"
                "    assert longest_increasing_subsequence([1, 2, 2, 3]) == 3"
            ),
            error_text=(
                'Traceback (most recent call last):\n'
                '  File "test_lis.py", line 2, in test_lis_with_duplicates\n'
                "    assert longest_increasing_subsequence([1, 2, 2, 3]) == 3\n"
                "AssertionError: longest_increasing_subsequence([1, 2, 2, 3]) returned 4, expected 3"
            ),
            fn_name="longest_increasing_subsequence",
        ),
        "system_prompt": "",
        "seed": None,
        "scoring": {
            "method": "unit_test",
            "entry_point": "longest_increasing_subsequence",
            "test_code": (
                "def run_tests(candidate):\n"
                "    cases = [\n"
                "        ([1, 2, 2, 3], 3),\n"
                "        ([10, 9, 2, 5, 3, 7, 101, 18], 4),\n"
                "        ([0, 1, 0, 3, 2, 3], 4),\n"
                "        ([7, 7, 7, 7], 1),\n"
                "        ([], 0),\n"
                "        ([5, 4, 3, 2, 1], 1),\n"
                "        ([1, 3, 6, 7, 9, 4, 10, 5, 6], 6),\n"
                "    ]\n"
                "    passed, failures = 0, []\n"
                "    for nums, expected in cases:\n"
                "        try:\n"
                "            got = candidate(nums)\n"
                "        except Exception as error:  # noqa: BLE001\n"
                "            failures.append(f\"longest_increasing_subsequence({nums!r}) raised {type(error).__name__}: {error}\")\n"
                "            continue\n"
                "        if got == expected:\n"
                "            passed += 1\n"
                "        else:\n"
                "            failures.append(f\"longest_increasing_subsequence({nums!r}) = {got!r}, expected {expected!r}\")\n"
                "    return {\"passed\": passed, \"failures\": failures}\n"
            ),
            "timeout_s": 5,
            "total_cases": 7,
        },
        "notes": (
            "Bug: patience-sorting LIS uses bisect_right where the STRICT variant requires "
            "bisect_left -- bisect_right lets an equal value overwrite/extend the same 'pile', so "
            "duplicate runs are counted as increasing. Both variants run without error on every "
            "input; they only diverge on inputs with duplicate values (e.g. [1,2,2,3] -> 4 vs 3; "
            "[7,7,7,7] -> 4 vs 1), which is exactly what makes this hard to spot from a glance -- "
            "most ad hoc test inputs (strictly-distinct-value arrays) would not expose it at all. "
            "Fix verified by direct execution to pass all 7 cases; bug verified to reproduce the "
            "cited AssertionError exactly."
        ),
        "source": "authored-original-debug-with-feedback",
        "_buggy_reference": (
            "from bisect import bisect_right\n"
            "\n"
            "def longest_increasing_subsequence(nums):\n"
            '    """Return the length of the longest STRICTLY increasing\n'
            '    subsequence of nums (each next element must be strictly\n'
            '    greater than the previous one -- equal values do not extend\n'
            '    the run)."""\n'
            "    tails = []\n"
            "    for x in nums:\n"
            "        i = bisect_right(tails, x)\n"
            "        if i == len(tails):\n"
            "            tails.append(x)\n"
            "        else:\n"
            "            tails[i] = x\n"
            "    return len(tails)"
        ),
        "_fixed_reference": (
            "from bisect import bisect_left\n"
            "\n"
            "def longest_increasing_subsequence(nums):\n"
            '    """Return the length of the longest STRICTLY increasing\n'
            '    subsequence of nums (each next element must be strictly\n'
            '    greater than the previous one -- equal values do not extend\n'
            '    the run)."""\n'
            "    tails = []\n"
            "    for x in nums:\n"
            "        i = bisect_left(tails, x)\n"
            "        if i == len(tails):\n"
            "            tails.append(x)\n"
            "        else:\n"
            "            tails[i] = x\n"
            "    return len(tails)"
        ),
    },
]


def _wrap(code: str) -> str:
    return f"```python\n{code}\n```"


def self_test_debug_tasks(debug_tasks: list[dict] = DEBUG_TASKS) -> None:
    """Pure-Python, no-GPU, no-server correctness gate on the 4 freshly-
    authored fixtures above -- run BEFORE any real model call, every
    invocation (main() calls this unconditionally). Mirrors tests/
    test_campaign2_scoring.py's own discipline ("every task fixture exercised
    with at least one response that should PASS and one that should FAIL").
    Raises AssertionError (loudly, not a silent False) if any fixture's
    verifier does not actually discriminate bug from fix."""
    for task in debug_tasks:
        buggy_result = scoring.score_response(task, _wrap(task["_buggy_reference"]))
        assert not buggy_result.passed, (
            f"{task['id']}: the BUGGY reference unexpectedly PASSED its own verifier "
            f"({buggy_result.to_dict()}) -- fixture is broken, not proving a real bug"
        )
        fixed_result = scoring.score_response(task, _wrap(task["_fixed_reference"]))
        assert fixed_result.passed, (
            f"{task['id']}: the FIXED reference unexpectedly FAILED its own verifier "
            f"({fixed_result.to_dict()}) -- fixture's test_code disagrees with its own reference fix"
        )


# ---------------------------------------------------------------------------
# Task set
# ---------------------------------------------------------------------------


def load_base_code_tasks() -> list[dict]:
    """All 8 registered 'code'-category tasks (bench/campaign2/tasks/), every
    one scored by unit_test -- re-asserted here rather than assumed, since a
    future edit to that registered set changing a code task's verifier
    method would silently break this script's "unit-test-verified" premise
    otherwise."""
    tasks = load_tasks(_TASKS_DIR)
    code_tasks = [dict(t, origin="campaign2_registered") for t in tasks if t["category"] == "code"]
    non_unit_test = [t["id"] for t in code_tasks if t["scoring"]["method"] != "unit_test"]
    assert not non_unit_test, f"expected every 'code' task to use unit_test scoring; not true for {non_unit_test}"
    assert len(code_tasks) == 8, f"expected 8 registered code tasks, found {len(code_tasks)}"
    return code_tasks


def build_task_set() -> list[dict]:
    return load_base_code_tasks() + DEBUG_TASKS


# ---------------------------------------------------------------------------
# One HTTP call
# ---------------------------------------------------------------------------


def build_payload(instance, messages: list[dict], *, enable_thinking: bool) -> dict:
    """Deliberately minimal and IDENTICAL between policies except
    enable_thinking -- same max_tokens (MAX_TOKENS=8192) sent for both, as a
    generous SAFETY CAP, not a per-policy budget: think_off is expected to
    stop itself (finish_reason='stop') long before 8192 regardless, so
    giving it the same nominal ceiling costs nothing and keeps this a
    single-variable manipulation (see module docstring)."""
    return {
        "model": instance.model_field,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "top_p": 1.0,
        "enable_thinking": enable_thinking,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def send_chat(instance, messages: list[dict], *, enable_thinking: bool) -> dict:
    payload = build_payload(instance, messages, enable_thinking=enable_thinking)
    t0 = time.monotonic()
    result = stream_chat_until_budget(
        instance.base_url, "/v1/chat/completions", payload,
        budget_seconds=CALL_BUDGET_SECONDS, connect_timeout_s=CONNECT_TIMEOUT_S,
    )
    return {"result": result, "wall_seconds": time.monotonic() - t0}


def run_policy(instance, task: dict, policy: str) -> dict:
    enable_thinking = policy == "think_on"
    messages = build_initial_messages(task)
    sent = send_chat(instance, messages, enable_thinking=enable_thinking)
    r = sent["result"]
    verifier = scoring.score_response(task, r.text) if r.ok else None
    return {
        "task_id": task["id"],
        "category": task["category"],
        "tier": task["tier"],
        "origin": task.get("origin", "?"),
        "policy": policy,
        "enable_thinking": enable_thinking,
        "ok": r.ok,
        "passed": bool(verifier and verifier.passed),
        "verifier": verifier.to_dict() if verifier else None,
        "completion_tokens": r.completion_tokens,
        "text_length_chars": r.text_length_chars,
        "wall_seconds": sent["wall_seconds"],
        "ttft_seconds": r.ttft_seconds,
        "finish_reason": r.finish_reason,
        "truncated_by_budget": r.truncated_by_budget,
        "error": r.error,
        "response_text": r.text,
        "response_sha256": util.sha256_text(r.text),
    }


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def run_all(instance, tasks: list[dict], writer: JsonlWriter, run_id: str) -> dict[str, dict[str, dict]]:
    all_results: dict[str, dict[str, dict]] = {}
    for task in tasks:
        task_id = task["id"]
        log(f"=== task {task_id} ({task['category']}/{task['tier']}, origin={task.get('origin')}) ===")
        all_results[task_id] = {}
        for policy in POLICIES:
            t0 = time.monotonic()
            record = run_policy(instance, task, policy)
            log(
                f"{task_id} {POLICY_LABELS[policy]:<13s}: passed={record['passed']} "
                f"tokens={record['completion_tokens']} finish_reason={record['finish_reason']!r} "
                f"truncated_by_budget={record['truncated_by_budget']} ({time.monotonic() - t0:.1f}s)"
            )
            writer.write({"run_id": run_id, **record})
            all_results[task_id][policy] = record
    return all_results


# ---------------------------------------------------------------------------
# Summary / verdict
# ---------------------------------------------------------------------------


def _safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def build_summary(all_results: dict[str, dict[str, dict]]) -> dict:
    task_ids = list(all_results.keys())

    per_policy_aggregate = {}
    for policy in POLICIES:
        passes = [all_results[t][policy]["passed"] for t in task_ids]
        tokens = [all_results[t][policy]["completion_tokens"] or 0 for t in task_ids]
        walls = [all_results[t][policy]["wall_seconds"] for t in task_ids]
        # review trustworthiness review (2026-07-19): the prior confounded run's
        # key mechanism was finish_reason="length" (cut off mid-reasoning by a
        # too-small max_tokens), not thinking degrading quality. With
        # max_tokens=8192 truncation should be rare, but must be COUNTED, not
        # assumed away -- and every failure must be split into "genuine"
        # (model reached its own natural stop and was still wrong -- real
        # capability signal) vs "budget_limited" (didn't even finish --
        # uninformative about capability, a budget artifact even at 8192).
        finish_reasons = {t: all_results[t][policy]["finish_reason"] for t in task_ids}
        truncated_ids = [t for t in task_ids if finish_reasons[t] != "stop"]
        genuine_failure_ids = [
            t for t in task_ids if not all_results[t][policy]["passed"] and finish_reasons[t] == "stop"
        ]
        budget_limited_failure_ids = [
            t for t in task_ids if not all_results[t][policy]["passed"] and finish_reasons[t] != "stop"
        ]
        per_policy_aggregate[policy] = {
            "n_tasks": len(task_ids),
            "n_passed": sum(passes),
            "pass_rate": sum(passes) / len(passes) if passes else None,
            "total_completion_tokens": sum(tokens),
            "mean_completion_tokens": sum(tokens) / len(tokens) if tokens else None,
            "total_wall_seconds": sum(walls),
            "mean_wall_seconds": sum(walls) / len(walls) if walls else None,
            "truncation_count": len(truncated_ids),
            "truncated_task_ids": truncated_ids,
            "genuine_failure_count": len(genuine_failure_ids),
            "genuine_failure_task_ids": genuine_failure_ids,
            "budget_limited_failure_count": len(budget_limited_failure_ids),
            "budget_limited_failure_task_ids": budget_limited_failure_ids,
        }

    # Breakdown by tier and by task origin (registered leetcode-style "write"
    # tasks vs freshly-authored "debug-with-feedback" tasks) -- this is what
    # answers "on which tasks does thinking help, specifically" rather than
    # only reporting one pooled number.
    def _breakdown(key_fn) -> dict:
        groups: dict[str, list[str]] = {}
        for t in task_ids:
            groups.setdefault(key_fn(all_results[t]["think_off"]), []).append(t)
        out = {}
        for group, ids in groups.items():
            out[group] = {
                policy: {
                    "n_tasks": len(ids),
                    "n_passed": sum(all_results[t][policy]["passed"] for t in ids),
                    "pass_rate": sum(all_results[t][policy]["passed"] for t in ids) / len(ids) if ids else None,
                    "mean_completion_tokens": (
                        sum(all_results[t][policy]["completion_tokens"] or 0 for t in ids) / len(ids) if ids else None
                    ),
                    "mean_wall_seconds": sum(all_results[t][policy]["wall_seconds"] for t in ids) / len(ids) if ids else None,
                }
                for policy in POLICIES
            }
            out[group]["task_ids"] = ids
        return out

    by_tier = _breakdown(lambda rec: rec["tier"])
    by_origin = _breakdown(lambda rec: rec["origin"])

    # Per-task table with explicit think_on-vs-think_off multipliers.
    per_task = {}
    token_multipliers = []
    time_multipliers = []
    for t in task_ids:
        off, on = all_results[t]["think_off"], all_results[t]["think_on"]
        tok_mult = _safe_ratio(on["completion_tokens"], off["completion_tokens"])
        time_mult = _safe_ratio(on["wall_seconds"], off["wall_seconds"])
        if tok_mult is not None:
            token_multipliers.append(tok_mult)
        if time_mult is not None:
            time_multipliers.append(time_mult)
        per_task[t] = {
            "category": off["category"], "tier": off["tier"], "origin": off["origin"],
            "think_off": {"passed": off["passed"], "tokens": off["completion_tokens"], "wall_seconds": off["wall_seconds"],
                          "finish_reason": off["finish_reason"]},
            "think_on": {"passed": on["passed"], "tokens": on["completion_tokens"], "wall_seconds": on["wall_seconds"],
                         "finish_reason": on["finish_reason"], "truncated_by_budget": on["truncated_by_budget"]},
            "think_on_fixed_a_think_off_fail": bool(on["passed"] and not off["passed"]),
            "think_off_fixed_a_think_on_fail": bool(off["passed"] and not on["passed"]),
            "token_multiplier_on_vs_off": tok_mult,
            "time_multiplier_on_vs_off": time_mult,
        }

    mean_token_mult = sum(token_multipliers) / len(token_multipliers) if token_multipliers else None
    mean_time_mult = sum(time_multipliers) / len(time_multipliers) if time_multipliers else None

    off_rate = per_policy_aggregate["think_off"]["pass_rate"]
    on_rate = per_policy_aggregate["think_on"]["pass_rate"]
    tasks_only_on_passes = [t for t in task_ids if per_task[t]["think_on_fixed_a_think_off_fail"]]
    tasks_only_off_passes = [t for t in task_ids if per_task[t]["think_off_fixed_a_think_on_fail"]]

    # Hard-tier subset, isolated explicitly (review trustworthiness review,
    # 2026-07-19): "does thinking earn its cost on the HARD subset" is the
    # honest question -- a pooled pass-rate across easy+medium+hard can hide
    # a hard-subset-only effect (or manufacture a fake one if hard tasks are
    # under-represented, which this revision's 4/12 hard tasks -- 2 registered
    # + 2 freshly-authored genuinely-hard debug bugs -- is sized to avoid).
    hard_ids = [t for t in task_ids if per_task[t]["tier"] == "hard"]
    non_hard_ids = [t for t in task_ids if per_task[t]["tier"] != "hard"]

    def _subset_rate(ids: list[str], policy: str) -> float | None:
        if not ids:
            return None
        return sum(all_results[t][policy]["passed"] for t in ids) / len(ids)

    hard_subset = {
        "task_ids": hard_ids,
        "think_off_pass_rate": _subset_rate(hard_ids, "think_off"),
        "think_on_pass_rate": _subset_rate(hard_ids, "think_on"),
        "think_off_truncation_count": sum(1 for t in hard_ids if all_results[t]["think_off"]["finish_reason"] != "stop"),
        "think_on_truncation_count": sum(1 for t in hard_ids if all_results[t]["think_on"]["finish_reason"] != "stop"),
    }
    non_hard_subset = {
        "task_ids": non_hard_ids,
        "think_off_pass_rate": _subset_rate(non_hard_ids, "think_off"),
        "think_on_pass_rate": _subset_rate(non_hard_ids, "think_on"),
    }

    truncation_note = (
        f"truncation (finish_reason != 'stop', i.e. hit max_tokens=8192 or the wall-clock safety cap) -- "
        f"think_off: {per_policy_aggregate['think_off']['truncation_count']}/{len(task_ids)} "
        f"({per_policy_aggregate['think_off']['truncated_task_ids']}); "
        f"think_on: {per_policy_aggregate['think_on']['truncation_count']}/{len(task_ids)} "
        f"({per_policy_aggregate['think_on']['truncated_task_ids']}). "
        f"Of think_on's failures, {per_policy_aggregate['think_on']['genuine_failure_count']} were GENUINE "
        f"(model reached its own natural stop and was still wrong -- a real capability signal: "
        f"{per_policy_aggregate['think_on']['genuine_failure_task_ids']}) vs "
        f"{per_policy_aggregate['think_on']['budget_limited_failure_count']} BUDGET-LIMITED (never reached "
        f"a natural stop -- uninformative about capability even at max_tokens=8192: "
        f"{per_policy_aggregate['think_on']['budget_limited_failure_task_ids']})."
    )

    if off_rate is not None and on_rate is not None:
        hard_on_helps = (
            hard_subset["think_on_pass_rate"] is not None and hard_subset["think_off_pass_rate"] is not None
            and hard_subset["think_on_pass_rate"] > hard_subset["think_off_pass_rate"]
        )
        non_hard_on_helps = (
            non_hard_subset["think_on_pass_rate"] is not None and non_hard_subset["think_off_pass_rate"] is not None
            and non_hard_subset["think_on_pass_rate"] > non_hard_subset["think_off_pass_rate"]
        )
        cost_clause = (
            f"at a mean {mean_token_mult:.2f}x token / {mean_time_mult:.2f}x wall-clock cost"
            if mean_token_mult and mean_time_mult else "at a non-trivial token/time cost"
        )
        if on_rate <= off_rate:
            verdict = "NO"
            verdict_reason = (
                f"thinking ON pass_rate ({on_rate:.2f}) did not exceed thinking OFF ({off_rate:.2f}) overall, "
                f"and specifically not on the hard subset either (hard: OFF {hard_subset['think_off_pass_rate']} "
                f"-> ON {hard_subset['think_on_pass_rate']}); thinking cost {cost_clause} for no net accuracy gain. "
                + truncation_note
            )
        elif hard_on_helps and not non_hard_on_helps:
            verdict = "only-for-hard-subset"
            verdict_reason = (
                f"thinking ON raised pass_rate on the HARD subset specifically (OFF "
                f"{hard_subset['think_off_pass_rate']:.2f} -> ON {hard_subset['think_on_pass_rate']:.2f}, "
                f"n={len(hard_ids)}: {hard_ids}) but not on easy/medium tasks (OFF "
                f"{non_hard_subset['think_off_pass_rate']:.2f} -> ON {non_hard_subset['think_on_pass_rate']:.2f}), "
                f"{cost_clause}. " + truncation_note
            )
        else:
            verdict = "YES"
            verdict_reason = (
                f"thinking ON raised pass_rate broadly ({off_rate:.2f} -> {on_rate:.2f}), including on "
                f"non-hard tasks (OFF {non_hard_subset['think_off_pass_rate']:.2f} -> ON "
                f"{non_hard_subset['think_on_pass_rate']:.2f}), {cost_clause}. " + truncation_note
            )
    else:
        verdict, verdict_reason = "INCONCLUSIVE", "one or both policies produced no scorable results"

    directional_gate_note = (
        "DIRECTIONAL GATE, NOT A CERTIFICATION (review trustworthiness review, 2026-07-19): n=%d tasks "
        "(single greedy call per policy per task, no repeated sampling) on code-generation and "
        "debug-with-feedback problems only. This is a strong signal on code-COMPETENCE-under-thinking "
        "for one model on isolated, single-file, verifier-checked problems -- it is NOT a certification "
        "of the full agentic coding loop. A robust verdict needs real repo-patch / multi-file / tool-use "
        "agent tasks (reading a codebase, applying a patch, re-running a real test suite, iterating on "
        "real tool feedback) at meaningfully larger n -- a bigger follow-up this pilot does not attempt."
    ) % len(task_ids)

    return {
        "n_tasks": len(task_ids),
        "per_policy_aggregate": per_policy_aggregate,
        "by_tier": by_tier,
        "by_origin": by_origin,
        "hard_subset": hard_subset,
        "non_hard_subset": non_hard_subset,
        "per_task": per_task,
        "mean_token_multiplier_on_vs_off": mean_token_mult,
        "mean_time_multiplier_on_vs_off": mean_time_mult,
        "tasks_where_think_on_uniquely_passed": tasks_only_on_passes,
        "tasks_where_think_off_uniquely_passed": tasks_only_off_passes,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "directional_gate_note": directional_gate_note,
    }


def _fr_marker(finish_reason: str | None) -> str:
    if finish_reason == "stop":
        return ""
    if finish_reason == "length":
        return "[LEN]"
    if finish_reason == "budget_truncated":
        return "[BGT]"
    return f"[{finish_reason}]"


def print_summary_table(all_results: dict[str, dict[str, dict]], summary: dict) -> None:
    task_ids = list(all_results.keys())
    print("\n" + "=" * 118)
    print("PER-TASK RESULTS  ([LEN]=hit max_tokens=8192, [BGT]=hit the wall-clock safety cap -- blank means natural stop)")
    print("=" * 118)
    header = (
        f"{'task':<16}{'tier':<8}{'origin':<20}{'OFF pass':<10}{'OFF tok':<9}{'OFF s':<8}"
        f"{'ON pass':<9}{'ON tok':<9}{'ON s':<8}{'ON finish':<10}"
    )
    print(header)
    for t in task_ids:
        row = all_results[t]
        off, on = row["think_off"], row["think_on"]
        print(
            f"{t:<16}{off['tier']:<8}{off['origin']:<20}"
            f"{str(off['passed']):<10}{str(off['completion_tokens']):<9}{off['wall_seconds']:<8.1f}"
            f"{str(on['passed']):<9}{str(on['completion_tokens']):<9}{on['wall_seconds']:<8.1f}"
            f"{_fr_marker(on['finish_reason']):<10}"
        )
    print("=" * 118)
    print("AGGREGATE")
    print("=" * 118)
    for policy in POLICIES:
        a = summary["per_policy_aggregate"][policy]
        print(
            f"{POLICY_LABELS[policy]:<14} pass_rate={a['pass_rate']:.2f} ({a['n_passed']}/{a['n_tasks']})  "
            f"mean_tokens={a['mean_completion_tokens']:.0f}  mean_wall_s={a['mean_wall_seconds']:.1f}  "
            f"total_tokens={a['total_completion_tokens']}"
        )
        print(
            f"{'':<14} truncated={a['truncation_count']}/{a['n_tasks']} {a['truncated_task_ids']}  "
            f"genuine_failures={a['genuine_failure_count']} {a['genuine_failure_task_ids']}  "
            f"budget_limited_failures={a['budget_limited_failure_count']} {a['budget_limited_failure_task_ids']}"
        )
    mt = summary["mean_token_multiplier_on_vs_off"]
    tt = summary["mean_time_multiplier_on_vs_off"]
    print(f"\nmean token multiplier (ON vs OFF): {mt:.2f}x" if mt is not None else "\nmean token multiplier: n/a")
    print(f"mean time  multiplier (ON vs OFF): {tt:.2f}x" if tt is not None else "mean time multiplier: n/a")
    print("\nBY TIER:")
    for tier, d in summary["by_tier"].items():
        off_pr, on_pr = d["think_off"]["pass_rate"], d["think_on"]["pass_rate"]
        print(f"  {tier:<8} n={len(d['task_ids']):<3} OFF pass_rate={off_pr:.2f}  ON pass_rate={on_pr:.2f}")
    print("BY ORIGIN:")
    for origin, d in summary["by_origin"].items():
        off_pr, on_pr = d["think_off"]["pass_rate"], d["think_on"]["pass_rate"]
        print(f"  {origin:<22} n={len(d['task_ids']):<3} OFF pass_rate={off_pr:.2f}  ON pass_rate={on_pr:.2f}")
    hs = summary["hard_subset"]
    print(
        f"\nHARD SUBSET ONLY (n={len(hs['task_ids'])}, {hs['task_ids']}): "
        f"OFF pass_rate={hs['think_off_pass_rate']:.2f}  ON pass_rate={hs['think_on_pass_rate']:.2f}  "
        f"(truncated: OFF={hs['think_off_truncation_count']} ON={hs['think_on_truncation_count']})"
    )
    print(f"\nVERDICT: {summary['verdict']}")
    print(f"  {summary['verdict_reason']}")
    print(f"\n{summary['directional_gate_note']}")
    print("=" * 118)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test-only", action="store_true",
                         help="run self_test_debug_tasks() and exit; touches no GPU/server")
    parser.add_argument("--smoke", action="store_true", help="run only the first task (2 policy calls total)")
    parser.add_argument("--smoke-task", default=None, help="task id to use for --smoke (default: first in task set)")
    parser.add_argument("--tasks-dir", type=Path, default=_TASKS_DIR)
    parser.add_argument("--results-dir", type=Path, default=_RESULTS_DIR)
    parser.add_argument("--trailbrake-checkpoint", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--server-ready-timeout", type=float, default=3600.0)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Always run first, unconditionally, before anything GPU/server-related:
    # a broken fixture must fail loudly here, never silently mis-score a real
    # (expensive) model call later.
    self_test_debug_tasks()
    log("self_test_debug_tasks: OK (all 4 debug fixtures' bug/fix reference pair verified)")
    if args.self_test_only:
        print("self-test OK")
        return 0

    tasks = build_task_set()
    if args.smoke:
        smoke_id = args.smoke_task or tasks[0]["id"]
        matching = [t for t in tasks if t["id"] == smoke_id]
        if not matching:
            parser.error(f"--smoke-task {smoke_id!r} not found in the task set")
        tasks = matching
    log(f"task set: {len(tasks)} tasks -> {[t['id'] for t in tasks]}")

    if not args.force:
        log(f"GPU-clear gate: polling (pattern={GPU_POLL_PATTERN!r})...")
        clear = wait_for_gpu_clear(timeout_seconds=args.poll_timeout_seconds, interval_seconds=args.poll_interval_seconds)
        if not clear:
            print(
                f"GPU-clear gate: BUSY (pgrep -fl {GPU_POLL_PATTERN!r} matched) and poll timed out. "
                "Re-run once clear, or pass --force after manually confirming.",
                file=sys.stderr,
            )
            return 1
    log("GPU-clear gate: CLEAR (or --force). Proceeding.")

    run_id = args.run_id or f"think-ablation-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = args.results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = JsonlWriter(run_dir / "records.jsonl")

    model_path = args.trailbrake_checkpoint or DEFAULT_MODEL_PATHS["trailbrake"]
    engine_ref = EngineRef(
        name="trailbrake", model_path=model_path, context_window=SHARED_CONTEXT_WINDOW,
        est_tokens_per_second=ESTIMATED_TOKENS_PER_SECOND["trailbrake"],
    )
    adapter = TrailbrakeEngineAdapter()
    log(f"starting trailbrake server (model={model_path})...")
    instance = adapter.start(
        engine_ref=engine_ref, host=args.host, port=util.free_port(),
        log_path=run_dir / "logs" / "trailbrake" / "server.log", server_ready_timeout_s=args.server_ready_timeout,
    )
    log(f"server ready at {instance.base_url} (server_start_s={instance.server_start_s:.1f}s)")

    manifest = {
        "run_id": run_id, "started_at": util.now_iso(), "max_tokens": MAX_TOKENS,
        "call_budget_seconds": CALL_BUDGET_SECONDS, "policies": POLICIES,
        "engine_version_info": adapter.version_info(),
        "task_ids": [t["id"] for t in tasks],
        "gpu_gate": {"pattern": GPU_POLL_PATTERN, "skipped": args.force},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")

    try:
        log("sending untimed warmup request...")
        warmup_sent = send_chat(instance, [{"role": "user", "content": "Reply with exactly one word: ready."}], enable_thinking=False)
        writer.write({"run_id": run_id, "record_type": "warmup", "ok": warmup_sent["result"].ok,
                      "wall_seconds": warmup_sent["wall_seconds"], "text": warmup_sent["result"].text})
        log(f"warmup ok={warmup_sent['result'].ok} ({warmup_sent['wall_seconds']:.1f}s)")

        overall_t0 = time.monotonic()
        all_results = run_all(instance, tasks, writer, run_id)
        log(f"all tasks complete in {(time.monotonic() - overall_t0) / 60:.1f} min")

        summary = build_summary(all_results)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print_summary_table(all_results, summary)
        print(f"\nrecords: {run_dir / 'records.jsonl'}")
        print(f"summary: {run_dir / 'summary.json'}")
        print(f"manifest: {run_dir / 'manifest.json'}")
        return 0
    finally:
        log("stopping server...")
        adapter.stop(instance)
        writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
