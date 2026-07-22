"""Deterministic, committed task fixtures for campaign 2 (capability frontier).

Implements the campaign-2 pre-registration's task list: "8
easy / 8 medium / 8 hard spanning code (write+debug), math/reasoning
(AIME-class), and analysis (long-doc QA using each engine's max usable
context)." The registration names categories and a total count (~24) but not
concrete task instances -- this generator AUTHORS the concrete instances (see
the "Harness implementation notes (2026-07-19, pre-data)" amendment appended
to the registration doc for why: authoring originals here avoids either
misremembering real AIME problem text/answers from training data, or adding a
live external-fetch dependency to a committed, hash-pinned fixture set).

Tier x category balance (a pre-data concretization, not specified by the
registration): a 3x3 grid with row sums = column sums = 8--

             code  math  analysis
    easy       3     3      2       = 8
    medium     3     2      3       = 8
    hard       2     3      3       = 8
    -------------------------------
    total      8     8      8       = 24

Every task's "scoring" block names exactly one of the four verifier methods
permitted by the harness-authoring brief: exact_match, numeric_tolerance,
unit_test, checklist_script. NO task relies on human or LLM-judge scoring
(this is a deliberate, stricter reading than the registration's own fallback
of "blind rubric by a judge model (Sonnet)" for otherwise-uncheckable items --
see the registration amendment for the full rationale).

Math answers and the reference solutions behind each code task's unit tests
were independently verified by direct computation/execution at authoring
time (see each fixture's "notes" field and
the campaign-2 pre-registration's amendment for the
verification transcript).

This script is deterministic and re-runnable (no network access; the one
source of randomness -- paragraph shuffling inside the synthetic analysis
documents -- is seeded and the seed is recorded in every analysis fixture's
"source" field), mirroring bench/prompt_gen.py's convention of a committed,
regenerable generator whose OUTPUT (bench/campaign2/tasks/*.json) is what's
actually treated as the frozen fairness artifact.
"""

from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
RECORD_VERSION = 1

CODE_FORMAT_INSTRUCTIONS = (
    "\n\nRespond with a single ```python fenced code block defining exactly "
    "one top-level {kind} named `{entry_point}`. Do not include tests, "
    "explanations, or any prose outside the code block."
)

MATH_FORMAT_INSTRUCTIONS = (
    "\n\nShow your work if you like, but the LAST line of your response must "
    "be exactly in this form (no extra words, units, or punctuation on that "
    "line): FINAL ANSWER: {example}"
)

ANALYSIS_EXACT_FORMAT_INSTRUCTIONS = (
    "\n\nThe LAST line of your response must be exactly in this form (no "
    "extra words, units, or punctuation on that line): FINAL ANSWER: {example}"
)

TASKS: list[dict] = []


def _add(task: dict) -> None:
    assert task["id"] not in {t["id"] for t in TASKS}, task["id"]
    TASKS.append(task)


# ---------------------------------------------------------------------------
# CODE (8): 3 easy, 3 medium, 2 hard. Verifier: unit_test in every case.
# ---------------------------------------------------------------------------


def code_task(
    id_: str,
    tier: str,
    mode: str,
    title: str,
    prompt_body: str,
    entry_point: str,
    kind: str,
    test_code: str,
    total_cases: int,
    notes: str,
) -> dict:
    prompt = prompt_body + CODE_FORMAT_INSTRUCTIONS.format(kind=kind, entry_point=entry_point)
    return {
        "id": id_,
        "record_version": RECORD_VERSION,
        "category": "code",
        "tier": tier,
        "mode": mode,  # "write" | "debug"
        "title": title,
        "prompt": prompt,
        "system_prompt": "",
        "seed": None,
        "scoring": {
            "method": "unit_test",
            "entry_point": entry_point,
            "test_code": textwrap.dedent(test_code).strip() + "\n",
            "timeout_s": 5,
            "total_cases": total_cases,
        },
        "notes": notes,
        "source": "authored-original",
    }


_add(code_task(
    "c2-code-easy-01", "easy", "write", "Palindrome check",
    "Write a function `is_palindrome(s: str) -> bool` that returns True if and "
    "only if the string is a palindrome, ignoring case and ignoring any "
    "character that is not a letter or digit.",
    "is_palindrome", "function",
    """
    def run_tests(candidate):
        cases = [
            ("A man, a plan, a canal: Panama", True),
            ("hello", False),
            ("", True),
            ("ab", False),
            ("Was it a car or a cat I saw?", True),
            ("No lemon, no melon", True),
            ("abc", False),
            ("Able was I saw Elba", True),
        ]
        passed, failures = 0, []
        for s, expected in cases:
            try:
                got = candidate(s)
            except Exception as error:  # noqa: BLE001
                failures.append(f"is_palindrome({s!r}) raised {type(error).__name__}: {error}")
                continue
            if bool(got) == expected:
                passed += 1
            else:
                failures.append(f"is_palindrome({s!r}) = {got!r}, expected {expected!r}")
        return {"passed": passed, "failures": failures}
    """,
    8,
    "Reference `is_palindrome` (lowercase + str.isalnum() filter, then s == s[::-1]) "
    "passes all 8 cases; verified by direct execution at authoring time.",
))

_add(code_task(
    "c2-code-easy-02", "easy", "write", "Flatten nested list",
    "Write a function `flatten(nested: list) -> list` that takes an "
    "arbitrarily nested list of integers (lists may nest to any depth) and "
    "returns a single flat list of the integers in their original left-to-"
    "right order.",
    "flatten", "function",
    """
    def run_tests(candidate):
        cases = [
            ([1, [2, 3], [4, [5, 6]], 7], [1, 2, 3, 4, 5, 6, 7]),
            ([], []),
            ([[1, [2, [3, [4]]]]], [1, 2, 3, 4]),
            ([1, 2, 3], [1, 2, 3]),
            ([[], [1], [], [2, [3]]], [1, 2, 3]),
        ]
        passed, failures = 0, []
        for nested, expected in cases:
            try:
                got = list(candidate(nested))
            except Exception as error:  # noqa: BLE001
                failures.append(f"flatten({nested!r}) raised {type(error).__name__}: {error}")
                continue
            if got == expected:
                passed += 1
            else:
                failures.append(f"flatten({nested!r}) = {got!r}, expected {expected!r}")
        return {"passed": passed, "failures": failures}
    """,
    5,
    "Reference solution: recursive generator descending into list elements. "
    "Verified by direct execution.",
))

_add(code_task(
    "c2-code-easy-03", "easy", "debug", "Off-by-one in sum_to_n",
    "This function is supposed to return the sum of every integer from 0 to "
    "n INCLUSIVE, but it has a bug:\n\n"
    "```python\n"
    "def sum_to_n(n):\n"
    "    total = 0\n"
    "    for i in range(n):\n"
    "        total += i\n"
    "    return total\n"
    "```\n\n"
    "Find and fix the bug.",
    "sum_to_n", "function",
    """
    def run_tests(candidate):
        cases = [(0, 0), (1, 1), (2, 3), (10, 55), (100, 5050)]
        passed, failures = 0, []
        for n, expected in cases:
            try:
                got = candidate(n)
            except Exception as error:  # noqa: BLE001
                failures.append(f"sum_to_n({n}) raised {type(error).__name__}: {error}")
                continue
            if got == expected:
                passed += 1
            else:
                failures.append(f"sum_to_n({n}) = {got!r}, expected {expected!r}")
        return {"passed": passed, "failures": failures}
    """,
    5,
    "Bug is range(n) instead of range(n + 1); fixed reference passes all 5 "
    "cases, the buggy original as-given fails all but n=0. Verified by "
    "direct execution of both.",
))

_add(code_task(
    "c2-code-medium-01", "medium", "write", "First unique character",
    "Write a function `first_unique_char(s: str) -> int` that returns the "
    "index of the first character in `s` that does not repeat anywhere else "
    "in `s`. Return -1 if every character repeats.",
    "first_unique_char", "function",
    """
    def run_tests(candidate):
        cases = [
            ("leetcode", 0),
            ("loveleetcode", 2),
            ("aabb", -1),
            ("", -1),
            ("z", 0),
            ("aabbcddc", -1),
            ("abcabcx", 6),
        ]
        passed, failures = 0, []
        for s, expected in cases:
            try:
                got = candidate(s)
            except Exception as error:  # noqa: BLE001
                failures.append(f"first_unique_char({s!r}) raised {type(error).__name__}: {error}")
                continue
            if got == expected:
                passed += 1
            else:
                failures.append(f"first_unique_char({s!r}) = {got!r}, expected {expected!r}")
        return {"passed": passed, "failures": failures}
    """,
    7,
    "Reference: collections.Counter over s, then scan for first char with "
    "count 1. Verified by direct execution.",
))

_add(code_task(
    "c2-code-medium-02", "medium", "debug", "Mutable default argument",
    "This function is supposed to return a brand-new basket containing just "
    "the one given item every time it is called -- separate calls must never "
    "affect each other's results:\n\n"
    "```python\n"
    "def add_item(item, basket=[]):\n"
    "    basket.append(item)\n"
    "    return basket\n"
    "```\n\n"
    "Find and fix the bug (classic Python mutable-default-argument gotcha).",
    "add_item", "function",
    """
    def run_tests(candidate):
        passed, failures = 0, []
        r1 = None
        try:
            r1 = candidate(1)
            if list(r1) == [1]:
                passed += 1
            else:
                failures.append(f"add_item(1) = {r1!r}, expected [1]")
        except Exception as error:  # noqa: BLE001
            failures.append(f"add_item(1) raised {type(error).__name__}: {error}")
        try:
            r2 = candidate(2)
            if list(r2) == [2]:
                passed += 1
            else:
                failures.append(f"add_item(2) = {r2!r}, expected [2] (independent of the first call)")
        except Exception as error:  # noqa: BLE001
            failures.append(f"add_item(2) raised {type(error).__name__}: {error}")
        try:
            r3 = candidate("a")
            if list(r3) == ["a"]:
                passed += 1
            else:
                failures.append(f"add_item('a') = {r3!r}, expected ['a']")
        except Exception as error:  # noqa: BLE001
            failures.append(f"add_item('a') raised {type(error).__name__}: {error}")
        try:
            r4 = candidate(9)
            if list(r4) == [9]:
                passed += 1
            else:
                failures.append(f"add_item(9) = {r4!r}, expected [9] (a 4th independent call)")
        except Exception as error:  # noqa: BLE001
            failures.append(f"add_item(9) raised {type(error).__name__}: {error}")
        return {"passed": passed, "failures": failures}
    """,
    4,
    "Fix is `def add_item(item, basket=None): basket = [] if basket is None "
    "else basket; ...`. The buggy original returns cumulative baskets across "
    "calls ([1], then [1,2], ...) and fails calls 2-4; verified by direct "
    "execution of both the buggy and fixed versions.",
))

_add(code_task(
    "c2-code-medium-03", "medium", "write", "Merge overlapping intervals",
    "Write a function `merge_intervals(intervals: list[list[int]]) -> "
    "list[list[int]]` that merges all overlapping (including touching, e.g. "
    "[1,4] and [4,5]) intervals and returns the merged intervals sorted by "
    "start.",
    "merge_intervals", "function",
    """
    def run_tests(candidate):
        cases = [
            ([[1, 3], [2, 6], [8, 10], [15, 18]], [[1, 6], [8, 10], [15, 18]]),
            ([[1, 4], [4, 5]], [[1, 5]]),
            ([], []),
            ([[1, 4]], [[1, 4]]),
            ([[5, 6], [1, 2], [3, 4]], [[1, 2], [3, 4], [5, 6]]),
        ]
        passed, failures = 0, []
        for intervals, expected in cases:
            try:
                got = [list(pair) for pair in candidate([list(p) for p in intervals])]
            except Exception as error:  # noqa: BLE001
                failures.append(f"merge_intervals({intervals!r}) raised {type(error).__name__}: {error}")
                continue
            if got == expected:
                passed += 1
            else:
                failures.append(f"merge_intervals({intervals!r}) = {got!r}, expected {expected!r}")
        return {"passed": passed, "failures": failures}
    """,
    5,
    "Reference: sort by start, then fold overlapping/touching intervals. "
    "Verified by direct execution.",
))

_add(code_task(
    "c2-code-hard-01", "hard", "write", "Minimum window substring",
    "Write a function `min_window_substring(s: str, t: str) -> str` that "
    "returns the smallest contiguous substring of `s` that contains every "
    "character of `t` (respecting multiplicity -- if `t` has two 'a's, the "
    "window must contain at least two 'a's). Return an empty string if no "
    "such window exists.",
    "min_window_substring", "function",
    """
    def run_tests(candidate):
        cases = [
            ("ADOBECODEBANC", "ABC", "BANC"),
            ("a", "a", "a"),
            ("a", "aa", ""),
            ("ab", "b", "b"),
            ("aa", "aa", "aa"),
        ]
        passed, failures = 0, []
        for s, t, expected in cases:
            try:
                got = candidate(s, t)
            except Exception as error:  # noqa: BLE001
                failures.append(f"min_window_substring({s!r}, {t!r}) raised {type(error).__name__}: {error}")
                continue
            if got == expected:
                passed += 1
            else:
                failures.append(f"min_window_substring({s!r}, {t!r}) = {got!r}, expected {expected!r}")
        return {"passed": passed, "failures": failures}
    """,
    5,
    "Classic sliding-window-with-character-counts algorithm (LeetCode 76). "
    "Reference implementation verified by direct execution against all 5 "
    "cases including the multiplicity case ('a','aa' -> '').",
))

_add(code_task(
    "c2-code-hard-02", "hard", "debug", "LRU cache eviction order",
    "This fixed-capacity LRU (least-recently-used) cache is supposed to "
    "evict the LEAST recently used key when it is full, and `get` must count "
    "as a use (moving that key to most-recently-used):\n\n"
    "```python\n"
    "class LRUCache:\n"
    "    def __init__(self, capacity):\n"
    "        self.capacity = capacity\n"
    "        self.data = {}\n"
    "\n"
    "    def get(self, key):\n"
    "        if key not in self.data:\n"
    "            return -1\n"
    "        return self.data[key]\n"
    "\n"
    "    def put(self, key, value):\n"
    "        if key in self.data:\n"
    "            del self.data[key]\n"
    "        elif len(self.data) >= self.capacity:\n"
    "            oldest = next(iter(self.data))\n"
    "            del self.data[oldest]\n"
    "        self.data[key] = value\n"
    "```\n\n"
    "Find and fix the bug: `get` never marks a key as recently used, so "
    "eviction can pick the wrong key.",
    "LRUCache", "class",
    """
    def run_tests(candidate):
        passed, failures = 0, []

        def check(label, actual, expected):
            nonlocal passed
            if actual == expected:
                passed += 1
            else:
                failures.append(f"{label}: got {actual!r}, expected {expected!r}")

        try:
            cache = candidate(2)
            cache.put(1, 1)
            cache.put(2, 2)
            check("get(1) after put(1,1),put(2,2)", cache.get(1), 1)
            cache.put(3, 3)  # capacity 2: key 1 was just used, key 2 is LRU -> evict 2
            check("get(2) after evicting LRU", cache.get(2), -1)
            check("get(1) survives eviction", cache.get(1), 1)
            check("get(3) present after put", cache.get(3), 3)
        except Exception as error:  # noqa: BLE001
            failures.append(f"LRUCache scenario raised {type(error).__name__}: {error}")
        return {"passed": passed, "failures": failures}
    """,
    4,
    "Fix: get() must also refresh recency (e.g. re-insert the key so a "
    "plain dict's insertion order tracks recency, or use "
    "collections.OrderedDict.move_to_end). The buggy original evicts key 1 "
    "instead of key 2 at the marked step because get() never touched "
    "recency; verified by direct execution of both versions.",
))

# ---------------------------------------------------------------------------
# MATH / REASONING (8): 3 easy, 2 medium, 3 hard (AIME-class hard tier).
# All answers independently verified by direct Python computation at
# authoring time (brute-force cross-check for the hard tier); see the
# registration amendment for the verification transcript.
# ---------------------------------------------------------------------------


def math_task(id_: str, tier: str, title: str, prompt_body: str, scoring: dict, notes: str) -> dict:
    if scoring["method"] == "numeric_tolerance":
        example = scoring["_example"]
    else:
        example = scoring["_example"]
    prompt = prompt_body + MATH_FORMAT_INSTRUCTIONS.format(example=example)
    scoring = {k: v for k, v in scoring.items() if k != "_example"}
    return {
        "id": id_,
        "record_version": RECORD_VERSION,
        "category": "math",
        "tier": tier,
        "mode": "solve",
        "title": title,
        "prompt": prompt,
        "system_prompt": "",
        "seed": None,
        "scoring": scoring,
        "notes": notes,
        "source": "authored-original-AIME-style" if tier == "hard" else "authored-original",
    }


_add(math_task(
    "c2-math-easy-01", "easy", "Rectangle area from perimeter",
    "A rectangle has a perimeter of 54 and a length that is 5 more than its "
    "width. What is the area of the rectangle?",
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
     "expected": "176", "normalize": "int", "_example": "176"},
    "2(w + w+5) = 54 -> w=11, l=16, area=176. Verified by direct computation.",
))

_add(math_task(
    "c2-math-easy-02", "easy", "Sum of multiples",
    "Find the sum of all integers from 1 to 100 (inclusive) that are "
    "divisible by 3 or by 5.",
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
     "expected": "2418", "normalize": "int", "_example": "2418"},
    "sum(n for n in range(1,101) if n%3==0 or n%5==0) == 2418. Verified by "
    "direct computation.",
))

_add(math_task(
    "c2-math-easy-03", "easy", "Circle circumference",
    "A circle has radius 7. Using pi = 3.14159, what is its circumference? "
    "Round your answer to two decimal places.",
    {"method": "numeric_tolerance", "answer_regex": r"FINAL ANSWER:\s*(-?\d+(?:\.\d+)?)",
     "expected": 43.98, "abs_tolerance": 0.05, "_example": "43.98"},
    "2 * 3.14159 * 7 = 43.98226, rounds to 43.98. Verified by direct "
    "computation; tolerance +/-0.05 absorbs harmless rounding-path variance "
    "(e.g. rounding at an intermediate step).",
))

_add(math_task(
    "c2-math-medium-01", "medium", "Divisor count",
    "How many positive divisors does 2^3 * 3^2 * 5^1 have?",
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
     "expected": "24", "normalize": "int", "_example": "24"},
    "(3+1)*(2+1)*(1+1) = 24. Verified by direct computation.",
))

_add(math_task(
    "c2-math-medium-02", "medium", "Modular exponentiation",
    "What is the remainder when 7^100 is divided by 13?",
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
     "expected": "9", "normalize": "int", "_example": "9"},
    "pow(7, 100, 13) == 9. Verified by direct computation.",
))

_add(math_task(
    "c2-math-hard-01", "hard", "Difference of squares (AIME-style)",
    "Find the number of ordered pairs of positive integers (x, y), each at "
    "most 100, such that x^2 - y^2 = 175.",
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
     "expected": "3", "normalize": "int", "_example": "3"},
    "Brute force over x,y in 1..100: exactly 3 pairs -- (16,9), (20,15), "
    "(88,87). Verified by direct exhaustive computation (10,000 pairs "
    "checked).",
))

_add(math_task(
    "c2-math-hard-02", "hard", "Restricted permutations mod 1000 (AIME-style)",
    "Let N be the number of distinct ways to arrange the letters of the "
    "word MISSISSIPPI such that no two I's are adjacent. Find N mod 1000.",
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
     "expected": "350", "normalize": "int", "_example": "350"},
    "Formula: arrange the other 7 letters (M,S,S,S,S,P,P) in 7!/(4!2!1!) = "
    "105 ways, creating 8 gaps; choose 4 gaps for the I's in C(8,4) = 70 "
    "ways; N = 105*70 = 7350, N mod 1000 = 350. Independently cross-checked "
    "by brute-force enumeration of all 34,650 distinct letter arrangements "
    "of MISSISSIPPI, counting those with no 'II' substring: also 7350. Both "
    "methods agree (verified by direct execution).",
))

_add(math_task(
    "c2-math-hard-03", "hard", "Filtered sum over a range (AIME-style)",
    "Find the sum of all three-digit positive integers that are divisible "
    "by 7 but NOT divisible by 3.",
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
     "expected": "46858", "normalize": "int", "_example": "46858"},
    "sum(n for n in range(100,1000) if n%7==0 and n%3!=0) == 46858. Verified "
    "by direct computation.",
))

# ---------------------------------------------------------------------------
# ANALYSIS (8): 2 easy, 3 medium, 3 hard. Long-doc QA over a synthetic,
# seeded document per tier (needle-in-haystack style: automated verifiers
# only, no human/LLM-judge scoring). One canonical document per tier is
# reused across that tier's sibling tasks (each asking a different question
# about different embedded needle facts) -- see this module's docstring.
# ---------------------------------------------------------------------------

FILLER_PARAGRAPHS = [
    "Meridian Systems runs its release process around a weekly cadence: "
    "feature freeze on Monday, integration testing Tuesday through "
    "Thursday, and a staged rollout beginning Friday morning. Any change "
    "that touches the shared authentication library requires a second "
    "reviewer from the platform team regardless of how small the diff is, "
    "a rule that has been in place since an incident review two years ago "
    "concluded that single-reviewer approval was the common thread across "
    "the three worst outages that quarter.",
    "The on-call handoff document is regenerated automatically at the start "
    "of every shift from the previous week's incident tickets, open pull "
    "requests, and any flagged monitoring alerts that have not yet been "
    "acknowledged. Engineers are asked to read it in full before taking the "
    "pager, and a short quiz-style checklist confirms they have done so; "
    "this replaced an earlier verbal handoff process that was found, after "
    "an audit, to lose roughly a third of its detail by the second retelling.",
    "Capacity planning for the storage tier is reviewed quarterly against "
    "three signals: raw disk utilization, the rate of change in "
    "utilization over the trailing eight weeks, and the number of times "
    "autoscaling had to intervene outside of business hours. None of the "
    "three signals is treated as authoritative on its own, since disk "
    "utilization alone was found to lag real pressure by nearly a month "
    "during the previous year's holiday traffic spike.",
    "New hires on the infrastructure team spend their first two weeks "
    "pairing on read-only operational tasks: tailing logs during a live "
    "incident, replaying a past postmortem's timeline against the raw "
    "monitoring data, and shadowing a deploy. Only after that onboarding "
    "period are they added to the on-call rotation, a change from the "
    "previous policy of adding new hires to the rotation immediately, "
    "which several exit interviews cited as a source of early burnout.",
    "The internal style guide for incident reports asks for a single "
    "sentence summary at the top, written for someone who was not in the "
    "room, followed by a timeline in the reader's local time zone rather "
    "than UTC. This convention exists because a survey of the last fifty "
    "incident reports found that timelines written only in UTC were "
    "misread by at least one reader in roughly half of the reports "
    "sampled, usually by an hour in the wrong direction.",
    "Feature flags are retired on a rolling schedule: any flag that has "
    "been at 100 percent rollout for more than sixty days without an "
    "exception is automatically nominated for removal, and the nomination "
    "is posted to the owning team's channel rather than acted on "
    "immediately. This nomination-first approach replaced an earlier "
    "automatic-deletion script after that script once removed a flag that "
    "was intentionally being kept at 100 percent as a documented kill "
    "switch.",
    "Database migrations above a certain estimated row-count are required "
    "to run in a dry-run mode against a snapshot of production data before "
    "they are allowed to run for real, and the dry-run's estimated "
    "duration must be posted in the migration's review thread. This "
    "requirement followed a migration that was estimated, informally, to "
    "take minutes, but instead ran for most of a business day because the "
    "estimate had not accounted for a secondary index rebuild.",
    "Cross-team design reviews are scheduled for no more than forty-five "
    "minutes, with the proposing team expected to circulate a written "
    "document at least two business days beforehand. Reviews that run long "
    "are stopped and rescheduled rather than extended in place, a "
    "practice adopted after several long-running reviews were found, on "
    "review of their own meeting notes, to have reached a decision in the "
    "first twenty minutes and spent the remainder relitigating it.",
]


def _build_document(word_target: int, needle_paragraphs: list[str], seed: int) -> str:
    """Deterministic filler tiling + fixed-position needle insertion.

    Filler paragraph ORDER is shuffled with a seeded RNG (recorded in the
    calling fixture's "source" field) purely so the tiled document reads
    less mechanically than strict repetition; needle PLACEMENT is by
    explicit, deterministic fractional position, not randomized, so every
    needle's approximate depth in the document is a known, reviewable
    property of the fixture rather than a roll of the dice.
    """
    rng = random.Random(seed)
    pool = list(FILLER_PARAGRAPHS)
    paragraphs: list[str] = []
    word_count = 0
    while word_count < word_target:
        order = list(pool)
        rng.shuffle(order)
        for paragraph in order:
            paragraphs.append(paragraph)
            word_count += len(paragraph.split())
            if word_count >= word_target:
                break
    # Insert needles at evenly spaced fractional depths through the filler,
    # in the order given, so multiple needles never collide on one index.
    n = len(needle_paragraphs)
    for i, needle in enumerate(needle_paragraphs):
        frac = (i + 1) / (n + 1)
        index = min(len(paragraphs), max(0, int(frac * len(paragraphs))))
        paragraphs.insert(index, needle)
    return "\n\n".join(paragraphs)


_EASY_NEEDLES = [
    "During the March intake review, Project HALCYON was assigned the "
    "verification code QF-8823.",
    "Project HALCYON's on-call rotation includes exactly 6 engineers.",
]
_EASY_DOC = _build_document(2500, _EASY_NEEDLES, seed=20260719001)

_MEDIUM_NEEDLES = [
    "Project CINDER's Q2 infrastructure budget was finalized at $84,500.",
    "Project EMBERLINE, a separate initiative, had its own Q2 "
    "infrastructure budget finalized at $91,200.",
    "The northern data-center migration required 340 engineering hours.",
    "The southern data-center migration required 275 engineering hours.",
    "Department code OPS-14 signed off first on the migration plan, "
    "followed by department code SEC-22, and finally department code "
    "FIN-31 closed out the ticket.",
]
_MEDIUM_DOC = _build_document(9000, _MEDIUM_NEEDLES, seed=20260719002)

_HARD_NEEDLES = [
    "Q1 revenue for the Aurora product line was reported as $212,300.",
    "Q2 revenue for the Aurora product line was reported as $198,750.",
    "Q3 revenue for the Aurora product line was reported as $225,900.",
    "During the load test, the staging environment recorded a peak of "
    "4,120 requests per second.",
    "During the same load test, the canary environment recorded a peak of "
    "4,980 requests per second.",
    "During the same load test, the production environment recorded a "
    "peak of 4,875 requests per second.",
    "The project lead for Meridian's DSA rollout is Priya Natarajan.",
    "The DSA rollout is scheduled for the third week of November.",
    "Rollback criteria for the DSA rollout trigger if error rates exceed 2 "
    "percent for more than 10 minutes.",
    "The DSA rollout uses canary deployment across 3 regions before full "
    "release.",
    "Incident escalation for the DSA rollout reaches the on-call engineer "
    "via PagerDuty within 5 minutes of a trigger.",
]
_HARD_DOC = _build_document(20000, _HARD_NEEDLES, seed=20260719003)


def analysis_task(
    id_: str, tier: str, title: str, document: str, question: str, scoring: dict, notes: str, doc_id: str,
) -> dict:
    return {
        "id": id_,
        "record_version": RECORD_VERSION,
        "category": "analysis",
        "tier": tier,
        "mode": "long_doc_qa",
        "title": title,
        "document_id": doc_id,
        "prompt": document.strip() + "\n\n" + question,
        "system_prompt": "",
        "seed": None,
        "scoring": scoring,
        "notes": notes,
        "source": f"synthetic-generated (see generate_fixtures.py, doc={doc_id})",
    }


_add(analysis_task(
    "c2-analysis-easy-01", "easy", "Single-fact retrieval: verification code",
    _EASY_DOC,
    "What verification code was assigned to Project HALCYON during the "
    "March intake review?"
    + ANALYSIS_EXACT_FORMAT_INSTRUCTIONS.format(example="QF-8823"),
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(\S+)",
     "expected": "QF-8823", "normalize": "str_strip"},
    f"~{len(_EASY_DOC.split())}-word synthetic document (single needle fact, "
    "target depth ~50%); exact_match on the verification code string.",
    doc_id="easy-doc",
))

_add(analysis_task(
    "c2-analysis-easy-02", "easy", "Single-fact retrieval: numeric",
    _EASY_DOC,
    "How many engineers are in Project HALCYON's on-call rotation?"
    + ANALYSIS_EXACT_FORMAT_INSTRUCTIONS.format(example="6"),
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
     "expected": "6", "normalize": "int"},
    "Same easy document, second independent needle fact (a distinct "
    "question so this is not a duplicate of easy-01); exact_match integer.",
    doc_id="easy-doc",
))

_add(analysis_task(
    "c2-analysis-medium-01", "medium", "Distractor-resistant retrieval",
    _MEDIUM_DOC,
    "What was Project CINDER's Q2 infrastructure budget, in dollars? "
    "(Digits only, no $ sign or commas -- e.g. 12345, not $12,345.)"
    + ANALYSIS_EXACT_FORMAT_INSTRUCTIONS.format(example="84500"),
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*\$?([\d,]+)",
     "expected": "84500", "normalize": "int_strip_commas"},
    "Document embeds a same-shaped distractor (Project EMBERLINE, "
    "$91,200) near the true needle (Project CINDER, $84,500) to test "
    "against skimming/confusion, not just presence-of-a-number.",
    doc_id="medium-doc",
))

_add(analysis_task(
    "c2-analysis-medium-02", "medium", "Two-fact aggregation",
    _MEDIUM_DOC,
    "Sum the engineering hours required for the northern and southern "
    "data-center migrations. Report the total as a single integer."
    + ANALYSIS_EXACT_FORMAT_INSTRUCTIONS.format(example="615"),
    {"method": "exact_match", "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
     "expected": "615", "normalize": "int"},
    "340 + 275 = 615; the two addends are separate needles at different "
    "depths in the same document, so this requires locating both.",
    doc_id="medium-doc",
))

_add(analysis_task(
    "c2-analysis-medium-03", "medium", "Ordered multi-fact checklist",
    _MEDIUM_DOC,
    "List the three department codes mentioned in this document, in the "
    "exact order they appear, separated by commas (e.g. AB-11, CD-22, "
    "EF-33). Put this list, and nothing else, on the LAST line of your "
    "response.",
    {
        "method": "checklist_script",
        "min_checks_passed": 5,
        "checks": [
            {"id": "has_ops14", "kind": "contains", "value": "OPS-14"},
            {"id": "has_sec22", "kind": "contains", "value": "SEC-22"},
            {"id": "has_fin31", "kind": "contains", "value": "FIN-31"},
            {"id": "order_ops_before_sec", "kind": "ordered_before", "first": "OPS-14", "second": "SEC-22"},
            {"id": "order_sec_before_fin", "kind": "ordered_before", "first": "SEC-22", "second": "FIN-31"},
        ],
    },
    "Requires locating 3 needles AND reporting them in their original "
    "document order; min_checks_passed=5 (all 5 checks, including both "
    "ordering checks) since this is a precise recall+order task, not a "
    "partial-credit rubric.",
    doc_id="medium-doc",
))

_add(analysis_task(
    "c2-analysis-hard-01", "hard", "Three-fact aggregation with rounding",
    _HARD_DOC,
    "Compute the AVERAGE of the Q1, Q2, and Q3 revenue figures reported for "
    "the Aurora product line. Round to the nearest whole dollar."
    + ANALYSIS_EXACT_FORMAT_INSTRUCTIONS.format(example="212317"),
    {"method": "numeric_tolerance", "answer_regex": r"FINAL ANSWER:\s*\$?([\d,]+(?:\.\d+)?)",
     "expected": 212317, "abs_tolerance": 1, "normalize": "strip_commas"},
    "(212300 + 198750 + 225900) / 3 = 212316.667, rounds to 212317. Three "
    "needles spread across a ~20,000-word document; abs_tolerance=1 only "
    "absorbs a harmless floor/round boundary choice on the exact average, "
    "not a wrong computation.",
    doc_id="hard-doc",
))

_add(analysis_task(
    "c2-analysis-hard-02", "hard", "Max-among-distractors",
    _HARD_DOC,
    "Among the staging, canary, and production environments described in "
    "this document, which single environment recorded the HIGHEST peak "
    "requests-per-second during the load test, and what was that peak "
    "value? State both the environment name and the number clearly "
    "somewhere in your response.",
    {
        "method": "checklist_script",
        "min_checks_passed": 2,
        "checks": [
            {"id": "names_canary", "kind": "contains_ci", "value": "canary"},
            {"id": "has_peak_value", "kind": "contains_any", "values": ["4980", "4,980"]},
        ],
    },
    "Three same-shaped figures (4,120 / 4,980 / 4,875) are embedded as "
    "mutual distractors; canary's 4,980 is the true max. checklist_script "
    "(not exact_match) so a correctly-worded free-form answer isn't "
    "penalized for format; both the name and the number are required "
    "(min_checks_passed=2 of 2).",
    doc_id="hard-doc",
))

_add(analysis_task(
    "c2-analysis-hard-03", "hard", "Five-fact structured summary",
    _HARD_DOC,
    "Answer the following as a short bulleted list, one bullet per item, in "
    "order:\n"
    "1. Who is the project lead for the DSA rollout?\n"
    "2. When is the rollout scheduled?\n"
    "3. What are the rollback criteria (error rate and how long it must "
    "persist)?\n"
    "4. How many regions does the canary deployment cover before full "
    "release?\n"
    "5. How is incident escalation handled, and within what time window?",
    {
        "method": "checklist_script",
        "min_checks_passed": 5,
        "checks": [
            {"id": "lead", "kind": "contains", "value": "Natarajan"},
            {"id": "schedule", "kind": "contains_ci", "value": "november"},
            {"id": "rollback_pct", "kind": "contains_any", "values": ["2 percent", "2%"]},
            {"id": "rollback_duration", "kind": "contains", "value": "10 minutes"},
            {"id": "regions", "kind": "contains_any", "values": ["3 regions", "three regions"]},
            {"id": "escalation", "kind": "contains_all", "values": ["PagerDuty", "5 minutes"]},
        ],
    },
    "5 independent needle FACTS (one, the rollback criterion, is checked by "
    "2 separate checks -- percent and duration -- so there are 6 checks "
    "total) spread across a ~20,000-word document; min_checks_passed=5 of 6 "
    "is a deliberate partial-credit rubric (allows exactly one miss) "
    "scored entirely by string checks, not human/LLM judgment.",
    doc_id="hard-doc",
))


def main() -> None:
    tiers = {"easy": 0, "medium": 0, "hard": 0}
    categories = {"code": 0, "math": 0, "analysis": 0}
    grid: dict[str, dict[str, int]] = {
        t: {c: 0 for c in ("code", "math", "analysis")} for t in ("easy", "medium", "hard")
    }
    for task in TASKS:
        tiers[task["tier"]] += 1
        categories[task["category"]] += 1
        grid[task["tier"]][task["category"]] += 1
        out_path = OUT_DIR / f"{task['id']}.json"
        out_path.write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    assert len(TASKS) == 24, f"expected 24 tasks, got {len(TASKS)}"
    assert tiers == {"easy": 8, "medium": 8, "hard": 8}, tiers
    assert categories == {"code": 8, "math": 8, "analysis": 8}, categories

    method_counts: dict[str, int] = {}
    for task in TASKS:
        method_counts[task["scoring"]["method"]] = method_counts.get(task["scoring"]["method"], 0) + 1

    manifest = {
        "record_version": RECORD_VERSION,
        "campaign": "campaign-2-capability-frontier",
        "generator": "bench/campaign2/tasks/generate_fixtures.py",
        "total_tasks": len(TASKS),
        "tier_totals": tiers,
        "category_totals": categories,
        "tier_by_category_grid": grid,
        "verifier_method_totals": method_counts,
        "task_ids_in_order": [task["id"] for task in TASKS],
        "notes": [
            "Tasks are AUTHORED originals (see each task's 'source' field), not "
            "transcriptions of real published benchmark items -- a deliberate "
            "departure from the registration's 'public benchmark items with "
            "published answers' language; see the registration amendment "
            "'Harness implementation notes (2026-07-19, pre-data)' for why.",
            "Every task has exactly one automated verifier method: unit_test, "
            "exact_match, numeric_tolerance, or checklist_script. No task is "
            "scored by a human or an LLM judge.",
            "Analysis-tier documents are synthetic, seeded, and reused across "
            "sibling tasks within the same tier (one document per tier, "
            "multiple questions against it) -- see each analysis task's "
            "'document_id' field.",
        ],
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
