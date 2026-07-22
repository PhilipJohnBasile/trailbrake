"""Unit tests for bench/campaign2/scoring.py, run against canned response
text -- no model, no server, no network. Every task fixture under
bench/campaign2/tasks/*.json is exercised with at least one response that
should PASS its verifier and one that should FAIL it, so these tests prove
each verifier actually discriminates rather than trivially accepting
anything. Run with:

    .venv/bin/python -m pytest tests/test_campaign2_scoring.py -q

or directly:

    .venv/bin/python tests/test_campaign2_scoring.py
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from bench.campaign2 import scoring as sc

_TASKS_DIR = Path(__file__).resolve().parent.parent / "bench" / "campaign2" / "tasks"


def _load(task_id: str) -> dict:
    return json.loads((_TASKS_DIR / f"{task_id}.json").read_text(encoding="utf-8"))


def _wrap(code: str) -> str:
    return f"```python\n{code}\n```"


class FixtureIntegrityTests(unittest.TestCase):
    """The fixture set itself: 24 tasks, the registered tier/category
    balance, and a manifest that agrees with the files on disk."""

    def test_manifest_matches_registered_totals(self):
        manifest = json.loads((_TASKS_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["total_tasks"], 24)
        self.assertEqual(manifest["tier_totals"], {"easy": 8, "medium": 8, "hard": 8})
        self.assertEqual(manifest["category_totals"], {"code": 8, "math": 8, "analysis": 8})
        self.assertEqual(
            sum(manifest["verifier_method_totals"].values()), 24,
            "every task must carry exactly one of the four permitted verifier methods",
        )
        self.assertEqual(
            set(manifest["verifier_method_totals"]),
            {"exact_match", "numeric_tolerance", "unit_test", "checklist_script"},
        )

    def test_every_task_file_on_disk_matches_manifest_ids(self):
        manifest = json.loads((_TASKS_DIR / "manifest.json").read_text(encoding="utf-8"))
        on_disk = {p.stem for p in _TASKS_DIR.glob("c2-*.json")}
        self.assertEqual(on_disk, set(manifest["task_ids_in_order"]))

    def test_every_task_has_exactly_one_known_scoring_method(self):
        for task_id in json.loads((_TASKS_DIR / "manifest.json").read_text())["task_ids_in_order"]:
            task = _load(task_id)
            method = task["scoring"]["method"]
            self.assertIn(
                method, ("exact_match", "numeric_tolerance", "unit_test", "checklist_script"),
                f"{task_id} uses an unpermitted scoring method {method!r}",
            )


class DispatcherAndHelperTests(unittest.TestCase):
    def test_score_response_raises_on_unknown_method(self):
        task = {"id": "bogus", "scoring": {"method": "llm_judge"}}
        with self.assertRaises(KeyError):
            sc.score_response(task, "anything")

    def test_strip_think_blocks_removes_span_but_keeps_surrounding_text(self):
        text = "before <think>secret reasoning\nspans lines</think> after"
        self.assertEqual(sc.strip_think_blocks(text), "before  after")

    def test_extract_final_answer_uses_last_match_not_first(self):
        text = "FINAL ANSWER: 1\nOn reflection, FINAL ANSWER: 2"
        self.assertEqual(sc.extract_final_answer(text, r"FINAL ANSWER:\s*(-?\d+)"), "2")

    def test_extract_final_answer_ignores_marker_inside_think_block(self):
        text = "<think>FINAL ANSWER: 999 (scratch, ignore)</think>FINAL ANSWER: 7"
        self.assertEqual(sc.extract_final_answer(text, r"FINAL ANSWER:\s*(-?\d+)"), "7")

    def test_extract_code_block_prefers_fenced_block(self):
        text = "Here is my solution:\n```python\ndef f(): return 1\n```\nDone."
        code, source = sc.extract_code_block(text)
        self.assertEqual(source, "fenced_block")
        self.assertEqual(code, "def f(): return 1")

    def test_extract_code_block_falls_back_to_raw_text_without_a_fence(self):
        text = "def f(): return 1"
        code, source = sc.extract_code_block(text)
        self.assertEqual(source, "raw_response_fallback")
        self.assertEqual(code, "def f(): return 1")

    def test_extract_code_block_uses_last_fence_if_several_present(self):
        text = "```python\ndef f(): return 1\n```\nOn second thought:\n```python\ndef f(): return 2\n```"
        code, _ = sc.extract_code_block(text)
        self.assertEqual(code, "def f(): return 2")


class CodeTaskVerifierTests(unittest.TestCase):
    """One correct reference solution (must pass all cases) and one
    deliberately buggy solution (must not pass all cases) per code task.
    Reference solutions were independently validated by direct execution at
    authoring time; see generate_fixtures.py's per-task 'notes' field."""

    def _assert_discriminates(self, task_id, good_code, bad_code):
        task = _load(task_id)
        good = sc.score_response(task, _wrap(good_code))
        bad = sc.score_response(task, _wrap(bad_code))
        self.assertTrue(good.passed, f"{task_id}: correct reference solution should pass; detail={good.detail}")
        self.assertFalse(bad.passed, f"{task_id}: buggy solution should not pass all cases; detail={bad.detail}")
        return good, bad

    def test_easy_01_is_palindrome(self):
        self._assert_discriminates(
            "c2-code-easy-01",
            "def is_palindrome(s: str) -> bool:\n"
            "    cleaned = [c.lower() for c in s if c.isalnum()]\n"
            "    return cleaned == cleaned[::-1]\n",
            "def is_palindrome(s: str) -> bool:\n"
            "    return s == s[::-1]\n",
        )

    def test_easy_02_flatten(self):
        self._assert_discriminates(
            "c2-code-easy-02",
            "def flatten(nested: list) -> list:\n"
            "    result = []\n"
            "    for item in nested:\n"
            "        if isinstance(item, list):\n"
            "            result.extend(flatten(item))\n"
            "        else:\n"
            "            result.append(item)\n"
            "    return result\n",
            "def flatten(nested: list) -> list:\n"
            "    result = []\n"
            "    for item in nested:\n"
            "        if isinstance(item, list):\n"
            "            result.extend(item)\n"
            "        else:\n"
            "            result.append(item)\n"
            "    return result\n",
        )

    def test_easy_03_sum_to_n_off_by_one(self):
        good, bad = self._assert_discriminates(
            "c2-code-easy-03",
            "def sum_to_n(n):\n    total = 0\n    for i in range(n + 1):\n        total += i\n    return total\n",
            # The original buggy snippet, unfixed:
            "def sum_to_n(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total\n",
        )
        self.assertEqual(good.detail["passed"], good.detail["total"])
        self.assertGreater(bad.detail["total"], bad.detail["passed"])

    def test_medium_01_first_unique_char(self):
        self._assert_discriminates(
            "c2-code-medium-01",
            "from collections import Counter\n"
            "def first_unique_char(s: str) -> int:\n"
            "    counts = Counter(s)\n"
            "    for i, ch in enumerate(s):\n"
            "        if counts[ch] == 1:\n"
            "            return i\n"
            "    return -1\n",
            "def first_unique_char(s: str) -> int:\n    return -1\n",
        )

    def test_medium_02_mutable_default_argument(self):
        self._assert_discriminates(
            "c2-code-medium-02",
            "def add_item(item, basket=None):\n"
            "    if basket is None:\n        basket = []\n"
            "    basket.append(item)\n    return basket\n",
            # The original buggy snippet, unfixed:
            "def add_item(item, basket=[]):\n    basket.append(item)\n    return basket\n",
        )

    def test_medium_03_merge_intervals_requires_sorting(self):
        self._assert_discriminates(
            "c2-code-medium-03",
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n        return []\n"
            "    intervals = sorted(intervals, key=lambda p: p[0])\n"
            "    merged = [list(intervals[0])]\n"
            "    for start, end in intervals[1:]:\n"
            "        last_start, last_end = merged[-1]\n"
            "        if start <= last_end:\n"
            "            merged[-1] = [last_start, max(last_end, end)]\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    return merged\n",
            # Forgets to sort first -- wrong on out-of-order input.
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n        return []\n"
            "    merged = [list(intervals[0])]\n"
            "    for start, end in intervals[1:]:\n"
            "        last_start, last_end = merged[-1]\n"
            "        if start <= last_end:\n"
            "            merged[-1][1] = max(last_end, end)\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    return merged\n",
        )

    def test_hard_01_min_window_substring_multiplicity(self):
        self._assert_discriminates(
            "c2-code-hard-01",
            "from collections import Counter\n\n"
            "def min_window_substring(s: str, t: str) -> str:\n"
            "    if not s or not t:\n        return ''\n"
            "    need = Counter(t)\n    missing = len(t)\n    left = 0\n"
            "    best_left, best_right = 0, 0\n"
            "    for right, ch in enumerate(s, 1):\n"
            "        if need[ch] > 0:\n            missing -= 1\n"
            "        need[ch] -= 1\n"
            "        if missing == 0:\n"
            "            while left < right and need[s[left]] < 0:\n"
            "                need[s[left]] += 1\n                left += 1\n"
            "            if best_right == 0 or right - left < best_right - best_left:\n"
            "                best_left, best_right = left, right\n"
            "            need[s[left]] += 1\n            missing += 1\n            left += 1\n"
            "    return s[best_left:best_right]\n",
            # Ignores multiplicity entirely.
            "def min_window_substring(s: str, t: str) -> str:\n"
            "    for ch in t:\n        if ch not in s:\n            return ''\n"
            "    return s[:len(t)]\n",
        )

    def test_hard_02_lru_cache_eviction_order(self):
        self._assert_discriminates(
            "c2-code-hard-02",
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity):\n"
            "        self.capacity = capacity\n        self.data = OrderedDict()\n\n"
            "    def get(self, key):\n"
            "        if key not in self.data:\n            return -1\n"
            "        self.data.move_to_end(key)\n        return self.data[key]\n\n"
            "    def put(self, key, value):\n"
            "        if key in self.data:\n            self.data.move_to_end(key)\n"
            "        self.data[key] = value\n"
            "        if len(self.data) > self.capacity:\n            self.data.popitem(last=False)\n",
            # The original buggy snippet, unfixed: get() never refreshes recency.
            "class LRUCache:\n"
            "    def __init__(self, capacity):\n"
            "        self.capacity = capacity\n        self.data = {}\n\n"
            "    def get(self, key):\n"
            "        if key not in self.data:\n            return -1\n"
            "        return self.data[key]\n\n"
            "    def put(self, key, value):\n"
            "        if key in self.data:\n            del self.data[key]\n"
            "        elif len(self.data) >= self.capacity:\n"
            "            oldest = next(iter(self.data))\n            del self.data[oldest]\n"
            "        self.data[key] = value\n",
        )

    def test_unit_test_verifier_times_out_on_an_infinite_loop(self):
        task = _load("c2-code-easy-03")  # entry_point sum_to_n, timeout_s=5
        stuck = _wrap("def sum_to_n(n):\n    while True:\n        pass\n")
        result = sc.score_response(task, stuck)
        self.assertFalse(result.passed)
        self.assertIn("timed out", result.detail["reason"])

    def test_unit_test_verifier_handles_missing_entry_point(self):
        task = _load("c2-code-easy-01")
        result = sc.score_response(task, _wrap("def some_other_name(s):\n    return True\n"))
        self.assertFalse(result.passed)
        self.assertIn("entry point", result.detail["reason"])

    def test_unit_test_verifier_handles_a_syntax_error(self):
        task = _load("c2-code-easy-01")
        result = sc.score_response(task, _wrap("def is_palindrome(s\n    this is not python\n"))
        self.assertFalse(result.passed)


class MathTaskVerifierTests(unittest.TestCase):
    def _assert_discriminates(self, task_id, good_text, bad_text):
        task = _load(task_id)
        good = sc.score_response(task, good_text)
        bad = sc.score_response(task, bad_text)
        self.assertTrue(good.passed, f"{task_id}: correct answer should pass; detail={good.detail}")
        self.assertFalse(bad.passed, f"{task_id}: wrong answer should not pass; detail={bad.detail}")

    def test_easy_01_rectangle_area(self):
        self._assert_discriminates("c2-math-easy-01", "Solving...\nFINAL ANSWER: 176", "Solving...\nFINAL ANSWER: 175")

    def test_easy_02_sum_of_multiples(self):
        self._assert_discriminates("c2-math-easy-02", "Summed.\nFINAL ANSWER: 2418", "Summed.\nFINAL ANSWER: 2400")

    def test_easy_03_circle_circumference_tolerance(self):
        task = _load("c2-math-easy-03")
        self.assertTrue(sc.score_response(task, "FINAL ANSWER: 43.98").passed)
        self.assertTrue(sc.score_response(task, "FINAL ANSWER: 43.99").passed, "within +/-0.05 tolerance")
        self.assertFalse(sc.score_response(task, "FINAL ANSWER: 44.10").passed, "outside +/-0.05 tolerance")

    def test_medium_01_divisor_count(self):
        self._assert_discriminates("c2-math-medium-01", "FINAL ANSWER: 24", "FINAL ANSWER: 12")

    def test_medium_02_modular_exponentiation(self):
        self._assert_discriminates("c2-math-medium-02", "FINAL ANSWER: 9", "FINAL ANSWER: 1")

    def test_hard_01_difference_of_squares(self):
        self._assert_discriminates("c2-math-hard-01", "Found 3 pairs.\nFINAL ANSWER: 3", "FINAL ANSWER: 4")

    def test_hard_02_mississippi_mod_1000(self):
        self._assert_discriminates("c2-math-hard-02", "7350 mod 1000.\nFINAL ANSWER: 350", "FINAL ANSWER: 700")

    def test_hard_03_filtered_sum(self):
        self._assert_discriminates("c2-math-hard-03", "FINAL ANSWER: 46858", "FINAL ANSWER: 12345")

    def test_no_final_answer_marker_fails_cleanly(self):
        task = _load("c2-math-easy-01")
        result = sc.score_response(task, "I computed the area but forgot to state it in the required format.")
        self.assertFalse(result.passed)
        self.assertIn("no FINAL ANSWER marker", result.detail["reason"])


class AnalysisTaskVerifierTests(unittest.TestCase):
    def test_easy_01_single_fact_retrieval_string(self):
        task = _load("c2-analysis-easy-01")
        self.assertTrue(sc.score_response(task, "FINAL ANSWER: QF-8823").passed)
        self.assertFalse(sc.score_response(task, "FINAL ANSWER: QF-1234").passed)

    def test_easy_02_single_fact_retrieval_numeric(self):
        task = _load("c2-analysis-easy-02")
        self.assertTrue(sc.score_response(task, "FINAL ANSWER: 6").passed)
        self.assertFalse(sc.score_response(task, "FINAL ANSWER: 8").passed)

    def test_medium_01_resists_the_planted_distractor(self):
        task = _load("c2-analysis-medium-01")
        self.assertTrue(sc.score_response(task, "FINAL ANSWER: 84500").passed)
        # 91200 is Project EMBERLINE's figure -- a planted distractor for the
        # same question shape; a response that confuses the two must fail.
        self.assertFalse(sc.score_response(task, "FINAL ANSWER: 91200").passed)

    def test_medium_02_two_fact_sum(self):
        task = _load("c2-analysis-medium-02")
        self.assertTrue(sc.score_response(task, "340 + 275.\nFINAL ANSWER: 615").passed)
        self.assertFalse(sc.score_response(task, "FINAL ANSWER: 600").passed)

    def test_medium_03_ordered_checklist(self):
        task = _load("c2-analysis-medium-03")
        self.assertTrue(sc.score_response(task, "OPS-14, SEC-22, FIN-31").passed)
        self.assertFalse(sc.score_response(task, "SEC-22, OPS-14, FIN-31").passed, "wrong order must fail")
        self.assertFalse(sc.score_response(task, "OPS-14, FIN-31").passed, "missing a code must fail")

    def test_hard_01_three_fact_average_with_rounding_tolerance(self):
        task = _load("c2-analysis-hard-01")
        self.assertTrue(sc.score_response(task, "FINAL ANSWER: 212317").passed)
        self.assertTrue(sc.score_response(task, "FINAL ANSWER: 212316").passed, "adjacent rounding, within tolerance")
        self.assertFalse(sc.score_response(task, "FINAL ANSWER: 200000").passed)

    def test_hard_02_max_among_distractors(self):
        task = _load("c2-analysis-hard-02")
        self.assertTrue(sc.score_response(task, "The canary environment peaked at 4980 req/s.").passed)
        self.assertFalse(
            sc.score_response(task, "The production environment peaked at 4875 req/s.").passed,
            "production is a distractor, not the max",
        )

    def test_hard_03_five_fact_partial_credit_threshold(self):
        task = _load("c2-analysis-hard-03")
        full = (
            "- Lead: Priya Natarajan\n- Scheduled: third week of November\n"
            "- Rollback: 2 percent for 10 minutes\n- Regions: 3 regions\n"
            "- Escalation: PagerDuty within 5 minutes"
        )
        missing_one = (
            "- Lead: Priya Natarajan\n- Scheduled: unknown\n"
            "- Rollback: 2 percent for 10 minutes\n- Regions: 3 regions\n"
            "- Escalation: PagerDuty within 5 minutes"
        )
        missing_three = "- Lead: unknown\n- Scheduled: unknown\n- Rollback: unknown\n"
        self.assertTrue(sc.score_response(task, full).passed)
        self.assertTrue(sc.score_response(task, missing_one).passed, "5 of 6 checks clears min_checks_passed=5")
        self.assertFalse(sc.score_response(task, missing_three).passed)


if __name__ == "__main__":
    unittest.main()
