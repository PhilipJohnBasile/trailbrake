"""Unit tests for bench/quality_floor/ -- run against canned response text and
hand-written fixture dicts, no model, no server, no network, no GPU. Mirrors
tests/test_campaign2_scoring.py's own convention: every verifier is exercised
with at least one input that should PASS and one that should FAIL, so these
tests prove each check actually discriminates rather than trivially
accepting anything.

Run with:

    .venv/bin/python -m pytest tests/test_quality_floor.py -q
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench.quality_floor import coding, floor_spec, long_context, tool_format
from bench.quality_floor import common as qf_common
from bench.quality_floor import run_quality_floor as rqf


def _fake_render_prompt(prompt: str, *, system_prompt: str = "", tools=None) -> str:
    return prompt


# ---------------------------------------------------------------------------
# floor_spec.evaluate_floor
# ---------------------------------------------------------------------------


def _perfect_scores() -> dict:
    return {
        "coding": {"pass_rate": 1.0, "mean_score": 1.0},
        "long_context": {"recall_accuracy": 1.0, "full_recall_rate": 1.0, "any_exact_loop_detected": False},
        "tool_format": {"tool_call_adherence_rate": 1.0, "json_format_adherence_rate": 1.0},
    }


class FloorSpecTests(unittest.TestCase):
    def test_baseline_scored_against_itself_always_passes(self):
        scores = _perfect_scores()
        verdict = floor_spec.evaluate_floor(scores, scores, drop_count=0)
        self.assertTrue(verdict.overall_pass)
        self.assertFalse(verdict.human_review_required)
        for dim in verdict.dimensions.values():
            self.assertTrue(dim.passed, f"{dim.name} unexpectedly failed against itself")

    def test_coding_passes_at_exact_boundary_thresholds(self):
        baseline = _perfect_scores()
        candidate = _perfect_scores()
        candidate["coding"] = {
            "pass_rate": 1.0 - floor_spec.CODING_MAX_PASS_RATE_DROP_VS_BASELINE,
            "mean_score": 1.0 - floor_spec.CODING_MAX_MEAN_SCORE_DROP_VS_BASELINE,
        }
        verdict = floor_spec.evaluate_floor(candidate, baseline, drop_count=4)
        self.assertTrue(verdict.dimensions["coding"].passed, verdict.dimensions["coding"].checks)

    def test_coding_fails_below_absolute_and_delta_floors(self):
        baseline = _perfect_scores()
        candidate = _perfect_scores()
        candidate["coding"] = {"pass_rate": 0.70, "mean_score": 0.50}
        verdict = floor_spec.evaluate_floor(candidate, baseline, drop_count=16)
        dim = verdict.dimensions["coding"]
        self.assertFalse(dim.passed)
        self.assertFalse(verdict.overall_pass)
        failed_ids = {c.check_id for c in dim.checks if not c.passed}
        self.assertEqual(failed_ids, {"A1", "A2", "A3"})

    def test_long_context_bright_line_loop_fails_even_with_perfect_recall(self):
        baseline = _perfect_scores()
        candidate = _perfect_scores()
        candidate["long_context"]["any_exact_loop_detected"] = True
        verdict = floor_spec.evaluate_floor(candidate, baseline, drop_count=8)
        dim = verdict.dimensions["long_context"]
        self.assertFalse(dim.passed)
        failed_ids = {c.check_id for c in dim.checks if not c.passed}
        self.assertEqual(failed_ids, {"B4"})

    def test_long_context_partial_recall_fails_absolute_and_delta(self):
        baseline = _perfect_scores()
        candidate = _perfect_scores()
        candidate["long_context"] = {"recall_accuracy": 0.5, "full_recall_rate": 0.0, "any_exact_loop_detected": False}
        verdict = floor_spec.evaluate_floor(candidate, baseline, drop_count=16)
        dim = verdict.dimensions["long_context"]
        self.assertFalse(dim.passed)
        failed_ids = {c.check_id for c in dim.checks if not c.passed}
        self.assertEqual(failed_ids, {"B1", "B2", "B3"})

    def test_tool_format_fails_independently_on_tool_calls_and_json(self):
        baseline = _perfect_scores()
        candidate = _perfect_scores()
        candidate["tool_format"] = {"tool_call_adherence_rate": 0.0, "json_format_adherence_rate": 1.0}
        verdict = floor_spec.evaluate_floor(candidate, baseline, drop_count=4)
        dim = verdict.dimensions["tool_format"]
        self.assertFalse(dim.passed)
        failed_ids = {c.check_id for c in dim.checks if not c.passed}
        self.assertEqual(failed_ids, {"C1", "C2"})  # json checks (C3/C4) still pass independently

    def test_to_dict_round_trips_check_ids(self):
        verdict = floor_spec.evaluate_floor(_perfect_scores(), _perfect_scores(), drop_count=0)
        payload = verdict.to_dict()
        self.assertEqual(payload["drop_count"], 0)
        coding_checks = {c["check_id"] for c in payload["dimensions"]["coding"]["checks"]}
        self.assertEqual(coding_checks, {"A1", "A2", "A3"})


# ---------------------------------------------------------------------------
# long_context.py
# ---------------------------------------------------------------------------


class LongContextTests(unittest.TestCase):
    def test_build_document_is_deterministic(self):
        kwargs = dict(seed=7, target_tokens=120, needle_specs=[("Test Alpha", 0.2), ("Test Beta", 0.8)])
        doc_a = long_context.build_document("doc-a", **kwargs)
        doc_b = long_context.build_document("doc-a", **kwargs)
        self.assertEqual(doc_a.document_text, doc_b.document_text)
        self.assertEqual([n.value for n in doc_a.needles], [n.value for n in doc_b.needles])

    def test_different_seeds_produce_different_needle_values(self):
        doc_a = long_context.build_document("d", seed=1, target_tokens=120, needle_specs=[("K", 0.5)])
        doc_b = long_context.build_document("d", seed=2, target_tokens=120, needle_specs=[("K", 0.5)])
        self.assertNotEqual(doc_a.needles[0].value, doc_b.needles[0].value)

    def test_perfect_answer_scores_full_recall(self):
        document = long_context.build_document(
            "doc-1", seed=11, target_tokens=200, needle_specs=[("Northwind rollout", 0.2), ("Helios migration", 0.8)]
        )
        response = "\n".join(f"ANSWER {n.index}: {n.value}" for n in document.needles)
        result = long_context.score_document_response(document, response)
        self.assertEqual(result["recall_accuracy"], 1.0)
        self.assertTrue(result["full_recall"])
        self.assertFalse(result["exact_loop_detected"])

    def test_missing_one_answer_is_partial_not_full_recall(self):
        document = long_context.build_document(
            "doc-2", seed=12, target_tokens=200,
            needle_specs=[("Alpha Project", 0.15), ("Beta Project", 0.5), ("Gamma Project", 0.85)],
        )
        # Only answer questions 1 and 3 -- question 2 is skipped entirely.
        response = f"ANSWER 1: {document.needles[0].value}\nANSWER 3: {document.needles[2].value}"
        result = long_context.score_document_response(document, response)
        self.assertEqual(result["n_correct"], 2)
        self.assertFalse(result["full_recall"])
        per_needle_by_q = {p["question_number"]: p for p in result["per_needle"]}
        self.assertFalse(per_needle_by_q[2]["correct"])
        self.assertIsNone(per_needle_by_q[2]["extracted"])

    def test_wrong_values_are_scored_incorrect_not_crash(self):
        document = long_context.build_document("doc-3", seed=13, target_tokens=150, needle_specs=[("Key", 0.5)])
        response = "ANSWER 1: totally-wrong-value"
        result = long_context.score_document_response(document, response)
        self.assertEqual(result["n_correct"], 0)
        self.assertFalse(result["full_recall"])

    def test_matching_is_case_insensitive_and_tolerant_of_extra_words(self):
        document = long_context.build_document("doc-4", seed=14, target_tokens=150, needle_specs=[("Key", 0.5)])
        value = document.needles[0].value
        response = f"ANSWER 1: I believe the code is {value.lower()}, based on the memo."
        result = long_context.score_document_response(document, response)
        self.assertTrue(result["per_needle"][0]["correct"])

    def test_think_block_is_stripped_before_matching_so_it_cannot_produce_a_false_match(self):
        document = long_context.build_document("doc-5", seed=15, target_tokens=150, needle_specs=[("Key", 0.5)])
        real_value = document.needles[0].value
        response = f"<think>maybe it's ANSWER 1: WRONG-DECOY-VALUE, let me reconsider</think>\nANSWER 1: {real_value}"
        result = long_context.score_document_response(document, response)
        self.assertTrue(result["per_needle"][0]["correct"])
        self.assertEqual(result["per_needle"][0]["extracted"], real_value)

    def test_exact_repetition_loop_is_detected(self):
        document = long_context.build_document("doc-6", seed=16, target_tokens=150, needle_specs=[("Key", 0.5)])
        looping_text = "the quick brown fox jumps over the lazy dog " * 30
        result = long_context.score_document_response(document, looping_text)
        self.assertTrue(result["exact_loop_detected"])

    def test_score_long_context_aggregates_across_documents(self):
        per_document = [
            {"doc_id": "a", "n_needles": 3, "n_correct": 3, "full_recall": True, "exact_loop_detected": False},
            {"doc_id": "b", "n_needles": 3, "n_correct": 1, "full_recall": False, "exact_loop_detected": False},
        ]
        aggregate = long_context.score_long_context(per_document)
        self.assertAlmostEqual(aggregate["recall_accuracy"], 4 / 6)
        self.assertAlmostEqual(aggregate["full_recall_rate"], 0.5)
        self.assertFalse(aggregate["any_exact_loop_detected"])

    def test_score_long_context_dimension_end_to_end_with_scripted_engine(self):
        target_tokens = 100
        documents = [
            long_context.build_document(spec["doc_id"], seed=spec["seed"], target_tokens=target_tokens, needle_specs=spec["needle_specs"])
            for spec in long_context.DEFAULT_DOCUMENT_SPECS
        ]
        responses = [("\n".join(f"ANSWER {n.index}: {n.value}" for n in doc.needles), {}) for doc in documents]
        engine = qf_common.ScriptedEngine(responses)
        result = long_context.score_long_context_dimension(engine, _fake_render_prompt, target_tokens=target_tokens)
        self.assertEqual(result["recall_accuracy"], 1.0)
        self.assertEqual(engine.calls_remaining, 0)


# ---------------------------------------------------------------------------
# tool_format.py
# ---------------------------------------------------------------------------


class ToolCallScoringTests(unittest.TestCase):
    def setUp(self):
        self.task = tool_format.TOOL_CALL_TASKS[0]  # get_weather: required location, unit
        self.assertEqual(self.task["expected_name"], "get_weather")

    def test_well_formed_call_passes(self):
        response = '<tool_call>\n{"name": "get_weather", "arguments": {"location": "Boston, MA", "unit": "fahrenheit"}}\n</tool_call>'
        result = tool_format.score_tool_call_task(self.task, response)
        self.assertTrue(result["passed"], result)

    def test_wrong_function_name_fails(self):
        response = '<tool_call>\n{"name": "wrong_fn", "arguments": {"location": "Boston", "unit": "fahrenheit"}}\n</tool_call>'
        result = tool_format.score_tool_call_task(self.task, response)
        self.assertFalse(result["passed"])
        self.assertIn("name", result["reason"])

    def test_missing_required_argument_fails(self):
        response = '<tool_call>\n{"name": "get_weather", "arguments": {"location": "Boston"}}\n</tool_call>'
        result = tool_format.score_tool_call_task(self.task, response)
        self.assertFalse(result["passed"])
        self.assertIn("missing required argument keys", result["reason"])

    def test_no_tool_call_tag_fails(self):
        response = "Sure, the weather in Boston is nice today."
        result = tool_format.score_tool_call_task(self.task, response)
        self.assertFalse(result["passed"])
        self.assertEqual(result["calls_found"], 0)

    def test_arguments_as_json_encoded_string_still_parses(self):
        inner = json.dumps({"location": "Boston", "unit": "celsius"})
        response = f'<tool_call>\n{{"name": "get_weather", "arguments": {json.dumps(inner)}}}\n</tool_call>'
        result = tool_format.score_tool_call_task(self.task, response)
        self.assertTrue(result["passed"], result)

    def test_last_of_multiple_tool_calls_is_used(self):
        response = (
            '<tool_call>\n{"name": "wrong_fn", "arguments": {}}\n</tool_call>\n'
            'then, on reflection:\n'
            '<tool_call>\n{"name": "get_weather", "arguments": {"location": "Boston", "unit": "celsius"}}\n</tool_call>'
        )
        result = tool_format.score_tool_call_task(self.task, response)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["calls_found"], 2)


class JsonFormatScoringTests(unittest.TestCase):
    def test_object_keys_with_enum_valid(self):
        task = next(t for t in tool_format.JSON_FORMAT_TASKS if t["id"] == "qf-json-incident")
        response = '{"summary": "Disk full during nightly backup.", "severity": "high"}'
        result = tool_format.score_json_format_task(task, response)
        self.assertTrue(result["passed"], result)

    def test_object_keys_with_enum_rejects_bad_enum_value(self):
        task = next(t for t in tool_format.JSON_FORMAT_TASKS if t["id"] == "qf-json-incident")
        response = '{"summary": "Disk full.", "severity": "critical"}'
        result = tool_format.score_json_format_task(task, response)
        self.assertFalse(result["passed"])

    def test_object_keys_with_enum_rejects_missing_key(self):
        task = next(t for t in tool_format.JSON_FORMAT_TASKS if t["id"] == "qf-json-incident")
        response = '{"summary": "Disk full."}'
        result = tool_format.score_json_format_task(task, response)
        self.assertFalse(result["passed"])
        self.assertIn("missing", result["reason"])

    def test_object_keys_with_enum_rejects_extra_key(self):
        task = next(t for t in tool_format.JSON_FORMAT_TASKS if t["id"] == "qf-json-incident")
        response = '{"summary": "Disk full.", "severity": "high", "extra": "nope"}'
        result = tool_format.score_json_format_task(task, response)
        self.assertFalse(result["passed"])
        self.assertIn("extra", result["reason"])

    def test_object_exact_values_pass_and_fail(self):
        task = next(t for t in tool_format.JSON_FORMAT_TASKS if t["id"] == "qf-json-arithmetic")
        self.assertTrue(tool_format.score_json_format_task(task, '{"sum": 128, "product": 3807}')["passed"])
        self.assertFalse(tool_format.score_json_format_task(task, '{"sum": 129, "product": 3807}')["passed"])

    def test_array_exact_values_pass_and_fail(self):
        task = next(t for t in tool_format.JSON_FORMAT_TASKS if t["id"] == "qf-json-primes")
        self.assertTrue(tool_format.score_json_format_task(task, "[2, 3, 5, 7, 11]")["passed"])
        self.assertFalse(tool_format.score_json_format_task(task, "[2, 3, 5, 7, 13]")["passed"])
        self.assertFalse(tool_format.score_json_format_task(task, "[3, 2, 5, 7, 11]")["passed"])  # order matters

    def test_no_parseable_json_fails(self):
        task = next(t for t in tool_format.JSON_FORMAT_TASKS if t["id"] == "qf-json-status")
        result = tool_format.score_json_format_task(task, "I'm not sure how to format that.")
        self.assertFalse(result["passed"])


class ExtractJsonTests(unittest.TestCase):
    def test_extracts_raw_json_verbatim(self):
        self.assertEqual(tool_format.extract_json('{"status": "ok"}'), {"status": "ok"})

    def test_extracts_from_fenced_json_block(self):
        text = 'Here you go:\n```json\n{"status": "ok"}\n```\nHope that helps!'
        self.assertEqual(tool_format.extract_json(text), {"status": "ok"})

    def test_extracts_via_bracket_trim_fallback(self):
        text = 'The answer is {"status": "ok"} as requested.'
        self.assertEqual(tool_format.extract_json(text), {"status": "ok"})

    def test_returns_none_when_nothing_parses(self):
        self.assertIsNone(tool_format.extract_json("There is no JSON here at all."))


class ToolFormatDimensionTests(unittest.TestCase):
    def test_end_to_end_with_scripted_engine_all_good(self):
        responses = []
        for task in tool_format.TOOL_CALL_TASKS:
            arguments = {key: f"v-{key}" for key in task["required_arg_keys"]}
            responses.append((f'<tool_call>\n{{"name": "{task["expected_name"]}", "arguments": {json.dumps(arguments)}}}\n</tool_call>', {}))
        for task in tool_format.JSON_FORMAT_TASKS:
            validator = task["validator"]
            if validator["kind"] == "object_keys_with_enum":
                payload = {k: (validator["enum_values"][0] if k == validator["enum_field"] else "x") for k in validator["required_keys"]}
            else:
                payload = validator["expected"]
            responses.append((json.dumps(payload), {}))
        engine = qf_common.ScriptedEngine(responses)
        result = tool_format.score_tool_format_dimension(engine, _fake_render_prompt)
        self.assertEqual(result["tool_call_adherence_rate"], 1.0)
        self.assertEqual(result["json_format_adherence_rate"], 1.0)
        self.assertEqual(engine.calls_remaining, 0)


# ---------------------------------------------------------------------------
# coding.py
# ---------------------------------------------------------------------------


class CodingTests(unittest.TestCase):
    def test_load_code_tasks_returns_exactly_the_registered_code_tasks(self):
        tasks = coding.load_code_tasks()
        self.assertEqual(len(tasks), 8)
        self.assertTrue(all(t["category"] == "code" for t in tasks))

    def test_score_coding_from_sweep_entry_filters_to_code_and_summarizes(self):
        rows = [{"task_id": f"code-{i}", "category": "code", "tier": "easy", "passed": i < 6, "score": 1.0 if i < 6 else 0.5} for i in range(8)]
        rows.append({"task_id": "math-1", "category": "math", "tier": "easy", "passed": True, "score": 1.0})
        entry = {"task_scores": {"results": rows}}
        summary = coding.score_coding_from_sweep_entry(entry)
        self.assertEqual(summary["n_tasks"], 8)  # the math row must be excluded
        self.assertAlmostEqual(summary["pass_rate"], 6 / 8)
        self.assertAlmostEqual(summary["mean_score"], (6 * 1.0 + 2 * 0.5) / 8)
        self.assertEqual(summary["source"], "reused_from_sweep")

    def test_score_coding_from_sweep_entry_raises_if_no_code_rows(self):
        entry = {"task_scores": {"results": [{"task_id": "math-1", "category": "math", "passed": True, "score": 1.0}]}}
        with self.assertRaises(KeyError):
            coding.score_coding_from_sweep_entry(entry)

    def test_score_coding_fresh_runs_all_8_tasks_against_scripted_engine(self):
        wrong_response = "```python\ndef _this_defines_nothing_useful():\n    pass\n```"
        engine = qf_common.ScriptedEngine([(wrong_response, {})] * 8)
        summary = coding.score_coding_fresh(engine, _fake_render_prompt)
        self.assertEqual(summary["n_tasks"], 8)
        self.assertEqual(summary["pass_rate"], 0.0)
        self.assertEqual(summary["source"], "freshly_measured")
        self.assertEqual(engine.calls_remaining, 0)

    def test_dispatcher_prefers_reuse_when_sweep_entry_given(self):
        rows = [{"task_id": f"code-{i}", "category": "code", "tier": "easy", "passed": True, "score": 1.0} for i in range(8)]
        entry = {"task_scores": {"results": rows}}
        # engine/render_prompt are never touched on the reuse path -- None is safe here.
        summary = coding.score_coding(None, None, sweep_drop_count_entry=entry)
        self.assertEqual(summary["source"], "reused_from_sweep")

    def test_dispatcher_falls_back_to_fresh_when_no_sweep_entry(self):
        engine = qf_common.ScriptedEngine([("no code here", {})] * 8)
        summary = coding.score_coding(engine, _fake_render_prompt, sweep_drop_count_entry=None)
        self.assertEqual(summary["source"], "freshly_measured")


# ---------------------------------------------------------------------------
# run_quality_floor.load_candidates / select_shippable_point
# ---------------------------------------------------------------------------


class LoadCandidatesTests(unittest.TestCase):
    def test_prefers_sweep_results_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            sweep_path = Path(tmp) / "sweep_results.json"
            ranking_path = Path(tmp) / "candidate_ranking.json"  # deliberately absent
            sweep_path.write_text(json.dumps({
                "drop_counts": {
                    "0": {"drop_count": 0, "skip_set": [], "task_scores": {"results": []}},
                    "4": {"drop_count": 4, "skip_set": [1, 2, 3, 4], "task_scores": {"results": []}},
                }
            }))
            candidates = rqf.load_candidates(sweep_results_path=sweep_path, candidate_ranking_path=ranking_path)
            self.assertEqual([c["drop_count"] for c in candidates], [0, 4])
            self.assertTrue(all(c["source"] == "sweep_results" for c in candidates))
            self.assertIsNotNone(candidates[1]["sweep_entry"])

    def test_falls_back_to_candidate_ranking_when_sweep_results_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            sweep_path = Path(tmp) / "sweep_results.json"  # absent
            ranking_path = Path(tmp) / "candidate_ranking.json"
            ranking_path.write_text(json.dumps({"sweep_drop_sets": {"0": [], "4": [1, 2, 3, 4]}}))
            candidates = rqf.load_candidates(sweep_results_path=sweep_path, candidate_ranking_path=ranking_path)
            self.assertEqual([c["drop_count"] for c in candidates], [0, 4])
            self.assertTrue(all(c["source"] == "candidate_ranking" for c in candidates))
            self.assertTrue(all(c["sweep_entry"] is None for c in candidates))

    def test_raises_when_neither_file_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                rqf.load_candidates(
                    sweep_results_path=Path(tmp) / "missing_sweep.json",
                    candidate_ranking_path=Path(tmp) / "missing_ranking.json",
                )

    def test_synthesizes_missing_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            sweep_path = Path(tmp) / "sweep_results.json"
            ranking_path = Path(tmp) / "candidate_ranking.json"
            sweep_path.write_text(json.dumps({
                "drop_counts": {"4": {"drop_count": 4, "skip_set": [1, 2], "task_scores": {"results": []}}}
            }))
            candidates = rqf.load_candidates(sweep_results_path=sweep_path, candidate_ranking_path=ranking_path)
            self.assertEqual([c["drop_count"] for c in candidates], [0, 4])
            self.assertEqual(candidates[0]["source"], "synthesized_baseline")
            self.assertEqual(candidates[0]["skip_set"], [])


class SelectShippablePointTests(unittest.TestCase):
    def _record(self, drop_count: int, overall_pass: bool, human_review: bool = False) -> dict:
        return {
            "drop_count": drop_count, "skip_set": list(range(drop_count)),
            "floor_verdict": {"overall_pass": overall_pass, "human_review_required": human_review},
        }

    def test_selects_least_pruned_passing_candidate(self):
        records = [self._record(0, True), self._record(4, False), self._record(8, True), self._record(16, True)]
        result = rqf.select_shippable_point(records)
        self.assertTrue(result["shippable"])
        self.assertEqual(result["drop_count"], 8)

    def test_no_candidate_passes_recommends_stock(self):
        records = [self._record(0, True), self._record(4, False), self._record(8, False)]
        result = rqf.select_shippable_point(records)
        self.assertFalse(result["shippable"])
        self.assertIn("ship stock", result["reason"])

    def test_no_pruned_candidates_at_all_recommends_stock(self):
        result = rqf.select_shippable_point([self._record(0, True)])
        self.assertFalse(result["shippable"])

    def test_carries_through_human_review_flag(self):
        records = [self._record(0, True), self._record(4, True, human_review=True)]
        result = rqf.select_shippable_point(records)
        self.assertTrue(result["shippable"])
        self.assertTrue(result["human_review_required"])


class SelfTestIntegrationTests(unittest.TestCase):
    def test_run_self_test_does_not_raise(self):
        # run_self_test() itself raises SystemExit on any internal
        # inconsistency (see its own assertions) -- calling it here keeps a
        # regression in that logic from silently going unnoticed by CI.
        rqf.run_self_test()


if __name__ == "__main__":
    unittest.main()
