"""Unit tests for the checkpointed-protocol outcome derivation
(bench/campaign2/run_campaign2.py::derive_budget_outcomes), the core of the
the external reviewer-ruled (2026-07-19) "success is absorbing" design: a single 15-minute
trajectory's checkpoints at 1/5/15 minutes are scored once each, and a
success at an earlier checkpoint is inherited by every later one with the
same time-to-correct, regardless of what the raw text at a later checkpoint
would independently score.

Pure logic, no model, no network, no subprocess beyond what the
`exact_match`/`unit_test` verifiers themselves need (instant either way).
Fabricated `Checkpoint` objects stand in for what streaming.py would
otherwise produce from a real SSE stream -- see the module docstring in
bench/campaign2/streaming.py and the throwaway fake-SSE-server validation
this build ran separately for the streaming layer itself (not committed;
the concurrency mechanics validated there are a different concern from the
pure derivation logic tested here).
"""

from __future__ import annotations

import unittest

from bench.campaign2.run_campaign2 import derive_budget_outcomes
from bench.campaign2.streaming import Checkpoint

_EXACT_MATCH_TASK = {
    "id": "fake-exact-match",
    "scoring": {
        "method": "exact_match",
        "answer_regex": r"FINAL ANSWER:\s*(-?\d+)",
        "expected": "42",
        "normalize": "int",
    },
}

_UNIT_TEST_TASK = {
    "id": "fake-unit-test",
    "scoring": {
        "method": "unit_test",
        "entry_point": "double",
        "test_code": (
            "def run_tests(candidate):\n"
            "    ok = candidate(3) == 6\n"
            "    return {'passed': int(ok), 'failures': [] if ok else ['double(3) != 6']}\n"
        ),
        "timeout_s": 5,
        "total_cases": 1,
    },
}


def _cp(seconds, snapshot_at, text, *, natural=False, truncated=False, tokens=None):
    return Checkpoint(
        checkpoint_seconds=seconds, snapshot_at_seconds=snapshot_at, text=text,
        completion_tokens=tokens, natural_completion=natural, truncated=truncated,
    )


class DeriveBudgetOutcomesTests(unittest.TestCase):
    def test_success_at_first_checkpoint_is_absorbed_by_every_later_budget(self):
        # Natural completion at 20s, well before the 60s first checkpoint:
        # all 3 checkpoints share the identical correct snapshot.
        text = "Work shown.\nFINAL ANSWER: 42"
        checkpoints = [
            _cp(60, 20.0, text, natural=True),
            _cp(300, 20.0, text, natural=True),
            _cp(900, 20.0, text, natural=True),
        ]
        outcomes = derive_budget_outcomes(_EXACT_MATCH_TASK, checkpoints, [1, 5, 15])
        for budget in (1, 5, 15):
            self.assertTrue(outcomes[budget]["success"], budget)
            self.assertEqual(outcomes[budget]["time_to_correct_seconds"], 20.0, budget)
        # All three inherit from the SAME first-success instant.
        self.assertEqual(
            {outcomes[b]["time_to_correct_seconds"] for b in (1, 5, 15)}, {20.0},
        )

    def test_success_only_reached_between_checkpoint_one_and_two(self):
        # Still running (wrong/incomplete) at 60s; naturally completes
        # correctly at 130s, between the 60s and 300s checkpoints.
        partial_wrong = "Still thinking, no final answer yet."
        complete_correct = "Work shown.\nFINAL ANSWER: 42"
        checkpoints = [
            _cp(60, 60.0, partial_wrong, natural=False),
            _cp(300, 130.0, complete_correct, natural=True),
            _cp(900, 130.0, complete_correct, natural=True),
        ]
        outcomes = derive_budget_outcomes(_EXACT_MATCH_TASK, checkpoints, [1, 5, 15])
        self.assertFalse(outcomes[1]["success"])
        self.assertIsNone(outcomes[1]["time_to_correct_seconds"])
        self.assertTrue(outcomes[5]["success"])
        self.assertEqual(outcomes[5]["time_to_correct_seconds"], 130.0)
        self.assertTrue(outcomes[15]["success"])
        self.assertEqual(outcomes[15]["time_to_correct_seconds"], 130.0)

    def test_never_succeeds_within_the_full_trajectory(self):
        wrong = "FINAL ANSWER: 0"
        checkpoints = [
            _cp(60, 60.0, "still going", natural=False),
            _cp(300, 300.0, "still going, more text", natural=False),
            _cp(900, 900.0, wrong, natural=False, truncated=True),
        ]
        outcomes = derive_budget_outcomes(_EXACT_MATCH_TASK, checkpoints, [1, 5, 15])
        for budget in (1, 5, 15):
            self.assertFalse(outcomes[budget]["success"], budget)
            self.assertIsNone(outcomes[budget]["time_to_correct_seconds"], budget)
        self.assertTrue(outcomes[15]["truncated"])

    def test_absorbing_success_overrides_a_later_checkpoints_own_raw_verdict(self):
        """The model states the correct answer early (checkpoint@60s passes),
        then keeps talking and second-guesses itself into a WRONG restated
        answer by natural completion (checkpoint@300s/900s's raw text would,
        independently, FAIL). Per the review ruling, the derived outcome at
        5 and 15 minutes must still be SUCCESS (inherited from the 60s
        checkpoint) -- the raw per-checkpoint verdict is preserved separately
        for audit, not silently discarded."""
        early_correct = "FINAL ANSWER: 42"
        later_rambled_into_wrong = "FINAL ANSWER: 42\nWait, let me reconsider...\nFINAL ANSWER: 7"
        checkpoints = [
            _cp(60, 45.0, early_correct, natural=False),
            _cp(300, 200.0, later_rambled_into_wrong, natural=True),
            _cp(900, 200.0, later_rambled_into_wrong, natural=True),
        ]
        outcomes = derive_budget_outcomes(_EXACT_MATCH_TASK, checkpoints, [1, 5, 15])
        # Derived (absorbing) outcomes: success everywhere, TTC pinned to the
        # EARLY correct instant, not the later natural-completion time.
        for budget in (1, 5, 15):
            self.assertTrue(outcomes[budget]["success"], budget)
            self.assertEqual(outcomes[budget]["time_to_correct_seconds"], 45.0, budget)
        # Raw per-checkpoint fact preserved for audit: checkpoint@5min/15min's
        # OWN text, scored independently, is actually wrong (last "FINAL
        # ANSWER" in that text is 7, not 42) -- this must NOT be silently
        # smoothed over even though the derived outcome overrides it.
        self.assertFalse(outcomes[5]["verifier_at_this_checkpoint"]["passed"])
        self.assertFalse(outcomes[15]["verifier_at_this_checkpoint"]["passed"])
        self.assertTrue(outcomes[1]["verifier_at_this_checkpoint"]["passed"])

    def test_identical_snapshots_are_scored_once_not_rerun_per_checkpoint(self):
        """Natural completion before the first checkpoint means all three
        checkpoints share byte-identical text; the (subprocess-spawning)
        unit_test verifier must only be invoked once for that shared text,
        not three times."""
        import bench.campaign2.run_campaign2 as run_campaign2_module

        call_count = {"n": 0}
        original = run_campaign2_module.scoring.score_response

        def counting_score_response(task, text):
            call_count["n"] += 1
            return original(task, text)

        run_campaign2_module.scoring.score_response = counting_score_response
        try:
            text = "```python\ndef double(x):\n    return x * 2\n```"
            checkpoints = [
                _cp(60, 5.0, text, natural=True),
                _cp(300, 5.0, text, natural=True),
                _cp(900, 5.0, text, natural=True),
            ]
            outcomes = derive_budget_outcomes(_UNIT_TEST_TASK, checkpoints, [1, 5, 15])
        finally:
            run_campaign2_module.scoring.score_response = original

        self.assertEqual(call_count["n"], 1, "identical snapshot text must be verified exactly once")
        for budget in (1, 5, 15):
            self.assertTrue(outcomes[budget]["success"], budget)

    def test_time_to_correct_reflects_verifier_latency_exclusion(self):
        """time_to_correct_seconds must equal the checkpoint's
        snapshot_at_seconds (captured before scoring), never anything
        influenced by how long the verifier itself took to run."""
        text = "FINAL ANSWER: 42"
        checkpoints = [_cp(60, 37.5, text, natural=True), _cp(300, 37.5, text, natural=True), _cp(900, 37.5, text, natural=True)]
        outcomes = derive_budget_outcomes(_EXACT_MATCH_TASK, checkpoints, [1, 5, 15])
        self.assertEqual(outcomes[1]["time_to_correct_seconds"], 37.5)


if __name__ == "__main__":
    unittest.main()
