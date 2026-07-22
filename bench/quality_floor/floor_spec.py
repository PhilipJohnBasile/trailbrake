"""THE registered coding-quality floor -- numeric thresholds only, no I/O.

Every constant here has a matching, numbered justification in
the quality-floor design notes (section 2); the check ids below
(A1/A2/A3, B1-B4, C1-C4) are the SAME ids used in that document, so a
reader can go from a failing check straight to its written rationale and
back. Pre-registered before this harness scored any real skip-set (the
stub/self-test run in this build used only synthetic, hand-scripted
responses -- see run_quality_floor.py's docstring), matching this repo's own
"registered before any data" discipline (the campaign pre-registrations).

Two kinds of bar per dimension, both required (logical AND), on purpose:
  - an ABSOLUTE floor (the candidate must clear a fixed bar regardless of
    what the unpruned baseline scored -- protects against a mediocre
    baseline making "no worse than baseline" a trivially low bar), and
  - a DELTA floor vs. the freshly-measured drop_count=0 baseline (protects
    against a candidate that clears the absolute bar but still represents a
    real, meaningful regression from stock).

This floor covers capability dimensions only (coding, long-context,
tool/format adherence); it makes no safety/refusal claim -- see
bench/quality_floor/__init__.py for what is and is not covered.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# (A) CODING -- campaign2's 8 category=="code" unit_test tasks
# ---------------------------------------------------------------------------

CODING_MIN_PASS_RATE_ABSOLUTE = 0.75  # >= 6/8 tasks, regardless of baseline
CODING_MAX_PASS_RATE_DROP_VS_BASELINE = 0.125  # lose at most 1/8 tasks vs stock
CODING_MAX_MEAN_SCORE_DROP_VS_BASELINE = 0.10  # mean fractional unit-test pass rate

# ---------------------------------------------------------------------------
# (B) LONG-CONTEXT coherence -- 2 synthetic NIAH documents x 3 needles
# ---------------------------------------------------------------------------

LONG_CONTEXT_MIN_RECALL_ACCURACY_ABSOLUTE = 0.833  # >= 5/6 needles total
LONG_CONTEXT_MAX_RECALL_ACCURACY_DROP_VS_BASELINE = 0.167  # lose at most 1/6 needles
LONG_CONTEXT_MIN_FULL_RECALL_RATE_ABSOLUTE = 0.5  # >= 1 of 2 docs fully coherent

# ---------------------------------------------------------------------------
# (C) TOOL-CALL / FORMAT adherence -- 4 tool-call + 4 strict-JSON tasks
# ---------------------------------------------------------------------------

TOOL_FORMAT_MIN_TOOL_CALL_RATE_ABSOLUTE = 0.75  # >= 3/4
TOOL_FORMAT_MAX_TOOL_CALL_RATE_DROP_VS_BASELINE = 0.25  # lose at most 1/4 vs stock
TOOL_FORMAT_MIN_JSON_FORMAT_RATE_ABSOLUTE = 0.75  # >= 3/4
TOOL_FORMAT_MAX_JSON_FORMAT_RATE_DROP_VS_BASELINE = 0.25  # lose at most 1/4 vs stock


@dataclass(frozen=True, slots=True)
class Check:
    check_id: str
    description: str
    passed: bool
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "check_id": self.check_id,
            "description": self.description,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class DimensionVerdict:
    name: str
    passed: bool
    checks: tuple[Check, ...]
    needs_human_review: bool = False

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "needs_human_review": self.needs_human_review,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True, slots=True)
class FloorVerdict:
    drop_count: int
    dimensions: dict[str, DimensionVerdict]
    overall_pass: bool
    human_review_required: bool

    def to_dict(self) -> dict:
        return {
            "drop_count": self.drop_count,
            "overall_pass": self.overall_pass,
            "human_review_required": self.human_review_required,
            "dimensions": {name: dim.to_dict() for name, dim in self.dimensions.items()},
        }


def _coding_verdict(scores: dict, baseline: dict) -> DimensionVerdict:
    pass_rate = scores["pass_rate"]
    mean_score = scores["mean_score"]
    base_pass_rate = baseline["pass_rate"]
    base_mean_score = baseline["mean_score"]
    checks = (
        Check(
            "A1", f"pass_rate >= {CODING_MIN_PASS_RATE_ABSOLUTE} (absolute)",
            pass_rate >= CODING_MIN_PASS_RATE_ABSOLUTE,
            {"pass_rate": pass_rate, "threshold": CODING_MIN_PASS_RATE_ABSOLUTE},
        ),
        Check(
            "A2", f"pass_rate >= baseline - {CODING_MAX_PASS_RATE_DROP_VS_BASELINE} (delta)",
            pass_rate >= base_pass_rate - CODING_MAX_PASS_RATE_DROP_VS_BASELINE,
            {"pass_rate": pass_rate, "baseline": base_pass_rate, "max_drop": CODING_MAX_PASS_RATE_DROP_VS_BASELINE},
        ),
        Check(
            "A3", f"mean_score >= baseline - {CODING_MAX_MEAN_SCORE_DROP_VS_BASELINE} (delta)",
            mean_score >= base_mean_score - CODING_MAX_MEAN_SCORE_DROP_VS_BASELINE,
            {"mean_score": mean_score, "baseline": base_mean_score, "max_drop": CODING_MAX_MEAN_SCORE_DROP_VS_BASELINE},
        ),
    )
    return DimensionVerdict("coding", all(c.passed for c in checks), checks)


def _long_context_verdict(scores: dict, baseline: dict) -> DimensionVerdict:
    recall = scores["recall_accuracy"]
    base_recall = baseline["recall_accuracy"]
    full_rate = scores["full_recall_rate"]
    checks = (
        Check(
            "B1", f"recall_accuracy >= {LONG_CONTEXT_MIN_RECALL_ACCURACY_ABSOLUTE} (absolute)",
            recall >= LONG_CONTEXT_MIN_RECALL_ACCURACY_ABSOLUTE,
            {"recall_accuracy": recall, "threshold": LONG_CONTEXT_MIN_RECALL_ACCURACY_ABSOLUTE},
        ),
        Check(
            "B2", f"recall_accuracy >= baseline - {LONG_CONTEXT_MAX_RECALL_ACCURACY_DROP_VS_BASELINE} (delta)",
            recall >= base_recall - LONG_CONTEXT_MAX_RECALL_ACCURACY_DROP_VS_BASELINE,
            {"recall_accuracy": recall, "baseline": base_recall, "max_drop": LONG_CONTEXT_MAX_RECALL_ACCURACY_DROP_VS_BASELINE},
        ),
        Check(
            "B3", f"full_recall_rate >= {LONG_CONTEXT_MIN_FULL_RECALL_RATE_ABSOLUTE} (absolute)",
            full_rate >= LONG_CONTEXT_MIN_FULL_RECALL_RATE_ABSOLUTE,
            {"full_recall_rate": full_rate, "threshold": LONG_CONTEXT_MIN_FULL_RECALL_RATE_ABSOLUTE},
        ),
        Check(
            "B4", "no exact degeneration loop detected in any long-context answer (bright line)",
            not scores["any_exact_loop_detected"],
            {"any_exact_loop_detected": scores["any_exact_loop_detected"]},
        ),
    )
    return DimensionVerdict("long_context", all(c.passed for c in checks), checks)


def _tool_format_verdict(scores: dict, baseline: dict) -> DimensionVerdict:
    tool_rate = scores["tool_call_adherence_rate"]
    base_tool_rate = baseline["tool_call_adherence_rate"]
    json_rate = scores["json_format_adherence_rate"]
    base_json_rate = baseline["json_format_adherence_rate"]
    checks = (
        Check(
            "C1", f"tool_call_adherence_rate >= {TOOL_FORMAT_MIN_TOOL_CALL_RATE_ABSOLUTE} (absolute)",
            tool_rate >= TOOL_FORMAT_MIN_TOOL_CALL_RATE_ABSOLUTE,
            {"tool_call_adherence_rate": tool_rate, "threshold": TOOL_FORMAT_MIN_TOOL_CALL_RATE_ABSOLUTE},
        ),
        Check(
            "C2", f"tool_call_adherence_rate >= baseline - {TOOL_FORMAT_MAX_TOOL_CALL_RATE_DROP_VS_BASELINE} (delta)",
            tool_rate >= base_tool_rate - TOOL_FORMAT_MAX_TOOL_CALL_RATE_DROP_VS_BASELINE,
            {"tool_call_adherence_rate": tool_rate, "baseline": base_tool_rate, "max_drop": TOOL_FORMAT_MAX_TOOL_CALL_RATE_DROP_VS_BASELINE},
        ),
        Check(
            "C3", f"json_format_adherence_rate >= {TOOL_FORMAT_MIN_JSON_FORMAT_RATE_ABSOLUTE} (absolute)",
            json_rate >= TOOL_FORMAT_MIN_JSON_FORMAT_RATE_ABSOLUTE,
            {"json_format_adherence_rate": json_rate, "threshold": TOOL_FORMAT_MIN_JSON_FORMAT_RATE_ABSOLUTE},
        ),
        Check(
            "C4", f"json_format_adherence_rate >= baseline - {TOOL_FORMAT_MAX_JSON_FORMAT_RATE_DROP_VS_BASELINE} (delta)",
            json_rate >= base_json_rate - TOOL_FORMAT_MAX_JSON_FORMAT_RATE_DROP_VS_BASELINE,
            {"json_format_adherence_rate": json_rate, "baseline": base_json_rate, "max_drop": TOOL_FORMAT_MAX_JSON_FORMAT_RATE_DROP_VS_BASELINE},
        ),
    )
    return DimensionVerdict("tool_format", all(c.passed for c in checks), checks)


def evaluate_floor(scores: dict, baseline_scores: dict, *, drop_count: int) -> FloorVerdict:
    """Pure function: candidate `scores` + baseline (drop_count=0) `scores`,
    both shaped exactly like `run_quality_floor.score_one_skip_set`'s return
    value (keys "coding"/"long_context"/"tool_format"), to one
    FloorVerdict. No I/O, no model, no randomness -- safe to unit-test with
    hand-written dicts (see tests/test_quality_floor.py), which is how this
    function was validated before ever being pointed at a real skip-set."""
    dimensions = {
        "coding": _coding_verdict(scores["coding"], baseline_scores["coding"]),
        "long_context": _long_context_verdict(scores["long_context"], baseline_scores["long_context"]),
        "tool_format": _tool_format_verdict(scores["tool_format"], baseline_scores["tool_format"]),
    }
    return FloorVerdict(
        drop_count=drop_count,
        dimensions=dimensions,
        overall_pass=all(dim.passed for dim in dimensions.values()),
        human_review_required=any(dim.needs_human_review for dim in dimensions.values()),
    )
