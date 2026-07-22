"""Dimension (a): CODING -- campaign2's 8 category=="code" unit_test tasks.

Two ways to get a score for one skip-set, producing the SAME output shape:

  - `score_coding_from_sweep_entry` -- reuse an already-measured
    bench/layer_skip/results/sweep_results.json drop-count entry's own
    `task_scores.results` (run_sweep.py's `default_task_ids()` already
    includes every code task, so the sweep has already paid this exact
    generation cost at temperature=0.0/greedy -- re-running it would not
    even produce a different number, only waste wall-clock and GPU time the
    task brief says not to contend for). Zero model calls.
  - `score_coding_fresh` -- actually call the engine. Used whenever no
    matching sweep entry is available (e.g. a skip-set not in
    sweep_results.json's drop_counts, such as a healed candidate scored
    directly against this harness, or `--self-test`, which has no sweep
    output to reuse at all). Mirrors bench/layer_skip/run_sweep.py's own
    `measure_task_scores` (same greedy/temperature=0.0 request shape),
    filtered to category=="code".

Both reuse bench/campaign2/scoring.py's `score_response` verifier directly
(never reimplemented) per the design brief's explicit instruction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CAMPAIGN2_TASKS_DIR = REPO_ROOT / "bench" / "campaign2" / "tasks"


def load_code_tasks() -> list[dict]:
    manifest = json.loads((CAMPAIGN2_TASKS_DIR / "manifest.json").read_text(encoding="utf-8"))
    tasks = []
    for task_id in manifest["task_ids_in_order"]:
        task = json.loads((CAMPAIGN2_TASKS_DIR / f"{task_id}.json").read_text(encoding="utf-8"))
        if task["category"] == "code":
            tasks.append(task)
    return tasks


def _summarize(results: list[dict]) -> dict:
    n = len(results)
    return {
        "n_tasks": n,
        "pass_rate": sum(1 for r in results if r["passed"]) / n if n else float("nan"),
        "mean_score": sum(r["score"] for r in results) / n if n else float("nan"),
        "results": results,
    }


def score_coding_from_sweep_entry(sweep_drop_count_entry: dict) -> dict:
    """`sweep_drop_count_entry` is one value of run_sweep.py's own
    `results["drop_counts"][key]` dict (i.e.
    `sweep_results["drop_counts"]["4"]`, etc.) -- see its `task_scores.results`
    list, each row shaped `{"task_id","category","tier","passed","score",...}`.
    Raises KeyError loudly (not a silent empty result) if that shape ever
    changes out from under this function -- an empty/wrong result silently
    passing every downstream floor check would be far worse than a loud
    crash here."""
    all_results = sweep_drop_count_entry["task_scores"]["results"]
    code_results = [r for r in all_results if r["category"] == "code"]
    if not code_results:
        raise KeyError(
            "sweep entry's task_scores.results contains no category=='code' rows -- "
            "was this sweep run with a --tasks subset that excluded code tasks?"
        )
    summary = _summarize(code_results)
    summary["source"] = "reused_from_sweep"
    return summary


def score_coding_fresh(engine, render_prompt, *, max_tokens: int = 800) -> dict:
    """Actually runs the 8 code tasks against `engine` (anything shaped like
    bench.layer_skip.common's InferenceEngine, or run_quality_floor.py's
    ScriptedEngine for --self-test) using `render_prompt` (a
    bench.quality_floor.common.ChatRenderer -- same convention as the other
    three dimension modules), exactly mirroring run_sweep.py's
    `measure_task_scores` request shape (greedy, temperature=0.0, top_p=1.0,
    thinking off, stop_on_eos=True)."""
    from bench.campaign2.scoring import score_response

    tasks = load_code_tasks()
    results = []
    for task in tasks:
        prompt_text = render_prompt(task["prompt"], system_prompt=task.get("system_prompt") or "")
        response_text, stats = engine.generate_with_stats(
            prompt_text, max_tokens=max_tokens, temperature=0.0, top_p=1.0, stop_on_eos=True
        )
        verdict = score_response(task, response_text)
        results.append(
            {
                "task_id": task["id"],
                "category": task["category"],
                "tier": task["tier"],
                "passed": verdict.passed,
                "score": verdict.score,
                "generated_tokens": stats.generated_tokens,
                "finish_reason": stats.finish_reason,
            }
        )
    summary = _summarize(results)
    summary["source"] = "freshly_measured"
    return summary


def score_coding(
    engine, render_prompt, *, sweep_drop_count_entry: dict[str, Any] | None = None, max_tokens: int = 800
) -> dict:
    """Dispatcher: reuse the sweep's own measurement when available, else run
    fresh. `sweep_drop_count_entry=None` always takes the fresh path (this is
    what --self-test uses, and what a caller re-scoring a candidate the
    sweep never measured -- e.g. a healed checkpoint -- would use too)."""
    if sweep_drop_count_entry is not None:
        return score_coding_from_sweep_entry(sweep_drop_count_entry)
    return score_coding_fresh(engine, render_prompt, max_tokens=max_tokens)
