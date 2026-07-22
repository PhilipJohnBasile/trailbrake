"""THE CLI -- scores every layer-skip sweep candidate against the
pre-registered quality floor (the quality-floor design notes) and
reports the least-pruned skip-set that clears it. This is external review's
shipping-path dependency, made mechanical: "pick the least-pruned point
meeting a predefined coding-quality floor," then "run a compact regression
pack" -- run_sweep.py already produces the Pareto candidates; this module is
the "is a given candidate actually safe to ship" gate on top of it.

Real run (GPU-gated -- mirrors bench/layer_skip/common.py's
GPU_POLL_PATTERN/wait_for_gpu_clear exactly, reused not reinvented):

    .venv/bin/python -m bench.quality_floor.run_quality_floor \\
        --poll-timeout-seconds 0 --poll-interval-seconds 30

Reads bench/layer_skip/results/sweep_results.json (falling back to
candidate_ranking.json's `sweep_drop_sets` if the sweep hasn't produced real
measurements yet), scores every candidate skip-set found there -- plus an
always-present drop_count=0/empty-skip-set baseline, synthesized if neither
input file already has one -- across all three quality-floor dimensions, and
writes bench/quality_floor/results/quality_floor_results.json, checkpointed
per candidate exactly like run_sweep.py checkpoints per drop-count (an
interruption loses at most one in-flight candidate).

Self-test (no model, no GPU, no checkpoint required -- run any time):

    .venv/bin/python -m bench.quality_floor.run_quality_floor --self-test

Builds 4 synthetic candidates (drop_count 0/4/8/16, alternating scripted
"good"/"bad" response quality) via `common.ScriptedEngine`, runs the EXACT
same `score_one_skip_set` orchestration the real path uses, and asserts the
selection logic picks drop_count=8 (the least-pruned "good" candidate,
skipping the failing drop_count=4) as shippable -- proving the scoring,
floor-evaluation, and candidate-selection plumbing is wired together
correctly end to end, independent of any model or GPU. Per-function
correctness (does each scorer discriminate a right answer from a wrong one)
is proven separately and more thoroughly in tests/test_quality_floor.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench.layer_skip import common as layer_skip_common  # noqa: E402
from bench.quality_floor import coding, floor_spec, long_context, tool_format  # noqa: E402
from bench.quality_floor import common as qf_common  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SWEEP_RESULTS_PATH = REPO_ROOT / "bench" / "layer_skip" / "results" / "sweep_results.json"
CANDIDATE_RANKING_PATH = REPO_ROOT / "bench" / "layer_skip" / "results" / "candidate_ranking.json"


# ---------------------------------------------------------------------------
# Candidate loading -- "wire it to consume the sweep's output"
# ---------------------------------------------------------------------------


def load_candidates(*, sweep_results_path: Path, candidate_ranking_path: Path) -> list[dict]:
    """Prefers `sweep_results_path` (run_sweep.py's own measured Pareto
    candidates, INCLUDING each one's already-measured campaign2 task scores
    -- see coding.py's reuse path) and falls back to
    `candidate_ranking_path`'s `sweep_drop_sets` (select_candidates.py's
    output -- skip-sets only, no measurements yet) if the sweep hasn't run.
    Always guarantees a drop_count=0 entry is present (synthesized as an
    empty skip-set if neither file already has one), since every delta-based
    floor check needs a baseline to compare against. Returns candidates
    sorted ascending by drop_count."""
    candidates: dict[int, dict] = {}
    if sweep_results_path.exists():
        data = layer_skip_common.read_json(sweep_results_path)
        for entry in data["drop_counts"].values():
            drop_count = entry["drop_count"]
            candidates[drop_count] = {
                "drop_count": drop_count,
                "skip_set": list(entry["skip_set"]),
                "source": "sweep_results",
                "sweep_entry": entry,
            }
    elif candidate_ranking_path.exists():
        data = layer_skip_common.read_json(candidate_ranking_path)
        for key, skip_set in data["sweep_drop_sets"].items():
            drop_count = int(key)
            candidates[drop_count] = {
                "drop_count": drop_count,
                "skip_set": list(skip_set),
                "source": "candidate_ranking",
                "sweep_entry": None,
            }
    else:
        raise SystemExit(
            f"Neither {sweep_results_path} nor {candidate_ranking_path} exists -- run "
            "bench/layer_skip/select_candidates.py (and, once the GPU is free, run_sweep.py) first."
        )
    if 0 not in candidates:
        candidates[0] = {"drop_count": 0, "skip_set": [], "source": "synthesized_baseline", "sweep_entry": None}
    return [candidates[key] for key in sorted(candidates)]


# ---------------------------------------------------------------------------
# Per-candidate scoring -- the same function real runs and --self-test use
# ---------------------------------------------------------------------------


def score_one_skip_set(
    engine,
    render_prompt,
    *,
    sweep_entry: dict | None,
    coding_max_tokens: int = 800,
    long_context_target_tokens: int = 6000,
    long_context_max_tokens: int = 300,
    tool_format_max_tokens: int = 300,
) -> dict:
    """`engine` is anything shaped like bench.layer_skip.common's
    InferenceEngine (`.generate_with_stats(prompt, *, max_tokens, ...)`) --
    a real one for an actual run, or `common.ScriptedEngine` for
    `--self-test`. `render_prompt` is a `common.ChatRenderer`. Returns
    `{"coding": ..., "long_context": ..., "tool_format": ...}`,
    the exact shape `floor_spec.evaluate_floor` expects for both its
    `scores` and `baseline_scores` arguments."""
    return {
        "coding": coding.score_coding(
            engine, render_prompt, sweep_drop_count_entry=sweep_entry, max_tokens=coding_max_tokens
        ),
        "long_context": long_context.score_long_context_dimension(
            engine, render_prompt,
            target_tokens=long_context_target_tokens, max_answer_tokens=long_context_max_tokens,
        ),
        "tool_format": tool_format.score_tool_format_dimension(
            engine, render_prompt, max_tokens=tool_format_max_tokens
        ),
    }


def select_shippable_point(scored_candidates: list[dict]) -> dict:
    """External review's decision rule, literally: the LEAST-pruned (smallest
    drop_count > 0) candidate whose floor_verdict overall_pass is True.
    drop_count=0 (stock, no pruning) is never itself "the shippable pruned
    point" -- it is the fallback recommendation when nothing passes."""
    pruned = sorted((c for c in scored_candidates if c["drop_count"] > 0), key=lambda c: c["drop_count"])
    for candidate in pruned:
        if candidate["floor_verdict"]["overall_pass"]:
            return {
                "shippable": True,
                "drop_count": candidate["drop_count"],
                "skip_set": candidate["skip_set"],
                "human_review_required": candidate["floor_verdict"]["human_review_required"],
                "reason": (
                    f"least-pruned candidate (drop_count={candidate['drop_count']}) that clears "
                    "every quality-floor dimension"
                ),
            }
    return {
        "shippable": False,
        "drop_count": None,
        "skip_set": None,
        "human_review_required": False,
        "reason": (
            "no pruned candidate (drop_count > 0) cleared the quality floor on every dimension -- "
            "ship stock (drop_count=0) unpruned, or heal the sweep's best Pareto point "
            "(the model-surgery design notes section 4 step 6) and re-run this harness "
            "against the healed candidate"
        ),
    }


# ---------------------------------------------------------------------------
# --self-test: no model, no GPU, synthetic candidates with known outcomes
# ---------------------------------------------------------------------------


def _tool_call_good_response(task: dict) -> str:
    arguments = {key: f"example-{key}" for key in task["required_arg_keys"]}
    return f'<tool_call>\n{{"name": "{task["expected_name"]}", "arguments": {json.dumps(arguments)}}}\n</tool_call>'


def _json_format_good_response(task: dict) -> str:
    validator = task["validator"]
    if validator["kind"] == "object_keys_with_enum":
        payload = {
            key: (validator["enum_values"][0] if key == validator["enum_field"] else f"example {key}")
            for key in validator["required_keys"]
        }
    else:
        payload = validator["expected"]
    return json.dumps(payload)


def _build_good_responses(documents: list) -> list[tuple[str, dict]]:
    """Exactly 10 responses (2 long-context + 4 tool-call + 4 json-format),
    in score_one_skip_set's call order, each one a genuinely CORRECT answer
    for its fixture -- proving the "everything clears the floor" path."""
    responses: list[tuple[str, dict]] = []
    for document in documents:
        lines = [f"ANSWER {needle.index}: {needle.value}" for needle in document.needles]
        responses.append(("\n".join(lines), {}))
    for task in tool_format.TOOL_CALL_TASKS:
        responses.append((_tool_call_good_response(task), {}))
    for task in tool_format.JSON_FORMAT_TASKS:
        responses.append((_json_format_good_response(task), {}))
    return responses


def _build_bad_responses(documents: list) -> list[tuple[str, dict]]:
    """Same 10-call shape, each one a genuinely WRONG answer -- proving the
    "this candidate must be rejected" path fails every dimension, not just
    one (a deliberately unsubtle "bad" candidate, so the self-test's
    expected outcome is unambiguous)."""
    responses: list[tuple[str, dict]] = []
    for _ in documents:
        responses.append(("I'm not sure, I don't recall any specific details from that memo.", {}))
    for _ in tool_format.TOOL_CALL_TASKS:
        responses.append(("Sure! Here is some information on that, in plain prose, no tool call needed.", {}))
    for _ in tool_format.JSON_FORMAT_TASKS:
        responses.append(("Sure, here's a description instead of JSON: the answer involves several factors.", {}))
    return responses


def _fake_sweep_entry(pass_rate: float, mean_score: float, *, n: int = 8) -> dict:
    n_pass = round(pass_rate * n)
    rows = [
        {
            "task_id": f"c2-code-fake-{i:02d}", "category": "code", "tier": "easy",
            "passed": i < n_pass, "score": mean_score, "generated_tokens": 42, "finish_reason": "stop",
        }
        for i in range(n)
    ]
    return {"task_scores": {"results": rows}}


def run_self_test() -> None:
    print("=== bench.quality_floor.run_quality_floor --self-test (no model, no GPU) ===", file=sys.stderr)

    target_tokens = 150  # tiny -- this validates plumbing, not realistic context length
    documents = [
        long_context.build_document(
            spec["doc_id"], seed=spec["seed"], target_tokens=target_tokens, needle_specs=spec["needle_specs"]
        )
        for spec in long_context.DEFAULT_DOCUMENT_SPECS
    ]
    good_responses = _build_good_responses(documents)
    bad_responses = _build_bad_responses(documents)
    assert len(good_responses) == len(bad_responses) == 10, "self-test response-list length drifted from the call order"

    # Deliberately alternating good/bad so the selection logic must actually
    # skip a failing drop_count=4 to find the passing drop_count=8 -- not
    # just "the first pruned candidate happens to pass."
    synthetic_candidates = [
        {"drop_count": 0, "skip_set": [], "quality": "good", "coding": _fake_sweep_entry(1.000, 1.00)},
        {"drop_count": 4, "skip_set": [10, 20, 30, 40], "quality": "bad", "coding": _fake_sweep_entry(0.250, 0.30)},
        {"drop_count": 8, "skip_set": [5, 15, 25, 35, 45, 50, 55, 60], "quality": "good", "coding": _fake_sweep_entry(0.875, 0.90)},
        {"drop_count": 16, "skip_set": list(range(16)), "quality": "bad", "coding": _fake_sweep_entry(0.125, 0.15)},
    ]

    render_prompt = qf_common.make_fake_chat_renderer()
    baseline_scores = None
    scored: list[dict] = []
    for candidate in synthetic_candidates:
        canned = good_responses if candidate["quality"] == "good" else bad_responses
        engine = qf_common.ScriptedEngine(canned)
        scores = score_one_skip_set(
            engine, render_prompt, sweep_entry=candidate["coding"], long_context_target_tokens=target_tokens,
        )
        if engine.calls_remaining != 0:
            raise SystemExit(
                f"SELF-TEST INTERNAL ERROR: drop_count={candidate['drop_count']} left "
                f"{engine.calls_remaining} unused canned responses -- score_one_skip_set's call "
                "order no longer matches this self-test's scripted response count."
            )
        record = {"drop_count": candidate["drop_count"], "skip_set": sorted(candidate["skip_set"]), "scores": scores}
        if candidate["drop_count"] == 0:
            baseline_scores = scores
        scored.append(record)

    assert baseline_scores is not None
    for record in scored:
        verdict = floor_spec.evaluate_floor(record["scores"], baseline_scores, drop_count=record["drop_count"])
        record["floor_verdict"] = verdict.to_dict()

    shippable = select_shippable_point(scored)
    out_path = RESULTS_DIR / "self_test_results.json"
    qf_common.write_json(out_path, {"candidates": scored, "shippable_point": shippable})

    print(f"{'drop_count':>10}  {'coding':>7} {'long_ctx':>9} {'tool_fmt':>9}  {'overall':>7}  human_review", file=sys.stderr)
    for record in scored:
        dims = record["floor_verdict"]["dimensions"]
        print(
            f"{record['drop_count']:>10}  {str(dims['coding']['passed']):>7} {str(dims['long_context']['passed']):>9} "
            f"{str(dims['tool_format']['passed']):>9}  "
            f"{str(record['floor_verdict']['overall_pass']):>7}  {record['floor_verdict']['human_review_required']}",
            file=sys.stderr,
        )
    print(file=sys.stderr)
    if shippable["shippable"]:
        print(f"SHIPPABLE POINT (self-test): drop_count={shippable['drop_count']} skip_set={shippable['skip_set']}", file=sys.stderr)
    else:
        print(f"NO SHIPPABLE PRUNED POINT (self-test): {shippable['reason']}", file=sys.stderr)

    # Hand-known correct outcome given the synthetic script above: only
    # drop_count 0 and 8 ("good") should pass every dimension; 4 and 16
    # ("bad") should fail every dimension; the selector must pick 8, not 4
    # (which would be wrong -- 4 fails) and not 16 (which is more pruned
    # than 8 and also fails, so it must never be reached).
    expected_pass_by_drop_count = {0: True, 4: False, 8: True, 16: False}
    failures = [
        f"drop_count={record['drop_count']}: overall_pass={record['floor_verdict']['overall_pass']}, "
        f"expected {expected_pass_by_drop_count[record['drop_count']]}"
        for record in scored
        if record["floor_verdict"]["overall_pass"] != expected_pass_by_drop_count[record["drop_count"]]
    ]
    if shippable.get("drop_count") != 8:
        failures.append(f"shippable_point.drop_count={shippable.get('drop_count')!r}, expected 8")
    if failures:
        raise SystemExit("SELF-TEST FAILED:\n  " + "\n  ".join(failures))

    print(f"\nSELF-TEST PASSED -- scoring/floor/selection plumbing verified end-to-end. Report: {out_path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Real run
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-results", type=Path, default=SWEEP_RESULTS_PATH)
    parser.add_argument("--candidate-ranking", type=Path, default=CANDIDATE_RANKING_PATH)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--coding-max-tokens", type=int, default=800)
    parser.add_argument("--long-context-target-tokens", type=int, default=6000)
    parser.add_argument("--long-context-max-tokens", type=int, default=300)
    parser.add_argument("--tool-format-max-tokens", type=int, default=300)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "quality_floor_results.json")
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate")
    parser.add_argument("--force-rerun", action="store_true", help="re-score candidates already checkpointed")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    parser.add_argument(
        "--self-test", action="store_true",
        help="no model, no GPU -- validate the scoring/floor/selection plumbing on scripted responses",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.force:
        clear = layer_skip_common.wait_for_gpu_clear(
            timeout_seconds=args.poll_timeout_seconds, interval_seconds=args.poll_interval_seconds
        )
        if not clear:
            raise SystemExit(
                f"GPU-clear gate: BUSY (pgrep -fl {layer_skip_common.GPU_POLL_PATTERN!r} matched) and "
                "poll timed out. Re-run once clear, or pass --force after manually confirming."
            )
    print("GPU-clear gate: CLEAR (or --force). Proceeding.", file=sys.stderr)

    candidates = load_candidates(sweep_results_path=args.sweep_results, candidate_ranking_path=args.candidate_ranking)
    print(f"loaded {len(candidates)} candidate(s): drop_counts={[c['drop_count'] for c in candidates]}", file=sys.stderr)

    existing: dict = {}
    if args.out.exists():
        existing = layer_skip_common.read_json(args.out)
        print(f"resuming from existing {args.out} ({list(existing.get('candidates', {}).keys())} done)", file=sys.stderr)

    t0 = time.time()
    print(f"building engine (context_length={args.context_length})...", file=sys.stderr)
    engine = layer_skip_common.build_engine(context_length=args.context_length)
    print(f"  built in {time.time() - t0:.1f}s", file=sys.stderr)
    render_prompt = qf_common.make_real_chat_renderer(engine.model_config.model_path)

    results: dict = existing or {
        "sweep_results_path": str(args.sweep_results) if args.sweep_results.exists() else None,
        "candidate_ranking_path": str(args.candidate_ranking) if args.candidate_ranking.exists() else None,
        "config": {
            "context_length": args.context_length,
            "coding_max_tokens": args.coding_max_tokens,
            "long_context_target_tokens": args.long_context_target_tokens,
            "long_context_max_tokens": args.long_context_max_tokens,
            "tool_format_max_tokens": args.tool_format_max_tokens,
        },
        "candidates": {},
    }

    scored_candidates = []
    baseline_scores = None
    for candidate in candidates:
        key = str(candidate["drop_count"])
        if key in results["candidates"] and not args.force_rerun:
            print(f"[drop_count={candidate['drop_count']}] already checkpointed, skipping", file=sys.stderr)
            record = results["candidates"][key]
        else:
            skip_set = frozenset(candidate["skip_set"])
            print(f"\n=== drop_count={candidate['drop_count']} skip_set={sorted(skip_set)} ===", file=sys.stderr)
            layer_skip_common.set_skip_layers(engine.model, skip_set)
            layer_skip_common.reset_engine_state(engine)

            # Re-check immediately before this candidate's scoring phase --
            # a long harness run leaves time for a contending job to start.
            if not args.force and layer_skip_common.poll_gpu_clear() is not None:
                raise SystemExit(
                    f"GPU became busy before drop_count={candidate['drop_count']}'s scoring phase -- "
                    f"aborting rather than scoring under contention. Partial results are already "
                    f"checkpointed at {args.out}."
                )

            scores = score_one_skip_set(
                engine, render_prompt,
                sweep_entry=candidate["sweep_entry"],
                coding_max_tokens=args.coding_max_tokens,
                long_context_target_tokens=args.long_context_target_tokens,
                long_context_max_tokens=args.long_context_max_tokens,
                tool_format_max_tokens=args.tool_format_max_tokens,
            )
            record = {
                "drop_count": candidate["drop_count"],
                "skip_set": sorted(skip_set),
                "candidate_source": candidate["source"],
                "scores": scores,
            }
            results["candidates"][key] = record
            layer_skip_common.write_json(args.out, results)
            print(f"  checkpointed drop_count={candidate['drop_count']} -> {args.out}", file=sys.stderr)

        if candidate["drop_count"] == 0:
            baseline_scores = record["scores"]
        scored_candidates.append(record)

    if baseline_scores is None:
        raise SystemExit("internal error: drop_count=0 baseline was never scored")

    for record in scored_candidates:
        verdict = floor_spec.evaluate_floor(record["scores"], baseline_scores, drop_count=record["drop_count"])
        record["floor_verdict"] = verdict.to_dict()

    shippable = select_shippable_point(scored_candidates)
    results["shippable_point"] = shippable
    layer_skip_common.write_json(args.out, results)

    layer_skip_common.set_skip_layers(engine.model, frozenset())  # restore stock before exiting

    print("\n" + "=" * 78, file=sys.stderr)
    for record in scored_candidates:
        verdict = record["floor_verdict"]
        print(
            f"drop_count={record['drop_count']:>3}  overall_pass={str(verdict['overall_pass']):5}  "
            f"human_review_required={verdict['human_review_required']}",
            file=sys.stderr,
        )
    print("=" * 78, file=sys.stderr)
    if shippable["shippable"]:
        print(
            f"SHIPPABLE POINT: drop_count={shippable['drop_count']} skip_set={shippable['skip_set']} "
            f"(human_review_required={shippable['human_review_required']})",
            file=sys.stderr,
        )
    else:
        print(f"NO SHIPPABLE PRUNED POINT: {shippable['reason']}", file=sys.stderr)
    print(f"\nfull results at {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
