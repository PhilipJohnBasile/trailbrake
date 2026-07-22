"""External-drafter speculative-decoding bench for trailbrake's Qwen3-32B-4bit
coding tier. See bench/spec_decode/__init__.py for the full experiment
description and _mlx_lm_worker.py's module docstring for why generation
happens in a subprocess via `uv run --with mlx-lm` rather than an in-process
mlx-lm import (trailbrake deliberately has no mlx-lm dependency).

Measures, for the SAME rendered chat prompt, greedy/temp=0 decoding:

  (a) acceptance rate     -- exact accepted/proposed accounting from
                             mlx-lm's own speculative_generate_step output
                             stream (see common.compute_acceptance_stats).
  (b) decode tok/s         -- WITH the drafter vs WITHOUT (target-only
                             baseline), using the same decode_tokens_per_second
                             formula as src/mlx_engine/engine.py's own
                             GenerationStats (mirrored, not reinvented).
  (c) losslessness check   -- the baseline's and the speculative run's
                             token-id sequences must be IDENTICAL (mlx-lm's
                             target model verifies every drafted token
                             against its own greedy choice, so this should
                             hold by construction -- this check proves it
                             empirically on real hardware rather than
                             assuming it).

Each variant (baseline, speculative) loads its model(s) ONCE, in its own
`uv run --with mlx-lm` subprocess, then runs `--warmups` discarded plus
`--runs` measured generations inside that SAME process (mirrors
bench/layer_skip's "load once, measure many" convention -- see
bench/layer_skip/common.py's `build_engine` docstring -- rather than paying
a fresh ~17GB (target) + drafter weight load per repeat measurement).

Usage:

    .venv/bin/python -m bench.spec_decode.run_spec_decode \\
        --poll-timeout-seconds 0 --poll-interval-seconds 30

    # quick end-to-end pipeline smoke test (tiny max-tokens/runs -- still a
    # REAL model load + REAL generation, GPU-gated, NOT a --self-test):
    .venv/bin/python -m bench.spec_decode.run_spec_decode --smoke

    # pure-logic self-test (no model, no GPU, no subprocess):
    .venv/bin/python -m bench.spec_decode.run_spec_decode --self-test
"""

from __future__ import annotations

import argparse
import json
import statistics as _stats
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench.layer_skip import common as layer_skip_common  # noqa: E402
from bench.spec_decode import common  # noqa: E402

BENCH_PROMPT = (
    "Write a Python function that merges two sorted lists into one sorted "
    "list without using the built-in sort, and explain its time complexity."
)


# ---------------------------------------------------------------------------
# --self-test: no model, no GPU, no subprocess, no uv -- pure logic only.
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    print("=== bench.spec_decode.run_spec_decode --self-test (no model, no GPU, no subprocess) ===", file=sys.stderr)

    # --- Step 1: decode_tokens_per_second -- exact formula match with
    # src/mlx_engine/engine.py's own GenerationStats.decode_tokens_per_second. ---
    print("\n--- decode_tokens_per_second arithmetic ---", file=sys.stderr)
    speed_checks = [
        ("10 tokens over 2.0s decode -> 4.5 tok/s (9 measured tokens / 2.0s)",
         common.decode_tokens_per_second(10, 2.0) == 4.5),
        ("1 token (no measurable decode interval) -> 0.0 tok/s",
         common.decode_tokens_per_second(1, 5.0) == 0.0),
        ("0 decode_seconds -> 0.0 tok/s (guarded, no ZeroDivisionError)",
         common.decode_tokens_per_second(50, 0.0) == 0.0),
        ("256 tokens over 10.0s -> 25.5 tok/s (255 measured / 10.0s)",
         common.decode_tokens_per_second(256, 10.0) == 25.5),
    ]
    for label, ok in speed_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)
    if not all(ok for _, ok in speed_checks):
        raise SystemExit("SELF-TEST FAILED: decode_tokens_per_second did not match hand-computed values.")

    # --- Step 2: summarize_speed_runs -- cross-checked against a fresh
    # `statistics` computation on the same input (not hand-typed magic
    # floats), so this check itself cannot be arithmetically wrong. ---
    print("\n--- summarize_speed_runs ---", file=sys.stderr)
    sample_speeds = [18.0, 22.0, 20.0, 24.0, 16.0]
    sample_rows = [{"run": i + 1, "decode_tokens_per_second": s} for i, s in enumerate(sample_speeds)]
    summary = common.summarize_speed_runs(sample_rows)
    summary_checks = [
        ("runs == 5", summary["runs"] == 5),
        ("median matches statistics.median", summary["median_tokens_per_second"] == _stats.median(sample_speeds)),
        ("mean matches statistics.mean", summary["mean_tokens_per_second"] == _stats.mean(sample_speeds)),
        ("min == 16.0", summary["min_tokens_per_second"] == 16.0),
        ("max == 24.0", summary["max_tokens_per_second"] == 24.0),
        (
            "CoV matches pstdev/mean",
            abs(summary["coefficient_of_variation"] - _stats.pstdev(sample_speeds) / _stats.mean(sample_speeds)) < 1e-12,
        ),
    ]
    for label, ok in summary_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)
    if not all(ok for _, ok in summary_checks):
        raise SystemExit("SELF-TEST FAILED: summarize_speed_runs did not match expected statistics.")

    # --- Step 3: compute_acceptance_stats -- exact accepted/proposed
    # accounting, hand-traced against mlx_lm.generate.speculative_generate_step's
    # own round logic (mlx_lm/generate.py:464-645 in a local `ml-explore/mlx-lm`
    # clone) -- see common.compute_acceptance_stats's own
    # docstring for the derivation. Four scenarios. ---
    print("\n--- compute_acceptance_stats (exact accepted/proposed reconstruction) ---", file=sys.stderr)

    # Scenario A: every draft accepted every round (best case) -- 2 full
    # rounds of num_draft_tokens=3 (3 accepts + 1 bonus each) + a final
    # 1-token round cut short by max_tokens (no bonus -- budget exhausted
    # exactly on the last accept, matching speculative_generate_step's own
    # "if ntoks == max_tokens: break" BEFORE its bonus-yield check).
    flags_a = [True, True, True, False, True, True, True, False, True]
    stats_a = common.compute_acceptance_stats(flags_a, num_draft_tokens=3, max_tokens=9)
    checks_a = [
        ("scenario A rounds == 3", stats_a["rounds"] == 3),
        ("scenario A proposed == 7", stats_a["proposed_draft_tokens"] == 7),
        ("scenario A accepted == 7", stats_a["accepted_draft_tokens"] == 7),
        ("scenario A acceptance_rate == 1.0", stats_a["acceptance_rate"] == 1.0),
        ("scenario A total_tokens_emitted == 9", stats_a["total_tokens_emitted"] == 9),
    ]
    for label, ok in checks_a:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)

    # Scenario B: mixed accept/reject across 4 rounds (num_draft_tokens=3,
    # max_tokens=10), hand-traced round by round:
    #   R1: draft 3, accept 2 reject 1              -> T,T,F   (proposed 3, accepted 2)
    #   R2: draft 3, reject immediately              -> F       (proposed 3, accepted 0)
    #   R3: draft 3, accept all 3 + bonus            -> T,T,T,F (proposed 3, accepted 3)
    #   R4: draft 2 (budget-limited), accept 1 reject 1 -> T,F (proposed 2, accepted 1)
    flags_b = [True, True, False, False, True, True, True, False, True, False]
    stats_b = common.compute_acceptance_stats(flags_b, num_draft_tokens=3, max_tokens=10)
    checks_b = [
        ("scenario B rounds == 4", stats_b["rounds"] == 4),
        ("scenario B proposed == 11 (3+3+3+2)", stats_b["proposed_draft_tokens"] == 11),
        ("scenario B accepted == 6 (2+0+3+1)", stats_b["accepted_draft_tokens"] == 6),
        ("scenario B acceptance_rate == 6/11", abs(stats_b["acceptance_rate"] - 6 / 11) < 1e-12),
        ("scenario B total_tokens_emitted == 10", stats_b["total_tokens_emitted"] == 10),
        ("scenario B mean_accepted_per_round == 1.5", stats_b["mean_accepted_per_round"] == 1.5),
    ]
    for label, ok in checks_b:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)

    # Scenario C: zero acceptance ever (worst case; also exercises the
    # final round's num_draft shrinking to 1 due to the max_tokens boundary
    # -- num_draft_tokens=2, max_tokens=6 -> 5 rounds of 2 would overshoot,
    # so the 6th round is budget-limited to 1).
    flags_c = [False, False, False, False, False, False]
    stats_c = common.compute_acceptance_stats(flags_c, num_draft_tokens=2, max_tokens=6)
    checks_c = [
        ("scenario C rounds == 6", stats_c["rounds"] == 6),
        ("scenario C proposed == 11 (2*5 + 1)", stats_c["proposed_draft_tokens"] == 11),
        ("scenario C accepted == 0", stats_c["accepted_draft_tokens"] == 0),
        ("scenario C acceptance_rate == 0.0", stats_c["acceptance_rate"] == 0.0),
        ("scenario C total_tokens_emitted == 6", stats_c["total_tokens_emitted"] == 6),
    ]
    for label, ok in checks_c:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)

    # Scenario D: a malformed stream (two True's back to back where a
    # single target-produced correction/bonus token was expected) must
    # raise rather than silently miscount -- mirrors this repo's general
    # "loudly refuse an inconsistency" convention (e.g. KVCache.reset's own
    # refusal, the safety-confirm harness's manifest_mismatches refusal).
    malformed_raised = False
    try:
        common.compute_acceptance_stats([True, True], num_draft_tokens=1, max_tokens=10)
    except ValueError:
        malformed_raised = True
    checks_d = [("malformed from_draft stream raises ValueError rather than miscounting", malformed_raised)]
    for label, ok in checks_d:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)

    if not all(ok for _, ok in checks_a + checks_b + checks_c + checks_d):
        raise SystemExit("SELF-TEST FAILED: compute_acceptance_stats did not match hand-traced ground truth -- see above.")

    # --- Step 4: compare_token_sequences + evaluate_losslessness ---
    print("\n--- lossless token-sequence comparison ---", file=sys.stderr)
    identical = common.compare_token_sequences([1, 2, 3, 4], [1, 2, 3, 4])
    diverging = common.compare_token_sequences([1, 2, 3, 4], [1, 2, 9, 4])
    shorter = common.compare_token_sequences([1, 2, 3, 4], [1, 2, 3])
    lossless_checks = [
        ("identical sequences -> identical=True", identical["identical"] is True),
        ("diverging at index 2 -> first_divergence_index == 2", diverging["identical"] is False and diverging["first_divergence_index"] == 2),
        (
            "diverging tokens reported correctly (3 vs 9)",
            diverging["baseline_token_at_divergence"] == 3 and diverging["speculative_token_at_divergence"] == 9,
        ),
        (
            "shorter-but-matching-prefix -> divergence at the shorter length (3)",
            shorter["identical"] is False and shorter["first_divergence_index"] == 3,
        ),
    ]
    for label, ok in lossless_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)
    if not all(ok for _, ok in lossless_checks):
        raise SystemExit("SELF-TEST FAILED: compare_token_sequences did not match expected behavior.")

    all_same = common.evaluate_losslessness([[1, 2, 3]], [[1, 2, 3], [1, 2, 3]])
    one_diverges = common.evaluate_losslessness([[1, 2, 3]], [[1, 2, 3], [1, 9, 3]])
    evaluate_checks = [
        ("all-identical baseline+speculative runs -> all_identical=True", all_same["all_identical"] is True),
        ("one diverging speculative run -> all_identical=False", one_diverges["all_identical"] is False),
    ]
    for label, ok in evaluate_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)
    if not all(ok for _, ok in evaluate_checks):
        raise SystemExit("SELF-TEST FAILED: evaluate_losslessness did not match expected behavior.")

    # --- Step 5: aggregate_variant_results -- end-to-end plumbing on
    # hand-built raw_results shaped exactly like _mlx_lm_worker.py's real
    # output, proving the orchestration this package's real run depends on
    # without invoking the worker/subprocess/mlx-lm/model at all. The two
    # speculative fake runs deliberately reuse flags_a (naturally a 9-token
    # stream) and flags_b (naturally 10 tokens) together under one shared
    # max_tokens=10 -- exactly the realistic "one run in a batch stopped
    # earlier than the nominal budget" shape compute_acceptance_stats's own
    # docstring discusses; accepted-token counts are invariant to this (a
    # generously-credited "proposed" count for the short run's final
    # partial round is the only difference -- see that docstring), so only
    # `accepted`, not `proposed`, is asserted for it below. ---
    print("\n--- aggregate_variant_results (end-to-end plumbing on fake worker output) ---", file=sys.stderr)
    fake_baseline_raw = [
        {"run": 1, "generated_tokens": 32, "decode_seconds": 2.0, "from_draft": [False] * 32},
        {"run": 2, "generated_tokens": 32, "decode_seconds": 1.8, "from_draft": [False] * 32},
    ]
    baseline_summary = common.aggregate_variant_results(fake_baseline_raw, num_draft_tokens=None, max_tokens=32)
    fake_speculative_raw = [
        {"run": 1, "generated_tokens": 9, "decode_seconds": 0.5, "from_draft": flags_a},
        {"run": 2, "generated_tokens": 10, "decode_seconds": 0.6, "from_draft": flags_b},
    ]
    speculative_summary = common.aggregate_variant_results(fake_speculative_raw, num_draft_tokens=3, max_tokens=10)
    aggregate_checks = [
        ("baseline aggregate has no 'acceptance' key (num_draft_tokens=None)", "acceptance" not in baseline_summary),
        ("baseline speed.runs == 2", baseline_summary["speed"]["runs"] == 2),
        ("speculative aggregate has 'acceptance'", "acceptance" in speculative_summary),
        ("speculative acceptance.per_run has 2 entries", len(speculative_summary["acceptance"]["per_run"]) == 2),
        (
            "speculative overall_accepted_draft_tokens == 7 + 6 == 13",
            speculative_summary["acceptance"]["overall_accepted_draft_tokens"] == stats_a["accepted_draft_tokens"] + 6,
        ),
    ]
    for label, ok in aggregate_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)
    if not all(ok for _, ok in aggregate_checks):
        raise SystemExit("SELF-TEST FAILED: aggregate_variant_results plumbing did not match expected shape/values.")

    # --- Step 6: parse_worker_output -- the subprocess-output parsing
    # boundary, exercised with hand-crafted stdout strings (no subprocess,
    # no mlx-lm, no uv). ---
    print("\n--- parse_worker_output (subprocess stdout parsing/validation) ---", file=sys.stderr)
    ok_payload = common.parse_worker_output(
        json.dumps({"ok": True, "variant": "baseline", "results": []}), command=["fake"]
    )
    parse_checks = [("valid ok:true JSON parses through", ok_payload["variant"] == "baseline")]
    for label, ok in parse_checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)

    stray_stdout = "huggingface_hub: some stray progress line\n" + json.dumps(
        {"ok": True, "variant": "speculative", "results": []}
    )
    stray_payload = common.parse_worker_output(stray_stdout, command=["fake"])
    parse_checks2 = [
        ("a stray non-JSON line before the real payload is ignored (last line wins)", stray_payload["variant"] == "speculative")
    ]
    for label, ok in parse_checks2:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}", file=sys.stderr)
    if not all(ok for _, ok in parse_checks + parse_checks2):
        raise SystemExit("SELF-TEST FAILED: parse_worker_output did not parse valid payloads correctly.")

    for bad_label, bad_stdout in [
        ("empty stdout", ""),
        ("non-JSON stdout", "not json at all"),
        ("ok:false payload", json.dumps({"ok": False, "error": "simulated worker failure"})),
    ]:
        raised = False
        try:
            common.parse_worker_output(bad_stdout, command=["fake"])
        except RuntimeError:
            raised = True
        print(f"  [{'PASS' if raised else 'FAIL'}] {bad_label} raises RuntimeError rather than returning garbage", file=sys.stderr)
        if not raised:
            raise SystemExit(f"SELF-TEST FAILED: parse_worker_output did not raise on {bad_label!r}.")

    out_path = common.RESULTS_DIR / "self_test_results.json"
    common.write_json(
        out_path,
        {
            "decode_tokens_per_second_checks": {label: ok for label, ok in speed_checks},
            "summarize_speed_runs_checks": {label: ok for label, ok in summary_checks},
            "compute_acceptance_stats_scenarios": {
                "A_all_accepted": {"stats": stats_a, "checks": {label: ok for label, ok in checks_a}},
                "B_mixed": {"stats": stats_b, "checks": {label: ok for label, ok in checks_b}},
                "C_all_rejected": {"stats": stats_c, "checks": {label: ok for label, ok in checks_c}},
                "D_malformed_stream_raises": {label: ok for label, ok in checks_d},
            },
            "lossless_checks": {label: ok for label, ok in lossless_checks},
            "evaluate_losslessness_checks": {label: ok for label, ok in evaluate_checks},
            "aggregate_variant_results_checks": {label: ok for label, ok in aggregate_checks},
            "parse_worker_output_checks": {
                **{label: ok for label, ok in parse_checks},
                **{label: ok for label, ok in parse_checks2},
            },
        },
    )
    print(
        f"\nSELF-TEST PASSED -- decode-speed arithmetic, acceptance-rate reconstruction (incl. a "
        f"malformed-stream refusal), lossless token-sequence comparison, end-to-end aggregation "
        f"plumbing, and worker-output parsing all verified against hand-traced ground truth. "
        f"Report: {out_path}",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# Real run (GPU-gated) -- fully implemented, NOT executed this session
# (GPU occupied by a concurrent capability experiment; see task instructions).
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-model", default=str(layer_skip_common.MODEL_PATH))
    parser.add_argument("--draft-model", default=str(common.DRAFT_MODEL_PATH))
    parser.add_argument("--num-draft-tokens", type=int, default=common.DEFAULT_NUM_DRAFT_TOKENS)
    parser.add_argument("--prompt", default=BENCH_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worker-timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--out", type=Path, default=common.RESULTS_DIR / "spec_decode_results.json")
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    parser.add_argument("--smoke", action="store_true", help="tiny sizes for an end-to-end pipeline sanity check (still a REAL GPU run)")
    parser.add_argument("--self-test", action="store_true", help="no model, no GPU, no subprocess -- validate accounting/math/comparison logic")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.smoke:
        args.max_tokens = 32
        args.warmups = 1
        args.runs = 1
        print("--smoke: max_tokens=32, warmups=1, runs=1 (still a REAL model load + REAL generation)", file=sys.stderr)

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

    prompt_text = common.render_bench_prompt(args.target_model, args.prompt)
    print(f"rendered prompt ({len(prompt_text)} chars): {prompt_text[:120]!r}...", file=sys.stderr)

    print("\n=== BASELINE (target-only, no drafter) ===", file=sys.stderr)
    t0 = time.time()
    baseline_payload = common.run_worker(
        target_model=args.target_model, draft_model=None, num_draft_tokens=None,
        max_tokens=args.max_tokens, prompt=prompt_text, seed=args.seed,
        warmups=args.warmups, runs=args.runs, timeout_seconds=args.worker_timeout_seconds,
    )
    print(f"  baseline done in {time.time() - t0:.1f}s (load_seconds={baseline_payload['load_seconds']:.1f}s)", file=sys.stderr)

    # Re-check immediately before the second (also timing-sensitive) phase
    # -- mirrors bench/layer_skip/run_sweep.py's own re-check discipline: a
    # long baseline phase leaves plenty of time for a contending job to
    # start after the top-of-script check.
    if not args.force and layer_skip_common.poll_gpu_clear() is not None:
        raise SystemExit(
            "GPU became busy before the speculative-decoding variant -- aborting rather than "
            "recording a contended tok/s number. Baseline already measured; re-run once clear."
        )

    print("\n=== SPECULATIVE (target + drafter) ===", file=sys.stderr)
    t0 = time.time()
    speculative_payload = common.run_worker(
        target_model=args.target_model, draft_model=args.draft_model, num_draft_tokens=args.num_draft_tokens,
        max_tokens=args.max_tokens, prompt=prompt_text, seed=args.seed,
        warmups=args.warmups, runs=args.runs, timeout_seconds=args.worker_timeout_seconds,
    )
    print(f"  speculative done in {time.time() - t0:.1f}s (load_seconds={speculative_payload['load_seconds']:.1f}s)", file=sys.stderr)

    baseline_summary = common.aggregate_variant_results(
        baseline_payload["results"], num_draft_tokens=None, max_tokens=args.max_tokens
    )
    speculative_summary = common.aggregate_variant_results(
        speculative_payload["results"], num_draft_tokens=args.num_draft_tokens, max_tokens=args.max_tokens
    )

    baseline_token_lists = [r["token_ids"] for r in baseline_payload["results"]]
    speculative_token_lists = [r["token_ids"] for r in speculative_payload["results"]]
    losslessness = common.evaluate_losslessness(baseline_token_lists, speculative_token_lists)

    baseline_median = baseline_summary["speed"]["median_tokens_per_second"]
    speculative_median = speculative_summary["speed"]["median_tokens_per_second"]
    speedup = speculative_median / baseline_median if baseline_median > 0 else float("nan")

    results = {
        "prompt": prompt_text,
        "config": {
            "target_model": args.target_model,
            "draft_model": args.draft_model,
            "num_draft_tokens": args.num_draft_tokens,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "warmups": args.warmups,
            "runs": args.runs,
        },
        "baseline": {"raw": baseline_payload, "summary": baseline_summary},
        "speculative": {"raw": speculative_payload, "summary": speculative_summary},
        "losslessness": losslessness,
        "speedup_median_tokens_per_second": speedup,
    }
    common.write_json(args.out, results)

    print("\n" + "=" * 78, file=sys.stderr)
    print(f"baseline median tok/s:    {baseline_median:.2f}", file=sys.stderr)
    print(f"speculative median tok/s: {speculative_median:.2f}", file=sys.stderr)
    print(f"speedup:                  {speedup:.3f}x", file=sys.stderr)
    print(f"acceptance rate:          {speculative_summary['acceptance']['overall_acceptance_rate']:.3f}", file=sys.stderr)
    print(f"losslessness:             {'PASS' if losslessness['all_identical'] else 'FAIL'}", file=sys.stderr)
    print("=" * 78, file=sys.stderr)
    print(f"\nfull results at {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
