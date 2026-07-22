"""Clean, same-prompt cold-vs-resume ABBA for trailbrake's KV-cache RESUME
claim (reusing a cached KV prefix vs a cold prefill).

Replaces an un-citable ad hoc benchmark a red-team review ruled WOUNDED: N=1
(a single sample, no interval); the cold control was measured against a
DIFFERENT prompt than the resume arm (so the ~142x delta could just as
easily be a prompt-length/content difference as a caching effect); and TTFT
accounting never stated what wall-clock it did or didn't include (process
start? model load? the KV-cache lookup itself? the first decode step?).
This harness fixes all three: the IDENTICAL prompt is timed in both arms on
EVERY trial (see `common.setup_for_arm` -- an untimed flush-or-prime request
runs immediately before each timed one, forcing a guaranteed cache MISS for
a cold trial or a guaranteed cache HIT for a resume trial, on ONE
trailbrake server process that is started once and never restarted
mid-sequence, so "fresh vs warm process" is never a confound), N>=5 per arm
with a real bootstrap CI in place of a single sample, and
`common.TTFT_DEFINITION` is one explicit string -- identical for every
trial regardless of arm -- carried verbatim into this script's own JSON
output.

Real run (GPU-gated -- mirrors bench/layer_skip/common.py's
GPU_POLL_PATTERN/wait_for_gpu_clear exactly, reused not reinvented; spawns
trailbrake itself, mode='cached' i.e. prompt-cache ENABLED, since a disabled
cache has no RESUME to measure):

    .venv/bin/python -m bench.kv_resume.run_kv_resume \\
        --context-label 4K --n-per-arm 5 \\
        --poll-timeout-seconds 0 --poll-interval-seconds 30

Writes bench/kv_resume/results/kv_resume_abba_results.json: the ABBA order,
every trial's outcome (including trailbrake's own `usage.prompt_cache_hit`
telemetry, cross-checked against what each arm predicts), each arm's
bootstrap median+CI, and a bootstrap CI on the cold/resume median speedup
ratio -- the number this harness exists to make trustworthy enough to cite
in place of the original ~142x figure.

--dry-run: print the planned ABBA schedule/config and exit without
spawning any process or touching mlx. Safe to run at any time.

Self-test (no model, no GPU, no HTTP, no server process -- run any time):

    .venv/bin/python -m bench.kv_resume.run_kv_resume --self-test

Validates, on scripted mock TTFT samples with a deliberately obvious
cold-vs-resume gap: the ABBA schedule builder produces balanced, valid ABBA
blocks whose lead assignment actually varies (not fixed to one arm) and
reproduces exactly given the same seed; `common.setup_for_arm`'s
flush-vs-prime decision (the actual cache-forcing logic a real run depends
on); and the bootstrap median/speedup CI machinery in stats.py correctly
recovers a clearly-separated two-arm result from noisy per-trial samples.
Does NOT re-prove bench.util.post_stream_completion or trailbrake's own
cache-hit telemetry -- those are only exercised for real by the (GPU-gated,
not run this session) real path above.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench import util  # noqa: E402
from bench.contenders.trailbrake import TrailbrakeAdapter  # noqa: E402
from bench.kv_resume import common as kv_common  # noqa: E402
from bench.kv_resume import stats as kv_stats  # noqa: E402
from bench.layer_skip import common as layer_skip_common  # noqa: E402
from bench.prompt_gen import CONTEXT_LADDER, load_fixture  # noqa: E402
from bench.run_campaign1 import resolve_checkpoint  # noqa: E402


# ---------------------------------------------------------------------------
# --self-test: no model, no GPU, no HTTP, no server process
# ---------------------------------------------------------------------------


def _mock_ttft_seconds(arm: str, rng: random.Random) -> float:
    """Synthetic, directionally-realistic per-arm TTFT sampler for
    --self-test only. Cold trials draw from a slower, wider distribution (a
    genuine multi-hundred-token chunked prefill is neither instant nor
    perfectly repeatable run to run); resume trials draw from a much
    faster, tighter one (an exact_hit's cached-logits reuse plus an O(1)
    cache fast-forward is cheap and low-variance). The numbers are
    illustrative only, picked so an honest bootstrap CI on each arm clearly
    separates them -- this is what --self-test proves (the PIPELINE
    correctly recovers a known, obvious separation from noisy per-trial
    samples), never a stand-in for a real measurement. Real runs never call
    this function -- see common.run_real_trial for the actual HTTP path."""
    if arm == kv_common.COLD:
        return max(0.005, rng.gauss(0.850, 0.060))
    return max(0.0005, rng.gauss(0.018, 0.003))


def _iter_blocks(schedule: list[kv_common.ScheduledTrial]):
    """Groups an ABBA schedule (already contiguous by block, 4 trials per
    block) into (block_index, [trials]) pairs, sorted by block_index."""
    blocks: dict[int, list[kv_common.ScheduledTrial]] = {}
    for trial in schedule:
        blocks.setdefault(trial.block_index, []).append(trial)
    return sorted(blocks.items())


def run_self_test() -> None:
    print("=== bench.kv_resume.run_kv_resume --self-test (no model, no GPU, no HTTP) ===", file=sys.stderr)

    n_per_arm = 7  # odd on purpose -- exercises the ceil-to-even-blocks rounding
    schedule_seed = 12345
    schedule = kv_common.build_abba_schedule(n_per_arm, seed=schedule_seed)
    counts = kv_common.arm_counts(schedule)

    # --- 1) ABBA schedule structural correctness ---
    assert counts[kv_common.COLD] == counts[kv_common.RESUME], f"unbalanced arms: {counts}"
    assert counts[kv_common.COLD] >= n_per_arm, f"only {counts[kv_common.COLD]} per arm, requested >= {n_per_arm}"
    assert counts[kv_common.COLD] == 8, f"expected ceil(7/2)*2 == 8 per arm, got {counts[kv_common.COLD]}"
    valid_patterns = (
        (kv_common.COLD, kv_common.RESUME, kv_common.RESUME, kv_common.COLD),
        (kv_common.RESUME, kv_common.COLD, kv_common.COLD, kv_common.RESUME),
    )
    for block_index, trials in _iter_blocks(schedule):
        pattern = tuple(t.arm for t in trials)
        assert pattern in valid_patterns, f"block {block_index} is not a valid ABBA pattern: {pattern}"
        assert [t.position_in_block for t in trials] == [0, 1, 2, 3], f"block {block_index} positions out of order"

    # --- 2) Reproducibility: same seed -> byte-identical schedule ---
    repeat = kv_common.build_abba_schedule(n_per_arm, seed=schedule_seed)
    assert [t.arm for t in repeat] == [t.arm for t in schedule], "same seed produced a different schedule"

    # --- 3) Randomization is real: block LEAD varies, not fixed to one arm ---
    # (50 blocks -- if a fair per-block coin flip always landed on the same
    # side that would be a ~1.8e-15 event, i.e. this checks the
    # implementation actually randomizes, not "got lucky/unlucky.")
    many_blocks = kv_common.build_abba_schedule(100, seed=schedule_seed)
    leads = {trials[0].arm for _, trials in _iter_blocks(many_blocks)}
    assert leads == set(kv_common.ARMS), f"block leads never varied across 50 blocks (seed={schedule_seed}): {leads}"

    # --- 4) Cache-forcing decision logic (setup_for_arm), no HTTP involved ---
    target = "the quick brown fox jumps over the lazy dog"
    flush_prompt, flush_role = kv_common.setup_for_arm(kv_common.COLD, target_prompt=target)
    prime_prompt, prime_role = kv_common.setup_for_arm(kv_common.RESUME, target_prompt=target)
    assert flush_role == "flush" and flush_prompt != target, "cold arm must flush with a prompt != target"
    assert prime_role == "prime" and prime_prompt == target, "resume arm must prime with the identical target prompt"

    # --- 5) Execute the schedule against MOCK TTFT data (no model/GPU/HTTP) ---
    rng = random.Random(schedule_seed + 1)
    cold_samples: list[float] = []
    resume_samples: list[float] = []
    trial_log = []
    for scheduled in schedule:
        ttft = _mock_ttft_seconds(scheduled.arm, rng)
        (cold_samples if scheduled.arm == kv_common.COLD else resume_samples).append(ttft)
        trial_log.append(
            {"index": scheduled.index, "block_index": scheduled.block_index, "arm": scheduled.arm, "ttft_seconds": ttft}
        )
    assert len(cold_samples) == len(resume_samples) == counts[kv_common.COLD], "arm sample counts drifted from the schedule"

    # --- 6) Bootstrap stats plumbing ---
    cold_ci = kv_stats.bootstrap_median_ci(cold_samples, resamples=2000, seed=schedule_seed)
    resume_ci = kv_stats.bootstrap_median_ci(resume_samples, resamples=2000, seed=schedule_seed)
    speedup = kv_stats.bootstrap_speedup_ci(cold_samples, resume_samples, resamples=2000, seed=schedule_seed)

    print(
        f"schedule: n_per_arm={counts[kv_common.COLD]} (requested {n_per_arm}), "
        f"blocks={len(schedule) // 4}, order={''.join(t.arm[0].upper() for t in schedule)}",
        file=sys.stderr,
    )
    print(
        f"cold   median={cold_ci.median * 1000:8.2f}ms  "
        f"CI=[{cold_ci.ci_low * 1000:8.2f}, {cold_ci.ci_high * 1000:8.2f}]ms  n={cold_ci.n}",
        file=sys.stderr,
    )
    print(
        f"resume median={resume_ci.median * 1000:8.2f}ms  "
        f"CI=[{resume_ci.ci_low * 1000:8.2f}, {resume_ci.ci_high * 1000:8.2f}]ms  n={resume_ci.n}",
        file=sys.stderr,
    )
    print(
        f"speedup (cold/resume) point={speedup.point_estimate:6.1f}x  "
        f"CI=[{speedup.ci_low:6.1f}x, {speedup.ci_high:6.1f}x]",
        file=sys.stderr,
    )

    # On this synthetic, deliberately well-separated mock data, the pipeline
    # must recover a clean, non-overlapping separation -- this is scripted
    # data with a ~45x built-in gap, not a real (possibly marginal) hardware
    # effect, so any failure here means the bootstrap/aggregation plumbing
    # itself is broken.
    failures = []
    if not (cold_ci.ci_low > resume_ci.ci_high):
        failures.append(f"cold/resume CIs overlap: cold={cold_ci} resume={resume_ci}")
    if not (speedup.ci_low > 1.0):
        failures.append(f"speedup CI does not clear 1x: {speedup}")
    if not (5.0 < speedup.point_estimate < 500.0):
        failures.append(
            f"speedup point estimate {speedup.point_estimate:.2f}x outside the sane illustrative "
            "range this mock generator targets"
        )

    out_path = kv_common.RESULTS_DIR / "self_test_results.json"
    payload = {
        "self_test": True,
        "n_per_arm_requested": n_per_arm,
        "n_per_arm_actual": counts[kv_common.COLD],
        "schedule_seed": schedule_seed,
        "abba_order": [t.arm for t in schedule],
        "ttft_inclusion_definition": kv_common.TTFT_DEFINITION,
        "trials": trial_log,
        "cold_ttft_seconds": dataclasses.asdict(cold_ci),
        "resume_ttft_seconds": dataclasses.asdict(resume_ci),
        "speedup_cold_over_resume": dataclasses.asdict(speedup),
        "passed": not failures,
        "failures": failures,
    }
    layer_skip_common.write_json(out_path, payload)

    if failures:
        raise SystemExit("SELF-TEST FAILED:\n  " + "\n  ".join(failures))

    print(
        "\nSELF-TEST PASSED -- ABBA scheduling + cache-forcing decision + bootstrap stats verified "
        f"end-to-end. Report: {out_path}",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# Real run (GPU-gated)
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--self-test", action="store_true",
        help="no model, no GPU, no HTTP, no server process -- validate ABBA scheduling, the "
        "flush/prime cache-forcing decision, and the bootstrap stats on scripted mock TTFT data",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the planned ABBA schedule/config and exit; spawns nothing")
    parser.add_argument("--checkpoint", type=Path, default=kv_common.DEFAULT_CHECKPOINT, help="override the checkpoint snapshot directory")
    parser.add_argument(
        "--context-label", default="4K", choices=list(CONTEXT_LADDER),
        help="bench/prompts/ fixture used as the (identical, both arms) target prompt",
    )
    parser.add_argument(
        "--n-per-arm", type=int, default=5,
        help="minimum trials per arm, rounded up to complete the last ABBA block (see build_abba_schedule)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=16,
        help="timed-request max_tokens -- small on purpose, only the first streamed token's arrival is ever timed",
    )
    parser.add_argument(
        "--setup-max-tokens", type=int, default=1,
        help="untimed flush/prime request max_tokens; must be >= 1 (see common.run_real_trial's docstring)",
    )
    parser.add_argument("--seed", type=int, default=kv_common.DEFAULT_SEED, help="ABBA block-order seed")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--server-ready-timeout", type=float, default=900.0)
    parser.add_argument("--resamples", type=int, default=kv_stats.DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--ci-level", type=float, default=kv_stats.DEFAULT_CI)
    parser.add_argument("--out", type=Path, default=kv_common.RESULTS_DIR / "kv_resume_abba_results.json")
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.n_per_arm < 5:
        parser.error(
            "--n-per-arm must be >= 5 (this harness's pre-registered floor for a citable CI; "
            "--self-test uses its own separate, larger n)"
        )
    if args.setup_max_tokens < 1:
        parser.error(
            "--setup-max-tokens must be >= 1 (a max_tokens=0 request never calls InferenceEngine._prefill "
            "at all, so it cannot flush or prime the cache -- see common.run_real_trial's docstring)"
        )

    schedule = kv_common.build_abba_schedule(args.n_per_arm, seed=args.seed)
    n_actual_per_arm = kv_common.arm_counts(schedule)[kv_common.COLD]

    if args.dry_run:
        print(json.dumps({
            "checkpoint": str(args.checkpoint),
            "context_label": args.context_label,
            "n_per_arm_requested": args.n_per_arm,
            "n_per_arm_actual": n_actual_per_arm,
            "seed": args.seed,
            "abba_order": [t.arm for t in schedule],
            "max_tokens": args.max_tokens,
            "setup_max_tokens": args.setup_max_tokens,
            "ttft_inclusion_definition": kv_common.TTFT_DEFINITION,
        }, indent=2))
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

    checkpoint = resolve_checkpoint(args.checkpoint)
    fixture = load_fixture(args.context_label)
    adapter = TrailbrakeAdapter()
    port = util.free_port()
    log_path = kv_common.RESULTS_DIR / "logs" / f"{args.out.stem}-server.log"

    print(
        f"starting trailbrake server (mode=cached, context_label={args.context_label}, "
        f"target_tokens={fixture.target_tokens}, n_per_arm={n_actual_per_arm}, "
        f"schedule={''.join(t.arm[0].upper() for t in schedule)})...",
        file=sys.stderr,
    )
    instance = adapter.start(
        checkpoint=checkpoint,
        host=args.host,
        port=port,
        context_tokens=fixture.target_tokens,
        max_tokens=max(args.max_tokens, args.setup_max_tokens),
        mode="cached",
        log_path=log_path,
        server_ready_timeout_s=args.server_ready_timeout,
    )
    print(
        f"  server ready in {instance.server_start_s:.1f}s (this is server_start_s -- excluded from "
        "every trial's TTFT below; see common.TTFT_DEFINITION)",
        file=sys.stderr,
    )

    trial_records: list[dict] = []
    try:
        for scheduled in schedule:
            if not args.force and layer_skip_common.poll_gpu_clear() is not None:
                raise SystemExit(
                    f"GPU became busy mid-sequence (trial index={scheduled.index}) -- aborting rather than "
                    f"measuring under contention. {len(trial_records)}/{len(schedule)} trial(s) already "
                    "recorded in-memory (not yet written -- rerun from scratch once clear)."
                )
            outcome = kv_common.run_real_trial(
                adapter, instance, checkpoint,
                target_prompt=fixture.decoded_text,
                arm=scheduled.arm,
                timed_max_tokens=args.max_tokens,
                setup_max_tokens=args.setup_max_tokens,
            )
            record = {"index": scheduled.index, "block_index": scheduled.block_index, "arm": scheduled.arm, **outcome}
            trial_records.append(record)
            if outcome["ok"]:
                print(
                    f"  [{scheduled.index:>3}] block={scheduled.block_index:>2} arm={scheduled.arm:<6} "
                    f"ok   ttft={outcome['ttft_seconds'] * 1000:8.2f}ms  "
                    f"cache_hit_matches_expectation={outcome['cache_hit_proof']['matches_arm_expectation']}",
                    file=sys.stderr,
                )
            else:
                print(
                    f"  [{scheduled.index:>3}] block={scheduled.block_index:>2} arm={scheduled.arm:<6} "
                    f"ERROR phase={outcome['phase']} error={outcome['error']}",
                    file=sys.stderr,
                )
    finally:
        adapter.stop(instance)

    errors = [r for r in trial_records if not r["ok"]]
    cold_samples = [r["ttft_seconds"] for r in trial_records if r["ok"] and r["arm"] == kv_common.COLD]
    resume_samples = [r["ttft_seconds"] for r in trial_records if r["ok"] and r["arm"] == kv_common.RESUME]
    cache_mismatches = [
        r for r in trial_records if r["ok"] and r["cache_hit_proof"]["matches_arm_expectation"] is False
    ]

    cold_ci = kv_stats.bootstrap_median_ci(cold_samples, resamples=args.resamples, ci_level=args.ci_level, seed=args.seed)
    resume_ci = kv_stats.bootstrap_median_ci(resume_samples, resamples=args.resamples, ci_level=args.ci_level, seed=args.seed)
    speedup = kv_stats.bootstrap_speedup_ci(
        cold_samples, resume_samples, resamples=args.resamples, ci_level=args.ci_level, seed=args.seed
    )

    results = {
        "harness": "bench.kv_resume",
        "purpose": (
            "Clean same-prompt cold-vs-resume ABBA replacing the un-citable ~142x claim "
            "(N=1, mismatched prompts between arms, ambiguous TTFT accounting)."
        ),
        "started_at": util.now_iso(),
        "checkpoint": {"repo_id": checkpoint.repo_id, "snapshot_dir": str(checkpoint.snapshot_dir)},
        "context_label": args.context_label,
        "target_tokens": fixture.target_tokens,
        "target_prompt_sha256": fixture.decoded_text_sha256,
        "max_tokens": args.max_tokens,
        "setup_max_tokens": args.setup_max_tokens,
        "n_per_arm_requested": args.n_per_arm,
        "n_per_arm_actual": n_actual_per_arm,
        "seed": args.seed,
        "abba_order": [t.arm for t in schedule],
        "ttft_inclusion_definition": kv_common.TTFT_DEFINITION,
        "server": {
            "command": instance.managed.command,
            "server_start_s": instance.server_start_s,
            "log_path": str(log_path),
        },
        "trials": trial_records,
        "n_errors": len(errors),
        "cache_hit_proof_mismatches": len(cache_mismatches),
        "cold_ttft_seconds": dataclasses.asdict(cold_ci),
        "resume_ttft_seconds": dataclasses.asdict(resume_ci),
        "speedup_cold_over_resume": dataclasses.asdict(speedup),
        "ended_at": util.now_iso(),
    }
    layer_skip_common.write_json(args.out, results)

    print("\n" + "=" * 78, file=sys.stderr)
    print(
        f"cold   median={cold_ci.median * 1000:8.2f}ms  "
        f"CI=[{cold_ci.ci_low * 1000:8.2f}, {cold_ci.ci_high * 1000:8.2f}]ms  n={cold_ci.n}",
        file=sys.stderr,
    )
    print(
        f"resume median={resume_ci.median * 1000:8.2f}ms  "
        f"CI=[{resume_ci.ci_low * 1000:8.2f}, {resume_ci.ci_high * 1000:8.2f}]ms  n={resume_ci.n}",
        file=sys.stderr,
    )
    print(
        f"speedup (cold median / resume median) = {speedup.point_estimate:.1f}x  "
        f"CI=[{speedup.ci_low:.1f}x, {speedup.ci_high:.1f}x]",
        file=sys.stderr,
    )
    if errors:
        print(f"\n{len(errors)} trial(s) ERRORED -- see {args.out}", file=sys.stderr)
    if cache_mismatches:
        print(
            f"\nWARNING: {len(cache_mismatches)} trial(s) show cache-hit telemetry inconsistent with "
            "their arm's expectation -- investigate before citing these numbers.",
            file=sys.stderr,
        )
    print(f"\nfull results at {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
