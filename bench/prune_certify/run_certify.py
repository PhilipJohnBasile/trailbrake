"""THE certification run -- re-measures bench/layer_skip's drop-12 skip_set
under a randomized-ABBA / multi-length / thermal-traced / start-vs-end
baseline protocol, closing the three gaps that got the original sweep ruled
WOUNDED (see package __init__.py for the full rationale).

For each generation length in `--lengths` (128/512/2048 tokens by default),
builds an independent randomized ABBA schedule (see abba.py) on ONE loaded
model/engine (skip_layers toggled in place between blocks -- see
bench.layer_skip.common.set_skip_layers/reset_engine_state -- so the ~17GB
weight load happens once for the whole certification run, not once per
block), and for every scheduled block:

  1. re-checks the GPU-clear gate (a single non-blocking poll -- a long
     certification run leaves plenty of time for a contending job to start
     mid-run, and the whole point of this harness is to not record a
     contended tok/s number and call it a certification);
  2. takes a thermal snapshot (pmset -g therm -- see thermal.py);
  3. measures decode tok/s for that block's arm (dense = stock model,
     pruned = the skip_set under certification) at that length;
  4. takes a second thermal snapshot.

Before AND after the whole per-length loop, measures a dedicated dense-only
baseline (same prompt, `--baseline-tokens` tokens, `--baseline-runs` repeats)
so a start-vs-end delta can answer, directly, "did this box's own dense
throughput hold steady across the run's full wall-clock duration" --
the WOUNDED sweep had no such check even in principle.

Real run (GPU-gated -- mirrors bench/layer_skip/run_sweep.py's GPU-clear
gate exactly, reused not reinvented via bench.layer_skip.common):

    .venv/bin/python -m bench.prune_certify.run_certify \\
        --poll-timeout-seconds 0 --poll-interval-seconds 30

Quick end-to-end pipeline smoke test (still touches the GPU/model, but with
tiny sizes -- NOT a substitute for --self-test, which touches neither):

    .venv/bin/python -m bench.prune_certify.run_certify --smoke

Self-test (no model, no GPU -- validates the ABBA scheduling, the median+CI
/ paired-verdict stats, and the thermal-parse logic against mock data;
run any time, including while the GPU is busy with something else):

    .venv/bin/python -m bench.prune_certify.run_certify --self-test
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

# Both bench/layer_skip and bench/prune_certify have their own common.py --
# aliased on import (mirrors bench/quality_floor/run_quality_floor.py's own
# `layer_skip_common` / `qf_common` split exactly) so neither shadows the
# other.
from bench.layer_skip import common as layer_skip_common  # noqa: E402
from bench.layer_skip.run_sweep import BENCH_PROMPT  # noqa: E402
from bench.prune_certify import abba, stats, thermal  # noqa: E402
from bench.prune_certify import common as pc_common  # noqa: E402


# ---------------------------------------------------------------------------
# Real-run helpers (mlx/model-touching -- never imported or called from
# run_self_test())
# ---------------------------------------------------------------------------


def _set_arm(engine, arm: str) -> None:
    skip_set = pc_common.SKIP_SET if arm == pc_common.PRUNED else frozenset()
    layer_skip_common.set_skip_layers(engine.model, skip_set)
    layer_skip_common.reset_engine_state(engine)


def _run_one_block(engine, prompt: str, *, tokens: int, label_prefix: str):
    """Runs and times one generation. Returns (gen_stats, thermal_before,
    thermal_after) -- no return-type annotation because `gen_stats` is an
    `mlx_engine.engine.GenerationStats`, and this module deliberately never
    imports mlx_engine at module scope (see the docstring at the top of this
    file / bench/layer_skip/common.py's own lazy-import convention)."""
    thermal_before = thermal.read_thermal_snapshot(label=f"{label_prefix} before")
    _, gen_stats = engine.generate_with_stats(prompt, max_tokens=tokens, stop_on_eos=False)
    thermal_after = thermal.read_thermal_snapshot(label=f"{label_prefix} after")
    if gen_stats.generated_tokens != tokens:
        raise RuntimeError(
            f"{label_prefix}: emitted {gen_stats.generated_tokens} tokens; expected {tokens}"
        )
    return gen_stats, thermal_before, thermal_after


def measure_dense_baseline(engine, prompt: str, *, tokens: int, runs: int, label: str) -> dict:
    _set_arm(engine, pc_common.DENSE)
    speeds = []
    thermal_snapshots = []
    for i in range(runs):
        gen_stats, t_before, t_after = _run_one_block(
            engine, prompt, tokens=tokens, label_prefix=f"{label} run={i}"
        )
        speeds.append(gen_stats.decode_tokens_per_second)
        thermal_snapshots.append(t_before)
        thermal_snapshots.append(t_after)
        print(f"    [{label} run={i}] {gen_stats.decode_tokens_per_second:.2f} tok/s", file=sys.stderr)
    return {
        "label": label,
        "tokens": tokens,
        "runs": runs,
        "decode_tokens_per_second": speeds,
        "thermal": thermal_snapshots,
    }


def run_length(engine, prompt: str, length: int, *, args: argparse.Namespace, seed: int) -> dict:
    print(f"  building ABBA schedule (cycles={args.cycles_per_length}, seed={seed})...", file=sys.stderr)
    schedule = abba.build_abba_schedule(args.cycles_per_length, seed=seed)
    balance = abba.balance_summary(schedule)
    print(f"    {balance}", file=sys.stderr)

    # Prime BOTH arms once, untimed, before the timed cycles begin -- a
    # skip_layers configuration used for the first time this process can
    # carry a one-time MLX lazy-graph cost; warming up both arms (not just
    # whichever happens to lead the schedule) keeps that cost off the timed
    # blocks symmetrically, matching run_sweep.py's own warmup discipline
    # (same tokens count as the real measurement, not a cheaper shortcut).
    for arm in (pc_common.DENSE, pc_common.PRUNED):
        _set_arm(engine, arm)
        for _ in range(args.warmups_per_arm):
            engine.generate_with_stats(prompt, max_tokens=length, stop_on_eos=False)

    blocks = []
    for block in schedule:
        if not args.force and layer_skip_common.poll_gpu_clear() is not None:
            raise SystemExit(
                f"GPU became busy before length={length} block={block.global_index} "
                f"(arm={block.arm}) -- aborting rather than recording a contended tok/s "
                f"number. Earlier blocks/lengths are already checkpointed at {args.out}."
            )
        _set_arm(engine, block.arm)
        label_prefix = f"len={length} block={block.global_index} arm={block.arm} ({block.pattern})"
        gen_stats, t_before, t_after = _run_one_block(
            engine, prompt, tokens=length, label_prefix=label_prefix
        )
        blocks.append(
            {
                **asdict(block),
                "length": length,
                "decode_tokens_per_second": gen_stats.decode_tokens_per_second,
                "generated_tokens": gen_stats.generated_tokens,
                "time_to_first_token_seconds": gen_stats.time_to_first_token_seconds,
                "thermal_before": t_before,
                "thermal_after": t_after,
            }
        )
        print(f"    [{label_prefix}] {gen_stats.decode_tokens_per_second:.2f} tok/s", file=sys.stderr)

    dense_speeds = [b["decode_tokens_per_second"] for b in blocks if b["arm"] == pc_common.DENSE]
    pruned_speeds = [b["decode_tokens_per_second"] for b in blocks if b["arm"] == pc_common.PRUNED]
    by_arm = {
        pc_common.DENSE: asdict(stats.single_arm_median_ci(dense_speeds, seed=seed)),
        pc_common.PRUNED: asdict(stats.single_arm_median_ci(pruned_speeds, seed=seed)),
    }
    return {
        "length": length,
        "seed": seed,
        "schedule_balance": balance,
        "blocks": blocks,
        "by_arm": by_arm,
        "pruned_vs_dense_speedup": stats.paired_speedup_verdict(dense_speeds, pruned_speeds, seed=seed),
    }


def build_certification_summary(results: dict) -> dict:
    """The single OVERALL_CERTIFIED boolean this whole harness exists to
    produce. Deliberately conjunctive and deliberately strict -- ANY of
    "a length's speedup verdict isn't WIN", "a length's ABBA schedule wasn't
    balanced", or "the end-of-run dense baseline DEGRADED vs the start" is
    exactly the kind of failure the red-team's WOUNDED verdict was about,
    so any one of them blocks certification rather than being averaged
    away."""
    per_length_verdict = {
        key: entry["pruned_vs_dense_speedup"]["verdict"] for key, entry in results["lengths_data"].items()
    }
    all_balanced = all(entry["schedule_balance"]["balanced"] for entry in results["lengths_data"].values())
    drift_verdict = results["start_vs_end_baseline_delta"]["verdict"]
    overall_certified = (
        len(per_length_verdict) > 0
        and all(v == "WIN" for v in per_length_verdict.values())
        and drift_verdict != "DEGRADED"
        and all_balanced
    )
    return {
        "per_length_verdict": per_length_verdict,
        "baseline_drift_verdict": drift_verdict,
        "abba_balanced_all_lengths": all_balanced,
        "overall_certified": overall_certified,
    }


def collect_thermal_series(results: dict) -> list[dict]:
    """Flattens every thermal snapshot taken anywhere in the run (start
    baseline, every block's before/after, end baseline) into one
    chronologically-sorted series -- the single "thermal trace" artifact,
    independent of which length/arm/phase each snapshot came from (that
    context is still available per-snapshot via its own `label`)."""
    snapshots: list[dict] = []
    if results.get("start_baseline"):
        snapshots.extend(results["start_baseline"]["thermal"])
    for key in sorted(results.get("lengths_data", {}), key=int):
        for block in results["lengths_data"][key]["blocks"]:
            snapshots.append(block["thermal_before"])
            snapshots.append(block["thermal_after"])
    if results.get("end_baseline"):
        snapshots.extend(results["end_baseline"]["thermal"])
    snapshots.sort(key=lambda s: s["timestamp"])
    return snapshots


def print_summary(results: dict) -> None:
    print(file=sys.stderr)
    print(
        f"{'length':>7} {'dense tok/s':>12} {'pruned tok/s':>13} {'median d%':>10} "
        f"{'ci_low%':>8} {'ci_high%':>9} {'verdict':>10} {'balanced':>9}",
        file=sys.stderr,
    )
    for key in sorted(results["lengths_data"], key=int):
        entry = results["lengths_data"][key]
        dense = entry["by_arm"][pc_common.DENSE]
        pruned = entry["by_arm"][pc_common.PRUNED]
        speedup = entry["pruned_vs_dense_speedup"]
        print(
            f"{entry['length']:>7} {dense['median']:>12.2f} {pruned['median']:>13.2f} "
            f"{speedup['median_percent_delta']:>9.1f}% {speedup['ci_low']:>7.1f}% "
            f"{speedup['ci_high']:>8.1f}% {speedup['verdict']:>10} "
            f"{str(entry['schedule_balance']['balanced']):>9}",
            file=sys.stderr,
        )
    drift = results["start_vs_end_baseline_delta"]
    print(
        f"\nstart-vs-end dense baseline: {drift['median_percent_delta']:+.1f}% "
        f"[{drift['ci_low']:+.1f}%, {drift['ci_high']:+.1f}%] -> {drift['verdict']}",
        file=sys.stderr,
    )
    print(f"\nOVERALL_CERTIFIED = {results['certification_summary']['overall_certified']}", file=sys.stderr)


def run_real(args: argparse.Namespace) -> None:
    if not args.force:
        clear = layer_skip_common.wait_for_gpu_clear(
            timeout_seconds=args.poll_timeout_seconds, interval_seconds=args.poll_interval_seconds
        )
        if not clear:
            raise SystemExit(
                f"GPU-clear gate: BUSY (pgrep -fl {layer_skip_common.GPU_POLL_PATTERN!r} matched) "
                "and poll timed out. Re-run once clear, or pass --force after manually confirming."
            )
    print("GPU-clear gate: CLEAR (or --force). Proceeding.", file=sys.stderr)

    lengths = sorted({int(x) for x in args.lengths.split(",") if x.strip() != ""})

    existing: dict = {}
    if args.out.exists():
        existing = layer_skip_common.read_json(args.out)
        print(f"resuming from existing {args.out}", file=sys.stderr)

    t0 = time.time()
    print(f"building engine (context_length={args.context_length})...", file=sys.stderr)
    engine = layer_skip_common.build_engine(context_length=args.context_length)
    print(f"  built in {time.time() - t0:.1f}s", file=sys.stderr)

    prompt = layer_skip_common.render_chat_prompt(engine.model_config, BENCH_PROMPT)

    results: dict = existing or {
        "meta": {
            "skip_set": sorted(pc_common.SKIP_SET),
            "lengths": lengths,
            "cycles_per_length": args.cycles_per_length,
            "blocks_per_length": args.cycles_per_length * 4,
            "warmups_per_arm": args.warmups_per_arm,
            "baseline_tokens": args.baseline_tokens,
            "baseline_runs": args.baseline_runs,
            "context_length": args.context_length,
            "seed": args.seed,
            "gpu_poll_pattern": layer_skip_common.GPU_POLL_PATTERN,
            "thermal_signal": "pmset -g therm",
            "started_at": time.time(),
        },
        "start_baseline": None,
        "end_baseline": None,
        "lengths_data": {},
    }

    if results.get("start_baseline") is None or args.force_rerun:
        if not args.force and layer_skip_common.poll_gpu_clear() is not None:
            raise SystemExit("GPU became busy before the start-of-run dense baseline -- aborting.")
        print("measuring start-of-run dense baseline...", file=sys.stderr)
        results["start_baseline"] = measure_dense_baseline(
            engine, prompt, tokens=args.baseline_tokens, runs=args.baseline_runs, label="start_baseline"
        )
        layer_skip_common.write_json(args.out, results)

    for length in lengths:
        key = str(length)
        if key in results["lengths_data"] and not args.force_rerun:
            print(f"[length={length}] already checkpointed, skipping", file=sys.stderr)
            continue
        if not args.force and layer_skip_common.poll_gpu_clear() is not None:
            raise SystemExit(
                f"GPU became busy before length={length} -- aborting. Partial results already "
                f"checkpointed at {args.out}."
            )
        print(f"\n=== length={length} ===", file=sys.stderr)
        # Seeded per length (not a single shared seed) so each length's ABBA
        # draw is independent and reproducible on its own -- see abba.py for
        # why the same seed always reproduces the same schedule.
        seed_for_length = args.seed * 1000 + length
        results["lengths_data"][key] = run_length(engine, prompt, length, args=args, seed=seed_for_length)
        layer_skip_common.write_json(args.out, results)
        print(f"  checkpointed length={length} -> {args.out}", file=sys.stderr)

    if results.get("end_baseline") is None or args.force_rerun:
        if not args.force and layer_skip_common.poll_gpu_clear() is not None:
            raise SystemExit("GPU became busy before the end-of-run dense baseline -- aborting.")
        print("measuring end-of-run dense baseline...", file=sys.stderr)
        results["end_baseline"] = measure_dense_baseline(
            engine, prompt, tokens=args.baseline_tokens, runs=args.baseline_runs, label="end_baseline"
        )
        layer_skip_common.write_json(args.out, results)

    results["start_vs_end_baseline_delta"] = stats.baseline_drift_verdict(
        results["start_baseline"]["decode_tokens_per_second"],
        results["end_baseline"]["decode_tokens_per_second"],
        seed=args.seed,
    )
    results["certification_summary"] = build_certification_summary(results)
    results["thermal_series"] = collect_thermal_series(results)
    results["meta"]["finished_at"] = time.time()
    layer_skip_common.write_json(args.out, results)

    layer_skip_common.set_skip_layers(engine.model, frozenset())  # restore stock before exiting
    print_summary(results)
    print(f"\ncertification run complete. results at {args.out}", file=sys.stderr)


# ---------------------------------------------------------------------------
# --self-test: no model, no GPU, no subprocess -- mock data only. Exercises
# the EXACT SAME abba/stats/thermal functions the real run above calls; the
# only thing self-tested-around is engine.generate_with_stats/pmset itself.
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    print("=== bench.prune_certify.run_certify --self-test (no model, no GPU) ===", file=sys.stderr)
    failures: list[str] = []

    # --- 1. ABBA scheduling: balance + randomization ------------------------
    print("[1/3] ABBA scheduling (balance + randomization)...", file=sys.stderr)
    seeds = range(20)
    n_cycles = 8
    first_arms: set[str] = set()
    pattern_totals: Counter = Counter()
    for seed in seeds:
        schedule = abba.build_abba_schedule(n_cycles, seed=seed)
        summary = abba.balance_summary(schedule)
        if not summary["balanced"]:
            failures.append(f"abba seed={seed}: schedule not balanced ({summary})")
        if summary["dense_count"] != n_cycles * 2 or summary["pruned_count"] != n_cycles * 2:
            failures.append(f"abba seed={seed}: expected {n_cycles * 2} of each arm, got {summary}")
        first_arms.add(schedule[0].arm)
        pattern_totals.update(summary["pattern_counts"])

    if len(first_arms) < 2:
        failures.append(
            f"abba randomization: leading arm was always {first_arms} across {len(seeds)} seeds -- "
            "expected BOTH dense and pruned to lead at least once (this is exactly the WOUNDED "
            "sweep's fixed dense-then-pruned confound if it doesn't)"
        )
    if pattern_totals.get("ABBA", 0) == 0 or pattern_totals.get("BAAB", 0) == 0:
        failures.append(
            f"abba randomization: only one pattern type ever drawn across "
            f"{len(seeds)}x{n_cycles} cycles: {dict(pattern_totals)}"
        )

    schedule_a = abba.build_abba_schedule(5, seed=42)
    schedule_b = abba.build_abba_schedule(5, seed=42)
    if schedule_a != schedule_b:
        failures.append("abba determinism: build_abba_schedule(seed=42) gave two different schedules")

    try:
        abba.build_abba_schedule(0, seed=0)
        failures.append("abba validation: n_cycles=0 should have raised ValueError")
    except ValueError:
        pass

    print(
        f"    balance/randomization OK across {len(seeds)} seeds x {n_cycles} cycles "
        f"(leading arms seen={sorted(first_arms)}, pattern totals={dict(pattern_totals)})",
        file=sys.stderr,
    )

    # --- 2. stats: median+CI, paired speedup verdict, baseline drift --------
    print("[2/3] stats (median+CI, paired verdicts)...", file=sys.stderr)

    flat = stats.single_arm_median_ci([12.0] * 6, seed=0)
    if not (flat.median == flat.ci_low == flat.ci_high == 12.0):
        failures.append(f"single_arm_median_ci: zero-variance input should collapse the CI to 12.0, got {flat}")

    noisy = stats.single_arm_median_ci([10.0, 11.0, 9.5, 10.5, 20.0, 9.8, 10.2], seed=0)
    if not (noisy.ci_low <= noisy.median <= noisy.ci_high):
        failures.append(f"single_arm_median_ci: CI ordering violated: {noisy}")

    # The actual claim under certification: pruned = 1.22x dense. Must read
    # as a clean WIN at +22%, not a TIE or a LOSS.
    dense_flat = [100.0] * 8
    pruned_122x = [122.0] * 8
    verdict_122 = stats.paired_speedup_verdict(dense_flat, pruned_122x, seed=0)
    if verdict_122["verdict"] != "WIN" or round(verdict_122["median_percent_delta"], 1) != 22.0:
        failures.append(f"paired_speedup_verdict: 122 vs 100 (the drop-12 claim) should be a clean WIN at +22%, got {verdict_122}")

    pruned_2pct = [102.0] * 8
    verdict_tie = stats.paired_speedup_verdict(dense_flat, pruned_2pct, seed=0)
    if verdict_tie["verdict"] != "TIE":
        failures.append(
            f"paired_speedup_verdict: +2% (below the {stats.WIN_THRESHOLD_PERCENT}% threshold) "
            f"should be TIE, got {verdict_tie}"
        )

    stable = stats.baseline_drift_verdict([100.0] * 5, [100.0] * 5, seed=0)
    degraded = stats.baseline_drift_verdict([100.0] * 5, [80.0] * 5, seed=0)
    improved = stats.baseline_drift_verdict([100.0] * 5, [120.0] * 5, seed=0)
    if stable["verdict"] != "STABLE":
        failures.append(f"baseline_drift_verdict: no change should be STABLE, got {stable}")
    if degraded["verdict"] != "DEGRADED":
        failures.append(f"baseline_drift_verdict: -20% end-vs-start should be DEGRADED, got {degraded}")
    if improved["verdict"] != "IMPROVED":
        failures.append(f"baseline_drift_verdict: +20% end-vs-start should be IMPROVED, got {improved}")

    print("    median+CI / paired-verdict / baseline-drift relabeling all OK", file=sys.stderr)

    # --- 3. thermal parse (mock text only -- never touches the real machine) -
    print("[3/3] thermal parse (mock pmset -g therm text)...", file=sys.stderr)

    # Fixture A: the ACTUAL live `pmset -g therm` output captured on this
    # development box (an Apple M5 Max) while this harness was being built --
    # verbatim, not invented. See thermal.py's docstring for the other
    # signals checked and ruled out on the same box.
    nominal_text = (
        "Note: No thermal warning level has been recorded\n"
        "Note: No performance warning level has been recorded\n"
        "Note: No CPU power status has been recorded\n"
    )
    nominal = thermal.parse_thermal_text(nominal_text)
    if nominal["any_warning_recorded"] or nominal["fields"] or len(nominal["notes"]) != 3 or nominal["unparsed"]:
        failures.append(f"thermal parse: nominal (real, observed) fixture parsed unexpectedly: {nominal}")

    # Fixture B: SYNTHETIC -- a populated-fields shape modeled on Apple's
    # documented pmset(1) therm fields. NOT observed live on this box
    # (nothing had thermally throttled while this harness was built); this
    # exercises the "a warning WAS recorded" parse path the self-test would
    # otherwise never cover.
    populated_text = "CPU_Scheduler_Limit\t= 100\nCPU_Available_CPUs\t= 16\nCPU_Speed_Limit\t= 85\n"
    populated = thermal.parse_thermal_text(populated_text)
    expected_fields = {"CPU_Scheduler_Limit": 100, "CPU_Available_CPUs": 16, "CPU_Speed_Limit": 85}
    if not populated["any_warning_recorded"] or populated["fields"] != expected_fields or populated["notes"] or populated["unparsed"]:
        failures.append(f"thermal parse: populated (synthetic) fixture parsed wrong: {populated}")

    garbage = thermal.parse_thermal_text("some future macOS field format we've never seen\n")
    if garbage["unparsed"] != ["some future macOS field format we've never seen"]:
        failures.append(f"thermal parse: unrecognized line should land in `unparsed`, got {garbage}")

    print("    nominal (real) + populated (synthetic) + unparsed-line fixtures all OK", file=sys.stderr)

    # collect_thermal_series: chronological flattening across phases
    mock_results = {
        "start_baseline": {"thermal": [{"timestamp": 3.0, "label": "start1"}, {"timestamp": 1.0, "label": "start0"}]},
        "lengths_data": {
            "128": {"blocks": [{"thermal_before": {"timestamp": 4.0, "label": "b0-before"}, "thermal_after": {"timestamp": 5.0, "label": "b0-after"}}]},
        },
        "end_baseline": {"thermal": [{"timestamp": 2.0, "label": "end0"}]},
    }
    series = collect_thermal_series(mock_results)
    timestamps = [s["timestamp"] for s in series]
    if len(series) != 5 or timestamps != sorted(timestamps):
        failures.append(f"collect_thermal_series: expected 5 snapshots in chronological order, got {series}")

    # --- bonus: the overall_certified roll-up rule itself --------------------
    print("[bonus] certification roll-up rule...", file=sys.stderr)
    all_win = {
        "lengths_data": {
            "128": {"schedule_balance": {"balanced": True}, "pruned_vs_dense_speedup": {"verdict": "WIN"}},
            "512": {"schedule_balance": {"balanced": True}, "pruned_vs_dense_speedup": {"verdict": "WIN"}},
        },
        "start_vs_end_baseline_delta": {"verdict": "STABLE"},
    }
    if not build_certification_summary(all_win)["overall_certified"]:
        failures.append("certification roll-up: all-WIN + balanced + STABLE drift should certify")

    degraded_drift = {**all_win, "start_vs_end_baseline_delta": {"verdict": "DEGRADED"}}
    if build_certification_summary(degraded_drift)["overall_certified"]:
        failures.append("certification roll-up: DEGRADED baseline drift must block certification even with all-WIN lengths")

    one_tie = {
        "lengths_data": {
            **all_win["lengths_data"],
            "2048": {"schedule_balance": {"balanced": True}, "pruned_vs_dense_speedup": {"verdict": "TIE"}},
        },
        "start_vs_end_baseline_delta": {"verdict": "STABLE"},
    }
    if build_certification_summary(one_tie)["overall_certified"]:
        failures.append("certification roll-up: a single non-WIN length must block certification")

    unbalanced = {
        "lengths_data": {
            "128": {"schedule_balance": {"balanced": False}, "pruned_vs_dense_speedup": {"verdict": "WIN"}},
        },
        "start_vs_end_baseline_delta": {"verdict": "STABLE"},
    }
    if build_certification_summary(unbalanced)["overall_certified"]:
        failures.append("certification roll-up: an unbalanced ABBA schedule must block certification")

    empty = {"lengths_data": {}, "start_vs_end_baseline_delta": {"verdict": "STABLE"}}
    if build_certification_summary(empty)["overall_certified"]:
        failures.append("certification roll-up: zero lengths run must not vacuously certify")

    print("    roll-up rule OK (all-WIN+balanced+stable certifies; any single failure blocks it)", file=sys.stderr)

    self_test_report = {
        "abba": {
            "seeds_checked": list(seeds),
            "n_cycles": n_cycles,
            "leading_arms_seen": sorted(first_arms),
            "pattern_totals": dict(pattern_totals),
        },
        "stats": {
            "drop12_claim_verdict": verdict_122,
            "tie_case_verdict": verdict_tie,
            "baseline_drift": {"stable": stable, "degraded": degraded, "improved": improved},
        },
        "thermal": {"nominal": nominal, "populated": populated, "garbage_unparsed": garbage["unparsed"]},
        "thermal_series_check": {"n_snapshots": len(series), "chronological": timestamps == sorted(timestamps)},
        "certification_rollup_checked": True,
        "failures": failures,
    }
    out_path = pc_common.RESULTS_DIR / "self_test_results.json"
    layer_skip_common.write_json(out_path, self_test_report)

    print(file=sys.stderr)
    if failures:
        raise SystemExit("SELF-TEST FAILED:\n  " + "\n  ".join(failures))
    print(
        f"SELF-TEST PASSED -- ABBA scheduling, stats, and thermal-parse plumbing verified "
        f"end-to-end. Report: {out_path}",
        file=sys.stderr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lengths", default=",".join(str(n) for n in pc_common.DEFAULT_LENGTHS))
    parser.add_argument(
        "--cycles-per-length", type=int, default=3,
        help="4 blocks (2 dense + 2 pruned) per cycle -> 12 blocks/length by default",
    )
    parser.add_argument(
        "--warmups-per-arm", type=int, default=1,
        help="untimed generations per arm before each length's timed ABBA cycles begin",
    )
    parser.add_argument("--baseline-tokens", type=int, default=128)
    parser.add_argument("--baseline-runs", type=int, default=5)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=pc_common.RESULTS_DIR / "certify_results.json")
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate")
    parser.add_argument("--force-rerun", action="store_true", help="re-measure lengths/baselines already checkpointed")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    parser.add_argument("--smoke", action="store_true", help="tiny sizes for an end-to-end pipeline sanity check")
    parser.add_argument(
        "--self-test", action="store_true",
        help="no model, no GPU -- validate ABBA/stats/thermal-parse plumbing on mock data",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.smoke:
        args.lengths = "8"
        args.cycles_per_length = 1
        args.warmups_per_arm = 0
        args.baseline_tokens = 8
        args.baseline_runs = 2

    run_real(args)


if __name__ == "__main__":
    main()
