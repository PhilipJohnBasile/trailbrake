"""Final Pareto analysis over run_sweep.py's checkpointed results.

Computes a proper WIN/LOSS/TIE verdict per drop-count (vs the drop_count=0
baseline) for decode tok/s -- reusing bench/analysis.py's OWN established
paired-bootstrap-CI convention (Amendment #7: "per-block paired deltas with
bootstrap CI... not min/max bands", WIN_THRESHOLD_PERCENT=5.0), per
the model-surgery design notes §4 step 5's explicit instruction to
reuse this repo's existing statistics rather than invent new ones. Also:

  - the arithmetic-PREDICTED speedup `1/(1-f)` (f = drop_count/64,
    the model-surgery design notes's exact-match-checked derivation)
    alongside the MEASURED one -- any material deviation is itself
    informative about whether the mechanism transfers cleanly to trailbrake's
    actual MLX implementation, not just the literature's PyTorch numbers;
  - a per-document-NLL bootstrap CI on the perplexity delta vs baseline
    (bench/sinq_eval/bootstrap_raw.py's convention -- the other established
    bootstrap already in this repo);
  - task-score / reasoning-mode-check / long-generation deltas as plain
    point comparisons (already small-N, verifier-scored, discrete -- a
    bootstrap CI over 3-18 binary outcomes is not more informative than the
    raw pass-rate delta).

Usage:

    .venv/bin/python -m bench.layer_skip.analyze_results \\
        --sweep-results bench/layer_skip/results/sweep_results.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench.analysis import (  # noqa: E402
    WIN_THRESHOLD_PERCENT,
    PairedDelta,
    bootstrap_ci,
    verdict_from_bootstrap,
)
from bench.layer_skip import common  # noqa: E402
from bench.sinq_eval.bootstrap_raw import bootstrap_raw_ci  # noqa: E402

NUM_LAYERS = 64  # Qwen3-32B; see the model-surgery design notes


def predicted_speedup(drop_count: int, num_layers: int = NUM_LAYERS) -> float:
    """the model-surgery design notes: speedup(f) = 1/(1-f), f = drop_count
    / num_layers -- context-independent (unlike KV quantization), because a
    dense decoder block owns both a weight slice and a KV-cache slice, so
    dropping fraction f of blocks removes fraction f of both decode-byte
    terms at once. Exact-match-checked there against E³-Pruner's own
    measured 1.33x at 25%/16-layers."""
    f = drop_count / num_layers
    return 1.0 / (1.0 - f) if f < 1.0 else float("inf")


def tokens_per_second_verdict(baseline_rows: list[dict], candidate_rows: list[dict]) -> dict:
    n = min(len(baseline_rows), len(candidate_rows))
    deltas = [
        PairedDelta(
            primary_value=candidate_rows[i]["decode_tokens_per_second"],
            other_value=baseline_rows[i]["decode_tokens_per_second"],
            higher_is_better=True,
        )
        for i in range(n)
    ]
    result = bootstrap_ci(deltas)
    verdict = verdict_from_bootstrap(result, threshold_percent=WIN_THRESHOLD_PERCENT)
    return {
        "n_paired_runs": result.n,
        "median_percent_delta": result.median_percent_delta,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "ci_level": result.ci_level,
        "threshold_percent": WIN_THRESHOLD_PERCENT,
        "verdict": verdict,
    }


def perplexity_delta_ci(baseline_per_doc: list[dict], candidate_per_doc: list[dict]) -> dict:
    """Per-document delta = candidate_mean_nll - baseline_mean_nll (nats/token);
    positive means the candidate (some layers dropped) is WORSE (higher
    loss) on that document. Bootstraps the plain nats difference, mirroring
    bench/sinq_eval/bootstrap_raw.py's own convention exactly (same
    resampling algorithm, same "positive/negative" sign discipline -- see
    that module's docstring)."""
    baseline_by_doc = {d["doc_id"]: d for d in baseline_per_doc}
    deltas = []
    skipped = []
    for cand in candidate_per_doc:
        base = baseline_by_doc.get(cand["doc_id"])
        if base is None:
            skipped.append(cand["doc_id"])
            continue
        deltas.append(cand["mean_nll_nats_per_token"] - base["mean_nll_nats_per_token"])
    boot = bootstrap_raw_ci(deltas)
    return {
        "n_documents": boot.n,
        "n_skipped": len(skipped),
        "median_nll_delta_nats_per_token": boot.median,
        "ci_low": boot.ci_low,
        "ci_high": boot.ci_high,
        "ci_level": boot.ci_level,
        "fraction_documents_worse": boot.win_fraction,  # "win" in that module = positive = candidate worse here
    }


def build_pareto_table(sweep_results: dict) -> list[dict]:
    drop_counts_data = sweep_results["drop_counts"]
    if "0" not in drop_counts_data:
        raise SystemExit("sweep_results.json has no drop_count=0 baseline -- cannot compute deltas")
    baseline = drop_counts_data["0"]

    table = []
    for key in sorted(drop_counts_data, key=int):
        entry = drop_counts_data[key]
        drop_count = entry["drop_count"]
        row = {
            "drop_count": drop_count,
            "skip_set": entry["skip_set"],
            "predicted_speedup_1_over_1_minus_f": predicted_speedup(drop_count),
            "measured_median_tokens_per_second": entry["decode_tokens_per_second"]["median_tokens_per_second"],
            "measured_speedup_vs_baseline": (
                entry["decode_tokens_per_second"]["median_tokens_per_second"]
                / baseline["decode_tokens_per_second"]["median_tokens_per_second"]
            ),
            "perplexity": entry["perplexity"]["perplexity"],
            "task_score_pass_rate": entry["task_scores"]["overall_pass_rate"],
            "task_score_mean_score": entry["task_scores"]["overall_mean_score"],
            "reasoning_check_pass_rate": entry["reasoning_mode_check"]["overall_pass_rate"],
            "reasoning_check_think_closed_rate": entry["reasoning_mode_check"]["think_closed_rate"],
            "long_gen_any_exact_loop_detected": entry["long_generation"]["any_exact_loop_detected"],
            "long_gen_min_distinct_ngram_ratio": entry["long_generation"]["min_distinct_ngram_ratio"],
        }
        if drop_count != 0:
            row["tokens_per_second_bootstrap"] = tokens_per_second_verdict(
                baseline["decode_tokens_per_second"]["rows"], entry["decode_tokens_per_second"]["rows"]
            )
            row["perplexity_delta_bootstrap"] = perplexity_delta_ci(
                baseline["perplexity"]["per_document"], entry["perplexity"]["per_document"]
            )
            row["task_score_pass_rate_delta"] = row["task_score_pass_rate"] - baseline["task_scores"]["overall_pass_rate"]
            row["reasoning_check_pass_rate_delta"] = (
                row["reasoning_check_pass_rate"] - baseline["reasoning_mode_check"]["overall_pass_rate"]
            )
        table.append(row)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-results", type=Path, default=common.RESULTS_DIR / "sweep_results.json")
    parser.add_argument("--out", type=Path, default=common.RESULTS_DIR / "pareto_analysis.json")
    args = parser.parse_args()

    sweep_results = common.read_json(args.sweep_results)
    table = build_pareto_table(sweep_results)

    print(f"{'drop':>5} {'pred x':>8} {'meas tok/s':>11} {'meas x':>8} {'tok/s verdict':>14} "
          f"{'ppl':>8} {'task pass%':>10} {'reason pass%':>12} {'loop?':>6}")
    for row in table:
        verdict = row.get("tokens_per_second_bootstrap", {}).get("verdict", "-- (baseline)")
        print(
            f"{row['drop_count']:>5} {row['predicted_speedup_1_over_1_minus_f']:>8.3f} "
            f"{row['measured_median_tokens_per_second']:>11.2f} {row['measured_speedup_vs_baseline']:>8.3f} "
            f"{verdict:>14} {row['perplexity']:>8.4f} {row['task_score_pass_rate'] * 100:>9.1f}% "
            f"{row['reasoning_check_pass_rate'] * 100:>11.1f}% {str(row['long_gen_any_exact_loop_detected']):>6}"
        )

    common.write_json(args.out, {"pareto_table": table, "sweep_results_path": str(args.sweep_results)})
    print(f"\nwrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
