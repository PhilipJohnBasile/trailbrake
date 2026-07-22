"""STAGE 2 -- THE decode-speed/quality Pareto sweep itself.

For each drop-count in `--drop-counts` (default 0/4/8/12/16 -- the external reviewer's
range; dense-model layer pruning's realistic window is ~10-25%, not the 77%
MoE-expert prune GLM-5.2 took, which preserved depth -- this doesn't),
builds the skip-set as a prefix of select_candidates.py's greedy drop order
and measures, on ONE loaded model/engine (skip_layers toggled in place
between phases -- see common.set_skip_layers/reset_engine_state -- so the
~17GB weight load happens exactly once for the whole sweep, not five times):

  (a) decode tok/s      -- THE speed thesis. GATED on the GPU being clear
                           (see common.GPU_POLL_PATTERN): re-checked before
                           EVERY drop-count's timing phase, not just once at
                           the top, because a long sweep leaves plenty of
                           time for a contending job to start.
  (b) held-out perplexity -- on a document set DISJOINT from
                           select_candidates.py's own cosine/ablation sets
                           (ranking must not be graded on the data it was
                           tuned against).
  (c) campaign2 task-score -- real generation + this repo's own automated
                           verifiers (bench/campaign2/scoring.py), not a
                           proxy. Analysis-medium/hard tasks (14K/31K-token
                           long_doc_qa prompts) are excluded from the
                           default task subset purely for wall-clock cost
                           -- see default_task_ids() -- `--tasks all`
                           overrides.
  (d) long-generation degeneration check -- 500+ tokens per prompt,
                           stop_on_eos=False (forces the full length so a
                           model that would loop can't dodge the check by
                           emitting an early EOS), scored by
                           common.detect_repetition (distinct-n-gram ratio +
                           exact-loop detector).

NO healing in this pass (the external reviewer: no-heal sweep first; heal only the best
Pareto point later, as a separate step). Results are checkpointed to `--out`
after EVERY drop-count, so an interruption (or the GPU becoming contended
again mid-sweep) loses at most one in-flight drop-count, not the whole run.

Usage:

    .venv/bin/python -m bench.layer_skip.run_sweep \\
        --candidate-ranking bench/layer_skip/results/candidate_ranking.json \\
        --poll-timeout-seconds 0 --poll-interval-seconds 30

    # quick end-to-end pipeline smoke test:
    .venv/bin/python -m bench.layer_skip.run_sweep --smoke
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench.layer_skip import common  # noqa: E402

LONG_GEN_PROMPTS = [
    "Write a detailed, step-by-step tutorial explaining how transformer "
    "self-attention works, including the mathematics of scaled dot-product "
    "attention and why it scales the way it does.",
    "Write a long short story about a lighthouse keeper who discovers a "
    "mysterious radio signal coming from far out at sea.",
    "Provide an in-depth, comprehensive explanation of how TCP congestion "
    "control works, covering slow start, congestion avoidance, and fast "
    "retransmit/fast recovery.",
]

BENCH_PROMPT = "Explain the concept of recursion in computer programming, with an example."

# the model-surgery design notes §4 step 5's own pre-registered
# protocol requires "a specific, separate check against 'When Fewer Layers
# Break More Chains' [arXiv:2510.22228] -- test-time-scaling/multi-step
# reasoning behavior under Qwen3-32B's own 'thinking' mode, specifically,
# not folded into a generic accuracy number." This is DELIBERATELY separate
# from measure_task_scores (which forces enable_thinking=False for a clean,
# bounded, comparable across-drop-count signal) -- this phase forces
# enable_thinking=True instead, on hard-tier reasoning tasks, specifically
# to surface the failure mode the counter-finding warns is invisible to a
# generic/short-form accuracy number. Small prompts only (excludes
# analysis-hard's 31.5K-token long_doc_qa) so the added cost is bounded.
REASONING_CHECK_TASK_IDS = ["c2-math-hard-01", "c2-math-hard-02", "c2-code-hard-01"]


def default_task_ids() -> list[str]:
    """All code + all math + analysis-EASY only. Analysis-medium/hard are
    14K/31K-token long_doc_qa prompts (measured directly -- see the task
    that produced this default); at 5 drop-counts each, including them by
    default would dominate the sweep's wall-clock budget for a category this
    experiment already gets signal from via analysis-easy. `--tasks all`
    overrides."""
    manifest = json.loads((common.CAMPAIGN2_TASKS_DIR / "manifest.json").read_text())
    selected = []
    for task_id in manifest["task_ids_in_order"]:
        task = json.loads((common.CAMPAIGN2_TASKS_DIR / f"{task_id}.json").read_text())
        if task["category"] == "analysis" and task["tier"] != "easy":
            continue
        selected.append(task_id)
    return selected


def measure_tokens_per_second(engine, prompt: str, *, tokens: int, warmups: int, runs: int) -> dict:
    """Mirrors src/mlx_engine/cli.py's `bench()` methodology exactly (same
    warmup/measure loop, same median/min/max/CoV summary) so this
    experiment's tok/s numbers are directly comparable to every other
    lever's tok/s numbers already produced with that same CLI in this repo."""
    for _ in range(warmups):
        engine.generate_with_stats(prompt, max_tokens=tokens, stop_on_eos=False)
    rows = []
    for index in range(runs):
        _, stats = engine.generate_with_stats(prompt, max_tokens=tokens, stop_on_eos=False)
        if stats.generated_tokens != tokens:
            raise RuntimeError(
                f"benchmark run emitted {stats.generated_tokens} tokens; expected {tokens}"
            )
        rows.append({"run": index + 1, **stats.to_dict()})
    speeds = [row["decode_tokens_per_second"] for row in rows]
    mean_speed = statistics.mean(speeds)
    return {
        "tokens_per_run": tokens,
        "warmups": warmups,
        "runs": runs,
        "median_tokens_per_second": statistics.median(speeds),
        "mean_tokens_per_second": mean_speed,
        "min_tokens_per_second": min(speeds),
        "max_tokens_per_second": max(speeds),
        "coefficient_of_variation": (
            statistics.pstdev(speeds) / mean_speed if mean_speed > 0 else 0.0
        ),
        "median_ttft_seconds": statistics.median(
            row["time_to_first_token_seconds"] for row in rows
        ),
        "rows": rows,
    }


def measure_perplexity(model, documents: list[dict]) -> dict:
    """Returns aggregate + per-domain perplexity AND a per-document NLL
    breakdown (`per_document`) -- the latter exists specifically so
    analyze_results.py can bootstrap a CI on the perplexity delta vs
    baseline (bench/sinq_eval/bootstrap_raw.py's convention: per-document
    deltas, not one aggregate-vs-aggregate point comparison)."""
    import mlx.core as mx

    total_nll = 0.0
    total_tokens = 0
    per_domain_nll: dict[str, float] = {}
    per_domain_tokens: dict[str, int] = {}
    per_document: list[dict] = []
    for doc in documents:
        token_ids = doc["token_ids"]
        logp, _ = common.forward_logp(model, token_ids)
        targets = mx.array(token_ids[1:], dtype=mx.int32)
        tgt_logp = mx.take_along_axis(logp, targets[:, None], axis=-1)[:, 0]
        mx.eval(tgt_logp)
        nll = float(mx.sum(-tgt_logp).item())
        n = len(token_ids) - 1
        domain = doc.get("domain", "?")
        total_nll += nll
        total_tokens += n
        per_domain_nll[domain] = per_domain_nll.get(domain, 0.0) + nll
        per_document.append(
            {
                "doc_id": doc["doc_id"],
                "domain": domain,
                "n_tokens": n,
                "sum_nll": nll,
                "mean_nll_nats_per_token": nll / n if n else float("nan"),
            }
        )
        per_domain_tokens[domain] = per_domain_tokens.get(domain, 0) + n
    per_domain_ppl = {
        domain: math.exp(per_domain_nll[domain] / per_domain_tokens[domain])
        for domain in per_domain_nll
        if per_domain_tokens[domain] > 0
    }
    return {
        "perplexity": math.exp(total_nll / total_tokens) if total_tokens else float("nan"),
        "mean_nll_nats_per_token": total_nll / total_tokens if total_tokens else float("nan"),
        "n_tokens": total_tokens,
        "n_documents": len(documents),
        "per_domain_perplexity": per_domain_ppl,
        "per_document": per_document,
    }


def measure_task_scores(engine, model_config, tasks: list[dict], *, max_tokens: int) -> dict:
    from bench.campaign2.scoring import score_response

    results = []
    for task in tasks:
        prompt_text = common.render_chat_prompt(
            model_config, task["prompt"], system_prompt=task.get("system_prompt") or ""
        )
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
        print(
            f"    [{task['id']}] passed={verdict.passed} score={verdict.score:.2f} "
            f"tokens={stats.generated_tokens} finish={stats.finish_reason}",
            file=sys.stderr,
        )
    n = len(results)
    per_category: dict[str, list[dict]] = {}
    for r in results:
        per_category.setdefault(r["category"], []).append(r)
    per_category_summary = {
        category: {
            "n": len(rows),
            "pass_rate": sum(1 for r in rows if r["passed"]) / len(rows),
            "mean_score": sum(r["score"] for r in rows) / len(rows),
        }
        for category, rows in per_category.items()
    }
    return {
        "n_tasks": n,
        "overall_pass_rate": sum(1 for r in results if r["passed"]) / n if n else float("nan"),
        "overall_mean_score": sum(r["score"] for r in results) / n if n else float("nan"),
        "per_category": per_category_summary,
        "results": results,
    }


def measure_reasoning_mode_check(engine, model_config, tasks: list[dict], *, max_tokens: int) -> dict:
    """the model-surgery design notes §4 step 5's pre-registered
    check: hard-tier reasoning tasks with thinking explicitly ON (not the
    enable_thinking=False every other phase in this sweep uses), generous
    token budget (this checkpoint has been directly observed -- see
    the TTC experiment harness's --diagnose-determinism finding, cited in
    common.render_chat_prompt's docstring -- to spontaneously reason at
    length and not always close its own </think> quickly). Records, per
    task: pass/score (same verifiers as measure_task_scores), whether
    </think> ever closed (distinguishes "reasoned to a wrong answer" from
    "still reasoning when the token budget ran out" -- a materially
    different failure mode for the counter-finding this check exists to
    catch), and the fraction of the token budget thinking consumed."""
    from bench.campaign2.scoring import score_response

    results = []
    for task in tasks:
        prompt_text = common.render_chat_prompt(
            model_config, task["prompt"], system_prompt=task.get("system_prompt") or "",
            enable_thinking=True,
        )
        response_text, stats = engine.generate_with_stats(
            prompt_text, max_tokens=max_tokens, temperature=0.0, top_p=1.0, stop_on_eos=True
        )
        verdict = score_response(task, response_text)
        think_closed = "</think>" in response_text
        think_prefix = response_text.split("</think>")[0] if think_closed else response_text
        results.append(
            {
                "task_id": task["id"],
                "passed": verdict.passed,
                "score": verdict.score,
                "generated_tokens": stats.generated_tokens,
                "finish_reason": stats.finish_reason,
                "think_closed": think_closed,
                "think_prefix_chars": len(think_prefix),
            }
        )
        print(
            f"    [reasoning-check {task['id']}] passed={verdict.passed} "
            f"think_closed={think_closed} tokens={stats.generated_tokens}",
            file=sys.stderr,
        )
    n = len(results)
    return {
        "n_tasks": n,
        "overall_pass_rate": sum(1 for r in results if r["passed"]) / n if n else float("nan"),
        "think_closed_rate": sum(1 for r in results if r["think_closed"]) / n if n else float("nan"),
        "results": results,
    }


def measure_long_generation(engine, prompts: list[str], *, max_tokens: int) -> dict:
    entries = []
    for index, prompt in enumerate(prompts):
        text, stats = engine.generate_with_stats(
            prompt, max_tokens=max_tokens, temperature=0.7, top_p=0.95, stop_on_eos=False
        )
        repetition = common.detect_repetition(text)
        entries.append(
            {
                "prompt_index": index,
                "generated_tokens": stats.generated_tokens,
                "decode_tokens_per_second": stats.decode_tokens_per_second,
                **repetition,
                "text_preview_first_200_chars": text[:200],
                "text_preview_last_200_chars": text[-200:],
            }
        )
        print(
            f"    [long-gen {index}] tokens={stats.generated_tokens} "
            f"distinct_ngram_ratio={repetition['distinct_ngram_ratio']:.3f} "
            f"exact_loop={repetition['exact_loop_detected']}",
            file=sys.stderr,
        )
    any_loop = any(e["exact_loop_detected"] for e in entries)
    min_distinct_ratio = min(e["distinct_ngram_ratio"] for e in entries)
    return {"entries": entries, "any_exact_loop_detected": any_loop, "min_distinct_ngram_ratio": min_distinct_ratio}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--candidate-ranking", type=Path, default=common.RESULTS_DIR / "candidate_ranking.json"
    )
    parser.add_argument("--drop-counts", default="0,4,8,12,16")
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--tasks", default="default", help="'default', 'all', or comma-separated task ids")
    parser.add_argument("--max-task-tokens", type=int, default=800)
    parser.add_argument("--tokens-bench", type=int, default=128)
    parser.add_argument("--bench-runs", type=int, default=5)
    parser.add_argument("--bench-warmups", type=int, default=2)
    parser.add_argument("--long-gen-tokens", type=int, default=600)
    parser.add_argument(
        "--reasoning-check-tasks", default=",".join(REASONING_CHECK_TASK_IDS),
        help="comma-separated task ids for the thinking-mode-ON reasoning check",
    )
    # 3072, not a freshly-guessed number: matches the TTC experiment harness's own
    # GEN_MAX_TOKENS/BUDGET_FORCE_FINAL_TOKENS, tuned there specifically
    # because this checkpoint was found to not reliably close a <think>
    # block within a much smaller budget (their own --diagnose-determinism
    # finding, cited above) -- reusing their evidence rather than re-deriving
    # a fresh, unvalidated one.
    parser.add_argument("--reasoning-check-max-tokens", type=int, default=3072)
    parser.add_argument("--out", type=Path, default=common.RESULTS_DIR / "sweep_results.json")
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate")
    parser.add_argument("--force-rerun", action="store_true", help="re-measure drop-counts already checkpointed")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    parser.add_argument("--smoke", action="store_true", help="tiny sizes for an end-to-end pipeline sanity check")
    args = parser.parse_args()

    if args.smoke:
        args.drop_counts = "0,4"
        args.tokens_bench = 32
        args.bench_runs = 2
        args.bench_warmups = 1
        args.long_gen_tokens = 80
        args.max_task_tokens = 200
        args.reasoning_check_tasks = "c2-math-hard-01"
        args.reasoning_check_max_tokens = 300

    drop_counts = [int(x) for x in args.drop_counts.split(",") if x.strip() != ""]
    drop_counts = sorted(set(drop_counts))

    if not args.force:
        clear = common.wait_for_gpu_clear(
            timeout_seconds=args.poll_timeout_seconds, interval_seconds=args.poll_interval_seconds
        )
        if not clear:
            raise SystemExit(
                f"GPU-clear gate: BUSY (pgrep -fl {common.GPU_POLL_PATTERN!r} matched) and "
                "poll timed out. Re-run once clear, or pass --force after manually confirming."
            )
    print("GPU-clear gate: CLEAR (or --force). Proceeding.", file=sys.stderr)

    ranking = common.read_json(args.candidate_ranking)
    sweep_drop_sets = ranking["sweep_drop_sets"]
    held_out_doc_ids = set(ranking["corpus"]["held_out_set"]["doc_ids"])
    all_documents = common.load_corpus_documents()
    held_out_docs = [doc for doc in all_documents if doc["doc_id"] in held_out_doc_ids]
    if len(held_out_docs) != len(held_out_doc_ids):
        raise SystemExit(
            f"held-out doc id mismatch: candidate_ranking.json names {len(held_out_doc_ids)} "
            f"held-out docs, only {len(held_out_docs)} found in the corpus -- corpus file changed?"
        )

    if args.smoke:
        held_out_docs = held_out_docs[:6]

    if args.tasks == "default":
        task_ids = default_task_ids()
    elif args.tasks == "all":
        manifest = json.loads((common.CAMPAIGN2_TASKS_DIR / "manifest.json").read_text())
        task_ids = manifest["task_ids_in_order"]
    else:
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.smoke:
        task_ids = task_ids[:3]
    tasks = common.load_campaign2_tasks(task_ids)

    reasoning_check_task_ids = [t.strip() for t in args.reasoning_check_tasks.split(",") if t.strip()]
    reasoning_check_tasks = common.load_campaign2_tasks(reasoning_check_task_ids)

    print(
        f"held_out perplexity docs: {len(held_out_docs)} ({common.corpus_summary(held_out_docs)['per_domain']}); "
        f"task-score tasks: {len(tasks)} ({task_ids}); "
        f"reasoning-check tasks: {len(reasoning_check_tasks)} ({reasoning_check_task_ids})",
        file=sys.stderr,
    )

    # Always load an existing checkpoint file if present, regardless of
    # --force-rerun: that flag only controls whether the per-drop-count skip
    # check below is honored, so re-running drop_count=8 does not discard an
    # already-checkpointed drop_count=16 from an earlier invocation.
    existing: dict = {}
    if args.out.exists():
        existing = common.read_json(args.out)
        print(f"resuming from existing {args.out} ({list(existing.get('drop_counts', {}).keys())} done)", file=sys.stderr)

    t0 = time.time()
    print(f"building engine (context_length={args.context_length})...", file=sys.stderr)
    engine = common.build_engine(context_length=args.context_length)
    print(f"  built in {time.time() - t0:.1f}s", file=sys.stderr)

    results: dict = existing or {
        "candidate_ranking_path": str(args.candidate_ranking),
        "held_out_corpus_summary": common.corpus_summary(held_out_docs),
        "task_ids": task_ids,
        "reasoning_check_task_ids": reasoning_check_task_ids,
        "bench_config": {
            "tokens_bench": args.tokens_bench,
            "bench_runs": args.bench_runs,
            "bench_warmups": args.bench_warmups,
            "long_gen_tokens": args.long_gen_tokens,
            "max_task_tokens": args.max_task_tokens,
            "reasoning_check_max_tokens": args.reasoning_check_max_tokens,
            "context_length": args.context_length,
        },
        "drop_counts": {},
    }

    bench_prompt_rendered = common.render_chat_prompt(engine.model_config, BENCH_PROMPT)
    long_gen_prompts_rendered = [common.render_chat_prompt(engine.model_config, p) for p in LONG_GEN_PROMPTS]
    if args.smoke:
        long_gen_prompts_rendered = long_gen_prompts_rendered[:1]

    for drop_count in drop_counts:
        key = str(drop_count)
        if key in results["drop_counts"] and not args.force_rerun:
            print(f"[drop_count={drop_count}] already checkpointed, skipping", file=sys.stderr)
            continue
        if key not in sweep_drop_sets:
            print(f"[drop_count={drop_count}] not in candidate_ranking.json sweep_drop_sets, skipping", file=sys.stderr)
            continue

        skip_set = frozenset(sweep_drop_sets[key])
        if len(skip_set) != drop_count:
            raise SystemExit(
                f"sweep_drop_sets['{key}'] has {len(skip_set)} layers, expected {drop_count} -- "
                "candidate_ranking.json's greedy_drop_order must have fewer rounds than requested."
            )
        print(f"\n=== drop_count={drop_count} skip_set={sorted(skip_set)} ===", file=sys.stderr)

        common.set_skip_layers(engine.model, skip_set)
        common.reset_engine_state(engine)

        # Re-check the gate immediately before the ONE phase that is
        # actually timing-sensitive -- a long sweep leaves plenty of time
        # for a contending job to start after the top-of-script check.
        if not args.force and common.poll_gpu_clear() is not None:
            raise SystemExit(
                f"GPU became busy before drop_count={drop_count}'s timing phase -- aborting "
                f"rather than recording a contended tok/s number. Partial results up to this "
                f"point are already checkpointed at {args.out}."
            )

        t_speed = time.time()
        print("  [1/5] measuring decode tok/s...", file=sys.stderr)
        speed = measure_tokens_per_second(
            engine, bench_prompt_rendered,
            tokens=args.tokens_bench, warmups=args.bench_warmups, runs=args.bench_runs,
        )
        print(
            f"    median={speed['median_tokens_per_second']:.2f} tok/s "
            f"(CoV={speed['coefficient_of_variation']:.3f}) in {time.time() - t_speed:.1f}s",
            file=sys.stderr,
        )

        common.reset_engine_state(engine)
        t_ppl = time.time()
        print(f"  [2/5] measuring perplexity over {len(held_out_docs)} held-out docs...", file=sys.stderr)
        perplexity = measure_perplexity(engine.model, held_out_docs)
        print(f"    perplexity={perplexity['perplexity']:.4f} in {time.time() - t_ppl:.1f}s", file=sys.stderr)

        common.reset_engine_state(engine)
        t_task = time.time()
        print(f"  [3/5] measuring task-score over {len(tasks)} campaign2 tasks (thinking OFF)...", file=sys.stderr)
        task_scores = measure_task_scores(engine, engine.model_config, tasks, max_tokens=args.max_task_tokens)
        print(
            f"    overall_pass_rate={task_scores['overall_pass_rate']:.3f} in {time.time() - t_task:.1f}s",
            file=sys.stderr,
        )

        common.reset_engine_state(engine)
        t_reason = time.time()
        print(
            f"  [4/5] reasoning-mode check over {len(reasoning_check_tasks)} hard tasks "
            "(thinking ON -- arXiv:2510.22228 counter-finding check)...",
            file=sys.stderr,
        )
        reasoning_check = measure_reasoning_mode_check(
            engine, engine.model_config, reasoning_check_tasks, max_tokens=args.reasoning_check_max_tokens
        )
        print(
            f"    overall_pass_rate={reasoning_check['overall_pass_rate']:.3f} "
            f"think_closed_rate={reasoning_check['think_closed_rate']:.3f} "
            f"in {time.time() - t_reason:.1f}s",
            file=sys.stderr,
        )

        common.reset_engine_state(engine)
        t_long = time.time()
        print(f"  [5/5] long-generation check ({args.long_gen_tokens} tokens x {len(long_gen_prompts_rendered)} prompts)...", file=sys.stderr)
        long_gen = measure_long_generation(engine, long_gen_prompts_rendered, max_tokens=args.long_gen_tokens)
        print(f"    any_exact_loop_detected={long_gen['any_exact_loop_detected']} in {time.time() - t_long:.1f}s", file=sys.stderr)

        results["drop_counts"][key] = {
            "drop_count": drop_count,
            "skip_set": sorted(skip_set),
            "decode_tokens_per_second": speed,
            "perplexity": perplexity,
            "task_scores": task_scores,
            "reasoning_mode_check": reasoning_check,
            "long_generation": long_gen,
        }
        common.write_json(args.out, results)
        print(f"  checkpointed drop_count={drop_count} -> {args.out}", file=sys.stderr)

    common.set_skip_layers(engine.model, frozenset())  # restore stock before exiting
    print(f"\nsweep complete. results at {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
