"""STAGE 1 -- candidate selection for the layer-skip Pareto sweep.

the external reviewer's protocol (cosine-alone is UNSAFE):

  1. Cosine-PREFILTER near-identity layers: mean cosine similarity between
     each decoder layer's input and output hidden state, on a calibration
     set, across all 64 layers. High similarity = the layer changes its
     input very little = a cheap redundancy SIGNAL, never the final answer.
  2. Shortlist the top `--pool-size` layers by that signal, THEN rank the
     shortlist by ACTUAL one-block ablation damage vs the full model, on a
     second, smaller, DISJOINT calibration set. The selection criterion is
     mean KL(full || skip-set) specifically (`greedy_rank`'s `key`, below)
     -- NLL delta and argmax agreement are computed and recorded alongside
     it for every round (see `evaluate_skip_set`, `greedy_round_diagnostics`
     in the output) as reported diagnostics, not folded into the ranking
     formula. (A second-opinion review correctly flagged an earlier version
     of this docstring for implying a combined "KL + NLL" objective that
     the code didn't actually implement -- fixed here to describe the code
     as written, not as a future combined-objective version might.)
  3. Greedily re-rank after each simulated deletion: the best *next* single
     layer to drop is re-evaluated against the model with everything already
     picked ALSO skipped, not against the original full model -- the best
     next-drop changes as layers are removed (the external reviewer's explicit instruction;
     a static one-shot ranking would silently violate this).

Output: results/candidate_ranking.json -- cosine similarity per layer, the
candidate pool, the greedy drop order (up to `--max-drop` layers, nested:
the first 4 are the drop-4 sweep point, the first 8 the drop-8 point, etc.),
per-round damage diagnostics, and the exact calibration/held-out document
ids used (for run_sweep.py to read back the held-out split from, and for
this report's own held-out-set-size honesty).

Usage (GPU-gated -- see common.py's GPU_POLL_PATTERN):

    .venv/bin/python -m bench.layer_skip.select_candidates \\
        --poll-timeout-seconds 0 --poll-interval-seconds 30

    # quick end-to-end pipeline smoke test (tiny pool/calibration, minutes
    # not tens of minutes) before committing to the real run:
    .venv/bin/python -m bench.layer_skip.select_candidates --smoke
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench.layer_skip import common  # noqa: E402
from bench.sinq_eval.common import summarize_kl  # noqa: E402


def _token_weighted_mean(values_by_doc: list[tuple[float, int]]) -> float:
    total_weight = sum(weight for _, weight in values_by_doc)
    if total_weight <= 0:
        return float("nan")
    return sum(value * weight for value, weight in values_by_doc) / total_weight


def run_cosine_prefilter(model, documents: list[dict]) -> list[float]:
    """Returns per-layer (index 0..num_layers-1) token-weighted mean cosine
    similarity across every document in `documents`. Assumes model's
    skip_layers is currently empty (the prefilter must see what every layer
    actually does)."""
    num_layers = len(model.model.layers)
    per_layer_weighted: list[list[tuple[float, int]]] = [[] for _ in range(num_layers)]
    for doc_index, doc in enumerate(documents):
        token_ids = doc["token_ids"]
        pairs = common.forward_layer_hidden_states(model, token_ids)
        sims = common.per_layer_cosine_similarity(pairs)
        for layer_index, sim in enumerate(sims):
            per_layer_weighted[layer_index].append((sim, len(token_ids)))
        print(
            f"  [cosine {doc_index + 1}/{len(documents)}] {doc['doc_id']} "
            f"(n={len(token_ids)})",
            file=sys.stderr,
        )
    return [_token_weighted_mean(weighted) for weighted in per_layer_weighted]


def _doc_trial_metrics(token_ids, baseline_logp, baseline_argmax, trial_logp, trial_argmax) -> dict:
    import mlx.core as mx

    targets = mx.array(token_ids[1:], dtype=mx.int32)
    base_tgt = mx.take_along_axis(baseline_logp, targets[:, None], axis=-1)[:, 0]
    trial_tgt = mx.take_along_axis(trial_logp, targets[:, None], axis=-1)[:, 0]
    p_base = mx.exp(baseline_logp)
    kl = mx.sum(p_base * (baseline_logp - trial_logp), axis=-1)
    agree = (mx.array(baseline_argmax) == mx.array(trial_argmax)).astype(mx.float32)
    mx.eval(base_tgt, trial_tgt, kl, agree)
    # positive nll_delta => trial is WORSE than baseline on this token
    # (lower target log-prob => higher NLL than baseline's).
    nll_delta = (base_tgt - trial_tgt).tolist()
    return {
        "kl": kl.tolist(),
        "nll_delta": nll_delta,
        "agree_sum": float(mx.sum(agree).item()),
        "n_tokens": len(token_ids) - 1,
    }


def precompute_baseline(model, documents: list[dict]) -> list[dict]:
    """One forward pass per ablation document with skip_layers=empty --
    reused as the fixed reference for every candidate/round below (never
    recomputed), since the full model never changes across the greedy loop."""
    common.set_skip_layers(model, frozenset())
    baseline = []
    for doc in documents:
        token_ids = doc["token_ids"]
        logp, argmax_ids = common.forward_logp(model, token_ids)
        baseline.append({"doc": doc, "logp": logp, "argmax": argmax_ids})
    return baseline


def evaluate_skip_set(model, baseline: list[dict], skip_set: frozenset[int]) -> dict:
    """Sets skip_set on `model`, re-scores every baseline document under it,
    and returns pooled damage diagnostics (KL summary, mean NLL delta, mean
    argmax agreement) across the whole ablation set."""
    common.set_skip_layers(model, skip_set)
    all_kl: list[float] = []
    all_nll_delta: list[float] = []
    total_tokens = 0
    total_agree = 0.0
    for entry in baseline:
        token_ids = entry["doc"]["token_ids"]
        trial_logp, trial_argmax = common.forward_logp(model, token_ids)
        metrics = _doc_trial_metrics(
            token_ids, entry["logp"], entry["argmax"], trial_logp, trial_argmax
        )
        all_kl.extend(metrics["kl"])
        all_nll_delta.extend(metrics["nll_delta"])
        total_tokens += metrics["n_tokens"]
        total_agree += metrics["agree_sum"]
    return {
        "kl_summary": summarize_kl(all_kl),
        "mean_nll_delta_nats": sum(all_nll_delta) / len(all_nll_delta) if all_nll_delta else float("nan"),
        "argmax_agreement_rate": total_agree / total_tokens if total_tokens else float("nan"),
        "n_tokens": total_tokens,
    }


def greedy_rank(
    model, baseline: list[dict], candidate_pool: list[int], max_drop: int
) -> list[dict]:
    """the external reviewer's greedy re-ranking loop: round k picks the single candidate
    whose ADDITION to the already-dropped set does the least damage, given
    everything picked in rounds < k is ALSO already skipped -- not a static
    one-shot ranking against the untouched full model."""
    remaining = list(candidate_pool)
    dropped: list[int] = []
    rounds: list[dict] = []
    for round_index in range(min(max_drop, len(candidate_pool))):
        started = time.time()
        best_candidate = None
        best_metrics = None
        for candidate in remaining:
            trial_skip = frozenset(dropped + [candidate])
            metrics = evaluate_skip_set(model, baseline, trial_skip)
            key = metrics["kl_summary"]["mean"]
            if best_metrics is None or key < best_metrics["kl_summary"]["mean"]:
                best_candidate = candidate
                best_metrics = metrics
        assert best_candidate is not None
        dropped.append(best_candidate)
        remaining.remove(best_candidate)
        rounds.append(
            {
                "round": round_index + 1,
                "layer_dropped": best_candidate,
                "cumulative_skip_set": sorted(dropped),
                **best_metrics,
            }
        )
        print(
            f"  [greedy round {round_index + 1}/{min(max_drop, len(candidate_pool))}] "
            f"dropped layer {best_candidate} (cumulative={sorted(dropped)}) "
            f"mean_kl_nats={best_metrics['kl_summary']['mean']:.5f} "
            f"agree={best_metrics['argmax_agreement_rate']:.4f} "
            f"({time.time() - started:.1f}s)",
            file=sys.stderr,
        )
    common.set_skip_layers(model, frozenset())  # restore stock before returning
    return rounds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cosine-docs-per-domain", type=int, default=8)
    parser.add_argument("--ablation-docs-per-domain", type=int, default=2)
    parser.add_argument("--held-out-docs-per-domain", type=int, default=15)
    parser.add_argument("--pool-size", type=int, default=24)
    parser.add_argument("--max-drop", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=common.RESULTS_DIR / "candidate_ranking.json")
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny pool/calibration sizes for an end-to-end pipeline sanity check",
    )
    args = parser.parse_args()

    if args.smoke:
        args.cosine_docs_per_domain = 2
        args.ablation_docs_per_domain = 1
        args.held_out_docs_per_domain = 2
        args.pool_size = 6
        # 4, not 3: run_sweep.py --smoke requests drop_count=4 by default, and
        # sweep_drop_sets only ever contains keys <= len(greedy_drop_order) --
        # a smoke run must actually reach round 4 for that pipeline path (a
        # real non-empty skip-set flowing through tok/s+perplexity+task-score+
        # long-gen) to be exercised at all, not silently skipped.
        args.max_drop = 4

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

    documents = common.load_corpus_documents()
    cosine_docs, ablation_docs, held_out_docs = common.split_corpus(
        documents,
        cosine_docs_per_domain=args.cosine_docs_per_domain,
        ablation_docs_per_domain=args.ablation_docs_per_domain,
        held_out_docs_per_domain=args.held_out_docs_per_domain,
        seed=args.seed,
    )
    print(
        f"corpus split: cosine={len(cosine_docs)} docs, ablation={len(ablation_docs)} docs, "
        f"held_out={len(held_out_docs)} docs (disjoint, seed={args.seed})",
        file=sys.stderr,
    )

    t0 = time.time()
    print("loading model (skip_layers=empty)...", file=sys.stderr)
    model, model_config = common.load_model(skip_layers=frozenset())
    num_layers = model_config.num_hidden_layers
    print(f"  loaded in {time.time() - t0:.1f}s ({num_layers} layers)", file=sys.stderr)

    t1 = time.time()
    print(f"[1/3] cosine prefilter over {len(cosine_docs)} calibration documents...", file=sys.stderr)
    cosine_by_layer = run_cosine_prefilter(model, cosine_docs)
    print(f"  done in {time.time() - t1:.1f}s", file=sys.stderr)

    ranked_by_redundancy = sorted(range(num_layers), key=lambda i: cosine_by_layer[i], reverse=True)
    pool_size = min(args.pool_size, num_layers)
    candidate_pool = ranked_by_redundancy[:pool_size]
    boundary_layers_in_pool = sorted(i for i in candidate_pool if i in (0, num_layers - 1))

    t2 = time.time()
    print(
        f"[2/3] precomputing full-model baseline over {len(ablation_docs)} ablation documents...",
        file=sys.stderr,
    )
    baseline = precompute_baseline(model, ablation_docs)
    print(f"  done in {time.time() - t2:.1f}s", file=sys.stderr)

    t3 = time.time()
    print(
        f"[3/3] greedy ablation ranking: pool={pool_size} candidates, "
        f"max_drop={args.max_drop} rounds...",
        file=sys.stderr,
    )
    rounds = greedy_rank(model, baseline, candidate_pool, args.max_drop)
    print(f"  done in {time.time() - t3:.1f}s", file=sys.stderr)

    greedy_drop_order = [round_["layer_dropped"] for round_ in rounds]

    report = {
        "model_path": str(model_config.model_path),
        "num_hidden_layers": num_layers,
        "seed": args.seed,
        "corpus": {
            "path": str(common.CORPUS_PATH),
            "cosine_set": common.corpus_summary(cosine_docs),
            "ablation_set": common.corpus_summary(ablation_docs),
            "held_out_set": common.corpus_summary(held_out_docs),
        },
        "cosine_similarity_by_layer": {
            str(i): cosine_by_layer[i] for i in range(num_layers)
        },
        "block_influence_by_layer": {
            # ShortGPT's Block Influence, BI(layer) = 1 - mean_cosine_similarity
            # (arXiv:2403.03853) -- same signal as cosine_similarity_by_layer,
            # just the literature's own naming/direction (LOW BI = redundant),
            # included for direct comparability with that paper's numbers.
            str(i): 1.0 - cosine_by_layer[i] for i in range(num_layers)
        },
        "pool_size": pool_size,
        "candidate_pool_ranked_by_redundancy": candidate_pool,
        "boundary_layers_in_pool": boundary_layers_in_pool,
        "boundary_layers_note": (
            "Non-empty means layer 0 (first) or "
            f"{num_layers - 1} (last) scored high enough on the cheap cosine "
            "signal to enter the ablation pool -- flagged, not excluded a priori: "
            "Gromov et al. (arXiv:2403.17887) find the final layer's angular "
            "distance is always maximal and explicitly advise never dropping it; "
            "this would be a surprising result worth extra scrutiny before "
            "trusting it, not a hardcoded assumption either way."
            if boundary_layers_in_pool
            else "Empty -- neither layer 0 nor the last layer entered the pool on "
            "the cosine signal alone, consistent with Gromov et al.'s "
            "(arXiv:2403.17887) finding that boundary layers -- especially the "
            "final one -- change the residual stream the most and should not be "
            "dropped."
        ),
        "greedy_drop_order": greedy_drop_order,
        "greedy_round_diagnostics": rounds,
        "sweep_drop_sets": {
            str(k): sorted(greedy_drop_order[:k])
            for k in (0, 4, 8, 12, 16)
            if k <= len(greedy_drop_order)
        },
        "methodology_notes": (
            "Cosine prefilter is a redundancy SIGNAL only (the external reviewer: cosine-alone is "
            "unsafe) -- the candidate pool it produces is shortlisted for the "
            "expensive step, never itself the ranking. The greedy ablation loop "
            "re-evaluates ALL remaining pool candidates against the model with "
            "everything already picked also skipped (not against the untouched "
            "full model) at every round, so the best next-drop is allowed to "
            "change as layers are removed. KL is exact in-process KL(full || "
            "skip-set) -- both arms are the SAME loaded weights with only "
            "skip_layers toggled, so (unlike bench/sinq_eval's cross-framework "
            "ΔNLL workaround) there is no memory-contention reason to fall back "
            "to a same-framework NLL-delta proxy here."
        ),
    }
    common.write_json(args.out, report)
    print(f"\nwrote {args.out}", file=sys.stderr)
    print(
        f"greedy drop order (first->last, up to {args.max_drop}): {greedy_drop_order}",
        file=sys.stderr,
    )
    print(f"sweep drop-sets: {report['sweep_drop_sets']}", file=sys.stderr)


if __name__ == "__main__":
    main()
