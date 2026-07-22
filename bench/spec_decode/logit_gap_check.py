"""Targeted follow-up for the spec-decode losslessness failure recorded in
bench/spec_decode/results/spec_decode_results.json (see run_spec_decode.py
+ _mlx_lm_worker.py for the eval this investigates): on the recorded
prompt, the speculative (drafter+target) variant deterministically
diverges from the plain-greedy baseline at generated-token index 23 --
baseline (sequential decode) picks token id 334, the speculative
(batched-verify) path instead picks 729, on all 3 repeat runs of each
variant (confirmed directly from the results file's own
`losslessness.checks[3..5]`, all three "baseline[0] vs speculative[i]"
entries -- read directly, not assumed).

Hypothesis under test: this is FP non-associativity between mlx-lm's own
two forward-call shapes (confirmed by reading the local clone at
a local mlx-lm checkout's mlx_lm/generate.py directly):

  - `generate_step`'s `_step` (the baseline path): exactly ONE new token
    per `model(...)` call, KV cache growing one position at a time.
  - `speculative_generate_step`'s `_step(model, model_cache, y,
    num_draft + 1)` (the verify half of the speculative path): up to
    `num_draft_tokens + 1` (here 4) new tokens verified in ONE batched
    `model(...)` call.

Matrix-multiply/attention reduction order can differ between a batch of
1x1 calls and one 1x4 call even though the causal math says they should
agree exactly -- this script tests whether that's actually what happened
here by reconstructing ONLY the sequential half (never batching the
forced continuation -- doing so would reintroduce, uncontrolled, the very
difference under investigation) up to the forward step that produces
generated-token index 23, and reporting where token ids 334 and 729 land
in that step's raw logits: value, softmax probability, rank, and the gap
between them.

Verdict:
  - near-tied (small logit/prob gap, both tokens plausible/high-rank)  ->
    benign FP non-associativity; the drafter is quality-equivalent and the
    ~2x speedup is safe as an opt-in lever.
  - large gap (334 clearly dominant, 729 far down in rank)             ->
    a real correctness bug in the speculative path, not FP noise --
    flag loudly, do not ship as "lossless".

Reuses (not reinvented):
  - bench/layer_skip/common.py's wait_for_gpu_clear / GPU_POLL_PATTERN --
    same GPU-contention gate every other real-model bench script in this
    repo uses before touching the GPU.
  - bench/spec_decode/common.py's read_json / write_json.
  - mlx_lm.load, called exactly like bench/spec_decode/_mlx_lm_worker.py
    calls it (see that file's own docstring for the confirmed API). The
    per-token forward-call shape mirrors mlx_lm.generate.generate_step's
    own `_step` rather than calling `generate_step` itself, because that
    generator only yields log-probabilities (post logsumexp-subtraction)
    at each step, never the raw pre-softmax logits this check needs.

Runs ONLY under `uv run --with mlx-lm` -- trailbrake deliberately
has no mlx-lm dependency (see _mlx_lm_worker.py's own docstring for why),
so mlx/mlx_lm imports are deferred to inside functions, never at module
level, exactly like that file's own convention.

Usage (from repo root; GPU should be clear -- confirmed clear at the time
this script was written):

    uv run --with mlx-lm python bench/spec_decode/logit_gap_check.py

    # skip the GPU-clear gate (only after independently confirming clear):
    uv run --with mlx-lm python bench/spec_decode/logit_gap_check.py --force
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench.layer_skip import common as layer_skip_common  # noqa: E402
from bench.spec_decode import common as spec_common  # noqa: E402

RESULTS_PATH = spec_common.RESULTS_DIR / "spec_decode_results.json"
OUT_PATH = spec_common.RESULTS_DIR / "logit_gap_check_results.json"


# ---------------------------------------------------------------------------
# Step 1: recover the EXACT prompt + divergence from the real eval's own
# recorded output -- no hand-transcribed token ids, no mlx/GPU needed here.
# ---------------------------------------------------------------------------


def load_recorded_divergence(results_path: Path) -> dict:
    """Reads spec_decode_results.json and cross-checks that all 3
    "baseline[0] vs speculative[i]" entries (`losslessness.checks[3..5]`)
    agree on the same first_divergence_index/baseline_token/
    speculative_token before trusting any of them -- they should, since the
    3 speculative repeat-runs already produced byte-identical token_ids
    (confirmed directly from the file), so this is a cheap consistency
    proof, not paranoia. Raises loudly (this repo's established convention
    -- e.g. common.compute_acceptance_stats's malformed-stream ValueError,
    KVCache.reset's refusal) rather than silently picking one entry if they
    ever disagree, and raises if the recorded checks report NO divergence
    at all (this script exists specifically to investigate one)."""
    payload = spec_common.read_json(results_path)
    checks = payload["losslessness"]["checks"]
    spec_checks = [c for c in checks if c["comparison"].startswith("baseline[0] vs speculative[")]
    if len(spec_checks) != 3:
        raise RuntimeError(
            f"expected exactly 3 'baseline[0] vs speculative[i]' checks in {results_path}, "
            f"found {len(spec_checks)}: {[c['comparison'] for c in spec_checks]}"
        )
    first = spec_checks[0]
    for other in spec_checks[1:]:
        key = ("first_divergence_index", "baseline_token_at_divergence", "speculative_token_at_divergence")
        if tuple(other[k] for k in key) != tuple(first[k] for k in key):
            raise RuntimeError(
                f"speculative repeat-runs disagree on the recorded divergence: {first} vs {other}"
            )
    if first["identical"]:
        raise RuntimeError(
            f"recorded losslessness check reports IDENTICAL (no divergence) -- nothing to "
            f"investigate: {first}"
        )

    baseline_tokens = payload["baseline"]["raw"]["results"][0]["token_ids"]
    speculative_tokens = payload["speculative"]["raw"]["results"][0]["token_ids"]
    divergence_index = first["first_divergence_index"]
    baseline_token = first["baseline_token_at_divergence"]
    speculative_token = first["speculative_token_at_divergence"]
    if baseline_tokens[divergence_index] != baseline_token:
        raise RuntimeError(
            f"baseline token_ids[{divergence_index}]={baseline_tokens[divergence_index]} does not "
            f"match recorded baseline_token_at_divergence={baseline_token}"
        )
    if speculative_tokens[divergence_index] != speculative_token:
        raise RuntimeError(
            f"speculative token_ids[{divergence_index}]={speculative_tokens[divergence_index]} does "
            f"not match recorded speculative_token_at_divergence={speculative_token}"
        )

    expected_model_path = str(layer_skip_common.MODEL_PATH)
    if payload["config"]["target_model"] != expected_model_path:
        print(
            f"WARNING: recorded target_model ({payload['config']['target_model']!r}) differs from "
            f"bench/layer_skip/common.py's current MODEL_PATH ({expected_model_path!r}) -- proceeding "
            "with the recorded path anyway (it is the one the real eval actually used).",
            file=sys.stderr,
        )

    return {
        "prompt_text": payload["prompt"],
        "target_model": payload["config"]["target_model"],
        "divergence_index": divergence_index,
        "baseline_token": baseline_token,
        "speculative_token": speculative_token,
        "forced_prefix_tokens": baseline_tokens[:divergence_index],
    }


# ---------------------------------------------------------------------------
# Step 2: replay the SEQUENTIAL (never-batched) numerical path up to the
# forward step that produces generated-token `divergence_index`. mlx/mlx_lm
# imported lazily -- only reachable under `uv run --with mlx-lm`.
# ---------------------------------------------------------------------------


def replay_sequential_logits(target_model_path: str, prompt_text: str, forced_prefix_tokens: list[int]) -> dict:
    """Loads the target model exactly as _mlx_lm_worker.py does
    (`mlx_lm.load`), then mirrors mlx_lm.generate.generate_step's own
    `_step` computation one token at a time: the ORIGINAL prompt's tokens
    (minus its last) are prefilled in one chunked call -- exactly matching
    generate_step's own prefill loop, since our prompt is far shorter than
    its 2048-token chunk size -- but every token after that (the last
    prompt token, then every one of `forced_prefix_tokens`) is fed through
    `model()` ONE AT A TIME, shape (1, 1), growing the KV cache a single
    position per call. This is deliberate: batching `forced_prefix_tokens`
    into the prefill chunk would reintroduce, uncontrolled, the very
    batched-vs-sequential numerical difference this check exists to
    isolate (that shape is speculative_generate_step's own `_step`, not
    generate_step's).

    Returns the raw (native-dtype) logits from the FINAL call -- the one
    whose input token is forced_prefix_tokens[-1], and whose cache context
    beforehand is the full prompt plus every token in
    forced_prefix_tokens[:-1] -- i.e. exactly the step that produces the
    NEXT token after the whole forced_prefix_tokens sequence. Also returns
    that step's own greedy argmax token id as a direct fidelity check
    against the recorded baseline token (argmax is invariant to the
    logsumexp shift and to upcasting precision, so this native-dtype
    argmax is exactly what generate_step's own `mx.argmax(logprobs)`
    sampler would have produced)."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models import cache as mlx_cache

    print(f"loading target model: {target_model_path}", file=sys.stderr)
    model, tokenizer = load(target_model_path)

    # Mirrors _mlx_lm_worker.py's own add_special_tokens heuristic exactly
    # (itself mirroring mlx_lm.generate.stream_generate's) -- prompt_text
    # here is the SAME already-chat-template-rendered string the real eval
    # passed as its worker's --prompt, read verbatim from the results JSON.
    add_special_tokens = tokenizer.bos_token is None or not prompt_text.startswith(tokenizer.bos_token)
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=add_special_tokens)
    if len(prompt_tokens) < 1:
        raise RuntimeError("tokenized prompt is empty -- cannot replay")

    prompt_cache = mlx_cache.make_prompt_cache(model)

    # Prefill all but the last prompt token in one chunked call -- mirrors
    # generate_step's own `while total_prompt_tokens - prompt_processed_tokens
    # > 1` loop (prefill_step_size=2048 default; our prompt is far shorter,
    # so this is a single chunk here, same as the real run was).
    prefill_step_size = 2048
    remaining = mx.array(prompt_tokens[:-1], dtype=mx.int64) if len(prompt_tokens) > 1 else mx.array([], dtype=mx.int64)
    while remaining.size > 0:
        n_to_process = min(prefill_step_size, remaining.size)
        model(remaining[:n_to_process][None], cache=prompt_cache)
        mx.eval([c.state for c in prompt_cache])
        remaining = remaining[n_to_process:]
        mx.clear_cache()

    # Single-new-token-per-call replay -- mirrors _step's exact computation
    # (model(...)[:, -1, :]) one token at a time. `single_step_feed` is the
    # last prompt token followed by every forced continuation token; the
    # LAST call's logits (input = forced_prefix_tokens[-1]) are what we want.
    single_step_feed = [prompt_tokens[-1]] + list(forced_prefix_tokens)
    print(f"replaying {len(single_step_feed)} sequential single-token forward calls...", file=sys.stderr)
    logits = None
    for token_id in single_step_feed:
        step_input = mx.array([token_id], dtype=mx.int64)
        logits = model(step_input[None], cache=prompt_cache)
        logits = logits[:, -1, :]
        mx.eval(logits)

    final_logits = logits[0]  # shape (vocab,), native dtype
    argmax_native = int(mx.argmax(final_logits).item())
    native_dtype = str(final_logits.dtype)
    logits_f32 = final_logits.astype(mx.float32)
    mx.eval(logits_f32)
    logits_list = logits_f32.tolist()
    mx.clear_cache()

    return {
        "argmax_native_dtype": argmax_native,
        "native_dtype": native_dtype,
        "vocab_size": len(logits_list),
        "logits_f32": logits_list,
    }


# ---------------------------------------------------------------------------
# Step 3: pure-python reporting math on the captured logit vector -- no mlx
# needed here, so this half is trivially inspectable/testable on its own.
# ---------------------------------------------------------------------------


def rank_and_gap(logits: list[float], baseline_token: int, speculative_token: int, *, top_k: int = 10) -> dict:
    """Computes, from a plain python list of float32 raw logits: log-sum-exp
    (same quantity mlx_lm.generate's own `_step` subtracts to get
    logprobs: `logits - mx.logsumexp(logits, keepdims=True)`), then for
    each of `baseline_token`/`speculative_token` -- logit value, logprob,
    softmax probability, and rank (1 = highest logit, ties broken by index
    order) -- plus the baseline-minus-speculative gap in both logit and
    probability space, and the top-`top_k` tokens by logit for context."""
    max_logit = max(logits)
    lse = max_logit + math.log(sum(math.exp(v - max_logit) for v in logits))
    descending_order = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)

    def describe(token_id: int) -> dict:
        logit = logits[token_id]
        logprob = logit - lse
        return {
            "token_id": token_id,
            "logit": logit,
            "logprob": logprob,
            "softmax_prob": math.exp(logprob),
            "rank": descending_order.index(token_id) + 1,
        }

    baseline_info = describe(baseline_token)
    speculative_info = describe(speculative_token)
    top_k_info = [
        {"token_id": tok, "logit": logits[tok], "softmax_prob": math.exp(logits[tok] - lse)}
        for tok in descending_order[:top_k]
    ]

    logit_gap = baseline_info["logit"] - speculative_info["logit"]
    prob_gap = baseline_info["softmax_prob"] - speculative_info["softmax_prob"]
    rank_gap = speculative_info["rank"] - baseline_info["rank"]

    # Convenience label only -- thresholds are a reasonable, clearly-stated
    # rule of thumb (a <3-nat logit gap is under a ~20x probability ratio;
    # top-50 rank means both tokens are plausible continuations to a
    # sampler), not the final word. The actual verdict belongs in the
    # report this script's caller writes, informed by these raw numbers.
    if speculative_info["rank"] <= 50 and abs(logit_gap) < 3.0:
        verdict_label = "benign_near_tie (small logit gap, both tokens high-rank)"
    else:
        verdict_label = "large_gap_flag_for_review (baseline token clearly dominant)"

    return {
        "vocab_size": len(logits),
        "logsumexp": lse,
        "argmax_token_id": descending_order[0],
        "baseline_token": baseline_info,
        "speculative_token": speculative_info,
        "logit_gap_baseline_minus_speculative": logit_gap,
        "prob_gap_baseline_minus_speculative": prob_gap,
        "rank_gap_speculative_minus_baseline": rank_gap,
        f"top{top_k}_by_logit": top_k_info,
        "verdict_label": verdict_label,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH, help="spec_decode_results.json to read the prompt + recorded divergence from")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--top-k", type=int, default=10, help="how many top-by-logit tokens to report for context")
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    args = parser.parse_args()

    divergence = load_recorded_divergence(args.results)
    print(
        f"recorded divergence: index={divergence['divergence_index']} "
        f"baseline_token={divergence['baseline_token']} speculative_token={divergence['speculative_token']} "
        f"(target_model={divergence['target_model']})",
        file=sys.stderr,
    )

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

    replay = replay_sequential_logits(
        divergence["target_model"], divergence["prompt_text"], divergence["forced_prefix_tokens"]
    )
    fidelity_ok = replay["argmax_native_dtype"] == divergence["baseline_token"]
    print(
        f"fidelity check: sequential-replay argmax={replay['argmax_native_dtype']} vs recorded "
        f"baseline_token={divergence['baseline_token']} -> {'MATCH' if fidelity_ok else 'MISMATCH'}",
        file=sys.stderr,
    )

    analysis = rank_and_gap(
        replay["logits_f32"], divergence["baseline_token"], divergence["speculative_token"], top_k=args.top_k
    )

    payload = {
        "source_results_path": str(args.results),
        "divergence": {k: v for k, v in divergence.items() if k != "forced_prefix_tokens"},
        "forced_prefix_length": len(divergence["forced_prefix_tokens"]),
        "replay_fidelity": {
            "sequential_replay_argmax": replay["argmax_native_dtype"],
            "matches_recorded_baseline_token": fidelity_ok,
            "native_dtype": replay["native_dtype"],
        },
        "analysis": analysis,
    }
    spec_common.write_json(args.out, payload)

    b = analysis["baseline_token"]
    s = analysis["speculative_token"]
    print("\n" + "=" * 78)
    print(f"prompt B, generated-token index {divergence['divergence_index']} -- target-model logit gap check")
    print("=" * 78)
    print(f"fidelity: sequential replay argmax == recorded baseline token? {'YES' if fidelity_ok else 'NO -- SEE WARNING ABOVE'}")
    print(f"vocab_size: {analysis['vocab_size']}   overall argmax token id: {analysis['argmax_token_id']}")
    print()
    print(f"{'token':>8} {'role':>12} {'logit':>12} {'logprob':>12} {'softmax_prob':>14} {'rank':>8}")
    print(f"{b['token_id']:>8} {'baseline':>12} {b['logit']:>12.4f} {b['logprob']:>12.4f} {b['softmax_prob']:>14.6e} {b['rank']:>8}")
    print(f"{s['token_id']:>8} {'speculative':>12} {s['logit']:>12.4f} {s['logprob']:>12.4f} {s['softmax_prob']:>14.6e} {s['rank']:>8}")
    print()
    print(f"logit gap (baseline - speculative):  {analysis['logit_gap_baseline_minus_speculative']:.6f}")
    print(f"prob  gap (baseline - speculative):  {analysis['prob_gap_baseline_minus_speculative']:.6e}")
    print(f"rank  gap (speculative - baseline):  {analysis['rank_gap_speculative_minus_baseline']}")
    print()
    print(f"VERDICT (heuristic label): {analysis['verdict_label']}")
    print("=" * 78)
    print(f"\nfull report at {args.out}")


if __name__ == "__main__":
    main()
