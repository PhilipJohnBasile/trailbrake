# Portions of this file are adapted from ml-explore/mlx-lm
# (https://github.com/ml-explore/mlx-lm), Copyright (c) Apple Inc.,
# licensed under the MIT License. See THIRD_PARTY_LICENSES.
"""Standalone mlx-lm generation worker for bench/spec_decode -- see that
package's __init__.py for why this file exists as a separate, non-`bench.*`-
importing script: trailbrake deliberately has no mlx-lm dependency
(bench/contenders/mlx_lm_baseline.py's own docstring: "the whole point of
trailbrake is 'no mlx-lm runtime dependency'"), so this runs inside `uv run
--with mlx-lm`'s ephemeral, cached environment instead of this repo's own
venv. Invoked by bench/spec_decode/common.py's `run_worker` as a subprocess;
never imported directly.

Confirmed API (read directly from a local `ml-explore/mlx-lm` clone,
not assumed): `mlx_lm.load(path_or_hf_repo)` accepts a local snapshot
directory directly (mlx_lm/utils.py's `load`/`_download`); mlx_lm/server.py
and mlx_lm/generate.py's own CLI both build their `--draft-model` support on
`mlx_lm.generate.speculative_generate_step(prompt, model, draft_model, *,
num_draft_tokens=..., max_tokens=...)`, which yields `(token, logprobs,
from_draft)` -- `from_draft=True` iff that token was an accepted draft
token, `False` for a target-produced correction or bonus token. The
non-speculative counterpart, `mlx_lm.generate.generate_step(prompt, model,
*, max_tokens=...)`, yields plain `(token, logprobs)`.

This worker calls `generate_step`/`speculative_generate_step` DIRECTLY --
not the higher-level `mlx_lm.stream_generate` -- for two reasons, both
about getting a clean, unconfounded benchmark measurement:

1. `stream_generate` unconditionally stops at the first EOS token
   (`if token in tokenizer.eos_token_ids: break` in mlx_lm/generate.py; no
   parameter disables it). bench/layer_skip/run_sweep.py's own
   `measure_tokens_per_second` deliberately passes `stop_on_eos=False` for
   exactly this reason: a benchmark needs the full requested token count,
   every run, for a clean throughput number. It also matters specifically
   for THIS package's acceptance-rate accounting (see common.py's
   `compute_acceptance_stats` docstring): an EOS-truncated round can end
   mid-draft-run, before some already-decided (but never yielded) accept/
   reject outcomes are observed. Calling the raw generators sidesteps this
   -- neither has any EOS-awareness at all, confirmed directly from their
   source.
2. Neither raw generator needs a detokenizer -- this worker only needs
   token ids (for the lossless comparison) and from_draft flags (for
   acceptance accounting), so skipping stream_generate's streaming-
   detokenization work costs nothing.

Prints exactly one JSON object to stdout (the LAST non-empty stdout line,
defensively, in case a transitively-imported library prints something
first); everything else (progress, warnings) goes to stderr.
"""

from __future__ import annotations

import argparse
import json
import sys
import time


def _run_one(model, draft_model, prompt_array, *, max_tokens: int, num_draft_tokens: int) -> dict:
    import mlx.core as mx
    from mlx_lm.generate import generate_step, speculative_generate_step

    mx.reset_peak_memory()
    tokens: list[int] = []
    from_draft_flags: list[bool] = []
    t_start = time.perf_counter()
    first_wall: float | None = None
    last_wall = t_start

    if draft_model is not None:
        generator = speculative_generate_step(
            prompt_array, model, draft_model,
            num_draft_tokens=num_draft_tokens, max_tokens=max_tokens,
        )
        for token, _logprobs, from_draft in generator:
            now = time.perf_counter()
            if first_wall is None:
                first_wall = now
            tokens.append(int(token))
            from_draft_flags.append(bool(from_draft))
            last_wall = now
    else:
        generator = generate_step(prompt_array, model, max_tokens=max_tokens)
        for token, _logprobs in generator:
            now = time.perf_counter()
            if first_wall is None:
                first_wall = now
            tokens.append(int(token))
            from_draft_flags.append(False)
            last_wall = now

    # Mirrors src/mlx_engine/engine.py's InferenceEngine.generate_with_stats
    # boundary exactly: decode_seconds runs from right after the FIRST
    # token to right after the LAST -- the anchor token's own production
    # time is what starts this clock, so it is not itself "inside" it (see
    # common.decode_tokens_per_second, applied later by the caller on
    # generated_tokens/decode_seconds computed here).
    prompt_seconds = (first_wall - t_start) if first_wall is not None else 0.0
    decode_seconds = (last_wall - first_wall) if (first_wall is not None and len(tokens) > 1) else 0.0
    active_memory = mx.get_active_memory()
    cache_memory = mx.get_cache_memory()
    return {
        "generated_tokens": len(tokens),
        "prompt_seconds": prompt_seconds,
        "decode_seconds": decode_seconds,
        # Legacy active-only high-water retained for receipt compatibility.
        # It excludes buffers held by the Metal allocator pool, so active plus
        # cache is the safety-relevant companion field.
        "peak_memory_gb": mx.get_peak_memory() / 1e9,
        "active_memory_gb": active_memory / 1e9,
        "cache_memory_gb": cache_memory / 1e9,
        "active_plus_cache_memory_gb": (active_memory + cache_memory) / 1e9,
        "token_ids": tokens,
        "from_draft": from_draft_flags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--num-draft-tokens", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    import mlx.core as mx
    from mlx_lm import load

    mx.random.seed(args.seed)

    t_load = time.perf_counter()
    model, tokenizer = load(args.target_model)
    draft_model = None
    if args.draft_model:
        draft_model, draft_tokenizer = load(args.draft_model)
        # Mirrors mlx_lm/generate.py's own CLI check verbatim (main(), just
        # above its speculative_generate_step call) -- refuse a
        # drafter/target vocab mismatch rather than silently drafting
        # tokens the target's tokenizer cannot even interpret consistently.
        if draft_tokenizer.vocab_size != tokenizer.vocab_size:
            raise ValueError("Draft model tokenizer does not match model tokenizer.")
    load_seconds = time.perf_counter() - t_load
    print(f"loaded target{' + draft' if draft_model is not None else ''} in {load_seconds:.1f}s", file=sys.stderr)

    # Mirrors mlx_lm.generate.stream_generate's own special-token heuristic
    # exactly (mlx_lm/generate.py) -- this worker calls the lower-level
    # generate_step/speculative_generate_step directly (see module
    # docstring), so it must replicate stream_generate's tokenization step
    # itself rather than getting it for free.
    add_special_tokens = tokenizer.bos_token is None or not args.prompt.startswith(tokenizer.bos_token)
    prompt_tokens = tokenizer.encode(args.prompt, add_special_tokens=add_special_tokens)
    prompt_array = mx.array(prompt_tokens)

    results = []
    total_calls = args.warmups + args.runs
    for i in range(total_calls):
        record = _run_one(
            model, draft_model, prompt_array,
            max_tokens=args.max_tokens, num_draft_tokens=args.num_draft_tokens,
        )
        if i < args.warmups:
            print(f"  warmup {i + 1}/{args.warmups} done ({record['generated_tokens']} tokens)", file=sys.stderr)
            continue
        record["run"] = i - args.warmups + 1
        record["text_preview_first_200_chars"] = tokenizer.decode(record["token_ids"])[:200]
        results.append(record)
        print(
            f"  run {record['run']}/{args.runs} done ({record['generated_tokens']} tokens, "
            f"decode_seconds={record['decode_seconds']:.2f})",
            file=sys.stderr,
        )

    payload = {
        "ok": True,
        "variant": "speculative" if args.draft_model else "baseline",
        "target_model": args.target_model,
        "draft_model": args.draft_model,
        "num_draft_tokens": args.num_draft_tokens if args.draft_model else None,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "warmups": args.warmups,
        "runs": args.runs,
        "load_seconds": load_seconds,
        "results": results,
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 -- must always emit one valid JSON line, even on failure
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        sys.exit(1)
