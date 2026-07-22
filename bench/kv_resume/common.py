"""Shared infrastructure for the KV-resume ABBA harness: the ABBA schedule
builder, the one TTFT-inclusion definition every trial in both arms is
measured against, and the real (GPU-gated) trial executor.

Nothing in this module imports mlx (or anything that transitively imports
mlx) AT MODULE LOAD TIME -- ``bench.util`` is pure stdlib (http.client,
subprocess, hashlib; confirmed by reading its own imports), and
``TrailbrakeAdapter``/the rest of ``bench.contenders`` only import
``mlx_engine`` lazily, inside methods, never at module scope (same
convention bench/layer_skip/common.py and bench/quality_floor/common.py
already establish). That means this module -- including ``run_real_trial``,
the function that actually drives an HTTP request against a live
trailbrake server -- is safe to import unconditionally from
run_kv_resume.py's ``--self-test`` path too; only *calling* ``run_real_trial``
(or starting a server via ``TrailbrakeAdapter.start``) touches a model or a
GPU.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from .. import util

KV_RESUME_DIR = Path(__file__).resolve().parent
RESULTS_DIR = KV_RESUME_DIR / "results"

# Mirrors bench/run_campaign1.py's own `_FULL_SNAPSHOT` literal path exactly
# (the same shared Division-A checkpoint every other real campaign in this
# repo runs against). Duplicated rather than imported: that name is
# underscore-prefixed (private) in run_campaign1.py -- see
# bench/quality_floor/common.py's own docstring for why a small documented
# duplication of a well-known constant beats reaching into a concurrently-
# owned module's private name.
DEFAULT_CHECKPOINT = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/"
    "snapshots/bcaaf7f538adf166c1080a2befdb4f6019f66639"
).expanduser()

# Fixed, documented seed for reproducible ABBA block order -- same
# "seeded so a re-run reproduces the same result" convention as
# bench/run_campaign1.py's DEFAULT_SEED and bench/analysis.py's bootstrap
# seed. Overridable via --seed.
DEFAULT_SEED = 20260720

COLD = "cold"
RESUME = "resume"
ARMS = (COLD, RESUME)

# Untimed cold-arm setup prompt: guaranteed byte-different from any real
# target prompt (bench/prompt_gen.py fixtures are tiled engineering prose;
# this is deliberately unrelated filler), so sending it evicts whatever the
# single-slot prompt cache currently holds. Its own generation is never
# timed and never inspected -- only the cache-state side effect matters.
FLUSH_PROMPT_TEXT = (
    "This is an unrelated cache-eviction filler prompt used only to occupy "
    "trailbrake's single-slot exact-match prompt cache immediately before a "
    "cold trial, so the next request -- for the real target prompt -- is a "
    "guaranteed prefill cache MISS. Its own output is discarded and never "
    "timed."
)

# ---------------------------------------------------------------------------
# The one TTFT-inclusion definition every trial in both arms is measured
# against. Carried verbatim into this harness's own JSON output (both
# --self-test and the real run) so a reader never has to guess what a number
# here does or doesn't cover.
# ---------------------------------------------------------------------------
TTFT_DEFINITION = (
    "TTFT = wall-clock seconds from immediately-before-HTTP-request-send "
    "(bench.util.post_stream_completion's `sent_at`) to the client's receipt "
    "of the first SSE chunk carrying non-empty generated text "
    "(`first_token_at`); bench.util.StreamResult.ttft_seconds = "
    "first_token_at - sent_at. This is this repo's one established TTFT "
    "boundary, not a new one invented for this harness -- see "
    "bench/util.py's post_stream_completion docstring and "
    "bench/run_campaign1.py's own manifest note and per-record "
    "'timing.ttft_boundary': 'request_send_to_first_streamed_content_token'. "
    "IDENTICAL measurement code path for both arms: there is no per-arm "
    "special-casing anywhere in this definition or in run_real_trial's "
    "implementation of it.\n"
    "INCLUDED inside every trial's timed interval, for both arms alike: "
    "HTTP request transmission; server-side request parsing/tokenization; "
    "the prompt-cache lookup itself (InferenceEngine._prefill's exact_hit "
    "check); whatever that lookup's outcome requires -- on a cache MISS "
    "(cold arm) the full chunked prefill compute over the prompt, on a "
    "cache HIT (resume arm) reuse of the previously-cached final-token "
    "logits plus an O(1) per-layer cache-offset fast-forward; the first "
    "decode/sampling step; and transmission of the first token back to the "
    "client. This is deliberate, not an oversight: the KV-cache "
    "lookup-and-(reuse-or-recompute) IS the mechanism 'KV-cache RESUME' "
    "claims a speedup from, so it belongs inside the timed window rather "
    "than being excluded from it.\n"
    "EXCLUDED from every trial in both arms, identically: process spawn and "
    "one-time model-weight loading (bench.util.wait_for_http_ready's "
    "server_start_s), and the one-time KV-cache buffer allocation done once "
    "at engine construction (InferenceEngine.__init__'s model.make_cache "
    "call). This harness starts exactly ONE trailbrake server process "
    "before any timed trial and never restarts it mid-ABBA-sequence, so "
    "these one-time costs are paid once, outside every trial, for both arms "
    "alike -- they are recorded separately (see the real run's "
    "'server.server_start_s') rather than folded into any trial's TTFT.\n"
    "Answering the four questions this string exists to answer, directly: "
    "process start? EXCLUDED (paid once, before the ABBA loop starts). "
    "model load? EXCLUDED (same reason). KV load? the one-time cache BUFFER "
    "allocation is excluded (same reason); the per-request cache "
    "LOOKUP-and-reuse-or-recompute is INCLUDED (see above -- that decision "
    "is exactly the effect under test). first-token compute? INCLUDED -- it "
    "is, definitionally, the end of the timed interval.\n"
    "Deliberate departure from bench/run_campaign1.py's own cold-block "
    "convention (a fresh server process per cold rep, so 'cold' there also "
    "bundles a from-scratch process/model load into a SEPARATE, "
    "not-TTFT, server_start_s bucket): holding the process and the loaded "
    "model constant across BOTH arms here removes 'fresh vs warm process' "
    "as a possible confound entirely, isolating exactly the KV-cache "
    "hit-vs-miss effect that 'KV-cache RESUME' is a claim about."
)


@dataclass(frozen=True, slots=True)
class ScheduledTrial:
    index: int  # position in the full schedule (0-based, execution order)
    block_index: int  # which ABBA block this trial belongs to (0-based)
    position_in_block: int  # 0..3 within its block
    arm: str  # "cold" | "resume"


def build_abba_schedule(n_per_arm: int, *, seed: int) -> list[ScheduledTrial]:
    """Counterbalanced ABBA schedule: ceil(n_per_arm / 2) blocks of 4 trials
    each, every block independently randomized as either
    [cold, resume, resume, cold] or [resume, cold, cold, resume] (a fair
    coin flip per block via `random.Random(seed).choice`, not a fixed
    alternation) -- classic ABBA counterbalancing, which cancels a linear
    drift confound (thermal throttling, background load ramping up over a
    long session) between the two arms regardless of which arm happens to
    lead a given block. Every block contributes exactly 2 cold + 2 resume
    trials, so the two arms are always exactly balanced in count
    (`arm_counts` below), never approximately.

    `n_per_arm` is a FLOOR, not an exact count: since each block contributes
    2 trials per arm, the actual per-arm count is `2 * ceil(n_per_arm / 2)`,
    i.e. `n_per_arm` itself if even, `n_per_arm + 1` if odd -- an odd
    request is rounded UP to complete its last block rather than truncated
    (truncating would break that block's own ABBA counterbalancing).
    Callers that need the exact actual count should use `arm_counts` on the
    returned schedule rather than assuming it equals the input.

    Deterministic given the same `seed` (same seed -> byte-identical
    schedule, `--self-test` checks this directly) -- matching this repo's
    established "seeded so a re-run reproduces the same result" convention
    (bench/run_campaign1.py's `block_order`, bench/analysis.py's
    `bootstrap_ci`).
    """
    if n_per_arm < 1:
        raise ValueError(f"n_per_arm must be >= 1, got {n_per_arm}")
    num_blocks = -(-n_per_arm // 2)  # ceil division, stdlib-only
    rng = random.Random(seed)
    schedule: list[ScheduledTrial] = []
    for block_index in range(num_blocks):
        lead = rng.choice(ARMS)
        other = RESUME if lead == COLD else COLD
        for position_in_block, arm in enumerate((lead, other, other, lead)):
            schedule.append(ScheduledTrial(len(schedule), block_index, position_in_block, arm))
    return schedule


def arm_counts(schedule: list[ScheduledTrial]) -> dict[str, int]:
    counts = {arm: 0 for arm in ARMS}
    for trial in schedule:
        counts[trial.arm] += 1
    return counts


def setup_for_arm(arm: str, *, target_prompt: str) -> tuple[str, str]:
    """Pure decision, no I/O: which untimed setup request (prompt, role)
    this arm needs immediately before its timed request. Split out of
    `run_real_trial` specifically so --self-test can verify this
    cache-forcing logic (flush vs prime; that resume's setup prompt really
    is byte-identical to the target while cold's is guaranteed different)
    with no HTTP/model/GPU dependency at all.

    - "cold": flush with FLUSH_PROMPT_TEXT (guaranteed != target_prompt) so
      the next (timed) request for target_prompt is a cache MISS.
    - "resume": prime with target_prompt itself so the next (timed) request
      for target_prompt is a cache HIT.
    """
    if arm == COLD:
        return FLUSH_PROMPT_TEXT, "flush"
    if arm == RESUME:
        return target_prompt, "prime"
    raise ValueError(f"unknown arm {arm!r}, expected one of {ARMS}")


def _send(adapter, instance, checkpoint, *, prompt: str, max_tokens: int):
    """One streamed request against an already-running server instance --
    thin wrapper reusing `adapter.build_request_payload` and
    `bench.util.post_stream_completion` exactly as bench/run_campaign1.py's
    own `send_timed_request` does, minus that function's token-array
    fallback dance (trailbrake's `accepts_token_array_prompt()` is always
    False, so this harness -- trailbrake-only by construction -- never needs it)."""
    payload = adapter.build_request_payload(
        model_field=instance.model_field,
        prompt_field=prompt,
        max_tokens=max_tokens,
        eos_token_id=checkpoint.eos_token_id,
    )
    result = util.post_stream_completion(
        instance.base_url, adapter.completions_path(), payload, headers=adapter.request_headers()
    )
    return result, payload


def run_real_trial(
    adapter,
    instance,
    checkpoint,
    *,
    target_prompt: str,
    arm: str,
    timed_max_tokens: int,
    setup_max_tokens: int,
) -> dict:
    """One ABBA trial against an already-running, already-warm trailbrake
    server (mode='cached', i.e. prompt-cache ENABLED -- a disabled cache has
    no RESUME to measure; see run_kv_resume.py's real-run path). `adapter`
    is a `bench.contenders.trailbrake.TrailbrakeAdapter`; `instance` is the
    `ServerInstance` its own `.start()` returned; `checkpoint` is a
    `bench.contenders.CheckpointRef`.

    Exactly one untimed setup request runs first (`setup_for_arm` decides
    which), then exactly one timed request against the IDENTICAL
    `target_prompt` in both arms -- the same prompt is what's timed
    regardless of arm; only the untimed step before it differs. Both setup
    requests use `setup_max_tokens` (must be >= 1: `InferenceEngine.
    stream_generate` returns before ever calling `_prefill` when
    max_tokens==0, per engine.py, which would leave cache state completely
    unchanged instead of flushing or priming it -- a max_tokens=0 setup
    request would silently do nothing). `post_stream_completion` always
    reads its stream through to `[DONE]`, so by the time a setup request's
    result is back, trailbrake's `_cached_prompt_ids`/`_cached_prompt_logits` have
    already been updated by that request's own `_prefill` call -- there is
    no race between "setup completed" and "cache state updated."

    Returns a plain dict (not a dataclass -- this goes straight into the
    run's JSON output, and every field here is already JSON-safe):
    `{"ok": True, "setup_role", "ttft_seconds", "decode_seconds",
    "completion_tokens", "cache_hit_proof"}` on success, or
    `{"ok": False, "phase", "setup_role", "error"}` on any failure (an HTTP
    error status, or a request that streamed zero content tokens so
    `ttft_seconds` is unavailable) -- the caller decides whether to abort or
    continue past one bad trial.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}, expected one of {ARMS}")

    setup_prompt, setup_role = setup_for_arm(arm, target_prompt=target_prompt)

    setup_result, _ = _send(adapter, instance, checkpoint, prompt=setup_prompt, max_tokens=setup_max_tokens)
    if not setup_result.ok:
        return {
            "ok": False,
            "phase": "setup",
            "setup_role": setup_role,
            "error": f"HTTP {setup_result.status}: {setup_result.error}",
        }

    timed_result, _ = _send(adapter, instance, checkpoint, prompt=target_prompt, max_tokens=timed_max_tokens)
    if not timed_result.ok:
        return {
            "ok": False,
            "phase": "timed",
            "setup_role": setup_role,
            "error": f"HTTP {timed_result.status}: {timed_result.error}",
        }
    if timed_result.ttft_seconds is None:
        return {
            "ok": False,
            "phase": "timed",
            "setup_role": setup_role,
            "error": "timed request streamed zero content tokens -- ttft_seconds unavailable",
        }

    is_repeat = arm == RESUME  # semantically correct either way: resume's
    # timed request really is a repeat of its own immediately-prior (prime)
    # request; cold's timed request really is NOT a repeat of its
    # immediately-prior (flush, a different prompt) request.
    cache_proof = adapter.read_cache_hit_proof(instance, stream_result=timed_result, is_repeat=is_repeat)
    raw_hit = cache_proof.evidence.get("prompt_cache_hit") if isinstance(cache_proof.evidence, dict) else None

    return {
        "ok": True,
        "setup_role": setup_role,
        "ttft_seconds": timed_result.ttft_seconds,
        "decode_seconds": timed_result.decode_seconds,
        "completion_tokens": timed_result.completion_tokens,
        "cache_hit_proof": {
            "proved": cache_proof.proved,
            "source": cache_proof.source,
            "evidence": cache_proof.evidence,
            # Ground-truth check independent of `proved` (which is itself
            # `hit AND is_repeat` -- see TrailbrakeAdapter.read_cache_hit_proof):
            # did the server's OWN raw telemetry say what this arm predicts?
            # None when this trailbrake version doesn't expose the field at
            # all (pre-0.2.1) rather than a silent False.
            "matches_arm_expectation": (None if raw_hit is None else bool(raw_hit) == (arm == RESUME)),
        },
    }
