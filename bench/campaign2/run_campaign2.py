#!/usr/bin/env python3
"""Campaign 2 capability-frontier runner.

Implements the campaign-2 pre-registration (registered
BEFORE any data, commit 89e27ba) plus its "Harness implementation notes
(2026-07-19, pre-data)" amendment and the "checkpointed single-run protocol"
amendment that followed a the external reviewer ruling on this build's own
open question about replay warmth. QUESTION: at what task difficulty does
GLM-5.2 744B (iliria, its own OpenAI-compatible serve mode) beat
trailbrake's Qwen3-32B-4bit given EQUAL wall-clock budgets?

DEFAULT PROTOCOL -- "checkpointed" (--protocol checkpointed, the external reviewer-ruled
2026-07-19): the three budgets (1/5/15 minutes) are cutoffs of ONE trajectory,
and success is absorbing (a correct answer at t seconds is correct for every
budget >= t) -- so this runner sends exactly ONE budget-blind, up-to-15-
minute request per (engine, task), snapshotting the response at each
checkpoint boundary, and DERIVES the 1/5/15-minute outcome table from
timestamps (see `derive_budget_outcomes`). 2 engines x 24 tasks = 48 runs,
not 144 cells -- there is no replay, so there is no cache/session-warmth
confound to control for at all in this protocol.

LEGACY PROTOCOL -- "tiered" (--protocol tiered, this build's ORIGINAL
design): three independent budget-scoped replays per (engine, task). Kept
only as future multi-attempt-arm code (e.g. trailbrake self-review at larger
budgets needs distinct, budget-scoped attempts by construction) -- NOT used
for the primary single-shot capability measurement anymore. the external reviewer's validity
condition (c): a multi-attempt arm needs VALIDATED SYMMETRIC cache-clearing
across BOTH engines before it may run at all; this build has not
implemented or validated that for iliria, so `--protocol tiered` combined
with `--trailbrake-strategy self-review` and iliria is BLOCKED by a hard guard in
`main()`, not just a docstring warning.

Every task is scored by a fully-automated verifier (bench/campaign2/
scoring.py) -- no human or judge-model scoring anywhere in this harness.
Both engines receive identical instruction text rendered through their OWN
chat template (see the registration amendment's "chat vs completions"
note), greedy (temperature=0.0) throughout, and are NEVER told their
wall-clock budget (validity condition (a); audited at startup by
`audit_prompts_no_budget_mention`, a hard gate, not a suggestion).

Usage (planning/inspection only -- safe at any time, spawns nothing):
    python -m bench.campaign2.run_campaign2 --dry-run
    python -m bench.campaign2.run_campaign2 --dry-run --smoke
    python -m bench.campaign2.run_campaign2 --dry-run --protocol tiered

Usage (REAL EXECUTION -- starts a real engine server, loads a real
checkpoint, burns real wall-clock budget -- NOT run by the harness-authoring
pass that built this script; for the coordinator once the machine is free
and this has had a review pass):
    python -m bench.campaign2.run_campaign2
    python -m bench.campaign2.run_campaign2 --smoke   # one cheap task, one
        engine (trailbrake by default) -- plumbing proof only, still a real
        request against a real loaded checkpoint.

See the campaign notes for the full usage/design writeup and
the campaign-2 pre-registration's amendments for every
concretization this harness had to make beyond the registration text.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import scoring
from .engines import (
    DEFAULT_MODEL_PATHS,
    ENGINE_REGISTRY,
    ESTIMATED_TOKENS_PER_SECOND,
    SHARED_CONTEXT_WINDOW,
    EngineRef,
)
from .streaming import Checkpoint, stream_chat_until_budget, stream_chat_with_checkpoints
from .. import util
from ..run_campaign1 import JsonlWriter, checkpoint_sha256_manifest, resolve_checkpoint

DEFAULT_BUDGETS_MINUTES = [1, 5, 15]
DEFAULT_ENGINES = ["trailbrake", "iliria"]
DEFAULT_TB_STRATEGY = "single"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PROTOCOL = "checkpointed"
PROTOCOL_CHOICES = ["checkpointed", "tiered"]
# Conservative and wide on purpose: trailbrake's own 32B cold boot was
# estimated at 30-60s (the campaign notes); iliria's M5 Max boot time
# for a 359GB streamed-from-disk checkpoint has NOT been measured on this
# machine anywhere in the sibling engine repo's docs (the only "load time ~30s"
# figure found, docs/history.md, is the ORIGINAL WSL2 dev box -- 25GB RAM, a
# slower drive, explicitly superseded prose -- not cited here as an M5 Max
# estimate). Re-estimate from the first real boot, same discipline campaign
# 1's README used for its own 32B ladder estimate.
DEFAULT_SERVER_READY_TIMEOUT_S = 3600.0
MAX_SELF_REVIEW_ITERATIONS = 6
MIN_SELF_REVIEW_ITERATION_SECONDS = 5.0
MAX_TOKENS_SAFETY_HEADROOM = 2.0  # multiplier over the registration-cited tok/s estimate
MIN_MAX_TOKENS = 64
CONTEXT_SAFETY_MARGIN_TOKENS = 64
CHARS_PER_TOKEN_ESTIMATE = 4  # matches iliria's own openai_server.py _TRIM_CHARS_PER_TOKEN heuristic

REVIEW_PROMPT = (
    "Review your previous answer above for correctness. If you find an "
    "error, provide a corrected, complete final answer, still following the "
    "exact response format the task asked for. If your previous answer is "
    "already correct, simply restate the final answer in that same format."
)

WARMUP_PROMPT = "Reply with exactly one word: ready."

_TASKS_DIR = Path(__file__).resolve().parent / "tasks"
_RESULTS_DIR = Path(__file__).resolve().parent / "results"


# --------------------------------------------------------------------------
# Task loading + the budget/time-mention audit (the external reviewer validity condition (a):
# "the model must NEVER be told its budget")
# --------------------------------------------------------------------------


def load_tasks(tasks_dir: Path) -> list[dict]:
    manifest = json.loads((tasks_dir / "manifest.json").read_text(encoding="utf-8"))
    tasks = []
    for task_id in manifest["task_ids_in_order"]:
        task = json.loads((tasks_dir / f"{task_id}.json").read_text(encoding="utf-8"))
        tasks.append(task)
    return tasks


# Deliberately TARGETED at self-referential deadline language directed at the
# model, not a blanket ban on duration words -- several tasks' own content
# legitimately mentions durations as needle facts or business content to
# retrieve/verify (e.g. analysis-medium-02's needle answer IS "340 + 275
# engineering hours"; analysis-hard-03's needle IS "10 minutes"). A blunt
# word-ban would flag those as false positives and, if "fixed" by scrubbing
# the words, would break the tasks themselves. This instead looks for
# phrasing that would let the model infer or reference ITS OWN generation
# time/budget constraint -- checked once at authoring time (this comment)
# and confirmed clean by `python -m bench.campaign2.run_campaign2 --dry-run`
# (which calls this at every invocation, not just once).
_BUDGET_MENTION_PATTERNS = [
    re.compile(r"\byou (?:have|only have|are given|must (?:respond|answer|reply))\b[^.]{0,60}\b(minute|second|hour)s?\b", re.IGNORECASE),
    re.compile(r"\byour (?:time limit|time budget|deadline|allotted time|response time)\b", re.IGNORECASE),
    # Anchored on a verb directed AT THE MODEL ("answer/respond/reply within
    # N minutes") -- deliberately NOT a bare "within N minutes" ban, since
    # that phrasing also appears as legitimate third-party business content
    # in this build's own analysis-tier needle facts (e.g. "reaches the
    # on-call engineer via PagerDuty within 5 minutes of a trigger" is the
    # answer to c2-analysis-hard-03, not a statement about the model's own
    # deadline). Confirmed by running this audit against all 24 real tasks.
    re.compile(r"\b(?:you|your answer|your response)\b[^.]{0,40}\b(?:answer|respond|reply)\s+within\s+\d+\s*(?:minute|second|hour)s?\b", re.IGNORECASE),
    re.compile(r"\b(?:answer|respond|reply)\s+within\s+\d+\s*(?:minute|second|hour)s?\b", re.IGNORECASE),
    re.compile(r"\btime\s+(?:limit|budget|remaining)\b", re.IGNORECASE),
    re.compile(r"\bwall.clock\b", re.IGNORECASE),
    re.compile(r"\bdeadline\b", re.IGNORECASE),
]


def audit_prompts_no_budget_mention(tasks: list[dict]) -> list[str]:
    """Return a list of violation strings (empty = clean). Scans every
    task's full rendered prompt AND the shared strings this runner appends
    to every conversation (REVIEW_PROMPT, WARMUP_PROMPT) -- a real request
    always includes exactly one of these plus a task prompt, never anything
    else, so scanning these two surfaces is exhaustive."""
    violations = []
    surfaces = [("REVIEW_PROMPT", REVIEW_PROMPT), ("WARMUP_PROMPT", WARMUP_PROMPT)]
    surfaces += [(task["id"], task["prompt"]) for task in tasks]
    if any(task.get("system_prompt") for task in tasks):
        surfaces += [(f"{task['id']}.system_prompt", task["system_prompt"]) for task in tasks if task.get("system_prompt")]
    for label, text in surfaces:
        for pattern in _BUDGET_MENTION_PATTERNS:
            match = pattern.search(text)
            if match:
                violations.append(f"{label}: matched {pattern.pattern!r} at {match.group(0)!r}")
    return violations


# --------------------------------------------------------------------------
# Budget / context-ceiling sizing
# --------------------------------------------------------------------------


def estimate_prompt_tokens(text: str) -> int:
    """chars/4 heuristic -- approximate, not tokenizer-exact (deliberately;
    see the registration amendment for why an exact per-engine tokenizer
    count was not pursued: iliria has no standalone Python tokenizer
    artifact, and trailbrake/Qwen3's tokenizer would not describe iliria's
    prompt-token cost anyway). Matches iliria's own internal heuristic
    for the same problem (openai_server.py's _TRIM_CHARS_PER_TOKEN)."""
    return len(text) // CHARS_PER_TOKEN_ESTIMATE


def compute_max_tokens_safety_cap(engine_name: str, run_seconds: float, remaining_context_tokens: int) -> int:
    """A generous SAFETY CEILING on the request's max_tokens field, sized
    from the registration's own cited throughput so a server-side hard
    token cap almost never fires before the wall-clock deadline does -- the
    ACTUAL stopping mechanism is streaming.py's client-side deadline, never
    this number. Never exceeds the remaining context budget (prompt + this
    value must not blow the shared 40960-token serving ceiling -- see
    engines.SHARED_CONTEXT_WINDOW)."""
    est_tps = ESTIMATED_TOKENS_PER_SECOND[engine_name]
    generous = int(est_tps * run_seconds * MAX_TOKENS_SAFETY_HEADROOM)
    return max(MIN_MAX_TOKENS, min(generous, remaining_context_tokens))


def context_fit(task: dict, engine_ref: EngineRef, run_seconds: float) -> dict:
    prompt_tokens = estimate_prompt_tokens(task["prompt"])
    remaining = engine_ref.context_window - prompt_tokens - CONTEXT_SAFETY_MARGIN_TOKENS
    fits = remaining > 0
    max_tokens = compute_max_tokens_safety_cap(engine_ref.name, run_seconds, remaining) if fits else 0
    return {
        "estimated_prompt_tokens": prompt_tokens,
        "context_window": engine_ref.context_window,
        "remaining_after_margin": remaining,
        "fits": fits,
        "max_tokens_safety_cap": max_tokens,
    }


# --------------------------------------------------------------------------
# Energy proxy (registration: "energy proxy (pmset battery drain per run
# recorded)")
# --------------------------------------------------------------------------


def read_battery_snapshot() -> dict:
    raw = util._run_text(["pmset", "-g", "batt"])
    percent, charging, power_source = None, None, None
    if raw:
        match = re.search(r"(\d+)%", raw)
        if match:
            percent = int(match.group(1))
        lowered = raw.lower()
        if "charging" in lowered or "discharging" in lowered:
            charging = "charging" in lowered and "discharging" not in lowered
        source_match = re.search(r"Now drawing from '([^']+)'", raw)
        if source_match:
            power_source = source_match.group(1)
    return {"raw": raw, "percent": percent, "charging": charging, "power_source": power_source, "captured_at": util.now_iso()}


def battery_energy_proxy(before: dict, after: dict) -> dict:
    delta = None
    if before.get("percent") is not None and after.get("percent") is not None:
        delta = after["percent"] - before["percent"]
    return {
        "before": before,
        "after": after,
        "percent_delta": delta,
        "note": (
            "Coarse proxy only (whole battery percentage points, not wattage): on AC power "
            "with the OS reporting 'charging', a delta near 0 or positive is expected regardless "
            "of engine load and does NOT mean zero energy was drawn -- see `power_source`/`charging` "
            "above before interpreting this as a comparison signal."
        ),
    }


# --------------------------------------------------------------------------
# Messages / warm-up
# --------------------------------------------------------------------------


def build_initial_messages(task: dict) -> list[dict]:
    messages = []
    if task.get("system_prompt"):
        messages.append({"role": "system", "content": task["system_prompt"]})
    messages.append({"role": "user", "content": task["prompt"]})
    return messages


def _response_record(result) -> dict:
    return {
        "text": result.text,
        "text_length_chars": result.text_length_chars,
        "completion_tokens": result.completion_tokens,
        "raw_utf8_sha256": util.sha256_bytes(result.text.encode("utf-8")),
        "finish_reason": result.finish_reason,
        "truncated_by_budget": result.truncated_by_budget,
    }


def send_warmup_request(adapter, instance, *, max_tokens: int = 8, timeout_s: float = 120.0) -> dict:
    """Untimed, unscored priming request sent ONCE right after an engine's
    server becomes ready, before any real per-task run -- absorbs any
    one-time first-request warm-up cost (graph/kernel compilation, thread
    pool spin-up, etc.) so it never contaminates whichever TASK happens to
    run first (the external reviewer's "server warm-up" preregistration item). Mirrors
    bench/run_campaign1.py's own `role="priming"` convention. Not scored,
    not part of the outcome table -- written to records.jsonl as its own
    clearly-labeled status="warmup" record purely for audit."""
    messages = [{"role": "user", "content": WARMUP_PROMPT}]
    payload = adapter.build_chat_payload(model_field=instance.model_field, messages=messages, max_tokens=max_tokens, cache_slot=None)
    started_at = util.now_iso()
    t0 = time.monotonic()
    result = stream_chat_until_budget(
        instance.base_url, adapter.chat_completions_path(), payload,
        budget_seconds=timeout_s, headers=adapter.request_headers(),
    )
    return {
        "status": "warmup",
        "engine": adapter.name,
        "prompt": WARMUP_PROMPT,
        "ok": result.ok,
        "elapsed_seconds": time.monotonic() - t0,
        "ttft_seconds": result.ttft_seconds,
        "response_text": result.text,
        "error": result.error,
        "started_at": started_at,
        "ended_at": util.now_iso(),
    }


def _tail_log(instance, tail_bytes: int = 8000) -> str:
    try:
        data = instance.managed.log_path.read_bytes()
    except OSError:
        return ""
    return data[-tail_bytes:].decode("utf-8", errors="replace")


# ==========================================================================
# DEFAULT PROTOCOL: checkpointed (one trajectory, derived 1/5/15 outcomes)
# ==========================================================================


def derive_budget_outcomes(task: dict, checkpoints: list[Checkpoint], budgets_minutes: list[int]) -> dict[int, dict]:
    """the review ruling, 2026-07-19: "the three budgets are cutoffs of the same
    trajectory, and success is absorbing." Scores each DISTINCT checkpoint
    snapshot exactly once (natural completion means later checkpoints share
    an identical snapshot -- deduped here so an expensive unit_test verifier
    subprocess never reruns on text it already scored), finds the FIRST
    (smallest checkpoint_seconds) snapshot whose verifier passes, and
    applies the absorbing rule: every checkpoint at or after that point is
    SUCCESS with the SAME time_to_correct_seconds, regardless of what the
    raw text at a LATER checkpoint would independently score (recorded per-
    checkpoint under "verifier_at_this_checkpoint" for audit either way --
    this asymmetry between the raw per-checkpoint verdict and the derived,
    absorbing outcome is a deliberate modeling choice, not a bug; see the
    registration amendment).

    Verifier latency is excluded from time_to_correct_seconds by
    construction: `checkpoint.snapshot_at_seconds` is captured by
    streaming.py BEFORE this function (and the verifier inside it) ever
    runs -- the clock stops at generation of the answer, not at scoring."""
    ordered = sorted(checkpoints, key=lambda c: c.checkpoint_seconds)
    verified_cache: dict[str, "scoring.VerifierResult"] = {}
    per_checkpoint = []
    for cp in ordered:
        if cp.text not in verified_cache:
            verified_cache[cp.text] = scoring.score_response(task, cp.text)
        per_checkpoint.append((cp, verified_cache[cp.text]))

    first_success_at: float | None = None
    outcomes: dict[int, dict] = {}
    for cp, verifier in per_checkpoint:
        if verifier.passed and first_success_at is None:
            first_success_at = cp.snapshot_at_seconds
        budget_minutes = int(round(cp.checkpoint_seconds / 60.0))
        success = first_success_at is not None and first_success_at <= cp.checkpoint_seconds
        outcomes[budget_minutes] = {
            "budget_minutes": budget_minutes,
            "checkpoint_seconds": cp.checkpoint_seconds,
            "snapshot_at_seconds": cp.snapshot_at_seconds,
            "natural_completion": cp.natural_completion,
            "truncated": cp.truncated,
            "success": success,
            "time_to_correct_seconds": first_success_at if success else None,
            "verifier_at_this_checkpoint": verifier.to_dict(),
            "response_text_length_chars": len(cp.text),
            "response_completion_tokens": cp.completion_tokens,
        }
    assert set(outcomes) == set(budgets_minutes), (outcomes.keys(), budgets_minutes)
    return outcomes


def run_checkpointed_cell(
    *,
    adapter,
    instance,
    engine_ref: EngineRef,
    task: dict,
    checkpoint_seconds: list[float],
    run_id: str,
) -> dict:
    budgets_minutes = [int(round(s / 60.0)) for s in checkpoint_seconds]
    base = {
        "record_version": 1,
        "run_id": run_id,
        "campaign": "campaign-2-capability-frontier",
        "protocol": "checkpointed",
        "engine": engine_ref.name,
        "task": {
            "id": task["id"], "category": task["category"], "tier": task["tier"], "mode": task.get("mode"),
            "verifier_method": task["scoring"]["method"],
            "prompt_sha256": util.sha256_text(task["prompt"]), "prompt_length_chars": len(task["prompt"]),
        },
        "budgets_minutes": budgets_minutes,
        "started_at": util.now_iso(),
    }
    run_seconds_ceiling = max(checkpoint_seconds)
    fit = context_fit(task, engine_ref, run_seconds_ceiling)
    base["estimated_prompt_tokens"] = fit["estimated_prompt_tokens"]
    base["max_tokens_requested"] = fit["max_tokens_safety_cap"]
    if not fit["fits"]:
        return {
            **base, "status": "SKIP",
            "skip_reason": (
                f"estimated prompt tokens ({fit['estimated_prompt_tokens']}) leaves no room under the "
                f"{engine_ref.context_window}-token serving ceiling (margin={CONTEXT_SAFETY_MARGIN_TOKENS}); "
                "a checkpoint/deployment-ceiling limit shared by both engines on this machine, not an "
                "engine-specific failure -- see engines.SHARED_CONTEXT_WINDOW."
            ),
            "ended_at": util.now_iso(),
        }

    battery_before = read_battery_snapshot()
    memory_before = util.read_rss_bytes(instance.managed.pid)
    try:
        messages = build_initial_messages(task)
        payload = adapter.build_chat_payload(
            model_field=instance.model_field, messages=messages, max_tokens=fit["max_tokens_safety_cap"], cache_slot=None,
        )
        stream_result = stream_chat_with_checkpoints(
            instance.base_url, adapter.chat_completions_path(), payload,
            checkpoint_seconds=checkpoint_seconds, headers=adapter.request_headers(),
        )
    except Exception as error:  # noqa: BLE001 -- one run's failure (including a
        # crashed engine process mid-request) must record ERROR and let the
        # remaining tasks/engines continue, never abort a multi-hour
        # unattended campaign over one bad run.
        return {
            **base, "status": "ERROR", "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(), "ended_at": util.now_iso(),
        }

    battery_after = read_battery_snapshot()
    memory_after = util.read_rss_bytes(instance.managed.pid)
    energy_proxy = battery_energy_proxy(battery_before, battery_after)
    memory = {
        "os_rss_bytes_before": memory_before, "os_rss_bytes_after": memory_after,
        "os_rss_delta_bytes": (memory_after - memory_before) if memory_before is not None and memory_after is not None else None,
    }
    hard_failure = not stream_result.ok and not (stream_result.checkpoints and stream_result.checkpoints[-1].truncated)
    if hard_failure or not stream_result.checkpoints:
        return {
            **base, "status": "ERROR",
            "error": stream_result.error or "no checkpoints produced (engine failed before first response)",
            "energy_proxy": energy_proxy, "memory": memory, "ended_at": util.now_iso(),
        }

    outcomes = derive_budget_outcomes(task, stream_result.checkpoints, budgets_minutes)
    cache_evidence = adapter.read_cache_hit_evidence(instance, usage=stream_result.final_usage, log_tail=_tail_log(instance))

    return {
        **base,
        "status": "ok",
        "run_seconds_ceiling": run_seconds_ceiling,
        "finish_reason": stream_result.finish_reason,
        "checkpoints": [
            {
                "checkpoint_seconds": cp.checkpoint_seconds, "snapshot_at_seconds": cp.snapshot_at_seconds,
                "natural_completion": cp.natural_completion, "truncated": cp.truncated,
                "response_text_length_chars": len(cp.text), "response_completion_tokens": cp.completion_tokens,
                "raw_utf8_sha256": util.sha256_bytes(cp.text.encode("utf-8")), "response_text": cp.text,
            }
            for cp in sorted(stream_result.checkpoints, key=lambda c: c.checkpoint_seconds)
        ],
        "outcomes": outcomes,
        "cache_hit_evidence": cache_evidence,
        "memory": memory,
        "energy_proxy": energy_proxy,
        "ended_at": util.now_iso(),
    }


def build_checkpointed_cell_plan(tasks: list[dict], engine_names: list[str], engine_refs: dict[str, EngineRef],
                                  checkpoint_seconds: list[float]) -> list[dict]:
    run_seconds_ceiling = max(checkpoint_seconds)
    plan = []
    for engine_name in engine_names:
        engine_ref = engine_refs[engine_name]
        for task in tasks:
            fit = context_fit(task, engine_ref, run_seconds_ceiling)
            plan.append({
                "engine": engine_name, "task_id": task["id"], "category": task["category"], "tier": task["tier"],
                "run_seconds_ceiling": run_seconds_ceiling, **fit,
            })
    return plan


# ==========================================================================
# LEGACY PROTOCOL: tiered (independent budget-scoped replays). Multi-attempt
# arms (e.g. self-review at larger budgets) only -- see module docstring and
# the hard guard in main().
# ==========================================================================


def run_single_shot(adapter, instance, task: dict, *, budget_seconds: float, max_tokens: int, cache_slot: int | None) -> dict:
    messages = build_initial_messages(task)
    payload = adapter.build_chat_payload(
        model_field=instance.model_field, messages=messages, max_tokens=max_tokens, cache_slot=cache_slot,
    )
    result = stream_chat_until_budget(
        instance.base_url, adapter.chat_completions_path(), payload,
        budget_seconds=budget_seconds, headers=adapter.request_headers(),
    )
    if not result.ok and not result.truncated_by_budget:
        return {"ok": False, "result": result, "verifier": None, "iterations": None, "time_to_correct_seconds": None}
    verifier = scoring.score_response(task, result.text)
    time_to_correct = result.end_to_end_seconds if verifier.passed else None
    return {
        "ok": True, "result": result, "verifier": verifier, "iterations": None,
        "time_to_correct_seconds": time_to_correct,
    }


def run_self_review(adapter, instance, task: dict, *, budget_seconds: float, max_tokens: int, cache_slot: int | None) -> dict:
    """Multi-attempt-arm strategy: registered as an available trailbrake-only
    orchestration policy ("self-review iterations"), never used for iliria
    (which "generates straight until budget", full stop). Only reachable
    under --protocol tiered, and only past main()'s symmetric-cache-clearing
    guard (the external reviewer validity condition (c)). Each iteration is scored
    immediately; iteration stops EARLY the moment a response passes its
    verifier."""
    messages = build_initial_messages(task)
    start = time.monotonic()
    deadline = start + budget_seconds
    iterations: list[dict] = []
    time_to_correct: float | None = None
    last_result = None
    last_verifier = None

    for iteration_index in range(1, MAX_SELF_REVIEW_ITERATIONS + 1):
        remaining = deadline - time.monotonic()
        if remaining < MIN_SELF_REVIEW_ITERATION_SECONDS:
            break
        payload = adapter.build_chat_payload(
            model_field=instance.model_field, messages=messages, max_tokens=max_tokens, cache_slot=cache_slot,
        )
        result = stream_chat_until_budget(
            instance.base_url, adapter.chat_completions_path(), payload,
            budget_seconds=remaining, headers=adapter.request_headers(),
        )
        if not result.ok and not result.truncated_by_budget:
            iterations.append({"iteration": iteration_index, "ok": False, "error": result.error})
            return {
                "ok": bool(iterations and last_result is not None), "result": last_result,
                "verifier": last_verifier, "iterations": iterations, "time_to_correct_seconds": time_to_correct,
            }
        verifier = scoring.score_response(task, result.text)
        iterations.append({
            "iteration": iteration_index,
            "response": _response_record(result),
            "verifier": verifier.to_dict(),
            "elapsed_since_cell_start_seconds": time.monotonic() - start,
        })
        last_result, last_verifier = result, verifier
        if verifier.passed and time_to_correct is None:
            time_to_correct = time.monotonic() - start
            break  # correct: stop revising rather than spend the rest of the budget
        if result.truncated_by_budget or not result.ok:
            break  # budget ran out mid-iteration; nothing left to revise with
        messages = messages + [
            {"role": "assistant", "content": result.text},
            {"role": "user", "content": REVIEW_PROMPT},
        ]

    return {
        "ok": last_result is not None, "result": last_result, "verifier": last_verifier,
        "iterations": iterations, "time_to_correct_seconds": time_to_correct,
    }


def run_cell(
    *,
    adapter,
    instance,
    engine_ref: EngineRef,
    task: dict,
    budget_minutes: float,
    trailbrake_strategy: str,
    cache_slot: int | None,
    run_id: str,
) -> dict:
    base = {
        "record_version": 1,
        "run_id": run_id,
        "campaign": "campaign-2-capability-frontier",
        "protocol": "tiered",
        "engine": engine_ref.name,
        "task": {
            "id": task["id"], "category": task["category"], "tier": task["tier"], "mode": task.get("mode"),
            "verifier_method": task["scoring"]["method"],
            "prompt_sha256": util.sha256_text(task["prompt"]), "prompt_length_chars": len(task["prompt"]),
        },
        "budget_minutes": budget_minutes,
        "cache_slot": cache_slot,
        "started_at": util.now_iso(),
    }
    fit = context_fit(task, engine_ref, budget_minutes * 60.0)
    base["estimated_prompt_tokens"] = fit["estimated_prompt_tokens"]
    base["max_tokens_requested"] = fit["max_tokens_safety_cap"]
    if not fit["fits"]:
        return {
            **base, "status": "SKIP",
            "skip_reason": (
                f"estimated prompt tokens ({fit['estimated_prompt_tokens']}) leaves no room under the "
                f"{engine_ref.context_window}-token serving ceiling (margin={CONTEXT_SAFETY_MARGIN_TOKENS}); "
                "a checkpoint/deployment-ceiling limit shared by both engines on this machine, not an "
                "engine-specific failure -- see engines.SHARED_CONTEXT_WINDOW."
            ),
            "ended_at": util.now_iso(),
        }

    strategy = trailbrake_strategy if engine_ref.name == "trailbrake" else "single"
    battery_before = read_battery_snapshot()
    memory_before = util.read_rss_bytes(instance.managed.pid)
    try:
        runner = run_self_review if strategy == "self-review" else run_single_shot
        outcome = runner(
            adapter, instance, task,
            budget_seconds=budget_minutes * 60.0, max_tokens=fit["max_tokens_safety_cap"], cache_slot=cache_slot,
        )
    except Exception as error:  # noqa: BLE001 -- one cell's failure (including a
        # crashed engine process mid-request) must record ERROR and let the
        # remaining cells/tasks/engines continue, never abort a multi-hour
        # unattended campaign over one bad cell.
        return {
            **base, "status": "ERROR", "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(), "ended_at": util.now_iso(),
        }

    battery_after = read_battery_snapshot()
    memory_after = util.read_rss_bytes(instance.managed.pid)
    energy_proxy = battery_energy_proxy(battery_before, battery_after)
    memory = {
        "os_rss_bytes_before": memory_before, "os_rss_bytes_after": memory_after,
        "os_rss_delta_bytes": (memory_after - memory_before) if memory_before is not None and memory_after is not None else None,
    }

    if not outcome["ok"] or outcome["result"] is None:
        result = outcome.get("result")
        return {
            **base, "status": "ERROR",
            "error": (result.error if result is not None else "no result produced (engine failed before first response)"),
            "orchestration": {"strategy": strategy, "iterations": outcome.get("iterations")},
            "energy_proxy": energy_proxy, "memory": memory, "ended_at": util.now_iso(),
        }

    result, verifier = outcome["result"], outcome["verifier"]
    response = _response_record(result)
    verifier_dict = verifier.to_dict()
    verifier_dict["time_to_correct_seconds"] = outcome["time_to_correct_seconds"]
    cache_evidence = adapter.read_cache_hit_evidence(instance, usage=result.usage, log_tail=_tail_log(instance))

    return {
        **base,
        "status": "ok",
        "orchestration": {
            "strategy": strategy,
            "iteration_count": len(outcome["iterations"]) if outcome["iterations"] else 1,
            "iterations": outcome["iterations"],
        },
        "timing": {
            "budget_seconds": budget_minutes * 60.0,
            "ttft_seconds": result.ttft_seconds,
            "decode_seconds": result.decode_seconds,
            "end_to_end_seconds": result.end_to_end_seconds,
        },
        "response": response,
        "verifier": verifier_dict,
        "cache_hit_evidence": cache_evidence,
        "memory": memory,
        "energy_proxy": energy_proxy,
        "ended_at": util.now_iso(),
    }


def build_cell_plan(tasks: list[dict], budgets: list[int], engine_names: list[str], engine_refs: dict[str, EngineRef]) -> list[dict]:
    plan = []
    for engine_name in engine_names:
        engine_ref = engine_refs[engine_name]
        for task in tasks:
            for budget_minutes in budgets:
                fit = context_fit(task, engine_ref, budget_minutes * 60.0)
                plan.append({
                    "engine": engine_name, "task_id": task["id"], "category": task["category"], "tier": task["tier"],
                    "budget_minutes": budget_minutes, **fit,
                })
    return plan


# --------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------


def check_iliria_wired_memory_preflight() -> dict:
    """Read-only preflight (no server/model touched): iliria's own launcher
    (c/run-m5max-serve.sh) does `sudo sysctl iogpu.wired_limit_mb=...` if the
    CURRENT value is below its configured default (122000), and this
    harness's subprocess convention (stdin redirected to /dev/null) means a
    real password prompt would fail fast rather than hang -- but if it DOES
    need a password and none is cached, the server launch fails outright.
    Surfaced here so a --dry-run run catches this before a real attempt."""
    current = util._run_text(["sysctl", "-n", "iogpu.wired_limit_mb"])
    try:
        current_mb = int(current) if current else None
    except ValueError:
        current_mb = None
    required_mb = 122000  # run-m5max-serve.sh's own default (ILI_WIRED_MB)
    passwordless_sudo = subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=5).returncode == 0
    would_need_sudo = current_mb is not None and current_mb < required_mb
    return {
        "current_iogpu_wired_limit_mb": current_mb,
        "launcher_default_required_mb": required_mb,
        "would_trigger_sudo_sysctl": would_need_sudo,
        "passwordless_sudo_available": passwordless_sudo,
        "risk": (
            "none: current wired limit already meets the launcher's default requirement"
            if not would_need_sudo else
            ("LOW: sudo would be invoked but a cached/passwordless credential is available"
             if passwordless_sudo else
             "HIGH: sudo would be invoked, no cached credential is available, and this harness "
             "runs subprocesses with stdin=/dev/null -- the server launch would fail rather than "
             "prompt. Run `sudo -v` immediately before executing, or set ILI_WIRED_MB at or below "
             f"{current_mb if current_mb is not None else 'the current value'} to skip this branch."
             )
        ),
    }


# --------------------------------------------------------------------------
# Dry-run reporting
# --------------------------------------------------------------------------


def _tasks_summary(tasks: list[dict]) -> dict:
    def _tally(field: str) -> dict:
        totals: dict[str, int] = {}
        for task in tasks:
            key = task["scoring"]["method"] if field == "verifier_method" else task[field]
            totals[key] = totals.get(key, 0) + 1
        return totals

    task_manifest = json.loads((_TASKS_DIR / "manifest.json").read_text(encoding="utf-8"))
    return {
        "total": len(tasks),
        "tier_totals": _tally("tier"),
        "category_totals": _tally("category"),
        "verifier_method_totals": _tally("verifier_method"),
        "ids": [t["id"] for t in tasks],
        "full_registered_task_set_for_reference": {
            "total": task_manifest["total_tasks"], "tier_totals": task_manifest["tier_totals"],
            "category_totals": task_manifest["category_totals"],
            "verifier_method_totals": task_manifest["verifier_method_totals"],
            "note": "the full 24-task registered set, regardless of --smoke filtering above",
        },
    }


def _engines_report(engine_names: list[str], engine_refs: dict[str, EngineRef], model_paths: dict[str, Path]) -> dict:
    adapters = {name: ENGINE_REGISTRY[name]() for name in engine_names}
    report = {}
    for name in engine_names:
        report[name] = {
            "model_path": str(model_paths[name]),
            "model_path_exists": model_paths[name].exists(),
            "context_window": engine_refs[name].context_window,
            "estimated_tokens_per_second_cited_by_registration": ESTIMATED_TOKENS_PER_SECOND[name],
            "version_info": adapters[name].version_info(),
        }
    return report


def build_dry_run_report(*, protocol: str, run_id: str, tasks: list[dict], budgets: list[int], engine_names: list[str],
                          engine_refs: dict[str, EngineRef], trailbrake_strategy: str, model_paths: dict[str, Path],
                          prompt_audit_violations: list[str]) -> dict:
    common = {
        "run_id": run_id,
        "campaign": "campaign-2-capability-frontier",
        "protocol": protocol,
        "dry_run": True,
        "note": "planning output only -- no process spawned, no HTTP request made, no model loaded",
        "prompt_budget_mention_audit": {
            "violations": prompt_audit_violations,
            "clean": not prompt_audit_violations,
            "note": "the external reviewer validity condition (a): the model must never be told its budget. "
                    "Targeted at self-referential deadline language, not a blanket duration-word ban "
                    "-- see audit_prompts_no_budget_mention's docstring for why (several tasks "
                    "legitimately mention durations as needle facts to retrieve, e.g. '340 engineering "
                    "hours', '10 minutes').",
        },
        "engines": _engines_report(engine_names, engine_refs, model_paths),
        "trailbrake_strategy": trailbrake_strategy,
        "budgets_minutes": budgets,
        "tasks_summary": _tasks_summary(tasks),
        "iliria_wired_memory_preflight": check_iliria_wired_memory_preflight() if "iliria" in engine_names else None,
    }

    if protocol == "tiered":
        cell_plan = build_cell_plan(tasks, budgets, engine_names, engine_refs)
        skipped = [c for c in cell_plan if not c["fits"]]
        worst_case_seconds_per_engine = {name: sum(b * 60 for _t in tasks for b in budgets) for name in engine_names}
        worst_case_total = sum(worst_case_seconds_per_engine.values())
        return {
            **common,
            "cell_count": len(cell_plan),
            "cells_that_would_skip_on_context_ceiling": skipped,
            "cell_plan": cell_plan,
            "estimated_wall_clock": {
                "worst_case_seconds_per_engine": worst_case_seconds_per_engine,
                "worst_case_seconds_total": worst_case_total,
                "worst_case_human_total": f"{worst_case_total / 3600:.1f}h",
                "worst_case_assumption": "every cell consumes its FULL budget with no early completion",
                "registration_cited_expected": (
                    "~2.5h engine-time each side (many runs end early at 1-min budgets) -- "
                    "the campaign-2 pre-registration's own cost line"
                ),
            },
            "multi_attempt_arm_note": (
                "LEGACY protocol -- multi-attempt arms only (e.g. trailbrake self-review at larger "
                "budgets) per the review ruling of 2026-07-19. main() hard-blocks "
                "--trailbrake-strategy self-review combined with iliria unless "
                "--acknowledge-unvalidated-multi-attempt-arm is passed, since symmetric cache-clearing "
                "across both engines has not been implemented or validated."
            ),
        }

    # protocol == "checkpointed" (default)
    checkpoint_seconds = [b * 60.0 for b in budgets]
    cell_plan = build_checkpointed_cell_plan(tasks, engine_names, engine_refs, checkpoint_seconds)
    skipped = [c for c in cell_plan if not c["fits"]]
    run_seconds_ceiling = max(checkpoint_seconds)
    worst_case_seconds_per_engine = {name: len(tasks) * run_seconds_ceiling for name in engine_names}
    worst_case_total = sum(worst_case_seconds_per_engine.values())
    return {
        **common,
        "run_count": len(cell_plan),
        "runs_that_would_skip_on_context_ceiling": skipped,
        "run_plan": cell_plan,
        "checkpoint_seconds": checkpoint_seconds,
        "estimand": (
            "Nested time-to-correct: a larger budget is the SAME trajectory extended, and success is "
            "absorbing -- a task solved at t seconds scores success for every budget >= t, with the "
            "SAME time_to_correct_seconds=t. There is no independent replay per budget, so there is no "
            "cache/session-warmth confound to control for in this protocol (the review ruling, 2026-07-19)."
        ),
        "estimated_wall_clock": {
            "worst_case_seconds_per_engine": worst_case_seconds_per_engine,
            "worst_case_seconds_total": worst_case_total,
            "worst_case_human_total": f"{worst_case_total / 3600:.1f}h",
            "worst_case_assumption": (
                f"every one of {len(tasks)} tasks x {len(engine_names)} engines runs the FULL "
                f"{run_seconds_ceiling:.0f}s ({run_seconds_ceiling / 60:.0f}-minute) trajectory with no "
                "natural completion before the final checkpoint"
            ),
            "expected_much_less": (
                "single-shot generations on these task sizes/difficulties are expected to reach a "
                "natural finish_reason='stop' well before 900s in the common case (the ruling's own "
                "framing: 'many runs end early'); this build has no empirical data yet to quantify how "
                "much less, since nothing has been executed -- report the first real run's actual "
                "natural-completion times rather than assuming a number here."
            ),
            "boot_time_not_included_above": (
                "trailbrake ~30-60s per the campaign notes' campaign-1 estimate; iliria's M5 Max "
                "boot time for this 359GB streamed-from-disk checkpoint is UNMEASURED in this pass -- do "
                "NOT assume the superseded ~30s WSL2-dev-box figure in docs/history.md applies here. "
                "Server boot (plus one untimed warm-up request) happens ONCE per engine for the whole "
                "campaign, so it is a small additive constant, not per-run."
            ),
        },
    }


# --------------------------------------------------------------------------
# Manifest (real-run path)
# --------------------------------------------------------------------------


def build_manifest(*, protocol: str, run_id: str, run_kind: str, tasks: list[dict], budgets: list[int],
                    engine_names: list[str], engine_refs: dict[str, EngineRef], trailbrake_strategy: str, adapters: dict,
                    model_paths: dict[str, Path], full_checkpoint_hash: bool) -> dict:
    checkpoints = {}
    if "trailbrake" in engine_names:
        trailbrake_ref = resolve_checkpoint(model_paths["trailbrake"])
        checkpoints["trailbrake"] = {
            "repo_id": trailbrake_ref.repo_id, "snapshot_dir": str(trailbrake_ref.snapshot_dir),
            "max_position_embeddings": trailbrake_ref.max_position_embeddings,
            "hashes": checkpoint_sha256_manifest(trailbrake_ref),
        }
    if "iliria" in engine_names:
        checkpoints["iliria"] = iliria_checkpoint_manifest(model_paths["iliria"], full_hash=full_checkpoint_hash)

    notes = [
        "max_tokens sent per request is a generous SAFETY CAP derived from the registration's own "
        "cited tok/s estimates (engines.ESTIMATED_TOKENS_PER_SECOND), never the actual stopping "
        "mechanism -- the wall-clock deadline in streaming.py is what actually stops generation; "
        "see each record's checkpoints/timing for truncated_by_budget / .truncated.",
        "Prompt token counts are a chars/4 ESTIMATE (estimate_prompt_tokens), not a per-engine "
        "tokenizer-exact count -- see the registration amendment for why an exact count was not "
        "pursued for both engines.",
        "One untimed warm-up request is sent per engine immediately after its server becomes ready, "
        "before any real per-task run (status='warmup' records in records.jsonl) -- absorbs one-time "
        "first-request cost so it never contaminates whichever task happens to run first.",
    ]
    if protocol == "checkpointed":
        notes.insert(0, (
            "CHECKPOINTED PROTOCOL (default, the review ruling 2026-07-19): ONE budget-blind trajectory per "
            "(engine, task), up to the largest budget; 1/5/15-minute outcomes are CHECKPOINTS on that "
            "single stream, derived via 'success is absorbing', not independent replays. This is why "
            "there is no cache/session-warmth confound and no cache_slot forcing in this protocol."
        ))
    else:
        notes.insert(0, (
            "TIERED PROTOCOL (legacy, multi-attempt arms only): three independent budget-scoped "
            "replays per (engine, task) against a server left alive for the whole campaign; both "
            "engines default to keeping their own prompt/KV cache on across a task's replays, "
            "recorded via cache_hit_evidence per record but NOT validated as symmetric across "
            "engines -- main() blocks --trailbrake-strategy self-review combined with iliria for exactly "
            "this reason unless explicitly acknowledged."
        ))

    return {
        "run_id": run_id, "campaign": "campaign-2-capability-frontier", "protocol": protocol, "run_kind": run_kind,
        "started_at": util.now_iso(), "budgets_minutes": budgets, "trailbrake_strategy": trailbrake_strategy,
        "host_platform": {"machine": platform.machine(), "macos_version": platform.mac_ver()[0], "python": sys.version},
        "environment_at_start": util.capture_environment(),
        "battery_at_start": read_battery_snapshot(),
        "iliria_wired_memory_preflight": check_iliria_wired_memory_preflight() if "iliria" in engine_names else None,
        "prompt_budget_mention_audit": audit_prompts_no_budget_mention(tasks),
        "engines": {
            name: {**adapters[name].version_info(), "context_window": engine_refs[name].context_window,
                   "estimated_tokens_per_second_cited_by_registration": ESTIMATED_TOKENS_PER_SECOND[name]}
            for name in engine_names
        },
        "checkpoints": checkpoints,
        "tasks_manifest": json.loads((_TASKS_DIR / "manifest.json").read_text(encoding="utf-8")),
        "notes": notes,
    }


def iliria_checkpoint_manifest(model_path: Path, *, full_hash: bool) -> dict:
    info: dict = {"model_path": str(model_path)}
    config_path = model_path / "config.json"
    if config_path.is_file():
        info["config_sha256"] = util.sha256_file(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        info["model_type"] = config.get("model_type")
        info["max_position_embeddings_native"] = config.get("max_position_embeddings")
    shard_info = []
    total_bytes = 0
    for shard in sorted(model_path.glob("out-*.safetensors")):
        stat = shard.stat()
        entry = {"name": shard.name, "size_bytes": stat.st_size, "mtime": stat.st_mtime}
        if full_hash:
            entry["sha256"] = util.sha256_file(shard)
        shard_info.append(entry)
        total_bytes += stat.st_size
    info["shards"] = shard_info
    info["shard_count"] = len(shard_info)
    info["total_shard_bytes"] = total_bytes
    info["full_hash_computed"] = full_hash
    if not full_hash:
        info["note"] = (
            f"Full sha256 over all {len(shard_info)} shards (~{total_bytes / 1e9:.0f} GB total) was "
            "skipped by default -- filename+size+mtime only. This is an intentional asymmetry with "
            "trailbrake's checkpoint (always fully hashed, ~34 GB, matching campaign 1's own "
            "unconditional convention): iliria's checkpoint is roughly 10x larger, and full-shard "
            "hashing here would add many minutes to every run's manifest step for comparatively "
            "little provenance value beyond size+mtime. Pass --full-checkpoint-hash to opt in."
        )
    return info


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the planned run/cell matrix and exit; spawns nothing")
    parser.add_argument("--smoke", action="store_true", help="one cheap task, one engine (plumbing proof)")
    parser.add_argument("--smoke-task", default="c2-math-easy-01", help="task id used by --smoke")
    parser.add_argument("--smoke-engine", default="trailbrake", choices=sorted(ENGINE_REGISTRY))
    parser.add_argument("--protocol", default=DEFAULT_PROTOCOL, choices=PROTOCOL_CHOICES,
                         help="checkpointed (default, the external reviewer-ruled 2026-07-19): one budget-blind trajectory "
                              "per (engine, task), 1/5/15-min outcomes derived from checkpoints. tiered "
                              "(legacy): independent budget-scoped replays, multi-attempt arms only.")
    parser.add_argument("--tasks-dir", type=Path, default=_TASKS_DIR)
    parser.add_argument("--results-dir", type=Path, default=_RESULTS_DIR)
    parser.add_argument("--engines", default=",".join(DEFAULT_ENGINES), help="comma-separated: " + ",".join(ENGINE_REGISTRY))
    parser.add_argument("--budgets", default=",".join(str(b) for b in DEFAULT_BUDGETS_MINUTES), help="comma-separated minutes")
    parser.add_argument("--trailbrake-checkpoint", type=Path, default=None)
    parser.add_argument("--iliria-model", type=Path, default=None)
    parser.add_argument("--trailbrake-strategy", default=DEFAULT_TB_STRATEGY, choices=["single", "self-review"])
    parser.add_argument("--acknowledge-unvalidated-multi-attempt-arm", action="store_true",
                         help="required to combine --protocol tiered + --trailbrake-strategy self-review + "
                              "iliria: the external reviewer validity condition (c) requires validated SYMMETRIC "
                              "cache-clearing across both engines before a multi-attempt arm may run; "
                              "this build has not implemented or validated that for iliria. Only pass "
                              "this if you have validated equivalent clearing out-of-band.")
    parser.add_argument("--iliria-kv-slots", type=int, default=2)
    parser.add_argument("--iliria-ngen", type=int, default=4096)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--server-ready-timeout", type=float, default=DEFAULT_SERVER_READY_TIMEOUT_S)
    parser.add_argument("--full-checkpoint-hash", action="store_true",
                         help="hash every byte of iliria's ~359GB checkpoint in the manifest (slow); "
                              "off by default, see iliria_checkpoint_manifest")
    parser.add_argument("--run-id", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    engine_names = args.engines.split(",")
    unknown = set(engine_names) - set(ENGINE_REGISTRY)
    if unknown:
        parser.error(f"unknown engines: {sorted(unknown)}; choices are {sorted(ENGINE_REGISTRY)}")
    budgets = [int(x) for x in args.budgets.split(",")]

    # ---- the external reviewer validity condition (b): the checkpointed protocol requires
    # ONE identical strategy for the whole trajectory; self-review is a
    # separate, not-yet-implemented multi-attempt arm. ----
    if args.protocol == "checkpointed" and args.trailbrake_strategy == "self-review":
        parser.error(
            "the review ruling (2026-07-19), validity condition (b): the checkpointed protocol requires a "
            "SINGLE identical strategy across the whole trajectory. --trailbrake-strategy self-review is a "
            "separate, not-yet-implemented multi-attempt arm requiring its own registration and "
            "validated symmetric cache-clearing. Use --protocol tiered for self-review, or drop "
            "--trailbrake-strategy self-review."
        )
    # ---- the external reviewer validity condition (c): a multi-attempt arm needs validated
    # SYMMETRIC cache-clearing across BOTH engines; not implemented here. ----
    if (
        args.protocol == "tiered" and "iliria" in engine_names and args.trailbrake_strategy == "self-review"
        and not args.acknowledge_unvalidated_multi_attempt_arm
    ):
        parser.error(
            "the review ruling (2026-07-19), validity condition (c): 'never clear only one engine -- if "
            "equivalent clearing is unavailable for iliria, the multi-attempt arm doesn't run.' This "
            "build has not implemented or validated symmetric cache-clearing for iliria, so "
            "--protocol tiered + --trailbrake-strategy self-review + iliria is blocked by default. Pass "
            "--acknowledge-unvalidated-multi-attempt-arm only if you have validated equivalent "
            "clearing out-of-band; otherwise drop --trailbrake-strategy self-review or --engines iliria."
        )

    tasks = load_tasks(args.tasks_dir)
    run_kind = "full"
    if args.smoke:
        matching = [t for t in tasks if t["id"] == args.smoke_task]
        if not matching:
            parser.error(f"--smoke-task {args.smoke_task!r} not found under {args.tasks_dir}")
        tasks = matching
        budgets = [1] if args.protocol == "tiered" else budgets  # checkpointed --smoke still runs the full ceiling; 1-min is just the smallest reported checkpoint
        engine_names = [args.smoke_engine]
        run_kind = "smoke"

    # ---- the external reviewer validity condition (a): the model must NEVER be told its
    # budget. Hard gate -- refuses to proceed (dry-run or real) if violated. ----
    violations = audit_prompts_no_budget_mention(tasks)
    if violations:
        parser.error(
            "prompt_budget_mention audit FAILED (the external reviewer validity condition (a): the model must never "
            "be told its budget) -- refusing to proceed:\n  " + "\n  ".join(violations)
        )

    model_paths = {
        "trailbrake": args.trailbrake_checkpoint or DEFAULT_MODEL_PATHS["trailbrake"],
        "iliria": args.iliria_model or DEFAULT_MODEL_PATHS["iliria"],
    }
    engine_refs = {
        name: EngineRef(
            name=name, model_path=model_paths[name], context_window=SHARED_CONTEXT_WINDOW,
            est_tokens_per_second=ESTIMATED_TOKENS_PER_SECOND[name],
        )
        for name in engine_names
    }
    run_id = args.run_id or f"{run_kind}-{args.protocol}-{time.strftime('%Y%m%d-%H%M%S')}"

    if args.dry_run:
        report = build_dry_run_report(
            protocol=args.protocol, run_id=run_id, tasks=tasks, budgets=budgets, engine_names=engine_names,
            engine_refs=engine_refs, trailbrake_strategy=args.trailbrake_strategy, model_paths=model_paths,
            prompt_audit_violations=violations,
        )
        print(json.dumps(report, indent=2, default=str))
        return 0

    # ---- Real execution path: NOT invoked by the harness-authoring pass
    # that built this script. Starts a real engine server, loads a real
    # checkpoint, sends real HTTP requests, burns real wall-clock budget. ----
    run_dir = args.results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = JsonlWriter(run_dir / "records.jsonl")

    adapters = {name: ENGINE_REGISTRY[name]() for name in engine_names}
    if "iliria" in adapters:
        adapters["iliria"] = ENGINE_REGISTRY["iliria"](kv_slots=args.iliria_kv_slots, ngen=args.iliria_ngen)

    manifest = build_manifest(
        protocol=args.protocol, run_id=run_id, run_kind=run_kind, tasks=tasks, budgets=budgets,
        engine_names=engine_names, engine_refs=engine_refs, trailbrake_strategy=args.trailbrake_strategy, adapters=adapters,
        model_paths=model_paths, full_checkpoint_hash=args.full_checkpoint_hash,
    )
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")

    checkpoint_seconds = [b * 60.0 for b in budgets]
    totals = {"ok": 0, "skip": 0, "error": 0}
    for engine_name in engine_names:
        adapter = adapters[engine_name]
        engine_ref = engine_refs[engine_name]
        log_path = run_dir / "logs" / engine_name / "server.log"
        instance = None
        try:
            instance = adapter.start(
                engine_ref=engine_ref, host=args.host, port=util.free_port(),
                log_path=log_path, server_ready_timeout_s=args.server_ready_timeout,
            )
        except Exception as error:  # noqa: BLE001 -- one engine failing to boot must
            # not prevent the OTHER engine's runs from happening.
            print(f"[{run_id}] ENGINE {engine_name} FAILED TO START: {type(error).__name__}: {error}", file=sys.stderr)
            for task in tasks:
                record = {
                    "record_version": 1, "run_id": run_id, "campaign": "campaign-2-capability-frontier",
                    "protocol": args.protocol, "engine": engine_name, "task": {"id": task["id"]},
                    "status": "ERROR", "error": f"engine failed to start: {type(error).__name__}: {error}",
                    "started_at": util.now_iso(), "ended_at": util.now_iso(),
                }
                writer.write(record)
                totals["error"] += 1
            continue

        warmup = send_warmup_request(adapter, instance)
        writer.write({"record_version": 1, "run_id": run_id, "campaign": "campaign-2-capability-frontier", **warmup})
        print(f"[{run_id}] {engine_name:<10s} warmup ok={warmup['ok']} elapsed={warmup['elapsed_seconds']:.1f}s", file=sys.stderr)

        try:
            if args.protocol == "checkpointed":
                for task in tasks:
                    record = run_checkpointed_cell(
                        adapter=adapter, instance=instance, engine_ref=engine_ref, task=task,
                        checkpoint_seconds=checkpoint_seconds, run_id=run_id,
                    )
                    writer.write(record)
                    totals["ok"] += record["status"] == "ok"
                    totals["skip"] += record["status"] == "SKIP"
                    totals["error"] += record["status"] == "ERROR"
                    outcome_summary = (
                        {b: record["outcomes"][b]["success"] for b in sorted(record["outcomes"])}
                        if record["status"] == "ok" else {}
                    )
                    print(
                        f"[{run_id}] {engine_name:<10s} {task['id']:<24s} status={record['status']} "
                        f"success@min={outcome_summary}", file=sys.stderr,
                    )
            else:  # tiered
                cache_slot = 0 if adapter.supports_cache_slot() else None
                for task in tasks:
                    for budget_minutes in budgets:
                        record = run_cell(
                            adapter=adapter, instance=instance, engine_ref=engine_ref, task=task,
                            budget_minutes=budget_minutes, trailbrake_strategy=args.trailbrake_strategy,
                            cache_slot=cache_slot, run_id=run_id,
                        )
                        writer.write(record)
                        totals["ok"] += record["status"] == "ok"
                        totals["skip"] += record["status"] == "SKIP"
                        totals["error"] += record["status"] == "ERROR"
                        print(
                            f"[{run_id}] {engine_name:<10s} {task['id']:<24s} budget={budget_minutes:>2d}min "
                            f"status={record['status']}", file=sys.stderr,
                        )
        finally:
            adapter.stop(instance)

    writer.close()
    print(json.dumps({"run_id": run_id, "protocol": args.protocol, "totals": totals}, indent=2))
    print(f"records: {run_dir / 'records.jsonl'}")
    print(f"manifest: {run_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
