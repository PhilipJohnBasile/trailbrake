#!/usr/bin/env python3
"""Campaign 1 head-to-head benchmark runner.

Implements the head-to-head pre-registration (binding,
pre-registered before any data) plus the dated amendment sections appended to
that file before this runner's first execution.

DIVISION A (default, --division A): the paired parity ladder. 4-contender
shared-checkpoint ladder (trailbrake, rapid-mlx, mlx-lm, omlx), 7
reps/cell, decomposed cold timing, forced exact 256-token decode, cache-hit
proof-or-UNPROVEN, randomized-balanced contender blocks with thermal/power
capture, bootstrap-CI paired-delta verdicts, dual memory accounting (native
mlx gauge where exposed + OS RSS delta always).

DIVISION B (--division B): vendor-max exhibition (registration amendment
2026-07-18). Each contender's own best config on its own best local
checkpoint (falling back to the shared Division-A checkpoint since no
alternate was named for it, with speed features turned on instead of
Division-A's parity-neutralized flags). Sampled, NOT parity-comparable --
every record carries division="B" and parity_comparable=false; a
fixed-task spot-check only, not a cross-contender diff. Not run this
session; the contenders' Division-B configs are best-effort reads of
--help text, marked UNVERIFIED in their own division_b_plan()
descriptions.

Usage:
    python -m bench.run_campaign1 --smoke
    python -m bench.run_campaign1 --dry-run
    python -m bench.run_campaign1 --dry-run --division B
    python -m bench.run_campaign1 --checkpoint /abs/path/to/qwen3-32b-4bit --reps 7

--smoke:   Qwen3-0.6B-4bit, context {0.5K}, 1 rep, all configured contenders,
           Division A only (registration amendment: "Keep smoke = Division A
           only"). Plumbing proof only -- never the full ladder.
--dry-run: Print the planned cell/block matrix (Division A) or vendor-max
           plan (Division B) and exit without spawning any process. Safe to
           run at any time; touches no MLX/HTTP server.

The full 32B campaign is deliberately NOT something this script's own
defaults encourage running unattended -- see the campaign notes for the
registered full-run invocation and its estimated wall-clock cost.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

from . import util
from .analysis import (
    PairedDelta,
    bootstrap_ci,
    campaign_pass,
    verdict_from_bootstrap,
)
from .contenders import REGISTRY, CheckpointRef, ContenderAdapter
from .prompt_gen import CONTEXT_LADDER, load_fixture

DEFAULT_MAX_TOKENS = 256
DEFAULT_REPS = 7  # amendment #7: 5 -> 7 (pre-data, see registration doc amendment)
DEFAULT_SEED = 20260718  # fixed, documented campaign seed for reproducible block order
DEFAULT_HOST = "127.0.0.1"
DEFAULT_SERVER_READY_TIMEOUT_S = 900.0

_SMOKE_SNAPSHOT = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/"
    "snapshots/73e3e38d981303bc594367cd910ea6eb48349da8"
).expanduser()
_FULL_SNAPSHOT = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/"
    "snapshots/bcaaf7f538adf166c1080a2befdb4f6019f66639"
).expanduser()


# --------------------------------------------------------------------------
# Checkpoint resolution
# --------------------------------------------------------------------------


def derive_repo_id(snapshot_dir: Path) -> str:
    """Mirror src/mlx_engine/server.py::_public_model_id's cache-dir parsing."""
    cache_dir_name = snapshot_dir.parent.parent.name if snapshot_dir.parent.name == "snapshots" else ""
    if cache_dir_name.startswith("models--"):
        return cache_dir_name.removeprefix("models--").replace("--", "/")
    return snapshot_dir.name


def resolve_checkpoint(snapshot_dir: Path) -> CheckpointRef:
    snapshot_dir = snapshot_dir.expanduser().resolve()
    config = json.loads((snapshot_dir / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config") or config
    max_pos = int(text.get("max_position_embeddings") or config.get("max_position_embeddings") or 32768)
    eos = config.get("eos_token_id", text.get("eos_token_id"))
    if isinstance(eos, list):
        eos = int(eos[0]) if eos else None
    elif eos is not None:
        eos = int(eos)
    return CheckpointRef(
        repo_id=derive_repo_id(snapshot_dir),
        snapshot_dir=snapshot_dir,
        max_position_embeddings=max_pos,
        eos_token_id=eos,
    )


def checkpoint_sha256_manifest(checkpoint: CheckpointRef) -> dict:
    hashes = {}
    for name in ("config.json", "tokenizer.json"):
        path = checkpoint.snapshot_dir / name
        if path.is_file():
            hashes[name] = util.sha256_file(path)
    shard_hashes = {}
    for shard in sorted(checkpoint.snapshot_dir.glob("*.safetensors")):
        shard_hashes[shard.name] = util.sha256_file(shard)
    return {"files": hashes, "safetensor_shards": shard_hashes}


# --------------------------------------------------------------------------
# Deterministic, reproducible-without-PYTHONHASHSEED block ordering
# --------------------------------------------------------------------------


def _stable_seed(*parts: str) -> int:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def block_order(seed: int, context_label: str, mode: str, contenders: list[str]) -> list[str]:
    import random

    rng = random.Random(_stable_seed(str(seed), context_label, mode))
    order = list(contenders)
    rng.shuffle(order)
    return order


# --------------------------------------------------------------------------
# Request payload construction + fallback + parity
# --------------------------------------------------------------------------


def _build_prompt_field(adapter: ContenderAdapter, fixture, force_text: bool = False):
    if adapter.accepts_token_array_prompt() and not force_text:
        return list(fixture.token_ids), "pretokenized_array"
    return fixture.decoded_text, "rendered_text"


def _token_parity(fed_as: str, usage: dict, target_tokens: int) -> dict:
    reported = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    if fed_as == "pretokenized_array":
        status = "exact_by_construction"
    elif reported is None:
        status = "not_verifiable_no_prompt_tokens_reported"
    elif reported == target_tokens:
        status = "count_match"
    else:
        status = "count_mismatch"
    return {"fed_as": fed_as, "reported_prompt_tokens": reported, "target_tokens": target_tokens, "status": status}


_ARRAY_PROMPT_REJECTION_STATUSES = (400, 404, 422)


def send_timed_request(adapter, instance, checkpoint, fixture, max_tokens, *, completions_path):
    """Send one streamed, timed request. Falls back token-array -> text once
    on a rejection status. Broadened past HTTP 400 after the smoke run found
    mlx-lm rejects a pretokenized-array prompt with 404 (a tokenizer-level
    "text input must be of type str..." error, not a routing 404) -- the
    working assumption that only 400 meant "this shape was rejected" was
    itself falsified by that server's actual behavior."""
    headers = adapter.request_headers()
    prompt_field, fed_as = _build_prompt_field(adapter, fixture)
    payload = adapter.build_request_payload(
        model_field=instance.model_field,
        prompt_field=prompt_field,
        max_tokens=max_tokens,
        eos_token_id=checkpoint.eos_token_id,
    )
    result = util.post_stream_completion(instance.base_url, completions_path, payload, headers=headers)
    if (
        not result.ok
        and result.status in _ARRAY_PROMPT_REJECTION_STATUSES
        and adapter.accepts_token_array_prompt()
    ):
        first_attempt_error = f"HTTP {result.status} with pretokenized_array prompt: {result.error}"
        prompt_field, fed_as = _build_prompt_field(adapter, fixture, force_text=True)
        fed_as = f"rendered_text_after_array_{result.status}"
        payload = adapter.build_request_payload(
            model_field=instance.model_field,
            prompt_field=prompt_field,
            max_tokens=max_tokens,
            eos_token_id=checkpoint.eos_token_id,
        )
        result = util.post_stream_completion(instance.base_url, completions_path, payload, headers=headers)
        if not result.ok:
            result.error = f"{first_attempt_error} | fallback also failed: {result.error}"
    instance.extra["last_payload"] = payload
    return result, fed_as, payload


# --------------------------------------------------------------------------
# Record construction
# --------------------------------------------------------------------------


def _base_record(
    *,
    run_id: str,
    campaign: str,
    contender: str,
    checkpoint: CheckpointRef,
    context_label: str,
    context_tokens: int,
    max_tokens: int,
    mode: str,
    rep: int,
    role: str,
    block_id: str,
) -> dict:
    return {
        "record_version": 1,
        "run_id": run_id,
        "campaign": campaign,
        "runtime": contender,
        "checkpoint": {"repo_id": checkpoint.repo_id, "snapshot_dir": str(checkpoint.snapshot_dir)},
        "cell": {"context_label": context_label, "context_tokens": context_tokens, "mode": mode},
        "rep": rep,
        "role": role,  # "timed" | "priming"
        "block_id": block_id,
        "max_tokens": max_tokens,
        "sampling": {"temperature": 0.0, "top_p": 1.0, "greedy": True, "seed": 0},
        "started_at": util.now_iso(),
    }


def _skip_record(base: dict, reason: str) -> dict:
    return {**base, "status": "SKIP", "skip_reason": reason}


def _error_record(
    base: dict,
    error: str,
    command: list[str] | None,
    log_path: str | None,
    *,
    traceback_text: str | None = None,
) -> dict:
    return {
        **base,
        "status": "ERROR",
        "error": error,
        "traceback": traceback_text,
        "process": {"command": command, "log_path": log_path},
    }


def _ok_record(
    base: dict,
    *,
    instance,
    result,
    fed_as: str,
    payload: dict,
    checkpoint: CheckpointRef,
    fixture,
    cache_proof,
    memory,
) -> dict:
    parity = _token_parity(fed_as, result.usage, fixture.target_tokens)
    forced_length_ok = result.completion_tokens == base["max_tokens"]
    # Parity hashing is normalized for the leading-space detokenizer
    # convention documented in util.normalize_completion_text_for_parity --
    # NOT for the raw HTTP response, which is preserved below (unnormalized)
    # so the normalization is auditable per-record rather than silently
    # applied. See the campaign notes' "Output parity" note.
    normalized_text = util.normalize_completion_text_for_parity(result.text)
    raw_text = normalized_text.encode("utf-8")
    unnormalized_text = result.text.encode("utf-8")
    return {
        **base,
        "status": "ok",
        "process": {
            "command": instance.managed.command,
            "pid": instance.managed.pid,
            "log_path": str(instance.managed.log_path),
        },
        "timing": {
            "ttft_boundary": "request_send_to_first_streamed_content_token",
            "server_start_s": instance.server_start_s,
            # Always null: none of the four servers expose a distinct
            # "weights finished loading" signal separate from "port is
            # answering HTTP" or "first request finished". Bundled into
            # server_start_s (preload-before-bind runtimes) or into
            # first_request_ttft_ms (omlx's lazy per-request load) -- see the
            # manifest's top-level "notes" and each adapter's
            # prompt_cache_semantics() for which applies to this runtime.
            "model_load_s": None,
            "first_request_ttft_ms": (result.ttft_seconds or 0.0) * 1000.0,
            "decode_seconds": result.decode_seconds,
            "decode_tokens_per_second": (
                (result.completion_tokens - 1) / result.decode_seconds
                if result.completion_tokens and result.decode_seconds and result.decode_seconds > 0
                else None
            ),
            "end_to_end_seconds": result.end_to_end_seconds,
        },
        "prompt": {
            "label": fixture.label,
            "target_tokens": fixture.target_tokens,
            "token_ids_sha256": fixture.token_ids_sha256,
            "parity": parity,
        },
        "request_payload": {
            **{k: v for k, v in payload.items() if k != "prompt"},
            "prompt": f"<redacted -- {len(str(payload.get('prompt', '')))} chars/ids; "
            f"see prompt.token_ids_sha256 above; fed_as={fed_as}>",
        },
        "output": {
            "requested_tokens": base["max_tokens"],
            "completion_tokens_reported": result.completion_tokens,
            "forced_length_verified": forced_length_ok,
            "raw_utf8_sha256": util.sha256_bytes(raw_text),
            "raw_utf8_length": len(raw_text),
            "raw_utf8_sha256_unnormalized": util.sha256_bytes(unnormalized_text),
            "leading_whitespace_normalized_for_parity": raw_text != unnormalized_text,
        },
        "cache": {
            "mode": base["cell"]["mode"],
            "proved": cache_proof.proved,
            "source": cache_proof.source,
            "evidence": cache_proof.evidence,
        },
        "memory": {
            "os_rss_bytes": memory.os_rss_bytes,
            "os_rss_delta_bytes": memory.os_rss_delta_bytes,
            "native_active_bytes": memory.native_active_bytes,
            "native_peak_bytes": memory.native_peak_bytes,
            "native_source": memory.native_source,
        },
        "ended_at": util.now_iso(),
    }


# --------------------------------------------------------------------------
# Cell execution
# --------------------------------------------------------------------------


class JsonlWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    def write(self, record: dict) -> None:
        self._fh.write(json.dumps(record, separators=(",", ":"), default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def run_cold_block(
    adapter_name: str,
    adapter: ContenderAdapter,
    checkpoint: CheckpointRef,
    fixture,
    *,
    reps: int,
    max_tokens: int,
    host: str,
    run_dir: Path,
    run_id: str,
    server_ready_timeout_s: float,
) -> list[dict]:
    records = []
    block_id = f"{fixture.label}:cold:{adapter_name}"
    for rep in range(1, reps + 1):
        base = _base_record(
            run_id=run_id,
            campaign="campaign-1-head-to-head",
            contender=adapter_name,
            checkpoint=checkpoint,
            context_label=fixture.label,
            context_tokens=fixture.target_tokens,
            max_tokens=max_tokens,
            mode="cold",
            rep=rep,
            role="timed",
            block_id=block_id,
        )
        port = util.free_port()
        log_path = run_dir / "logs" / adapter_name / fixture.label / "cold" / f"rep{rep}.log"
        ok, reason = adapter.supports_cell(checkpoint, fixture.target_tokens, max_tokens)
        if not ok:
            records.append(_skip_record(base, reason))
            continue
        instance = None
        try:
            instance = adapter.start(
                checkpoint=checkpoint,
                host=host,
                port=port,
                context_tokens=fixture.target_tokens,
                max_tokens=max_tokens,
                mode="cold",
                log_path=log_path,
                server_ready_timeout_s=server_ready_timeout_s,
            )
            result, fed_as, payload = send_timed_request(
                adapter, instance, checkpoint, fixture, max_tokens,
                completions_path=adapter.completions_path(),
            )
            if not result.ok:
                records.append(
                    _error_record(base, f"HTTP {result.status}: {result.error}", instance.managed.command, str(log_path))
                )
                continue
            cache_proof = adapter.read_cache_hit_proof(instance, stream_result=result, is_repeat=False)
            memory = adapter.read_memory(instance)
            records.append(
                _ok_record(
                    base, instance=instance, result=result, fed_as=fed_as, payload=payload,
                    checkpoint=checkpoint, fixture=fixture, cache_proof=cache_proof, memory=memory,
                )
            )
        except Exception as error:  # noqa: BLE001 -- a bug or an unexpected contender
            # response must record one ERROR rep and let the campaign continue
            # (remaining reps, contenders, and cells), never abort a multi-hour
            # unattended run over one contender's misbehavior.
            command = instance.managed.command if instance is not None else None
            records.append(
                _error_record(
                    base, f"{type(error).__name__}: {error}", command, str(log_path),
                    traceback_text=traceback.format_exc(),
                )
            )
        finally:
            if instance is not None:
                adapter.stop(instance)
    return records


def run_cached_block(
    adapter_name: str,
    adapter: ContenderAdapter,
    checkpoint: CheckpointRef,
    fixture,
    *,
    reps: int,
    max_tokens: int,
    host: str,
    run_dir: Path,
    run_id: str,
    server_ready_timeout_s: float,
) -> list[dict]:
    records = []
    block_id = f"{fixture.label}:cached:{adapter_name}"
    ok, reason = adapter.supports_cell(checkpoint, fixture.target_tokens, max_tokens)
    base_template = dict(
        run_id=run_id, campaign="campaign-1-head-to-head", contender=adapter_name, checkpoint=checkpoint,
        context_label=fixture.label, context_tokens=fixture.target_tokens, max_tokens=max_tokens,
        mode="cached", block_id=block_id,
    )
    if not ok:
        for rep in range(0, reps + 1):
            role = "priming" if rep == 0 else "timed"
            base = _base_record(rep=rep, role=role, **base_template)
            records.append(_skip_record(base, reason))
        return records

    port = util.free_port()
    log_path = run_dir / "logs" / adapter_name / fixture.label / "cached" / "server.log"
    instance = None
    try:
        instance = adapter.start(
            checkpoint=checkpoint, host=host, port=port,
            context_tokens=fixture.target_tokens, max_tokens=max_tokens, mode="cached",
            log_path=log_path, server_ready_timeout_s=server_ready_timeout_s,
        )
        # Untimed priming request: populates whatever prompt cache the runtime has.
        base = _base_record(rep=0, role="priming", **base_template)
        result, fed_as, payload = send_timed_request(
            adapter, instance, checkpoint, fixture, max_tokens, completions_path=adapter.completions_path()
        )
        if not result.ok:
            records.append(_error_record(base, f"HTTP {result.status}: {result.error}", instance.managed.command, str(log_path)))
            return records
        cache_proof = adapter.read_cache_hit_proof(instance, stream_result=result, is_repeat=False)
        memory = adapter.read_memory(instance)
        records.append(
            _ok_record(base, instance=instance, result=result, fed_as=fed_as, payload=payload,
                       checkpoint=checkpoint, fixture=fixture, cache_proof=cache_proof, memory=memory)
        )

        for rep in range(1, reps + 1):
            base = _base_record(rep=rep, role="timed", **base_template)
            adapter.before_repeat_request(instance)
            result, fed_as, payload = send_timed_request(
                adapter, instance, checkpoint, fixture, max_tokens, completions_path=adapter.completions_path()
            )
            if not result.ok:
                records.append(_error_record(base, f"HTTP {result.status}: {result.error}", instance.managed.command, str(log_path)))
                continue
            cache_proof = adapter.read_cache_hit_proof(instance, stream_result=result, is_repeat=True)
            memory = adapter.read_memory(instance)
            records.append(
                _ok_record(base, instance=instance, result=result, fed_as=fed_as, payload=payload,
                           checkpoint=checkpoint, fixture=fixture, cache_proof=cache_proof, memory=memory)
            )
    except Exception as error:  # noqa: BLE001 -- see run_cold_block's matching comment
        base = _base_record(rep=-1, role="timed", **base_template)
        command = instance.managed.command if instance is not None else None
        records.append(
            _error_record(
                base, f"{type(error).__name__}: {error}", command, str(log_path),
                traceback_text=traceback.format_exc(),
            )
        )
    finally:
        if instance is not None:
            adapter.stop(instance)
    return records


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def plan_cells(context_labels: list[str], contenders: list[str], seed: int) -> list[dict]:
    plan = []
    for label in context_labels:
        for mode in ("cold", "cached"):
            plan.append({"context_label": label, "mode": mode, "order": block_order(seed, label, mode, contenders)})
    return plan


def division_b_dry_run_plan(adapters: dict[str, ContenderAdapter], shared_checkpoint: CheckpointRef) -> dict:
    """Same spirit as --dry-run for Division A: show what WOULD run, touching
    no MLX/process/server. Used both by `--dry-run --division B` and folded
    into the real run's manifest."""
    plan = {}
    for name, adapter in adapters.items():
        b_plan = adapter.division_b_plan()
        if b_plan is None:
            plan[name] = {"participates": False, "reason": "no Division-B plan configured for this contender"}
            continue
        checkpoint_path = b_plan.get("checkpoint_path") or str(shared_checkpoint.snapshot_dir)
        plan[name] = {
            "participates": True,
            "checkpoint_path": checkpoint_path,
            "uses_shared_division_a_checkpoint": b_plan.get("checkpoint_path") is None,
            "description": b_plan["description"],
        }
    return plan


def run_division_b_exhibition(
    adapters: dict[str, ContenderAdapter],
    shared_checkpoint: CheckpointRef,
    *,
    max_tokens: int,
    host: str,
    run_dir: Path,
    server_ready_timeout_s: float,
    spot_check_label: str = "0.5K",
) -> list[dict]:
    """DIVISION B: vendor-max exhibition (registration amendment 2026-07-18).
    Each contender's best config on its best local checkpoint; sampled, NOT
    parity-comparable -- every record carries division="B" and
    parity_comparable=False so it can never be mistaken for a Division-A
    paired result. Fixed-task spot-check only (one prompt fixture, reused
    from the committed Division-A prompts purely for a stable, known input --
    not a comparison across contenders). None of this has been executed:
    Division B is coded but not run this session; see each adapter's
    division_b_plan()/build_division_b_command() for which configs are
    dry-run-verified -- the Division-B speed toggles were not, and are
    marked UNVERIFIED in their own plans."""
    records: list[dict] = []
    fixture = load_fixture(spot_check_label)
    for name, adapter in adapters.items():
        base = {
            "record_version": 1,
            "division": "B",
            "parity_comparable": False,
            "runtime": name,
            "started_at": util.now_iso(),
        }
        plan = adapter.division_b_plan()
        if plan is None:
            records.append(
                {**base, "status": "SKIP", "skip_reason": "no Division-B plan configured for this contender"}
            )
            continue

        checkpoint = (
            resolve_checkpoint(Path(plan["checkpoint_path"])) if plan.get("checkpoint_path") else shared_checkpoint
        )
        port = util.free_port()
        log_path = run_dir / "logs" / "division_b" / name / "server.log"
        instance = None
        try:
            instance = adapter.start_division_b(
                checkpoint=checkpoint, host=host, port=port, max_tokens=max_tokens,
                log_path=log_path, server_ready_timeout_s=server_ready_timeout_s,
            )
            prompt_field, fed_as = _build_prompt_field(adapter, fixture)
            # Division B is explicitly sampled/vendor-tuned, not greedy parity:
            # no forced min_tokens/logit_bias/temperature=0 here. Each
            # adapter's own build_division_b_command already set its serving
            # defaults (e.g. a nonzero sampling temperature) server-side.
            # Auth headers and the array->text prompt fallback mirror the
            # Division-A request path (first B run failed omlx 401 / rapid-mlx
            # 400 for lack of exactly these two behaviors).
            headers = adapter.request_headers()

            def _b_payload(field):
                return {
                    "model": instance.model_field,
                    "prompt": field,
                    "max_tokens": max_tokens,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }

            result = util.post_stream_completion(
                instance.base_url, adapter.completions_path(), _b_payload(prompt_field), headers=headers
            )
            if (
                not result.ok
                and result.status in _ARRAY_PROMPT_REJECTION_STATUSES
                and adapter.accepts_token_array_prompt()
            ):
                first_attempt_error = f"HTTP {result.status} with pretokenized_array prompt: {result.error}"
                prompt_field, fed_as = _build_prompt_field(adapter, fixture, force_text=True)
                fed_as = f"rendered_text_after_array_{result.status}"
                result = util.post_stream_completion(
                    instance.base_url, adapter.completions_path(), _b_payload(prompt_field), headers=headers
                )
                if not result.ok:
                    result.error = f"{first_attempt_error} | fallback also failed: {result.error}"
            record = {
                **base,
                "checkpoint": {"repo_id": checkpoint.repo_id, "snapshot_dir": str(checkpoint.snapshot_dir)},
                "plan_description": plan["description"],
                "prompt_fed_as": fed_as,
                "process": {
                    "command": instance.managed.command,
                    "pid": instance.managed.pid,
                    "log_path": str(instance.managed.log_path),
                },
            }
            if not result.ok:
                record["status"] = "ERROR"
                record["error"] = f"HTTP {result.status}: {result.error}"
            else:
                record["status"] = "ok"
                record["timing"] = {
                    "server_start_s": instance.server_start_s,
                    "first_request_ttft_ms": (result.ttft_seconds or 0.0) * 1000.0,
                    "decode_tokens_per_second": (
                        (result.completion_tokens - 1) / result.decode_seconds
                        if result.completion_tokens and result.decode_seconds and result.decode_seconds > 0
                        else None
                    ),
                }
                record["output"] = {
                    "completion_tokens_reported": result.completion_tokens,
                    "raw_utf8_sha256": util.sha256_bytes(
                        util.normalize_completion_text_for_parity(result.text).encode("utf-8")
                    ),
                    "spot_check_note": (
                        "fixed-task sanity only -- sampled, not greedy; NOT a correctness or "
                        "speed comparison across contenders"
                    ),
                }
            records.append(record)
        except Exception as error:  # noqa: BLE001 -- see run_cold_block's matching comment
            records.append(
                {
                    **base,
                    "status": "ERROR",
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                }
            )
        finally:
            if instance is not None:
                adapter.stop(instance)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="0.6B, {0.5K}, 1 rep, plumbing proof only")
    parser.add_argument("--dry-run", action="store_true", help="print the planned matrix and exit; spawns nothing")
    parser.add_argument(
        "--division",
        choices=["A", "B"],
        default="A",
        help=(
            "A (default): paired parity ladder, shared checkpoint, cold/cached, bootstrap "
            "verdicts. B: vendor-max exhibition -- each contender's own best config/checkpoint, "
            "sampled, NOT parity-comparable, fixed-task spot-check only. --smoke implies A."
        ),
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="override the checkpoint snapshot directory")
    parser.add_argument(
        "--contexts", default=None, help="comma-separated ladder labels, default all: " + ",".join(CONTEXT_LADDER)
    )
    parser.add_argument(
        "--contenders", default=None, help="comma-separated contender names, default all: " + ",".join(REGISTRY)
    )
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--server-ready-timeout", type=float, default=DEFAULT_SERVER_READY_TIMEOUT_S)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    if args.smoke:
        checkpoint_path = args.checkpoint or _SMOKE_SNAPSHOT
        context_labels = ["0.5K"]
        reps = 1
        run_kind = "smoke"
    else:
        checkpoint_path = args.checkpoint or _FULL_SNAPSHOT
        context_labels = args.contexts.split(",") if args.contexts else list(CONTEXT_LADDER)
        reps = args.reps
        run_kind = "full"

    contender_names = args.contenders.split(",") if args.contenders else list(REGISTRY)
    unknown = set(contender_names) - set(REGISTRY)
    if unknown:
        parser.error(f"unknown contenders: {sorted(unknown)}; choices are {sorted(REGISTRY)}")

    if args.division == "B" and args.smoke:
        parser.error("--smoke is Division-A-only (registration amendment: 'Keep smoke = Division A only')")

    checkpoint = resolve_checkpoint(checkpoint_path)
    run_id = args.run_id or f"{run_kind}-division{args.division}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = args.results_dir / run_id
    adapters = {name: REGISTRY[name]() for name in contender_names}
    cell_plan = plan_cells(context_labels, contender_names, args.seed) if args.division == "A" else []

    if args.dry_run:
        if args.division == "B":
            print(json.dumps({
                "run_id": run_id,
                "division": "B",
                "note": "vendor-max exhibition -- sampled, NOT parity-comparable; see each plan's description",
                "shared_checkpoint": {"repo_id": checkpoint.repo_id},
                "plan": division_b_dry_run_plan(adapters, checkpoint),
            }, indent=2))
            return 0
        print(json.dumps({
            "run_id": run_id,
            "checkpoint": {"repo_id": checkpoint.repo_id, "max_position_embeddings": checkpoint.max_position_embeddings},
            "reps": reps,
            "max_tokens": args.max_tokens,
            "cells": [
                {
                    **cell,
                    "fits_checkpoint": (
                        CONTEXT_LADDER[cell["context_label"]] + args.max_tokens
                        <= checkpoint.max_position_embeddings
                    ),
                }
                for cell in cell_plan
            ],
        }, indent=2))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    writer = JsonlWriter(run_dir / "records.jsonl")

    manifest = {
        "run_id": run_id,
        "campaign": "campaign-1-head-to-head",
        "division": args.division,
        "run_kind": run_kind,
        "started_at": util.now_iso(),
        "seed": args.seed,
        "reps": reps,
        "max_tokens": args.max_tokens,
        "host_platform": {
            "machine": platform.machine(),
            "macos_version": platform.mac_ver()[0],
            "python": sys.version,
        },
        "environment_at_start": util.capture_environment(),
        "checkpoint": {
            "repo_id": checkpoint.repo_id,
            "snapshot_dir": str(checkpoint.snapshot_dir),
            "max_position_embeddings": checkpoint.max_position_embeddings,
            "eos_token_id": checkpoint.eos_token_id,
            "hashes": checkpoint_sha256_manifest(checkpoint),
        },
        "contenders": {
            name: {
                **adapter.version_info(),
                "prompt_cache_semantics": adapter.prompt_cache_semantics(),
                "supports_min_tokens": adapter.supports_min_tokens(),
                "supports_logit_bias_eos_suppression": adapter.supports_logit_bias_eos_suppression(),
                "accepts_token_array_prompt": adapter.accepts_token_array_prompt(),
            }
            for name, adapter in adapters.items()
        },
        "cell_plan": cell_plan,
        "notes": [
            "TTFT boundary identical for all contenders: request-send -> first streamed "
            "content token over the OpenAI-compatible /v1/completions SSE stream.",
            "cold = fresh server process torn down after exactly one request; "
            "server_start_s = process spawn -> first HTTP response (any status), which "
            "necessarily bundles model load time for every contender here since none of "
            "the four expose a distinct load-finished signal over HTTP.",
            "cached = one server process serves an untimed priming request (role=priming) "
            "then `reps` timed identical-prompt requests (role=timed); decode tok/s and "
            "peak memory reported for the registered 'decode tok/s over 256 tokens' axis "
            "are read from these cached/warm-server reps rather than re-measured on a third "
            "server lifecycle, since decode throughput for a fixed-length greedy "
            "continuation does not depend on how the prompt was prefilled -- documented "
            "here rather than silently assumed.",
            "A context cell whose prompt_tokens + max_tokens exceeds the checkpoint's own "
            "max_position_embeddings is SKIPped for every contender uniformly (checkpoint "
            "ceiling, not a runtime-specific limitation) -- see per-record skip_reason.",
            "Native memory is reported only where a contender's own HTTP API exposes it "
            "(rapid-mlx: /metrics; current trailbrake: /v1/telemetry/memory, whose peak "
            "field is the high-water across MLX active+cache and macOS physical footprint). "
            "OS RSS delta from server-ready baseline is reported for all contenders "
            "uniformly. Older trailbrake receipts predate that endpoint and remain null; "
            "mlx-lm/omlx absence is recorded rather than backfilled.",
        ]
        if args.division == "A"
        else [
            "DIVISION B (vendor-max exhibition, registration amendment 2026-07-18): each "
            "contender's own best config on its own best local checkpoint (or the shared "
            "Division-A checkpoint where none was named/available -- see each contender's "
            "manifest entry's division_b_plan description). Sampled, not greedy; NOT "
            "parity-comparable across contenders by design -- every record carries "
            "division='B' and parity_comparable=false. Fixed-task spot-check only, one "
            "prompt fixture reused for a stable known input, not a cross-contender diff. "
            "The contenders' Division-B 'best config' flags are NOT dry-run-verified -- "
            "read each division_b_plan()'s description for what is and is not confirmed "
            "before trusting a Division-B run.",
        ],
        "division_b_plan": division_b_dry_run_plan(adapters, checkpoint) if args.division == "B" else None,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")

    if args.division == "B":
        records = run_division_b_exhibition(
            adapters, checkpoint, max_tokens=args.max_tokens, host=args.host,
            run_dir=run_dir, server_ready_timeout_s=args.server_ready_timeout,
        )
        totals = {"ok": 0, "skip": 0, "error": 0}
        for record in records:
            writer.write(record)
            totals["ok"] += record["status"] == "ok"
            totals["skip"] += record["status"] == "SKIP"
            totals["error"] += record["status"] == "ERROR"
            print(
                f"[{run_id}] division=B {record['runtime']:<12s} status={record['status']}",
                file=sys.stderr,
            )
        writer.close()
        print(json.dumps({"run_id": run_id, "division": "B", "totals": totals}, indent=2))
        print(f"records: {run_dir / 'records.jsonl'}")
        print(f"manifest: {run_dir / 'manifest.json'}")
        return 0

    total_ok = total_skip = total_error = 0
    for cell in cell_plan:
        label = cell["context_label"]
        mode = cell["mode"]
        fixture = load_fixture(label)
        for name in cell["order"]:
            adapter = adapters[name]
            runner = run_cold_block if mode == "cold" else run_cached_block
            records = runner(
                name, adapter, checkpoint, fixture,
                reps=reps, max_tokens=args.max_tokens, host=args.host,
                run_dir=run_dir, run_id=run_id, server_ready_timeout_s=args.server_ready_timeout,
            )
            for record in records:
                writer.write(record)
                total_ok += record["status"] == "ok"
                total_skip += record["status"] == "SKIP"
                total_error += record["status"] == "ERROR"
            print(
                f"[{run_id}] {label:>5s} {mode:>6s} {name:<12s} "
                f"ok={sum(r['status'] == 'ok' for r in records)} "
                f"skip={sum(r['status'] == 'SKIP' for r in records)} "
                f"error={sum(r['status'] == 'ERROR' for r in records)}",
                file=sys.stderr,
            )
    writer.close()

    summary = summarize(run_dir, contender_names, reps=reps)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"run_id": run_id, "totals": {"ok": total_ok, "skip": total_skip, "error": total_error}}, indent=2))
    print(f"records: {run_dir / 'records.jsonl'}")
    print(f"manifest: {run_dir / 'manifest.json'}")
    print(f"summary: {run_dir / 'summary.json'}")
    return 0


def summarize(run_dir: Path, contender_names: list[str], *, reps: int) -> dict:
    """Human-readable per-cell medians + (data permitting) trailbrake-vs-other bootstrap verdicts."""
    records = [json.loads(line) for line in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if line]
    by_cell_contender: dict[tuple, list[dict]] = {}
    for record in records:
        if record["status"] != "ok" or record.get("role") == "priming":
            continue
        key = (record["cell"]["context_label"], record["cell"]["mode"], record["runtime"])
        by_cell_contender.setdefault(key, []).append(record)

    table = {}
    for (label, mode, name), rows in sorted(by_cell_contender.items()):
        ttfts = [r["timing"]["first_request_ttft_ms"] for r in rows]
        decodes = [r["timing"]["decode_tokens_per_second"] for r in rows if r["timing"]["decode_tokens_per_second"]]
        mems = [r["memory"]["os_rss_delta_bytes"] for r in rows if r["memory"]["os_rss_delta_bytes"] is not None]
        table[f"{label}:{mode}:{name}"] = {
            "n": len(rows),
            "median_ttft_ms": statistics.median(ttfts) if ttfts else None,
            "median_decode_tps": statistics.median(decodes) if decodes else None,
            "median_os_rss_delta_bytes": statistics.median(mems) if mems else None,
            "cache_hit_proved_count": sum(1 for r in rows if r["cache"]["proved"]),
            "forced_length_verified_count": sum(1 for r in rows if r["output"]["forced_length_verified"]),
        }

    verdicts = {}
    if "trailbrake" in contender_names:
        for label in {k[0] for k in by_cell_contender}:
            for mode in ("cold", "cached"):
                trailbrake_rows = by_cell_contender.get((label, mode, "trailbrake"), [])
                for other in contender_names:
                    if other == "trailbrake":
                        continue
                    other_rows = by_cell_contender.get((label, mode, other), [])
                    n = min(len(trailbrake_rows), len(other_rows))
                    if n < 2:
                        continue
                    ttft_metric = "cached_ttft" if mode == "cached" else "cold_ttft"
                    # Registered decode metric comes from the cold cells
                    # (sustained decode, priming-free); cached-cell decode is
                    # recorded as supplementary, not fed to campaign_pass.
                    decode_metric = "decode" if mode == "cold" else "cached_decode"
                    for metric, field, higher in (
                        (ttft_metric, "first_request_ttft_ms", False),
                        (decode_metric, "decode_tokens_per_second", True),
                    ):
                        pairs = [
                            (trailbrake_rows[i]["timing"][field], other_rows[i]["timing"][field])
                            for i in range(n)
                        ]
                        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                        if len(pairs) < 2:
                            continue
                        deltas = [
                            PairedDelta(primary_value=a, other_value=b, higher_is_better=higher)
                            for a, b in pairs
                        ]
                        result = bootstrap_ci(deltas, seed=0)
                        verdicts[f"{label}:{metric}:vs_{other}"] = {
                            "bootstrap": dataclasses.asdict(result),
                            "verdict": verdict_from_bootstrap(result),
                        }
    # campaign_pass expects "{context}:{metric}" keys; a context-metric is a
    # WIN only if trailbrake WINs it against EVERY contender with data ("beats the
    # best contender", per the registered criterion).
    cell_verdicts: dict[str, str] = {}
    for key, v in verdicts.items():
        label, metric, _vs = key.split(":", 2)
        agg_key = f"{label}:{metric}"
        prior = cell_verdicts.get(agg_key)
        if prior is None:
            cell_verdicts[agg_key] = v["verdict"]
        elif v["verdict"] != "WIN":
            cell_verdicts[agg_key] = v["verdict"] if prior == "WIN" else prior
    return {
        "reps_per_cell": reps,
        "per_cell": table,
        "verdicts_vs_trailbrake": verdicts,
        "campaign_pass_verdicts": cell_verdicts,
        "campaign_pass": campaign_pass(cell_verdicts) if cell_verdicts else None,
    }


if __name__ == "__main__":
    raise SystemExit(main())
