from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .. import util
from .base import CacheHitProof, CheckpointRef, ContenderAdapter, MemoryReading, Mode, ServerInstance

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class TrailbrakeAdapter(ContenderAdapter):
    name = "trailbrake"

    def supports_min_tokens(self) -> bool:
        return True  # trailbrake's stream_generate(min_tokens=max_tokens) suppresses EOS sampling exactly

    def supports_logit_bias_eos_suppression(self) -> bool:
        return False  # server.py never reads a logit_bias field

    def accepts_token_array_prompt(self) -> bool:
        return False  # server.py: "if not isinstance(prompt, str): raise ValueError(...)"

    def prompt_cache_semantics(self) -> str:
        return (
            "Exact full-prompt-match KV reuse only (InferenceEngine._prefill): a repeated "
            "request hits the cache iff its token ids are byte-identical to the immediately "
            "prior cached prompt AND the cache still has capacity for the new "
            "max_tokens. Arbitrary shared-prefix reuse is deliberately NOT implemented -- "
            "engine.py documents that partial-prefix reuse changed prefill chunk boundaries "
            "and was observed to flip greedy tokens via floating-point drift, so it was "
            "removed rather than shipped as an unsound optimization. Enabled by default; "
            "--no-prompt-cache disables it for the cold-mode server."
        )

    def version_info(self) -> dict:
        from mlx_engine import __version__ as engine_version

        commit = None
        try:
            commit = (
                subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=_REPO_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=True,
                )
                .stdout.strip()
            )
        except (OSError, subprocess.SubprocessError, subprocess.CalledProcessError):
            pass
        return {
            "name": self.name,
            "package_version": engine_version,
            "source_commit": commit,
            "python": sys.executable,
        }

    def resolve_model_field(self, checkpoint: CheckpointRef) -> str:
        # "default" is always in the server's model_aliases set regardless of
        # how the HF cache directory name maps to a public model id.
        return "default"

    def health_path(self) -> str:
        return "/health"

    def build_command(
        self,
        *,
        checkpoint: CheckpointRef,
        model_field: str,
        host: str,
        port: int,
        context_tokens: int,
        max_tokens: int,
        mode: Mode,
    ) -> list[str]:
        command = [
            sys.executable,
            "-m",
            "mlx_engine",
            "serve",
            "--model",
            str(checkpoint.snapshot_dir),
            "--host",
            host,
            "--port",
            str(port),
            "--context",
            str(context_tokens + max_tokens),
            "--prefill-chunk",
            "2048",
        ]
        if mode == "cold":
            command.append("--no-prompt-cache")
        return command

    def read_cache_hit_proof(self, instance: ServerInstance, *, stream_result, is_repeat: bool) -> CacheHitProof:
        # trailbrake 0.2.1+ serializes usage.prompt_cache_hit (additive telemetry
        # patch made AFTER the Division-A ladder completed under 0.2.0; any
        # run relying on this field is supplementary evidence under 0.2.1,
        # never a replacement of 0.2.0 results).
        hit = stream_result.usage.get("prompt_cache_hit") if isinstance(stream_result.usage, dict) else None
        if isinstance(hit, bool):
            return CacheHitProof(
                proved=hit and is_repeat,
                source="trailbrake usage.prompt_cache_hit (0.2.1 telemetry)",
                evidence={"prompt_cache_hit": hit, "is_repeat": is_repeat},
            )
        return CacheHitProof(
            proved=False,
            source="trailbrake 0.2.0 HTTP API",
            evidence={
                "reason": (
                    "InferenceEngine.GenerationStats.prompt_cache_hit is computed internally "
                    "on every request but is not serialized into either the non-streaming or "
                    "streaming /v1/completions response body in 0.2.0 (the version the "
                    "Division-A ladder ran under). 0.2.1 adds usage.prompt_cache_hit; absent "
                    "that field this proof remains uncollectable over HTTP."
                )
            },
        )

    def read_memory(self, instance: ServerInstance) -> MemoryReading:
        base = super().read_memory(instance)
        # trailbrake 0.2.2+ adds GET /v1/telemetry/memory (additive; see server.py
        # and src/mlx_engine/telemetry.py). 0.2.1 and earlier 404 here, so
        # this falls back to the OS-RSS-only reading super().read_memory()
        # already computed -- same supplementary-evidence discipline as the
        # usage.prompt_cache_hit patch (0.2.1): an older server's absence of
        # a field is recorded as a fact about that version, never faked, and
        # never used to rewrite a result already committed under that
        # version (e.g. Campaign 1's Division A ladder, run under 0.2/0.2.1,
        # keeps its recorded native_source: None).
        status, payload, _ = util.get_json(instance.base_url, "/v1/telemetry/memory", timeout_s=5.0)
        if status == 200 and isinstance(payload, dict):
            mlx_stats = payload.get("mlx")
            if isinstance(mlx_stats, dict):
                active = mlx_stats.get("active_bytes")
                peak = mlx_stats.get("peak_bytes")
                high_water = payload.get("high_water_bytes")
                source = mlx_stats.get("source")
                if isinstance(active, int) and isinstance(peak, int) and isinstance(source, str):
                    base.native_active_bytes = active
                    # MLX peak is active-only and omits the retained Metal
                    # buffer pool. New servers expose a monotonic high-water
                    # across active+cache and macOS phys_footprint. Use it
                    # when available, preserving peak as the fallback for
                    # pre-hardening 0.2.2 telemetry.
                    base.native_peak_bytes = high_water if isinstance(high_water, int) else peak
                    base.native_source = (
                        "trailbrake GET /v1/telemetry/memory: "
                        f"active={source}; peak="
                        f"{'telemetry high_water_bytes' if isinstance(high_water, int) else source}"
                    )
                    return base
        base.native_source = None  # not exposed via HTTP on this server (pre-0.2.2, or unreachable)
        return base

    # ---- Division B ("vendor-max exhibition") -- coded, not executed this session --
    def division_b_plan(self) -> dict | None:
        return {
            "checkpoint_path": None,  # reuse the shared Division-A checkpoint
            "description": (
                "trailbrake 0.2 accepts only model_type='qwen3' (dense) checkpoints "
                "(src/mlx_engine/config.py SUPPORTED_MODEL_TYPES = {'qwen3'}) -- it cannot load "
                "the Qwen3.5/3.6 MoE+MTP ('qwen3_5'/A3B-family) checkpoints other Division-B "
                "vendors are running, so per the coordinator's own note this is recorded as "
                "trailbrake's Division-B constraint rather than worked around: it runs the same "
                "shared Qwen3-32B-4bit checkpoint as Division A. 'lookahead ON' names trailbrake's "
                "always-on asynchronous one-token decode lookahead (README.md /engine.py) -- "
                "there is no CLI toggle for it in v0.2 (confirmed: no 'lookahead' flag anywhere "
                "in src/mlx_engine/cli.py); it is not a distinct Division-B mode to configure, "
                "just trailbrake's normal serving path, which already always runs with it on."
            ),
        }

    def build_division_b_command(
        self, *, checkpoint: CheckpointRef, model_field: str, host: str, port: int, max_tokens: int
    ) -> list[str]:
        # Identical to a normal (non-parity-neutralized) trailbrake serve command --
        # trailbrake has no extra "best config" knobs beyond what Division A already
        # runs, per division_b_plan()'s note. Prompt cache stays enabled
        # (Division A's cold servers are the only ones that disable it).
        return [
            sys.executable,
            "-m",
            "mlx_engine",
            "serve",
            "--model",
            str(checkpoint.snapshot_dir),
            "--host",
            host,
            "--port",
            str(port),
            "--context",
            str(checkpoint.max_position_embeddings),
            "--prefill-chunk",
            "2048",
        ]
