from __future__ import annotations

import re

from .. import util
from .base import CacheHitProof, CheckpointRef, ContenderAdapter, MemoryReading, Mode, ServerInstance

_METAL_ACTIVE_RE = re.compile(r"^rapid_mlx_metal_active_memory_bytes\s+([\d.eE+-]+)", re.M)
_METAL_PEAK_RE = re.compile(r"^rapid_mlx_metal_peak_memory_bytes\s+([\d.eE+-]+)", re.M)
_PREFIX_HITS_RE = re.compile(r"^rapid_mlx_prefix_cache_hits_total\s+([\d.eE+-]+)", re.M)
_PREFIX_TOKENS_SAVED_RE = re.compile(r"^rapid_mlx_prefix_cache_tokens_saved_total\s+([\d.eE+-]+)", re.M)


class RapidMLXAdapter(ContenderAdapter):
    name = "rapid-mlx"

    def supports_min_tokens(self) -> bool:
        return True  # attempted; verified post-hoc via completion_tokens count

    def supports_logit_bias_eos_suppression(self) -> bool:
        return True  # vllm_mlx.api.models / routes/chat.py parse a logit_bias field

    def accepts_token_array_prompt(self) -> bool:
        return True  # attempted; verified post-hoc, falls back to text on HTTP 400

    def prompt_cache_semantics(self) -> str:
        return (
            "Radix-trie prefix cache (default index='radix', R15-P1): O(prefix_len) longest-"
            "prefix lookup, so partial-prefix reuse -- not just exact full-prompt matches -- "
            "can hit. --enable-prefix-cache / --disable-prefix-cache toggles it; "
            "/metrics exposes rapid_mlx_prefix_cache_{hits,misses,tokens_saved}_total and "
            "rapid_mlx_metal_{active,peak}_memory_bytes as process-cumulative counters/gauges, "
            "scraped here before and after each request to prove hits and read native memory."
        )

    def version_info(self) -> dict:
        version = util._run_text(["rapid-mlx", "--version"]) or "unknown"
        return {"name": self.name, "package_version": version, "underlying_package": "vllm_mlx"}

    def resolve_model_field(self, checkpoint: CheckpointRef) -> str:
        return checkpoint.repo_id  # rapid-mlx resolves HF repo ids against its own HF cache

    def health_path(self) -> str:
        return "/healthz"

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
            "rapid-mlx",
            "--no-telemetry",
            "serve",
            model_field,
            "--host",
            host,
            "--port",
            str(port),
            "--log-level",
            "INFO",
            "--max-num-seqs",
            "1",
            "--max-concurrent-requests",
            "1",
            "--prefill-batch-size",
            "1",
            "--completion-batch-size",
            "1",
            "--kv-cache-dtype",
            "bf16",
            "--no-spec-decode",
            "--pflash",
            "off",
            "--no-thinking",
            "--no-tool-call-parser",
            "--no-reasoning-parser",
            "--no-mllm",
            "--max-tokens",
            str(max_tokens),
            "--kv-disk-checkpoint-interval",
            "0",
        ]
        # --response-cache-entries (full deterministic-response cache, "zero GPU
        # decode" on an exact repeat) and --hybrid-cache-entries both default to
        # 0/disabled and are deliberately left unset here: enabling either would
        # make a "cached" rep return instantly without a genuine decode, which
        # would measure a different thing than the registered prefix-reuse
        # cached-TTFT/decode-tps cell and silently invalidate the comparison.
        command += ["--disable-prefix-cache"] if mode == "cold" else ["--enable-prefix-cache"]
        return command

    def env(self) -> dict:
        return {"RAPID_MLX_TELEMETRY": "0"}

    def _scrape_metrics(self, instance: ServerInstance) -> str | None:
        status, _, raw = util.get_json(instance.base_url, "/metrics", timeout_s=5.0)
        return raw if status == 200 else None

    def before_repeat_request(self, instance: ServerInstance) -> None:
        # Without this, read_cache_hit_proof's "before" baseline is always
        # missing and every cached-mode cell would silently read as unproved
        # even on a genuine hit -- must run right before each timed repeat.
        text = self._scrape_metrics(instance)
        match = _PREFIX_HITS_RE.search(text) if text is not None else None
        instance.extra["prefix_cache_hits_before"] = float(match.group(1)) if match else None

    def read_cache_hit_proof(self, instance: ServerInstance, *, stream_result, is_repeat: bool) -> CacheHitProof:
        text = self._scrape_metrics(instance)
        if text is None:
            return CacheHitProof(
                proved=False, source="rapid-mlx /metrics", evidence={"reason": "metrics endpoint unreachable"}
            )
        hits_match = _PREFIX_HITS_RE.search(text)
        saved_match = _PREFIX_TOKENS_SAVED_RE.search(text)
        hits = float(hits_match.group(1)) if hits_match else None
        tokens_saved = float(saved_match.group(1)) if saved_match else None
        before_hits = instance.extra.get("prefix_cache_hits_before")
        proved = bool(
            is_repeat
            and hits is not None
            and before_hits is not None
            and hits > before_hits
        )
        return CacheHitProof(
            proved=proved,
            source="rapid-mlx /metrics rapid_mlx_prefix_cache_hits_total (sticky monotonic counter)",
            evidence={
                "prefix_cache_hits_total": hits,
                "prefix_cache_hits_total_before_request": before_hits,
                "prefix_cache_tokens_saved_total": tokens_saved,
                "is_repeat_request": is_repeat,
            },
        )

    def read_memory(self, instance: ServerInstance) -> MemoryReading:
        base = super().read_memory(instance)
        text = self._scrape_metrics(instance)
        if text is not None:
            active_match = _METAL_ACTIVE_RE.search(text)
            peak_match = _METAL_PEAK_RE.search(text)
            base.native_active_bytes = int(float(active_match.group(1))) if active_match else None
            base.native_peak_bytes = int(float(peak_match.group(1))) if peak_match else None
            base.native_source = "rapid-mlx /metrics rapid_mlx_metal_{active,peak}_memory_bytes"
        return base

    # ---- Division B ("vendor-max, FROZEN-ENVIRONMENT exhibition") -- coded, not executed this session --
    def division_b_plan(self) -> dict | None:
        return {
            "checkpoint_path": None,  # no alternate checkpoint was named for rapid-mlx
            "description": (
                "Vendor-default frozen-environment config (the external reviewed design decision, "
                "2026-07-18): plain serve on the shared Qwen3-32B-4bit with no "
                "--speculative-config -- rapid-mlx's own continuous-batching / int4-KV-cache / "
                "prefix-cache defaults as installed, unmodified. NOT a capability gap: DDTree and "
                "DFlash are each gated to a single non-4bit alias (qwen3.5-9b-8bit / "
                "qwen3.5-27b-8bit respectively) that is not present in the local HF cache, and "
                "DFlash additionally needs the mlx_vlm runtime, which is not installed; native MTP "
                "needs a Qwen3.5/3.6-family checkpoint, and every one of those in the local HF "
                "cache is an empty metadata-only stub (config.json + safetensors index, no weight "
                "blobs). Suffix/n-gram decoding needs no download and is not alias-gated, but is "
                "deliberately excluded too: rapid-mlx's own aliases.json bench registry rates it "
                "'avoid' for chat-style content on every comparable dense checkpoint with data, and "
                "no Qwen3-32B-4bit-specific measurement overrides that. See "
                "the head-to-head pre-registration's 'rapid-mlx Division B design "
                "decision' section for the full evidence and the pre-registered B-AMEND-1 slot "
                "(DFlash, if a download/install is later authorized)."
            ),
        }

    def build_division_b_command(
        self, *, checkpoint: CheckpointRef, model_field: str, host: str, port: int, max_tokens: int
    ) -> list[str]:
        return [
            "rapid-mlx",
            "--no-telemetry",
            "serve",
            model_field,
            "--host",
            host,
            "--port",
            str(port),
            "--log-level",
            "INFO",
            "--enable-prefix-cache",
            "--max-tokens",
            str(max_tokens),
        ]
