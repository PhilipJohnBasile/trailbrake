from __future__ import annotations

from .. import util
from .base import CacheHitProof, CheckpointRef, ContenderAdapter, MemoryReading, Mode, ServerInstance

# mlx-lm is deliberately NOT a dependency of this repo or its venv (the whole
# point of trailbrake is "no mlx-lm runtime dependency"). It is invoked through
# `uv run --with mlx-lm`, which resolves an isolated, cached environment on
# every launch. That resolution overhead (typically well under a second once
# uv's cache is warm, as it was when this adapter was built and smoke-tested)
# becomes part of server_start_s below; it is a harness/packaging artifact,
# not a measurement of mlx-lm server's own boot performance, and is recorded
# as such in the manifest rather than silently folded into a "fair" number.
_UV_RUN_PREFIX = ["uv", "run", "--with", "mlx-lm", "python", "-m", "mlx_lm"]


class MLXLMAdapter(ContenderAdapter):
    name = "mlx-lm"

    def supports_min_tokens(self) -> bool:
        return False  # not a field in mlx_lm.server's CompletionRequest

    def supports_logit_bias_eos_suppression(self) -> bool:
        return True  # mlx_lm/server.py: self.logit_bias = self.body.get("logit_bias", None)

    def accepts_token_array_prompt(self) -> bool:
        # Empirically False, not just "unattempted": the smoke run's first
        # cold rep tried a pretokenized-array prompt and mlx_lm/server.py
        # rejected it with HTTP 404 and body "text input must be of type
        # `str` (single example), `list[str]` (batch...)..." -- a tokenizer-
        # level type-mismatch error, not a routing 404 (the health check hit
        # the same server on /v1/models and got 200 first). The generic
        # runner-level fallback (send_timed_request in run_campaign1.py)
        # would have recovered from this via its retry-on-{400,404,422}
        # path regardless, but there is no reason to pay a wasted round-trip
        # every rep once the answer is known: this returns False directly.
        return False

    def prompt_cache_semantics(self) -> str:
        return (
            "In-process LRUPromptCache keyed by exact/nearest cached prefix "
            "(mlx_lm/server.py fetch_nearest_cache); size bounded by --prompt-cache-size / "
            "--prompt-cache-bytes. Cache-hit evidence (usage.prompt_tokens_details."
            "cached_tokens) is only attached to NON-streaming responses in this version -- "
            "the timed TTFT requests here are always streaming (for boundary parity with the "
            "other three contenders), so cached-mode cells fire one additional, untimed, "
            "non-streaming probe request with the identical prompt purely to read that field "
            "as an out-of-band cache-hit proof; it never contributes to a timed metric."
        )

    def version_info(self) -> dict:
        raw = util._run_text(
            ["uv", "run", "--with", "mlx-lm", "python", "-c", "import mlx_lm; print(mlx_lm.__version__)"],
            timeout=60.0,
        )
        return {"name": self.name, "package_version": raw, "invocation": " ".join(_UV_RUN_PREFIX)}

    def resolve_model_field(self, checkpoint: CheckpointRef) -> str:
        return str(checkpoint.snapshot_dir)

    def health_path(self) -> str:
        return "/v1/models"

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
            *_UV_RUN_PREFIX,
            "server",
            "--model",
            model_field,
            "--host",
            host,
            "--port",
            str(port),
            "--temp",
            "0",
            "--top-p",
            "1",
            "--top-k",
            "0",
            "--max-tokens",
            str(max_tokens),
            "--log-level",
            "INFO",
        ]
        command += ["--prompt-cache-size", "0"] if mode == "cold" else ["--prompt-cache-size", "8"]
        return command

    def read_cache_hit_proof(self, instance: ServerInstance, *, stream_result, is_repeat: bool) -> CacheHitProof:
        if not is_repeat:
            return CacheHitProof(
                proved=False,
                source="mlx-lm usage.prompt_tokens_details.cached_tokens (non-stream probe)",
                evidence={"reason": "not a repeat request; nothing to prove yet"},
            )
        payload = dict(instance.extra.get("last_payload") or {})
        status, body, raw = util.post_json_completion(instance.base_url, "/v1/completions", payload)
        cached_tokens = None
        if isinstance(body, dict):
            details = (body.get("usage") or {}).get("prompt_tokens_details") or {}
            cached_tokens = details.get("cached_tokens")
        return CacheHitProof(
            proved=bool(cached_tokens is not None and cached_tokens > 0),
            source="mlx-lm usage.prompt_tokens_details.cached_tokens (non-stream probe)",
            evidence={"probe_status": status, "cached_tokens": cached_tokens, "probe_raw": raw[:500]},
        )

    def read_memory(self, instance: ServerInstance) -> MemoryReading:
        base = super().read_memory(instance)
        base.native_source = None  # mlx_lm.server exposes no memory gauge over HTTP
        return base

    # ---- Division B ("vendor-max exhibition") -- coded, not executed this session --
    def division_b_plan(self) -> dict | None:
        return {
            "checkpoint_path": None,  # no alternate checkpoint was named for mlx-lm
            "description": (
                "'default best' per the registration amendment: mlx-lm has no speculative/"
                "batching speed toggle comparable to the other four, so Division B for it is "
                "mlx_lm.server's own unmodified defaults (temp=0.0 default, prompt cache at its "
                "built-in default rather than Division A's parity-forced 0/8) against the same "
                "shared checkpoint. NOTE this makes mlx-lm's Division-B decode greedy while "
                "some other contenders' Division-B configs sample at a nonzero temperature -- an "
                "inconsistency worth flagging to the coordinator before this actually runs, "
                "since 'default best' most literally means mlx-lm's own defaults rather than an "
                "invented sampling temperature to match the others."
            ),
        }

    def build_division_b_command(
        self, *, checkpoint: CheckpointRef, model_field: str, host: str, port: int, max_tokens: int
    ) -> list[str]:
        return [
            *_UV_RUN_PREFIX,
            "server",
            "--model",
            model_field,
            "--host",
            host,
            "--port",
            str(port),
            "--max-tokens",
            str(max_tokens),
            "--log-level",
            "INFO",
        ]
