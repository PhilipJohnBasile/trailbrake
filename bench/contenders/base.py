"""Shared contender adapter contract.

Every adapter drives its runtime purely as an OpenAI-compatible HTTP server:
spawn the runtime's own `serve`-style CLI as a subprocess, poll until it
answers HTTP, issue streaming /v1/completions requests, and tear the process
down. No adapter imports its runtime as a Python library -- that would make
the harness a white box for some contenders and a black box for others, which
is exactly the asymmetry the registration's fairness controls exist to avoid.

Capability flags (`supports_min_tokens`, `supports_logit_bias_eos_suppression`,
`accepts_token_array_prompt`) record what each adapter's server API *should*
accept per its own source/docs; `run_campaign1.py` always verifies the
outcome post-hoc (exact 256-token count, cache-hit proof) rather than trusting
the flags blindly, and records what actually happened -- never fakes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .. import util

Mode = Literal["cold", "cached"]


@dataclass(frozen=True, slots=True)
class CheckpointRef:
    repo_id: str
    snapshot_dir: Path
    max_position_embeddings: int
    eos_token_id: int | None


@dataclass
class ServerInstance:
    adapter_name: str
    managed: util.ManagedProcess
    base_url: str
    model_field: str
    mode: Mode
    server_start_s: float
    baseline_rss_bytes: int | None
    extra: dict = field(default_factory=dict)


@dataclass
class CacheHitProof:
    proved: bool
    source: str
    evidence: dict


@dataclass
class MemoryReading:
    os_rss_bytes: int | None
    os_rss_delta_bytes: int | None
    native_active_bytes: int | None
    native_peak_bytes: int | None
    native_source: str | None


class ContenderAdapter:
    name: str = "unset"

    # ---- capability declarations (best-effort; always verified post-hoc) --
    def supports_min_tokens(self) -> bool:
        return False

    def supports_logit_bias_eos_suppression(self) -> bool:
        return False

    def accepts_token_array_prompt(self) -> bool:
        return False

    def prompt_cache_semantics(self) -> str:
        raise NotImplementedError

    # ---- version / addressing ---------------------------------------------
    def version_info(self) -> dict:
        raise NotImplementedError

    def resolve_model_field(self, checkpoint: CheckpointRef) -> str:
        raise NotImplementedError

    def max_usable_context(self, checkpoint: CheckpointRef) -> int:
        return checkpoint.max_position_embeddings

    def supports_cell(
        self, checkpoint: CheckpointRef, context_tokens: int, max_tokens: int
    ) -> tuple[bool, str | None]:
        ceiling = self.max_usable_context(checkpoint)
        total = context_tokens + max_tokens
        if total > ceiling:
            return False, (
                f"prompt({context_tokens}) + max_tokens({max_tokens}) = {total} tokens "
                f"exceeds checkpoint native max_position_embeddings={ceiling}; "
                "this is a checkpoint-level ceiling shared by every contender, not "
                f"a {self.name}-specific limitation"
            )
        return True, None

    # ---- process lifecycle --------------------------------------------------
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
        raise NotImplementedError

    def env(self) -> dict:
        return {}

    def request_headers(self) -> dict:
        """Extra HTTP headers this adapter's client requests need (e.g. an
        Authorization bearer token for a server configured to require one).
        Empty by default -- most contenders need none."""
        return {}

    def health_path(self) -> str:
        return "/health"

    def completions_path(self) -> str:
        return "/v1/completions"

    def start(
        self,
        *,
        checkpoint: CheckpointRef,
        host: str,
        port: int,
        context_tokens: int,
        max_tokens: int,
        mode: Mode,
        log_path: Path,
        server_ready_timeout_s: float = 900.0,
    ) -> ServerInstance:
        model_field = self.resolve_model_field(checkpoint)
        command = self.build_command(
            checkpoint=checkpoint,
            model_field=model_field,
            host=host,
            port=port,
            context_tokens=context_tokens,
            max_tokens=max_tokens,
            mode=mode,
        )
        managed = util.spawn(command, log_path=log_path, env=self.env())
        base_url = f"http://{host}:{port}"
        server_start_s = util.wait_for_http_ready(
            managed, base_url + self.health_path(), timeout_s=server_ready_timeout_s
        )
        baseline_rss = util.read_rss_bytes(managed.pid)
        return ServerInstance(
            adapter_name=self.name,
            managed=managed,
            base_url=base_url,
            model_field=model_field,
            mode=mode,
            server_start_s=server_start_s,
            baseline_rss_bytes=baseline_rss,
        )

    def stop(self, instance: ServerInstance) -> None:
        util.terminate(instance.managed)

    # ---- request payload ----------------------------------------------------
    def build_request_payload(
        self,
        *,
        model_field: str,
        prompt_field,
        max_tokens: int,
        eos_token_id: int | None,
    ) -> dict:
        payload = {
            "model": model_field,
            "prompt": prompt_field,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.supports_min_tokens():
            payload["min_tokens"] = max_tokens
        if self.supports_logit_bias_eos_suppression() and eos_token_id is not None:
            payload["logit_bias"] = {str(eos_token_id): -100.0}
        return payload

    # ---- proof of cache hit / memory -----------------------------------------
    def before_repeat_request(self, instance: ServerInstance) -> None:
        """Hook: stash whatever pre-request baseline this adapter needs into
        `instance.extra` right before a timed repeat request is sent, so
        `read_cache_hit_proof` can diff before/after. No-op by default."""
        return None

    def read_cache_hit_proof(
        self, instance: ServerInstance, *, stream_result, is_repeat: bool
    ) -> CacheHitProof:
        return CacheHitProof(
            proved=False,
            source=f"{self.name}: no cache-hit signal implemented",
            evidence={},
        )

    def read_memory(self, instance: ServerInstance) -> MemoryReading:
        rss = util.read_rss_bytes(instance.managed.pid)
        delta = None
        if rss is not None and instance.baseline_rss_bytes is not None:
            delta = rss - instance.baseline_rss_bytes
        return MemoryReading(
            os_rss_bytes=rss,
            os_rss_delta_bytes=delta,
            native_active_bytes=None,
            native_peak_bytes=None,
            native_source=None,
        )

    # ---- Division B ("vendor-max exhibition", registration amendment 2026-07-18) --
    # Coded per the registered plan; NOT executed this session (scheduled
    # separately once the machine frees and this has had a review pass -- none
    # of this has been dry-run-verified the way Division A's commands were).
    def division_b_plan(self) -> dict | None:
        """Return {"checkpoint_path": str|None, "description": str} or None if
        this contender has no distinct Division-B configuration. A None
        `checkpoint_path` means "reuse the shared Division-A checkpoint"
        (e.g. trailbrake, which cannot run the MoE/MTP checkpoints named for
        other vendors). Returning None from this method entirely means this
        contender does not participate in Division B."""
        return None

    def build_division_b_command(
        self, *, checkpoint: CheckpointRef, model_field: str, host: str, port: int, max_tokens: int
    ) -> list[str]:
        raise NotImplementedError

    def start_division_b(
        self,
        *,
        checkpoint: CheckpointRef,
        host: str,
        port: int,
        max_tokens: int,
        log_path: Path,
        server_ready_timeout_s: float = 900.0,
    ) -> ServerInstance:
        """Mirrors start(), but builds the Division-B command instead of
        Division A's parity command. A separate method rather than a branch
        inside start() so Division A's (verified) path is untouched by
        Division B's (unverified) one."""
        model_field = self.resolve_model_field(checkpoint)
        command = self.build_division_b_command(
            checkpoint=checkpoint, model_field=model_field, host=host, port=port, max_tokens=max_tokens
        )
        managed = util.spawn(command, log_path=log_path, env=self.env())
        base_url = f"http://{host}:{port}"
        server_start_s = util.wait_for_http_ready(
            managed, base_url + self.health_path(), timeout_s=server_ready_timeout_s
        )
        baseline_rss = util.read_rss_bytes(managed.pid)
        return ServerInstance(
            adapter_name=self.name,
            managed=managed,
            base_url=base_url,
            model_field=model_field,
            mode="cold",  # division B has no cold/cached axis; placeholder for schema reuse
            server_start_s=server_start_s,
            baseline_rss_bytes=baseline_rss,
        )
