from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .. import util
from .base import CacheHitProof, CheckpointRef, ContenderAdapter, MemoryReading, Mode, ServerInstance

_SETTINGS_PATH = Path("~/.omlx/settings.json").expanduser()

_CACHE_LOG_KEYWORDS = (
    "cache hit",
    "cache_hit",
    "ssd cache",
    "paged cache",
    "prefix cache",
    "reused",
    "cache reuse",
)


class OMLXAdapter(ContenderAdapter):
    name = "omlx"

    def __init__(self, ssd_cache_root: Path | None = None) -> None:
        self._ssd_cache_root = ssd_cache_root or Path(tempfile.gettempdir()) / "trailbrake-campaign1-omlx-ssd-cache"

    def supports_min_tokens(self) -> bool:
        return True  # attempted; verified post-hoc via completion_tokens count

    def supports_logit_bias_eos_suppression(self) -> bool:
        return True  # attempted; verified post-hoc

    def accepts_token_array_prompt(self) -> bool:
        return True  # attempted; verified post-hoc, falls back to text on HTTP 400

    def prompt_cache_semantics(self) -> str:
        return (
            "Multi-model LRU server with an optional paged SSD KV cache "
            "(--paged-ssd-cache-dir, oMLX's headline feature per the coordinator's brief). "
            "--no-cache disables it for cold-mode boots (the underlying mlx-lm BatchGenerator "
            "still manages in-memory KV state per the CLI help, but that state cannot survive "
            "cold mode's fresh-process-per-rep boundary anyway). Models are discovered from "
            "the standard HF cache by repo id (--hf-cache, default on) rather than passed as a "
            "serve argument, so the first request against a freshly booted process also pays "
            "model-load time -- server_start_s here only proves the HTTP listener is up, and "
            "model load for omlx is bundled into first_request_ttft_ms, documented in the "
            "manifest rather than invented as a separate number."
        )

    def version_info(self) -> dict:
        version = util._run_text(["omlx", "--version"]) or "unknown"
        return {"name": self.name, "package_version": version}

    def resolve_model_field(self, checkpoint: CheckpointRef) -> str:
        # Confirmed via the smoke run's actual 404 body ("Model
        # 'mlx-community/Qwen3-0.6B-4bit' not found. Available models: ...
        # mlx-community--Qwen3-0.6B-4bit ..."): omlx's own model registry
        # keys models by the HF cache directory's literal "org--name" form,
        # not the "org/name" repo id -- --hf-cache discovery does not
        # normalize the separator back to a slash. Replace, don't assume.
        return checkpoint.repo_id.replace("/", "--")

    def health_path(self) -> str:
        return "/health"

    @staticmethod
    def _configured_api_key() -> str | None:
        # ~/.omlx/settings.json is a persistent, machine-wide config this
        # adapter does not own or want to modify. Discovered live during the
        # smoke run: this machine's omlx has auth.skip_api_key_verification
        # = false with a configured auth.api_key, so every request (not just
        # server startup) 401s unless both the server is told the key
        # (--api-key) AND this adapter's own HTTP client sends it back
        # (request_headers() below). Read dynamically rather than hardcoding
        # the machine's configured key value into source control.
        try:
            settings = json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        auth = settings.get("auth") or {}
        if auth.get("skip_api_key_verification"):
            return None
        return auth.get("api_key") or None

    def request_headers(self) -> dict:
        key = self._configured_api_key()
        return {"Authorization": f"Bearer {key}"} if key else {}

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
            "omlx",
            "serve",
            "--host",
            host,
            "--port",
            str(port),
            "--log-level",
            "info",
            "--max-concurrent-requests",
            "1",
        ]
        key = self._configured_api_key()
        if key:
            command += ["--api-key", key]
        if mode == "cold":
            command.append("--no-cache")
        else:
            cache_dir = self._ssd_cache_root / f"run-{port}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            command += ["--paged-ssd-cache-dir", str(cache_dir)]
        return command

    def read_cache_hit_proof(self, instance: ServerInstance, *, stream_result, is_repeat: bool) -> CacheHitProof:
        if not is_repeat:
            return CacheHitProof(
                proved=False,
                source="omlx server log (keyword heuristic)",
                evidence={"reason": "not a repeat request; nothing to prove yet"},
            )
        try:
            log_text = instance.managed.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            return CacheHitProof(
                proved=False, source="omlx server log", evidence={"reason": f"could not read log: {error}"}
            )
        tail = log_text[-8000:].lower()
        matched = [kw for kw in _CACHE_LOG_KEYWORDS if kw in tail]
        return CacheHitProof(
            proved=bool(matched),
            source="omlx server log (substring heuristic over the last 8000 chars, no documented "
            "machine-readable cache-hit API found for this version)",
            evidence={"matched_keywords": matched},
        )

    def read_memory(self, instance: ServerInstance) -> MemoryReading:
        base = super().read_memory(instance)
        base.native_source = None  # no documented memory gauge found on this omlx version's HTTP API
        return base

    # ---- Division B ("vendor-max exhibition") -- coded, not executed this session --
    def division_b_plan(self) -> dict | None:
        return {
            "checkpoint_path": None,  # no alternate checkpoint was named for omlx
            "description": (
                "'batching+SSD cache ON' per the registration amendment: --max-concurrent-"
                "requests raised to its own default (8) instead of Division A's parity-forced "
                "1, and --paged-ssd-cache-dir enabled (omlx's headline feature). UNVERIFIED: "
                "not dry-run or executed this session."
            ),
        }

    def build_division_b_command(
        self, *, checkpoint: CheckpointRef, model_field: str, host: str, port: int, max_tokens: int
    ) -> list[str]:
        cache_dir = self._ssd_cache_root / f"division-b-run-{port}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        command = [
            "omlx",
            "serve",
            "--host",
            host,
            "--port",
            str(port),
            "--log-level",
            "info",
            "--paged-ssd-cache-dir",
            str(cache_dir),
        ]
        key = self._configured_api_key()
        if key:
            command += ["--api-key", key]
        return command
