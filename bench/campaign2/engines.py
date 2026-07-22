"""Engine adapters for campaign 2.

Campaign 1's `bench.contenders.ContenderAdapter` contract (checkpoint-ref
with `max_position_embeddings` read from an MLX `config.json`, a `mode:
cold|cached` axis, `supports_min_tokens`/`accepts_token_array_prompt`
capability flags aimed at forcing an EXACT decode length for speed parity)
is purpose-built for campaign 1's paired parity ladder. Campaign 2 measures
CAPABILITY under a wall-clock budget, not speed parity, and has only two
engines that are not even serving the same model family -- so this module
defines a smaller, purpose-built `EngineAdapter` contract instead of
stretching campaign 1's, while still reusing its process-lifecycle
primitives (`bench.util.spawn` / `wait_for_http_ready` / `terminate`) and,
for trailbrake specifically, its existing adapter (`TrailbrakeAdapter`) for
everything that IS shared: process build/version/cache-hit-proof.

Both engines are driven purely as OpenAI-compatible HTTP servers over
`/v1/chat/completions`, exactly like campaign 1's contenders -- see each
adapter's `prompt_cache_semantics` docstring-equivalent notes below for the
one place they genuinely differ from campaign 1's completions-shaped
request: campaign 2 always uses the CHAT endpoint (a single user message per
turn) so each engine renders its own native chat template over an identical
instruction string, rather than sending a raw, template-free completion
string (see the registration amendment's "chat vs completions" note for why).
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import util
from ..contenders.trailbrake import TrailbrakeAdapter

# TB_ILIRIA_REPO: local checkout of the sibling iliria engine repo (a
# SEPARATE repo from this one). Defaults to a `~/git/iliria` sibling checkout
# convention; override via env var for any other layout.
_ILIRIA_REPO = Path(os.environ.get("TB_ILIRIA_REPO", "~/git/iliria")).expanduser()
_ILI_C_DIR = _ILIRIA_REPO / "c"
_RUN_M5MAX_SERVE_SH = _ILI_C_DIR / "run-m5max-serve.sh"

# Shared serving context ceiling for THIS machine (a coincidence worth citing,
# not assumed): trailbrake's Qwen3-32B-4bit checkpoint has
# max_position_embeddings=40960 (bench/run_campaign1.py's resolve_checkpoint,
# confirmed campaign-1 finding); iliria's own production launcher
# (run-m5max-serve.sh) configures --ctx 40960 for the on-disk GLM-5.2 744B
# checkpoint too (ILI_CTX default), even though that checkpoint's own
# config.json declares max_position_embeddings=1048576 natively -- 40960 is
# this DEPLOYMENT's configured ceiling, not the architecture's theoretical
# maximum. Campaign 2 treats 40960 as "each engine's max usable context" for
# sizing the analysis tier and the per-cell max_tokens safety cap (see
# run_campaign2.py's compute_max_tokens_safety_cap).
SHARED_CONTEXT_WINDOW = 40960

DEFAULT_TB_SNAPSHOT = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/"
    "snapshots/bcaaf7f538adf166c1080a2befdb4f6019f66639"
).expanduser()
# TB_ILIRIA_MODEL: local path to the iliria-side checkpoint used for this
# campaign (a large, non-HF-cache model directory) -- override for any other
# machine's layout; the CLI's own --iliria-model flag overrides this default
# directly (see run_campaign2.py's argument parser).
DEFAULT_ILIRIA_MODEL = Path(
    os.environ.get("TB_ILIRIA_MODEL", "~/models/GLM-5.2-colibri-int4-with-int8-mtp")
).expanduser()

# Registration-cited throughput estimates (the campaign notes capability-frontier-
# registration.md: "GLM-5.2 744B (iliria, ~1.6 tok/s) ... trailbrake's Qwen3-32B
# (~26 tok/s)"), used ONLY to size a generous per-cell `max_tokens` SAFETY CAP
# so a server-side hard token limit does not fire before the wall-clock
# budget does. The actual stopping mechanism is the client-side deadline in
# run_campaign2.py's streaming loop, never this estimate -- see
# compute_max_tokens_safety_cap's docstring.
ESTIMATED_TOKENS_PER_SECOND = {"trailbrake": 26.0, "iliria": 1.6}


@dataclass
class EngineRef:
    name: str
    model_path: Path
    context_window: int = SHARED_CONTEXT_WINDOW
    est_tokens_per_second: float = 0.0


@dataclass
class EngineInstance:
    name: str
    managed: util.ManagedProcess
    base_url: str
    model_field: str
    server_start_s: float
    baseline_rss_bytes: int | None
    extra: dict = field(default_factory=dict)


class EngineAdapter:
    name: str = "unset"

    def version_info(self) -> dict:
        raise NotImplementedError

    def resolve_model_field(self, engine_ref: EngineRef) -> str:
        raise NotImplementedError

    def build_command(self, *, engine_ref: EngineRef, host: str, port: int) -> list[str]:
        raise NotImplementedError

    def env(self, *, engine_ref: EngineRef, host: str, port: int) -> dict:
        return {}

    def request_headers(self) -> dict:
        return {}

    def health_path(self) -> str:
        return "/health"

    def chat_completions_path(self) -> str:
        return "/v1/chat/completions"

    def supports_cache_slot(self) -> bool:
        return False

    def build_chat_payload(
        self, *, model_field: str, messages: list[dict], max_tokens: int, cache_slot: int | None = None
    ) -> dict:
        """Deliberately minimal and identical in spirit for both engines:
        temperature=0.0/top_p=1.0 always (registration: "Greedy where scoring
        needs determinism ... answers are judged on CONTENT"), streamed, with
        usage accounting requested. Neither engine is sent `seed`, `stop`,
        `logprobs`, or penalty fields -- iliria's /v1/chat/completions
        rejects all four with an explicit 400 (openai_server.py
        generation_options()), and rather than special-case trailbrake to
        accept a superset, campaign 2 simply never sends fields that are not
        universally supported by both engines' HTTP APIs."""
        payload: dict[str, Any] = {
            "model": model_field,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if cache_slot is not None and self.supports_cache_slot():
            payload["cache_slot"] = cache_slot
        return payload

    def read_cache_hit_evidence(self, instance: EngineInstance, *, usage: dict, log_tail: str) -> dict:
        """Best-effort, proof-or-UNPROVEN like campaign 1's CacheHitProof --
        never assumed. See each subclass for its own evidence source."""
        return {"proved": False, "source": f"{self.name}: no cache-hit signal implemented", "evidence": {}}

    def start(self, *, engine_ref: EngineRef, host: str, port: int, log_path: Path, server_ready_timeout_s: float) -> EngineInstance:
        model_field = self.resolve_model_field(engine_ref)
        command = self.build_command(engine_ref=engine_ref, host=host, port=port)
        managed = util.spawn(command, log_path=log_path, env=self.env(engine_ref=engine_ref, host=host, port=port))
        base_url = f"http://{host}:{port}"
        server_start_s = util.wait_for_http_ready(managed, base_url + self.health_path(), timeout_s=server_ready_timeout_s)
        baseline_rss = util.read_rss_bytes(managed.pid)
        return EngineInstance(
            name=self.name, managed=managed, base_url=base_url, model_field=model_field,
            server_start_s=server_start_s, baseline_rss_bytes=baseline_rss,
        )

    def stop(self, instance: EngineInstance) -> None:
        util.terminate(instance.managed)


class TrailbrakeEngineAdapter(EngineAdapter):
    """Thin campaign-2 wrapper around bench.contenders.trailbrake.
    TrailbrakeAdapter: reuses ITS process-lifecycle plumbing (build_command,
    version_info, resolve_model_field, request_headers, read_cache_hit_proof)
    verbatim, since none of that is campaign-1-specific -- only the per-cell
    REQUEST shape (chat, not completions) is written fresh here. Always
    started in "cached" mode (prompt cache stays ON, i.e. `--no-prompt-cache`
    is never passed) -- see the registration amendment's note on why both
    engines keep default caching on for campaign 2, unlike campaign 1's
    explicit cold/cached axis."""

    name = "trailbrake"

    def __init__(self) -> None:
        self._delegate = TrailbrakeAdapter()

    def version_info(self) -> dict:
        return self._delegate.version_info()

    def resolve_model_field(self, engine_ref: EngineRef) -> str:
        from ..contenders.base import CheckpointRef

        ref = CheckpointRef(
            repo_id="mlx-community/Qwen3-32B-4bit", snapshot_dir=engine_ref.model_path,
            max_position_embeddings=engine_ref.context_window, eos_token_id=None,
        )
        return self._delegate.resolve_model_field(ref)

    def build_command(self, *, engine_ref: EngineRef, host: str, port: int) -> list[str]:
        from ..contenders.base import CheckpointRef

        ref = CheckpointRef(
            repo_id="mlx-community/Qwen3-32B-4bit", snapshot_dir=engine_ref.model_path,
            max_position_embeddings=engine_ref.context_window, eos_token_id=None,
        )
        # context_tokens=window, max_tokens=0 -> `--context {window}` exactly;
        # mode="cached" -> --no-prompt-cache is NOT passed (cache stays on).
        return self._delegate.build_command(
            checkpoint=ref, model_field=self.resolve_model_field(engine_ref), host=host, port=port,
            context_tokens=engine_ref.context_window, max_tokens=0, mode="cached",
        )

    def health_path(self) -> str:
        return self._delegate.health_path()

    def request_headers(self) -> dict:
        return self._delegate.request_headers()

    def read_cache_hit_evidence(self, instance: EngineInstance, *, usage: dict, log_tail: str) -> dict:
        proof = self._delegate.read_cache_hit_proof(
            instance, stream_result=_UsageOnlyStreamResult(usage), is_repeat=True
        )
        return {"proved": proof.proved, "source": proof.source, "evidence": proof.evidence}


class _UsageOnlyStreamResult:
    """Duck-typed shim so TrailbrakeAdapter.read_cache_hit_proof (which only
    reads `stream_result.usage`) can be reused without importing campaign 1's
    full StreamResult dataclass here."""

    def __init__(self, usage: dict) -> None:
        self.usage = usage


class IliriaEngineAdapter(EngineAdapter):
    """iliria (GLM-5.2 744B) via its own production launcher,
    c/run-m5max-serve.sh, in the iliria repo (a SEPARATE repo from this
    one, see TB_ILIRIA_REPO above -- see the campaign notes capability-frontier-
    registration.md's amendment for how that was located and read).

    build_command runs the launcher script itself (not a hand-rolled `illi
    serve ...` invocation) so campaign 2 never re-derives this machine's
    measured M5-Max tuning flags (METAL_PREFILL, PIPE, OMP thread count,
    AUTOPIN, etc.) -- those all come from run-m5max-serve.sh's own defaults,
    which already do their own `cd c/ && exec ./illi serve ...`, sidestepping
    any cwd-handling this adapter would otherwise need. Per-run overrides
    (host, port, kv-slots, ctx, ngen) are passed as ILI_* environment
    variables, exactly the mechanism the script itself reads them through.
    """

    name = "iliria"

    def __init__(self, model_id: str = "glm-5.2-iliria", kv_slots: int = 2, ngen: int = 4096) -> None:
        self.model_id = model_id
        # kv_slots=2 matches the launcher's (run-m5max-serve.sh) own default.
        # An earlier build of this adapter deliberately forced kv_slots=1 so
        # a task's repeated budget replays would share one warm slot under
        # the (now superseded) tiered-per-budget-replay protocol. The
        # checkpointed protocol (default, per external review, 2026-07-19) sends
        # exactly ONE request per task -- there is no replay to keep warm or
        # cold, so that rationale no longer applies, and the tool's own
        # recommended default is used instead absent a reason to deviate.
        self.kv_slots = kv_slots
        # ngen is iliria's server-side HARD CEILING on any single response
        # (openai_server.py's --max-tokens / ILI_NGEN); sized generously
        # (see run_campaign2.compute_max_tokens_safety_cap) so it is not what
        # actually stops generation at budget.
        self.ngen = ngen

    def version_info(self) -> dict:
        commit = None
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=_ILIRIA_REPO, capture_output=True, text=True, timeout=5, check=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError, subprocess.CalledProcessError):
            pass
        return {
            "name": self.name,
            "repo": str(_ILIRIA_REPO),
            "source_commit": commit,
            "server_entry_point": "c/run-m5max-serve.sh (execs ./illi serve; HTTP gateway documented in "
                                   "c/openai_server.py, README.md's 'Serving: OpenAI-compatible API' section)",
            "python": sys.executable,
        }

    def resolve_model_field(self, engine_ref: EngineRef) -> str:
        return self.model_id

    def build_command(self, *, engine_ref: EngineRef, host: str, port: int) -> list[str]:
        return ["/bin/bash", str(_RUN_M5MAX_SERVE_SH), str(engine_ref.model_path)]

    def env(self, *, engine_ref: EngineRef, host: str, port: int) -> dict:
        return {
            "ILI_HOST": host,
            "ILI_PORT": str(port),
            "ILI_MODEL_ID": self.model_id,
            "ILI_KV_SLOTS": str(self.kv_slots),
            "ILI_CTX": str(engine_ref.context_window),
            "ILI_NGEN": str(self.ngen),
            "ILI_THINK": "0",  # thinking off by default anyway; explicit for auditability
            "ILI_API_KEY": "",  # no auth for a loopback-only campaign server
        }

    def health_path(self) -> str:
        return "/health"

    def supports_cache_slot(self) -> bool:
        return True

    def read_cache_hit_evidence(self, instance: EngineInstance, *, usage: dict, log_tail: str) -> dict:
        # openai_server.py has no `usage.prompt_cache_hit`-style field; the
        # only documented evidence is the serve log's own
        # "[API] KV slot S prefix P/N token, prefill K" line (parsed the same
        # way c/scripts/serve_gate.py does). Best-effort substring/regex scan
        # over the tail of this cell's own log slice -- proof-or-UNPROVEN,
        # never assumed.
        import re

        match = None
        for match in re.finditer(r"\[API\] KV slot (\d+) prefix (\d+)/(\d+) token, prefill (\d+)", log_tail):
            pass  # take the LAST match in this cell's log slice
        if match is None:
            return {
                "proved": False,
                "source": "iliria server log '[API] KV slot ...' line (not found in this cell's log slice)",
                "evidence": {},
            }
        slot, prefix, prompt_tokens, prefill = match.groups()
        return {
            "proved": int(prefill) < int(prompt_tokens),
            "source": "iliria server log '[API] KV slot S prefix P/N token, prefill K' line",
            "evidence": {
                "slot": int(slot), "prefix_tokens": int(prefix), "prompt_tokens": int(prompt_tokens),
                "prefill_tokens": int(prefill),
            },
        }


ENGINE_REGISTRY: dict[str, type[EngineAdapter]] = {
    "trailbrake": TrailbrakeEngineAdapter,
    "iliria": IliriaEngineAdapter,
}

DEFAULT_MODEL_PATHS: dict[str, Path] = {
    "trailbrake": DEFAULT_TB_SNAPSHOT,
    "iliria": DEFAULT_ILIRIA_MODEL,
}
