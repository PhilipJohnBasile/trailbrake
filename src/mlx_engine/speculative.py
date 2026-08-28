# Portions of this file are adapted from ml-explore/mlx-lm
# (https://github.com/ml-explore/mlx-lm), Copyright (c) Apple Inc.,
# licensed under the MIT License. See THIRD_PARTY_LICENSES.
"""Opt-in external-drafter speculative decoding for the serving path.

OFF by default. Set TB_DRAFT_MODEL to an absolute path to a draft-model
snapshot directory to turn it on; TB_NUM_DRAFT_TOKENS (default 3, matching
mlx_lm.generate's own CLI default and bench/spec_decode/common.py's
DEFAULT_NUM_DRAFT_TOKENS) controls how many tokens the draft model proposes
per round. Unset TB_DRAFT_MODEL (the default) leaves the normal
InferenceEngine/no-mlx-lm serving path in engine.py completely untouched --
cli.py's serve_command is the only caller that chooses between the two
engine implementations, and it chooses this one only when
SpeculativeConfig.from_env().enabled is True.

THE CERTIFIED RESULT THIS WIRES, NOT A NEW ONE: bench/spec_decode/
run_spec_decode.py measured a REAL (GPU, not --self-test) run of exactly the
call this module makes -- mlx_lm.generate.stream_generate(..., draft_model=
<Qwen3-0.6B-4bit>, num_draft_tokens=3) against a Qwen3-32B-4bit target on
trailbrake's own coding-tier prompt -- and recorded
(bench/spec_decode/results/spec_decode_results.json): 25.5 -> 50.4 median
decode tok/s (1.97x speedup), 73.3% draft-token acceptance rate, and 256/256
generated tokens identical to plain greedy decoding EXCEPT ONE (generated-
token index 23, reproduced on all 3 repeat runs of each variant).
bench/spec_decode/logit_gap_check.py root-caused that one divergence to
floating-point non-associativity between a batched verify forward pass and
sequential single-token decode -- logit gap 0.0 at the divergence point,
both tokens argmax-adjacent in bf16 ("benign_near_tie", not a correctness
bug -- see bench/spec_decode/results/logit_gap_check_results.json).

**Treat this mode as QUALITY-EQUIVALENT to the dense baseline, not
bit-identical.** That is a documentation/expectation-setting distinction,
not a defect being papered over: mlx-lm's target model verifies every
drafted token against its own greedy choice by construction, so divergence
should be vanishingly rare, but this project has one empirical, benign
counterexample and says so rather than claiming losslessness it has not
proven. See the sibling engine's ops/canary/ for the guarded-canary control-plane
that gates real traffic to this mode behind that same evidence file.

Two deliberate scope limits, both enforced (not silently ignored) by
`SpeculativeEngine.stream_generate`:

  1. No trailbrake-style exact-repeat-prompt KV cache reuse ("KV-resume" -- see
     engine.py's InferenceEngine._prefill). That is a separate, already-
     proven capability of the default (non-drafter) serving path; composing
     the two certified wins was out of scope for this change.
     `_last_prompt_cache_hit` is therefore always False here.
  2. Greedy decoding only (temperature=0.0, top_p=1.0, min_tokens=0) -- the
     only configuration the certified result above actually measured. A
     request that asks for anything else with the drafter enabled raises
     ValueError (-> HTTP 400 via server.py's existing exception handling)
     rather than silently running an unverified configuration.

Lazy mlx_lm import (mirrors bench/spec_decode/_mlx_lm_worker.py's own
convention EXACTLY, for the same reason: trailbrake deliberately has
no mlx-lm *runtime* dependency -- pyproject.toml's core `dependencies` list
does not include it; mlx-lm is listed only under the `spec-decode` optional-
dependencies extra, `pip install trailbrake[spec-decode]`). `mlx_lm`
is only ever imported inside `SpeculativeEngine.__init__`'s default-argument
branch -- never at module load time, and never at all unless
TB_DRAFT_MODEL is actually set. Every test in tests/test_speculative.py
injects a fake `loader`/`generate_fn` instead, so the test suite never needs
mlx-lm installed.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import mlx.core as mx

from .config import EngineConfig, ModelConfig
from .engine import GenerationStats
from .hardware import HardwareProfile
from .telemetry import _mlx_memory_stats, _process_memory_stats

DRAFT_MODEL_ENV_VAR = "TB_DRAFT_MODEL"
NUM_DRAFT_TOKENS_ENV_VAR = "TB_NUM_DRAFT_TOKENS"

# Matches mlx_lm.generate's own CLI default (--num-draft-tokens) and
# bench/spec_decode/common.py's DEFAULT_NUM_DRAFT_TOKENS -- not an
# independently invented number, and the exact value the certified bench
# result (see module docstring) was measured at.
DEFAULT_NUM_DRAFT_TOKENS = 3


@dataclass(frozen=True, slots=True)
class SpeculativeConfig:
    """Env-driven config -- mirrors config.py's SKIP_LAYERS_ENV_VAR /
    parse_skip_layers convention: unset/empty is the on/off switch, parsing
    lives in one place, and the mechanism is otherwise inert unless a human
    deliberately sets the env var."""

    draft_model_path: Path | None
    num_draft_tokens: int

    @property
    def enabled(self) -> bool:
        return self.draft_model_path is not None

    @classmethod
    def from_env(cls, env: "dict[str, str] | None" = None) -> "SpeculativeConfig":
        """`env` is injectable purely so tests can pass a scratch dict
        instead of mutating process-wide os.environ; production call sites
        (cli.py) never pass it."""
        source = env if env is not None else os.environ
        num_draft_tokens = DEFAULT_NUM_DRAFT_TOKENS
        raw_num = source.get(NUM_DRAFT_TOKENS_ENV_VAR)
        if raw_num is not None and raw_num.strip():
            try:
                num_draft_tokens = int(raw_num.strip())
            except ValueError as error:
                raise ValueError(
                    f"{NUM_DRAFT_TOKENS_ENV_VAR} must be an integer, got {raw_num!r}"
                ) from error
            if num_draft_tokens < 1:
                raise ValueError(f"{NUM_DRAFT_TOKENS_ENV_VAR} must be >= 1, got {num_draft_tokens}")

        raw_path = source.get(DRAFT_MODEL_ENV_VAR)
        if raw_path is None or not raw_path.strip():
            return cls(draft_model_path=None, num_draft_tokens=num_draft_tokens)

        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            raise ValueError(f"{DRAFT_MODEL_ENV_VAR} must be an absolute path, got {raw_path!r}")
        return cls(draft_model_path=path, num_draft_tokens=num_draft_tokens)


def _reconstruct_acceptance_rate(
    from_draft_flags: list[bool], *, num_draft_tokens: int, max_tokens: int
) -> float | None:
    """Exact accepted/proposed accounting from mlx-lm's own
    speculative_generate_step output stream (one bool per emitted token --
    True iff that token was an accepted draft token). This is the SAME
    round-by-round reconstruction bench/spec_decode/common.py's
    `compute_acceptance_stats` performs -- see that function's docstring for
    the full derivation (per round, the draft model proposes
    `num_draft = min(remaining_budget, num_draft_tokens)` tokens, verified in
    ONE target forward call, yielding zero or more `True`s then, unless the
    budget was hit exactly, one `False` correction/bonus token) -- duplicated
    here in a smaller form purely for module independence: src/ does not
    import from bench/ (bench is not part of the installable package -- see
    pyproject.toml's `[tool.hatch.build.targets.wheel]` packages list).

    Deliberately softer than bench's own version in one way: a malformed
    stream (one that violates the "some True's then one False" round shape)
    returns None instead of raising. Bench raises because a malformed
    stream there means the harness itself has a bug worth surfacing loudly;
    here, this is a best-effort TELEMETRY computation running inside a real
    request -- it must never take down a response over an accounting
    mismatch. Also returns None (never NaN) when zero tokens were proposed,
    so this always round-trips through `json.dumps` cleanly.
    """
    ntoks = 0
    accepted = 0
    proposed = 0
    index = 0
    total = len(from_draft_flags)
    while ntoks < max_tokens and index < total:
        num_draft = min(max_tokens - ntoks, num_draft_tokens)
        proposed += num_draft
        accepted_this_round = 0
        while accepted_this_round < num_draft and index < total and from_draft_flags[index]:
            accepted_this_round += 1
            accepted += 1
            ntoks += 1
            index += 1
        if ntoks >= max_tokens:
            break
        if index < total:
            if from_draft_flags[index]:
                return None  # malformed stream -- see docstring; never crash a request over telemetry
            ntoks += 1
            index += 1
    return accepted / proposed if proposed else None


class SpeculativeEngine:
    """Drop-in substitute for InferenceEngine's server-facing surface (see
    server.py's `make_handler`/`serve`, which are otherwise unchanged and
    duck-type whatever `engine` object cli.py's serve_command constructs).
    Active only when `SpeculativeConfig.enabled` is True. See module
    docstring for the certified result this wires and its two deliberate
    scope limits.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        engine_config: EngineConfig,
        hardware: HardwareProfile,
        spec_config: SpeculativeConfig,
        *,
        loader: "Callable[[str], tuple[Any, Any]] | None" = None,
        generate_fn: "Callable[..., Iterator[Any]] | None" = None,
    ) -> None:
        if not spec_config.enabled:
            raise ValueError(
                "SpeculativeEngine requires an enabled SpeculativeConfig "
                f"({DRAFT_MODEL_ENV_VAR} must be set) -- cli.py's serve_command "
                "should never construct this class otherwise."
            )
        self.model_config = model_config
        self.engine_config = engine_config
        self.hardware = hardware
        self.spec_config = spec_config

        # No trailbrake-style KV pool to report for this path -- see class
        # docstring point 1. server.py's memory_telemetry.snapshot() already
        # degrades gracefully on an empty list (KvPoolStats(entries=0,
        # allocated_bytes=0, source=None) -- see telemetry.py's
        # _kv_pool_stats), so this is a documented observability gap, not a
        # crash risk. Named `cache_entries` to match InferenceEngine's own
        # multi-slot prompt cache's telemetry property (engine.py) -- the two
        # engines are duck-typed against the same name by server.py's GET
        # handlers, one always empty, one a flattened multi-slot view.
        self.cache_entries: list = []
        self._last_prompt_tokens = 0
        self._last_prompt_cache_hit = False  # always -- see class docstring point 1
        self._last_finish_reason = "length"
        self._last_draft_acceptance_rate: float | None = None
        # No matched-prefix concept either (point 1 again) -- deliberately
        # left unset rather than pinned to 0: server.py reads this via
        # getattr(engine, "_last_matched_prefix_tokens", None), so an honest
        # "not applicable" (None) surfaces over HTTP instead of a
        # misleading "matched zero tokens" measurement that was never taken.

        if loader is None or generate_fn is None:
            # Real production path -- lazy import, see module docstring.
            import mlx_lm as _mlx_lm
            from mlx_lm.generate import stream_generate as _mlx_lm_stream_generate

            loader = loader or _mlx_lm.load
            generate_fn = generate_fn or _mlx_lm_stream_generate

        self._generate_fn = generate_fn
        self._target_model, self._tokenizer = loader(str(model_config.model_path))
        assert spec_config.draft_model_path is not None  # SpeculativeConfig.enabled already checked this
        self._draft_model, draft_tokenizer = loader(str(spec_config.draft_model_path))
        # Mirrors bench/spec_decode/_mlx_lm_worker.py's own check verbatim:
        # refuse a drafter/target vocab mismatch rather than silently
        # drafting tokens the target's tokenizer cannot interpret consistently.
        if draft_tokenizer.vocab_size != self._tokenizer.vocab_size:
            raise ValueError("Draft model tokenizer does not match target model tokenizer.")

    def stream_generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        min_tokens: int = 0,
    ) -> Iterator[tuple[str, int]]:
        if not stop_on_eos:
            raise ValueError(
                "SpeculativeEngine does not support stop_on_eos=False (mlx_lm.generate."
                "stream_generate always stops on EOS; trailbrake's own HTTP server never requests "
                "otherwise -- see server.py's _generation_args)."
            )
        if min_tokens > 0:
            raise ValueError(
                "min_tokens > 0 is not yet supported with the speculative drafter enabled "
                "-- the certified bench result never exercised it (see module docstring)."
            )
        if temperature != 0.0 or top_p != 1.0:
            raise ValueError(
                "The speculative drafter path only supports greedy decoding (temperature=0.0, "
                "top_p=1.0) -- the certified bench result (see module docstring) was measured "
                "at greedy only; refusing to run an unverified sampling configuration rather "
                "than silently doing so."
            )
        if max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")

        self._last_finish_reason = "length"
        self._last_draft_acceptance_rate = None
        self._last_prompt_cache_hit = False

        # Mirrors mlx_lm.generate.stream_generate's own special-token
        # heuristic exactly (and _mlx_lm_worker.py's copy of it) -- computed
        # here (not left to the generate_fn call below) purely so
        # `_last_prompt_tokens` is correct even in the zero-response edge
        # case (max_tokens==0, or an immediate first-token EOS), matching
        # engine.py's InferenceEngine which sets it right after encoding,
        # before generation starts.
        add_special_tokens = (
            self._tokenizer.bos_token is None or not prompt.startswith(self._tokenizer.bos_token)
        )
        prompt_ids = self._tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        self._last_prompt_tokens = len(prompt_ids)
        if not prompt_ids:
            raise ValueError("Prompt must encode to at least one token")
        if len(prompt_ids) + max_tokens > self.engine_config.context_length:
            raise ValueError("Prompt plus requested output exceeds configured context length")
        if max_tokens == 0:
            return

        from_draft_flags: list[bool] = []
        response = None
        for response in self._generate_fn(
            self._target_model,
            self._tokenizer,
            prompt,
            max_tokens=max_tokens,
            draft_model=self._draft_model,
            num_draft_tokens=self.spec_config.num_draft_tokens,
        ):
            from_draft_flags.append(bool(response.from_draft))
            yield response.text, response.token

        if response is not None:
            self._last_finish_reason = response.finish_reason or "length"
        self._last_draft_acceptance_rate = _reconstruct_acceptance_rate(
            from_draft_flags, num_draft_tokens=self.spec_config.num_draft_tokens, max_tokens=max_tokens
        )

    def generate_with_stats(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
        min_tokens: int = 0,
    ) -> tuple[str, GenerationStats]:
        """Mirrors engine.py's InferenceEngine.generate_with_stats formula
        EXACTLY (same decode_tokens_per_second/TTFT boundary -- the first
        emitted token anchors the end of prefill/start of decode) so the two
        engines' telemetry are always comparable."""
        mx.reset_peak_memory()
        started = time.perf_counter()
        first_at: float | None = None
        parts: list[str] = []
        count = 0
        for text, _ in self.stream_generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_on_eos=stop_on_eos,
            min_tokens=min_tokens,
        ):
            if first_at is None:
                first_at = time.perf_counter()
            parts.append(text)
            count += 1
        finished = time.perf_counter()
        first_at = first_at or finished
        decode_seconds = max(0.0, finished - first_at)
        measured_decode_tokens = max(0, count - 1)
        mlx_memory = _mlx_memory_stats()
        process_memory = _process_memory_stats()
        stats = GenerationStats(
            prompt_tokens=self._last_prompt_tokens,
            matched_prefix_tokens=0,
            prefilled_tokens=self._last_prompt_tokens,
            generated_tokens=count,
            prompt_cache_hit=False,
            finish_reason=self._last_finish_reason,
            time_to_first_token_seconds=first_at - started,
            decode_seconds=decode_seconds,
            decode_tokens_per_second=(
                measured_decode_tokens / decode_seconds if decode_seconds > 0 else 0.0
            ),
            peak_memory_bytes=mlx_memory.peak_bytes or 0,
            draft_acceptance_rate=self._last_draft_acceptance_rate,
            mlx_active_memory_bytes=mlx_memory.active_bytes,
            mlx_cache_memory_bytes=mlx_memory.cache_bytes,
            mlx_active_plus_cache_bytes=mlx_memory.active_plus_cache_bytes,
            process_phys_footprint_bytes=process_memory.phys_footprint_bytes,
            process_lifetime_max_phys_footprint_bytes=(
                process_memory.lifetime_max_phys_footprint_bytes
            ),
        )
        return "".join(parts), stats


def load_speculative_engine(
    hardware: HardwareProfile,
    model_path: "str | Path",
    engine_config: EngineConfig,
    spec_config: SpeculativeConfig,
) -> SpeculativeEngine:
    """Mirrors engine.py's own `load_engine` factory shape exactly."""
    return SpeculativeEngine(ModelConfig.load(model_path), engine_config, hardware, spec_config)
