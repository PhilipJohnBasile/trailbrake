from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from typing import Iterator

import mlx.core as mx
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from .attention_backends import select_attention_backend
from .config import EngineConfig, ModelConfig
from .hardware import HardwareProfile
from .memory import (
    MemoryPlan,
    _resolve_prompt_cache_slot_count,
    apply_memory_plan,
    build_memory_plan,
)
from .models import create_model
from .sampling import sample, validate_sampling
from .telemetry import _mlx_memory_stats, _process_memory_stats
from .weights import load_mlx_weights


@dataclass(frozen=True, slots=True)
class GenerationStats:
    prompt_tokens: int
    matched_prefix_tokens: int
    prefilled_tokens: int
    generated_tokens: int
    prompt_cache_hit: bool
    finish_reason: str
    time_to_first_token_seconds: float
    decode_seconds: float
    decode_tokens_per_second: float
    peak_memory_bytes: int
    # Optional: only meaningful when the opt-in external-drafter speculative
    # decoding path is active (see speculative.py's SpeculativeEngine). None
    # for every plain InferenceEngine request -- this field exists so
    # server.py can read it uniformly off either engine's GenerationStats
    # without a type check.
    draft_acceptance_rate: float | None = None
    # peak_memory_bytes is retained for API compatibility, but MLX defines it
    # as the high-water mark of active allocations only. These additive fields
    # carry the allocator-resident and macOS-footprint signals needed for safe
    # unified-memory accounting.
    mlx_active_memory_bytes: int | None = None
    mlx_cache_memory_bytes: int | None = None
    mlx_active_plus_cache_bytes: int | None = None
    process_phys_footprint_bytes: int | None = None
    process_lifetime_max_phys_footprint_bytes: int | None = None

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Multi-slot, longest-prefix prompt cache
# ---------------------------------------------------------------------------
#
# Replaces the old single-slot *exact-match* design (one `_cached_prompt_ids`
# / `_cached_prompt_logits` pair per engine; any non-identical prompt evicted
# it unconditionally -- see git history of this file and
# tests/test_kv_pool_hardening.py's pre-multi-slot docstring). That design
# only ever helped the literal-same-request-resubmitted case (a retry, or a
# benchmark loop). Every real multi-turn conversation misses on turn 2
# onward, because turn 2's prompt is turn 1's prompt *plus* turn 1's
# response *plus* new content -- never byte-identical to anything the single
# slot remembered -- so the entire prompt re-prefills from scratch on every
# message. That is the measured pain this design fixes (agent clients such
# as opencode: ~40s TTFT on every message against a ~14K-token prompt).
#
# Design: N independent KV-cache slots (`_PromptCacheSlot`), each pinned to
# a `context_length`-capable set of per-layer caches. On every request, the
# slot with the LONGEST safely-reusable common token-id prefix against the
# incoming prompt is selected (`_best_slot_match`); its cache is rewound
# (`KVCache.reset`, which only moves the logical offset -- it never
# reallocates or clears the underlying buffer, so rewinding is cheap and the
# data ahead of the new offset stays untouched until something overwrites
# it) to the matched length, and only the *remaining suffix* is prefilled.
# No match clearing the reuse floor -> miss -> the LRU slot (oldest
# `last_used`) is evicted for a fresh, full prefill. After generation, the
# active slot's `token_ids` is extended with what was actually generated
# (`_commit_active_slot`), so the *next* turn of the *same* conversation
# finds its own entire previous turn sitting in the slot as a ready-made
# prefix -- the common case this whole feature exists for.
#
# Floating-point safety (the reason the old design's own removed prefix-
# reuse attempt was reverted -- see this file's git history,
# docs/ARCHITECTURE.md, and tests/test_kv_pool_hardening.py's docstring:
# "changing prefill chunk boundaries can introduce enough floating-point
# drift to change greedy tokens"; also previously registered as a lead
# candidate design -- "deterministic prefix reuse with a stated
# output-invariance contract" -- unbuilt until now).
# `mx.fast.scaled_dot_product_attention` and the surrounding projection
# matmuls are only *approximately* invariant to how a sequence is chunked
# into forward calls: causally, position i's attention output depends only
# on tokens [0, i], but the underlying Metal kernels' internal reduction/
# tiling order can depend on the BATCH shape a position is computed
# alongside, so the same token content computed via a differently-chunked
# forward-call history is not guaranteed bit-identical (MLX upstream,
# ml-explore/mlx#878, confirms run-to-run float nondeterminism from this
# class of cause is "expected"). Reusing raw KV bytes verbatim never
# recomputes anything, so it can never itself introduce drift -- the risk is
# only in whether the *reused span's own history* used the same chunk
# boundaries a fresh computation of that span would use. Two cases are
# provably safe to reuse UNROUNDED (no special handling needed beyond
# comparing token ids):
#
#   1. `raw_match == slot.prompt_len`: the match lands exactly where the
#      slot's own most recent `_prefill` call stopped and decode began.
#      Everything in `[0, prompt_len)` was written by ONE prefill call
#      chunked identically to how a fresh prefill of that same span would
#      chunk it (both start at absolute position 0 with the same
#      `prefill_chunk_size`) -- there is no alternate chunking to diverge
#      from. Covers the exact-repeat-prompt case (test (a)) even once a
#      slot has since been extended by generation.
#   2. `raw_match == len(slot.token_ids)`: the ENTIRE slot -- prompt plus
#      whatever has been generated since -- is a prefix of the new prompt.
#      This is pure decode continuation: every generated token was already
#      written one at a time (causal, unbatched, the most granular and
#      least chunk-ambiguous forward call there is), and resuming from here
#      is computationally identical to that same generation simply
#      continuing across an HTTP request boundary. Covers the common
#      multi-turn-conversation case (test (d)) -- the reason this feature
#      exists.
#
# Any OTHER (interior) match -- e.g. two unrelated conversations sharing
# only a long system-prompt prefix -- is rounded DOWN to the nearest
# `prefill_chunk_size` multiple before being reused. A chunk-aligned prefix
# was written using the exact same absolute chunk boundaries
# (`range(0, N, chunk_size)`, content-independent) that a fresh prefill of
# any prompt sharing that prefix would also use, so the reused KV is
# chunk-shape-identical to what a cold recompute would have produced for
# that span -- the "full-prefill-chunk-granular prefix reuse" mechanism
# previously proposed in design review. This does not (and does not claim
# to) eliminate ml-explore/mlx#878-class run-to-run nondeterminism -- that
# is a pre-existing, orthogonal MLX property this change neither causes nor
# can fix -- it only ensures this feature does not add a NEW, larger source
# of drift on top of it. checkpoint matches (cases 1/2 above) bypass the
# reuse floor below entirely: they are proven, not heuristic, so the floor
# (which exists to filter out coincidental/weak interior overlaps) does not
# apply to them.
#
# Reuse floor (interior matches only): below `_MIN_REUSE_MATCH_TOKENS`
# tokens, or below `_MIN_REUSE_MATCH_FRACTION` of the candidate slot's own
# length, a match is treated as coincidental overlap (e.g. a shared system
# prompt against an otherwise-unrelated conversation) rather than a genuine
# continuation -- below that bar, the bookkeeping/eviction cost of reusing a
# slot for a marginal saving is not worth it; a plain fresh prefill (cheap,
# for something this small) is simpler and just as fast.
_MIN_REUSE_MATCH_TOKENS = 256
_MIN_REUSE_MATCH_FRACTION = 0.5


def _common_prefix_length(a: "list[int]", b: "tuple[int, ...]") -> int:
    """Longest exact token-id agreement between `a` and `b`, from index 0.
    O(min(len(a), len(b))) pure-Python comparison -- trivial next to one
    HTTP request's model compute (a 14K-token prompt checked against 4
    slots is at most ~56K integer comparisons).
    """
    length = 0
    for x, y in zip(a, b):
        if x != y:
            break
        length += 1
    return length


@dataclass
class _PromptCacheSlot:
    """One reusable KV-cache slot in the multi-slot longest-prefix prompt
    cache (see the module-level design docstring above).

    `cache` is a full independent set of per-layer KV caches (the same
    shape `InferenceEngine.__init__` used to build a single, unnamed
    `self._cache` before this change -- now one per slot).

    `token_ids` is the exact token sequence this slot's `cache` currently
    holds live KV for: prompt-only immediately after `_prefill`, extended
    to prompt+generated once a generation using this slot finishes (see
    `InferenceEngine._commit_active_slot`) so the *next* request in the same
    conversation is very likely to find this slot's entire `token_ids` as
    (a prefix of) its own prompt.

    `prompt_len` is `len(token_ids)` at the moment the slot's most recent
    `_prefill` call finished -- i.e. where that request's own decode began.
    Together with `len(token_ids)` (the slot's current full length), these
    are the slot's two provably-safe, unrounded reuse checkpoints (see the
    module docstring's floating-point-safety section).

    `logits` is the model's final-position output for `token_ids[-1]`,
    valid ONLY while `prompt_len == len(token_ids)` (nothing has decoded
    against this slot since its last prefill) -- the sole input to the
    zero-recompute exact-repeat fast path (`InferenceEngine._prefill`'s
    `full_exact` branch; the direct generalization of the pre-multi-slot
    design's `_cached_prompt_logits`, now one per slot). Set back to `None`
    the moment `token_ids` is extended by generation, since it would
    otherwise silently refer to the wrong (earlier, shorter) position.

    `last_used` (via `time.monotonic()`) drives eviction: on a miss, the
    slot with the smallest `last_used` is evicted for the fresh prefill.
    """

    cache: list
    token_ids: "tuple[int, ...]" = ()
    prompt_len: int = 0
    logits: "mx.array | None" = None
    last_used: float = 0.0


class InferenceEngine:
    def __init__(
        self,
        hardware: HardwareProfile,
        model_config: ModelConfig,
        engine_config: EngineConfig,
    ) -> None:
        self.hardware = hardware
        self.model_config = model_config
        self.engine_config = engine_config
        self.memory_plan: MemoryPlan = build_memory_plan(hardware, model_config, engine_config)
        apply_memory_plan(self.memory_plan)
        self.tokenizer = Tokenizer.from_file(str(model_config.model_path / "tokenizer.json"))
        self.model = create_model(model_config)
        self.model.prepare_for_quantized_weights()
        load_mlx_weights(self.model, model_config.model_path)
        self.model.eval()
        mx.eval(self.model.parameters())
        # The moat: select_attention_backend defaults to lossless fp16 always,
        # unless the user explicitly opted into quantized KV (see
        # attention_backends.py). trailbrake is single-sequence-decode only today,
        # hence the literal batch=1 -- not a placeholder for an unbuilt feature.
        attention_backend = select_attention_backend(
            context_len=self.engine_config.context_length,
            batch=1,
            config=self.engine_config,
        )
        num_slots, self.prompt_cache_bytes_per_slot = _resolve_prompt_cache_slot_count(
            model_config, engine_config
        )
        self.prompt_cache_slots = num_slots
        self._slots: list[_PromptCacheSlot] = [
            _PromptCacheSlot(
                cache=self.model.make_cache(
                    self.engine_config.context_length,
                    backend=attention_backend,
                    kv_group_size=self.engine_config.kv_group_size,
                )
            )
            for _ in range(num_slots)
        ]
        self._active_slot: _PromptCacheSlot | None = None
        self._last_prompt_tokens = 0
        self._last_matched_prefix_tokens = 0
        self._last_prefilled_tokens = 0
        self._last_prompt_cache_hit = False
        self._last_finish_reason = "length"

    @property
    def cache_entries(self) -> list:
        """Flattened per-layer KV-cache entries across every prompt-cache
        slot -- one flat list of `prompt_cache_slots x num_hidden_layers`
        entries, each already exposing `.nbytes`
        (`mlx_engine.models.qwen3.KVCache` / `QuantizedKVCache`). Feeds
        `telemetry.py`'s `_kv_pool_stats` via `server.py`'s two memory-
        telemetry GET handlers, so the reported KV-pool size reflects the
        TRUE total across every slot instead of just one.
        """
        return list(chain.from_iterable(slot.cache for slot in self._slots))

    def clear_prompt_cache(self) -> None:
        """Discard every slot's reusable prompt state while retaining each
        slot's allocated KV buffers (generalizes the pre-multi-slot,
        single-cache version of this method one-for-one: same
        retained-buffers contract, now applied uniformly across every
        slot)."""
        for slot in self._slots:
            slot.token_ids = ()
            slot.prompt_len = 0
            slot.logits = None

    def _reset_cache(self, cache: list, offset: int = 0) -> None:
        """Resets every layer's cache to `offset`.

        A layer named in the model's own `skip_layers` (models/qwen3.py's
        `Transformer` -- empty/absent for every model that doesn't opt into
        the layer-skip mechanism) is always reset to 0 regardless of
        `offset`, never fast-forwarded to it: a skipped layer's cache is
        never written (`Attention.__call__`/`cache.update()` is never
        reached for a skipped index -- see `Transformer.__call__`), so its
        offset never advances past 0 in the first place. `_prefill`'s
        cache-hit paths call this with a nonzero `offset` to fast-forward
        (or rewind) every layer to a matched prefix length in one step;
        applying that same fast-forward to a permanently-0 layer would ask
        `KVCache.reset` to advance past data that was never written, which
        it correctly refuses. Confirmed directly, not hypothetical: this
        crashed the first real layer-skip sweep the moment an identical
        prompt was requested twice in a row with a non-empty `skip_layers`
        ("Cannot advance KV cache from logical offset 0 to N without
        writing the intervening positions").
        """
        # getattr at both hops, not just the last: test doubles elsewhere in
        # this repo's own suite (e.g. test_kv_pool_hardening.py's _FakeModel)
        # stub out InferenceEngine.model without a nested `.model` at all --
        # confirmed directly (AttributeError caught by the full suite before
        # this landed), not assumed.
        skip_layers = getattr(getattr(self.model, "model", None), "skip_layers", frozenset())
        for index, layer_cache in enumerate(cache):
            layer_cache.reset(0 if index in skip_layers else offset)

    def _cache_state(self, cache: list) -> list[mx.array]:
        return [
            state
            for layer_cache in cache
            for state in (layer_cache.keys, layer_cache.values)
            if state is not None
        ]

    def _reserve_cache(self, cache: list, length: int) -> None:
        for layer_cache in cache:
            layer_cache.reserve(length)

    def _cache_has_capacity(self, cache: list, length: int) -> bool:
        def _capacity(component) -> int | None:
            # Plain fp16 KVCache stores a single mx.array; QuantizedKVCache
            # (int8_composition/fused_quantized) stores a (packed, scales, biases)
            # 3-tuple whose length axis lives at the same position (index 2) in
            # each element -- see attention_backends.QuantizedKVCache._alloc.
            if component is None:
                return None
            head = component[0] if isinstance(component, tuple) else component
            return head.shape[2]

        return all(
            (keys_capacity := _capacity(layer_cache.keys)) is not None
            and keys_capacity >= length
            and (values_capacity := _capacity(layer_cache.values)) is not None
            and values_capacity >= length
            for layer_cache in cache
        )

    def _is_eos(self, token: int) -> bool:
        eos = self.model_config.eos_token_id
        if eos is None:
            return False
        return token in eos if isinstance(eos, tuple) else token == eos

    def _eos_ids(self) -> tuple[int, ...]:
        eos = self.model_config.eos_token_id
        if eos is None:
            return ()
        return eos if isinstance(eos, tuple) else (eos,)

    def _sample_next(
        self,
        logits: mx.array,
        *,
        position: int,
        min_tokens: int,
        temperature: float,
        top_p: float,
        stop_on_eos: bool,
    ) -> mx.array:
        excluded = self._eos_ids() if stop_on_eos and position < min_tokens else ()
        return sample(
            logits,
            temperature=temperature,
            top_p=top_p,
            excluded_token_ids=excluded,
        )

    def _chunk_align(self, length: int) -> int:
        chunk_size = self.engine_config.prefill_chunk_size
        return (length // chunk_size) * chunk_size

    @staticmethod
    def _clears_reuse_floor(effective_match: int, slot: "_PromptCacheSlot") -> bool:
        return (
            effective_match > _MIN_REUSE_MATCH_TOKENS
            and effective_match > _MIN_REUSE_MATCH_FRACTION * len(slot.token_ids)
        )

    def _match_slot(self, prompt_ids: "list[int]", slot: "_PromptCacheSlot") -> "int | None":
        """Effective (safely-reusable) common-prefix length between
        `prompt_ids` and `slot`, or `None` if `slot` has nothing cached or
        does not clear the reuse floor. See the module docstring for the
        two checkpoint positions that are always safe to reuse unrounded,
        and why any other (interior) match is rounded down to a
        `prefill_chunk_size` boundary and floor-checked instead.
        """
        if not slot.token_ids:
            return None
        raw = _common_prefix_length(prompt_ids, slot.token_ids)
        if raw == 0:
            return None
        if raw == slot.prompt_len or raw == len(slot.token_ids):
            return raw
        effective = self._chunk_align(min(raw, len(prompt_ids) - 1))
        if effective == 0 or not self._clears_reuse_floor(effective, slot):
            return None
        return effective

    def _best_slot_match(
        self, prompt_ids: "list[int]"
    ) -> "tuple[_PromptCacheSlot, int] | tuple[None, None]":
        best_slot: _PromptCacheSlot | None = None
        best_match = 0
        for slot in self._slots:
            match = self._match_slot(prompt_ids, slot)
            if match is not None and match > best_match:
                best_slot, best_match = slot, match
        if best_slot is None:
            return None, None
        return best_slot, best_match

    def _run_prefill_chunks(self, cache: list, prompt_ids: "list[int]", *, base_offset: int) -> mx.array:
        """Prefill `prompt_ids[base_offset:]` into `cache` (already
        positioned at logical offset `base_offset`, via `_reset_cache`),
        chunked exactly like a cold prefill from scratch: fixed-size chunks
        over everything but the last token, then the last token alone for
        logits (reserving the last prompt token for the sampled step matches
        the reference decode path and avoids materializing unused
        vocabulary logits for intermediate prefill chunks). Mirrors the
        pre-multi-slot `_prefill`'s own chunk loop field-for-field; only
        parametrized by which cache to write into and where the suffix
        starts. Always called with a non-empty suffix -- every caller caps
        `base_offset` at `len(prompt_ids) - 1` (see `_prefill`).
        """
        remaining_ids = prompt_ids[base_offset:]
        chunk_size = self.engine_config.prefill_chunk_size
        prefill_ids = remaining_ids[:-1]
        for start in range(0, len(prefill_ids), chunk_size):
            chunk = prefill_ids[start : start + chunk_size]
            tokens = mx.array([chunk], dtype=mx.int32)
            self.model(tokens, cache)
            mx.eval(self._cache_state(cache))
            mx.clear_cache()

        final_token = mx.array([[remaining_ids[-1]]], dtype=mx.int32)
        return self.model(final_token, cache)[:, -1, :]

    def _fresh_prefill(
        self,
        slot: "_PromptCacheSlot",
        prompt_ids: "list[int]",
        *,
        base_offset: int,
        required_length: int,
        persist: bool,
    ) -> mx.array:
        """Rewind `slot` to `base_offset` (0 for a miss/disabled-cache, or a
        matched prefix length for a partial hit), reserve headroom for
        `required_length`, and prefill the remaining suffix. `persist`
        controls whether the slot's identity is recorded for future
        matching (`False` only for the `enable_prompt_cache=False` path,
        which must never let a later request appear to "hit" against it).
        """
        self._reset_cache(slot.cache, base_offset)
        self._reserve_cache(slot.cache, required_length)
        logits = self._run_prefill_chunks(slot.cache, prompt_ids, base_offset=base_offset)
        self._last_matched_prefix_tokens = base_offset
        self._last_prefilled_tokens = len(prompt_ids) - base_offset
        self._last_prompt_cache_hit = base_offset > 0
        if persist:
            slot.token_ids = tuple(prompt_ids)
            slot.prompt_len = len(prompt_ids)
            slot.logits = logits
        else:
            slot.token_ids = ()
            slot.prompt_len = 0
            slot.logits = None
        slot.last_used = time.monotonic()
        self._active_slot = slot
        return logits

    def _prefill(self, prompt_ids: "list[int]", *, required_length: int) -> mx.array:
        if not self.engine_config.enable_prompt_cache:
            return self._fresh_prefill(
                self._slots[0],
                prompt_ids,
                base_offset=0,
                required_length=required_length,
                persist=False,
            )

        slot, match = self._best_slot_match(prompt_ids)
        if match is None:
            lru_slot = min(self._slots, key=lambda candidate: candidate.last_used)
            return self._fresh_prefill(
                lru_slot, prompt_ids, base_offset=0, required_length=required_length, persist=True
            )

        assert slot is not None
        full_exact = (
            match == len(prompt_ids) == len(slot.token_ids)
            and slot.logits is not None
            and self._cache_has_capacity(slot.cache, required_length)
        )
        if full_exact:
            self._reset_cache(slot.cache, match)
            self._reserve_cache(slot.cache, required_length)
            self._last_matched_prefix_tokens = match
            self._last_prefilled_tokens = 0
            self._last_prompt_cache_hit = True
            slot.last_used = time.monotonic()
            self._active_slot = slot
            assert slot.logits is not None
            return slot.logits

        # Partial hit (or a full-content match whose logits are stale --
        # see the module docstring's `slot.logits` invalidation note):
        # always leave at least the final prompt token to be freshly
        # sampled, matching the miss path's own convention.
        prefill_start = min(match, len(prompt_ids) - 1)
        return self._fresh_prefill(
            slot, prompt_ids, base_offset=prefill_start, required_length=required_length, persist=True
        )

    def _commit_active_slot(self, generated_ids: "list[int]") -> None:
        """After a request's decode loop stops -- naturally, on EOS, or (see
        MidStreamCancellationTests) abandoned mid-stream, in which case this
        simply never runs -- extend the active slot's `token_ids` with what
        was actually generated, so the next request in the same
        conversation gets full credit for it as a reusable prefix.

        CALLER CONTRACT: `generated_ids` must contain only tokens whose own
        KV is actually present in the cache buffer -- i.e. tokens that were
        themselves fed through `self.model(...)` at some point, not merely
        sampled and yielded. This matters because of `stream_generate`'s own
        one-token lookahead: writing token X's KV is a side effect of the
        *next* iteration's lookahead forward call, so the very last token of
        a generation that ends naturally (max_tokens reached, not EOS) is
        yielded but never fed through the model -- its slot in the cache
        buffer was never written. `stream_generate`'s natural-completion
        return point accounts for this by passing `generated_ids[:-1]`; its
        EOS return point does not need to (the EOS token itself is already
        excluded from `generated_ids`, and every token before it WAS written
        by the lookahead call from the iteration that detected EOS).
        Getting this wrong is not merely suboptimal: claiming a slot length
        the cache buffer cannot back raises inside `KVCache.reset` the next
        time this slot is matched ("Cannot advance KV cache from logical
        offset N to N+1 without writing the intervening positions") --
        caught directly by this file's own
        MultiSlotConversationContinuityTests before this contract was made
        explicit here.

        If this never runs at all (generator abandoned mid-stream), the
        slot's `token_ids` under-reports what the cache buffer physically
        holds instead. That remains always safe: `_match_slot` can only
        ever request rewinding to a position `<= len(slot.token_ids)`, and
        `KVCache.reset` already refuses to advance past a position it
        hasn't been told was written -- under-reporting can only forgo a
        (small, rare) optimization, never cause a bad reuse. Only
        OVER-reporting (claiming more than the buffer has) is the unsafe
        direction, which is exactly what the caller contract above exists
        to prevent.

        Invalidates `slot.logits`: it was captured for the ORIGINAL
        prompt's own final position, which is no longer this slot's logical
        end once generated tokens are appended -- returning it for a future
        (now-mismatched) "whole slot" match would silently be wrong. The
        next exact-repeat of the original prompt alone still gets a near-
        total checkpoint-based partial hit (via `slot.prompt_len`), just not
        literally zero recompute; a continuing conversation -- the case
        this feature targets -- gets the full, unrounded win via
        `len(slot.token_ids)`. See the module docstring.
        """
        slot = self._active_slot
        if slot is None or not generated_ids:
            return
        slot.token_ids = slot.token_ids + tuple(generated_ids)
        slot.logits = None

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
        if max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        if min_tokens < 0 or min_tokens > max_tokens:
            raise ValueError("min_tokens must be between 0 and max_tokens")
        validate_sampling(temperature=temperature, top_p=top_p)
        encoded = self.tokenizer.encode(prompt)
        prompt_ids = encoded.ids
        self._last_prompt_tokens = len(prompt_ids)
        self._last_matched_prefix_tokens = 0
        self._last_prefilled_tokens = 0
        self._last_prompt_cache_hit = False
        self._last_finish_reason = "length"
        if not prompt_ids:
            raise ValueError("Prompt must encode to at least one token")
        if len(prompt_ids) + max_tokens > self.engine_config.context_length:
            raise ValueError("Prompt plus requested output exceeds configured context length")
        if max_tokens == 0:
            return

        mx.random.seed(self.engine_config.seed)
        logits = self._prefill(prompt_ids, required_length=len(prompt_ids) + max_tokens)
        assert self._active_slot is not None
        cache = self._active_slot.cache
        next_token = self._sample_next(
            logits,
            position=0,
            min_tokens=min_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_on_eos=stop_on_eos,
        )
        if self.engine_config.enable_prompt_cache:
            mx.async_eval(next_token, logits)
        else:
            mx.async_eval(next_token)

        detokenizer = DecodeStream(skip_special_tokens=False)
        generated_ids: list[int] = []
        emitted = ""
        for position in range(max_tokens):
            following_token = None
            if position + 1 < max_tokens:
                next_logits = self.model(next_token.reshape(1, 1), cache)[:, -1, :]
                following_token = self._sample_next(
                    next_logits,
                    position=position + 1,
                    min_tokens=min_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop_on_eos=stop_on_eos,
                )
                mx.async_eval(following_token)

            token_id = int(next_token.item())
            if stop_on_eos and self._is_eos(token_id):
                self._last_finish_reason = "stop"
                self._commit_active_slot(generated_ids)
                return
            generated_ids.append(token_id)
            delta = detokenizer.step(self.tokenizer, token_id) or ""
            emitted += delta
            if position + 1 == max_tokens:
                final_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
                if final_text.startswith(emitted):
                    delta += final_text[len(emitted) :]
            yield delta, token_id
            if following_token is None:
                # The just-yielded token (generated_ids[-1]) is the ONE
                # token in this whole loop whose own KV was never written:
                # writing token X's KV is a side effect of the *next*
                # iteration's lookahead call (`self.model(next_token, ...)`
                # above), and there is no next iteration once max_tokens is
                # reached. Commit everything EXCEPT it -- see
                # _commit_active_slot's docstring for why claiming a
                # position the cache buffer doesn't actually have would be
                # unsafe (not merely suboptimal, unlike the generator-
                # abandonment case that under-reports).
                self._commit_active_slot(generated_ids[:-1])
                return
            next_token = following_token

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
            matched_prefix_tokens=self._last_matched_prefix_tokens,
            prefilled_tokens=self._last_prefilled_tokens,
            generated_tokens=count,
            prompt_cache_hit=self._last_prompt_cache_hit,
            finish_reason=self._last_finish_reason,
            time_to_first_token_seconds=first_at - started,
            decode_seconds=decode_seconds,
            decode_tokens_per_second=(
                measured_decode_tokens / decode_seconds if decode_seconds > 0 else 0.0
            ),
            peak_memory_bytes=mlx_memory.peak_bytes or 0,
            mlx_active_memory_bytes=mlx_memory.active_bytes,
            mlx_cache_memory_bytes=mlx_memory.cache_bytes,
            mlx_active_plus_cache_bytes=mlx_memory.active_plus_cache_bytes,
            process_phys_footprint_bytes=process_memory.phys_footprint_bytes,
            process_lifetime_max_phys_footprint_bytes=(
                process_memory.lifetime_max_phys_footprint_bytes
            ),
        )
        return "".join(parts), stats


def load_engine(
    hardware: HardwareProfile,
    model_path: str | Path,
    engine_config: EngineConfig,
) -> InferenceEngine:
    return InferenceEngine(hardware, ModelConfig.load(model_path), engine_config)
