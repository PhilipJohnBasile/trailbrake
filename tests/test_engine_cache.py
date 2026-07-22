from __future__ import annotations

import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is not installed")
class EnginePromptCacheTests(unittest.TestCase):
    """Direct `_prefill`-level tests of the multi-slot longest-prefix prompt
    cache (engine.py). Mirrors this file's own long-standing FakeCache/
    FakeModel/`__new__`-bypass idiom: a bare `InferenceEngine`, one
    hand-populated `_PromptCacheSlot`, and assertions on exactly which
    forward calls happened and how the slot's bookkeeping moved.
    """

    @staticmethod
    def _engine(*, capacity: int, offset: int, prompt_len: int | None = None):
        import mlx.core as mx

        from mlx_engine.engine import InferenceEngine, _PromptCacheSlot

        class FakeCache:
            def __init__(self):
                self.keys = mx.zeros((1, 1, capacity, 1), dtype=mx.bfloat16)
                self.values = mx.zeros((1, 1, capacity, 1), dtype=mx.bfloat16)
                self.offset = offset
                self.reserve_offsets: list[tuple[int, int]] = []

            def reset(self, new_offset=0):
                if new_offset > self.offset:
                    raise ValueError("cannot advance")
                self.offset = new_offset

            def reserve(self, length):
                self.reserve_offsets.append((self.offset, length))
                if self.keys.shape[2] < length:
                    self.keys = mx.zeros((1, 1, length, 1), dtype=mx.bfloat16)
                    self.values = mx.zeros((1, 1, length, 1), dtype=mx.bfloat16)

        class FakeModel:
            def __init__(self):
                self.calls: list[int] = []

            def __call__(self, tokens, caches):
                length = tokens.shape[1]
                self.calls.append(length)
                for cache in caches:
                    cache.offset += length
                return mx.zeros((1, length, 32), dtype=mx.float32)

        engine = InferenceEngine.__new__(InferenceEngine)
        engine.engine_config = SimpleNamespace(enable_prompt_cache=True, prefill_chunk_size=4)
        engine.model = FakeModel()
        engine._active_slot = None
        engine._slots = [
            _PromptCacheSlot(
                cache=[FakeCache()],
                token_ids=(1, 2),
                prompt_len=prompt_len if prompt_len is not None else 2,
                logits=mx.ones((1, 32), dtype=mx.float32),
            )
        ]
        engine._last_matched_prefix_tokens = 0
        engine._last_prefilled_tokens = 0
        engine._last_prompt_cache_hit = False
        return engine

    def test_exact_hit_reuses_only_when_capacity_is_already_sufficient(self):
        engine = self._engine(capacity=16, offset=8)
        cached_logits = engine._slots[0].logits

        logits = engine._prefill([1, 2], required_length=10)

        self.assertIs(logits, cached_logits)
        self.assertEqual(engine.model.calls, [])
        self.assertEqual(engine._slots[0].cache[0].offset, 2)
        self.assertEqual(engine._slots[0].cache[0].reserve_offsets, [(2, 10)])
        self.assertEqual(engine._last_matched_prefix_tokens, 2)
        self.assertEqual(engine._last_prefilled_tokens, 0)
        self.assertTrue(engine._last_prompt_cache_hit)
        self.assertIs(engine._active_slot, engine._slots[0])

    def test_exact_hit_with_insufficient_capacity_reuses_all_but_the_final_token(self):
        """When the matched slot's cache lacks capacity for `required_length`,
        the zero-recompute shortcut is skipped (mirrors the pre-multi-slot
        design's own choice here exactly -- see `_prefill`'s `full_exact`
        check), but unlike that design, the match is NOT thrown away
        entirely: the checkpoint match (`raw == slot.prompt_len == len(
        slot.token_ids)`) is still used, capped to leave only the final
        prompt token to be freshly sampled (the same convention every
        prefill path uses). A 2-token prompt therefore reuses 1 token and
        recomputes 1 -- strictly better than a full cold recompute, and
        still correct: `_reset_cache`/`reserve` are exercised on the SAME
        general (nonzero-offset, capacity-growing) path a real partial hit
        uses, not a special case.
        """
        engine = self._engine(capacity=4, offset=8)

        engine._prefill([1, 2], required_length=10)

        self.assertEqual(engine._slots[0].cache[0].reserve_offsets, [(1, 10)])
        self.assertEqual(engine.model.calls, [1])
        self.assertEqual(engine._slots[0].cache[0].offset, 2)
        self.assertEqual(engine._last_matched_prefix_tokens, 1)
        self.assertEqual(engine._last_prefilled_tokens, 1)
        self.assertTrue(engine._last_prompt_cache_hit)
        self.assertEqual(engine._slots[0].token_ids, (1, 2))

    def test_a_exact_repeat_prompt_is_a_full_hit_with_zero_prefill(self):
        """Task test (a): submitting the identical prompt twice in a row
        (nothing else happening in between -- the classic retry/benchmark-
        loop scenario the original single-slot design targeted) must still
        be a full, zero-recompute hit: existing behavior preserved exactly,
        not merely approximated.
        """
        engine = self._engine(capacity=16, offset=2, prompt_len=2)
        # Make this look like a genuinely fresh, never-decoded slot: offset
        # equals prompt_len (nothing has advanced past the prefill yet).
        engine._slots[0].cache[0].offset = 2

        first_logits = engine._prefill([1, 2], required_length=8)
        self.assertEqual(engine.model.calls, [])  # already "prefilled" by fixture; no model call
        self.assertTrue(engine._last_prompt_cache_hit)
        self.assertEqual(engine._last_prefilled_tokens, 0)

        calls_before = len(engine.model.calls)
        second_logits = engine._prefill([1, 2], required_length=8)

        self.assertIs(second_logits, first_logits)
        self.assertEqual(len(engine.model.calls), calls_before)  # zero additional forward calls
        self.assertEqual(engine._last_matched_prefix_tokens, 2)
        self.assertEqual(engine._last_prefilled_tokens, 0)
        self.assertTrue(engine._last_prompt_cache_hit)


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is not installed")
class PartialPrefixReuseTests(unittest.TestCase):
    """Task test (b): a new prompt that extends a cached slot's own prompt
    with a new suffix reuses the shared prefix and prefills ONLY the
    suffix -- asserted directly via the number of tokens each fake forward
    call processed, not inferred from timing.
    """

    @staticmethod
    def _engine(*, chunk_size: int = 64):
        import mlx.core as mx

        from mlx_engine.engine import InferenceEngine, _PromptCacheSlot

        class FakeCache:
            def __init__(self):
                self.keys = None
                self.values = None
                self.offset = 0

            def reset(self, new_offset=0):
                if new_offset > self.offset:
                    raise ValueError("cannot advance")
                self.offset = new_offset

            def reserve(self, length):
                if self.keys is None or self.keys.shape[2] < length:
                    self.keys = mx.zeros((1, 1, length, 1), dtype=mx.bfloat16)
                    self.values = mx.zeros((1, 1, length, 1), dtype=mx.bfloat16)

        class FakeModel:
            def __init__(self):
                self.call_lengths: list[int] = []

            def __call__(self, tokens, caches):
                length = tokens.shape[1]
                self.call_lengths.append(length)
                for cache in caches:
                    cache.offset += length
                return mx.zeros((1, length, 32), dtype=mx.float32)

        engine = InferenceEngine.__new__(InferenceEngine)
        engine.engine_config = SimpleNamespace(enable_prompt_cache=True, prefill_chunk_size=chunk_size)
        engine.model = FakeModel()
        engine._active_slot = None
        engine._slots = [_PromptCacheSlot(cache=[FakeCache()])]
        engine._last_matched_prefix_tokens = 0
        engine._last_prefilled_tokens = 0
        engine._last_prompt_cache_hit = False
        return engine

    def test_shared_prefix_plus_new_suffix_only_prefills_the_suffix(self):
        engine = self._engine(chunk_size=64)
        prompt_a = list(range(1, 601))  # 600 tokens, fresh miss

        engine._prefill(prompt_a, required_length=650)
        self.assertEqual(engine._last_matched_prefix_tokens, 0)
        self.assertEqual(engine._last_prefilled_tokens, 600)
        self.assertFalse(engine._last_prompt_cache_hit)
        self.assertEqual(engine._slots[0].token_ids, tuple(prompt_a))

        suffix = list(range(10_000, 10_050))  # 50 new tokens
        prompt_b = prompt_a + suffix  # 650 tokens total, shares all of prompt_a

        engine.model.call_lengths.clear()
        logits = engine._prefill(prompt_b, required_length=700)

        # Only the 50-token suffix was prefilled -- the 600-token shared
        # prefix's KV was reused verbatim (checkpoint match: raw ==
        # slot.prompt_len == 600, unrounded, no floor applied).
        self.assertEqual(engine._last_matched_prefix_tokens, 600)
        self.assertEqual(engine._last_prefilled_tokens, 50)
        self.assertTrue(engine._last_prompt_cache_hit)
        # Total tokens actually pushed through the fake model this call is
        # exactly the 50-token suffix (chunked), never the full 650.
        self.assertEqual(sum(engine.model.call_lengths), 50)
        self.assertLess(sum(engine.model.call_lengths), len(prompt_b))
        self.assertIsNotNone(logits)
        self.assertEqual(engine._slots[0].token_ids, tuple(prompt_b))

    def test_interior_match_against_an_unrelated_slot_is_chunk_aligned_and_floored(self):
        """A match that lands in the *middle* of a slot's own history (not
        at a checkpoint) is rounded down to a `prefill_chunk_size` boundary
        before being reused -- the floating-point safety argument in
        engine.py's module docstring. With chunk_size=64, a 100-token raw
        overlap against an 8000-token unrelated slot rounds down to 64
        (64 // 64 * 64), which then fails the floor (64 is not >256), so
        this correctly registers as a MISS rather than a tiny, low-value
        partial hit.
        """
        engine = self._engine(chunk_size=64)
        slot = engine._slots[0]
        slot.token_ids = tuple(range(1, 8001))  # 8000-token unrelated slot
        slot.prompt_len = 8000

        # Shares the first 100 tokens, then diverges completely.
        new_prompt = list(range(1, 101)) + list(range(50_000, 50_600))

        engine._prefill(new_prompt, required_length=len(new_prompt) + 10)

        self.assertEqual(engine._last_matched_prefix_tokens, 0)
        self.assertFalse(engine._last_prompt_cache_hit)
        self.assertEqual(engine._last_prefilled_tokens, len(new_prompt))


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is not installed")
class ResetCacheSkipLayersTests(unittest.TestCase):
    """Regression coverage for a real crash: the first real layer-skip sweep
    (bench/layer_skip/run_sweep.py) hit `ValueError: Cannot advance KV cache
    from logical offset 0 to N without writing the intervening positions`
    the moment an identical prompt was requested twice in a row with a
    non-empty skip_layers. `_prefill`'s exact-hit path fast-forwards every
    layer's cache to the same offset uniformly (`_reset_cache(cache,
    len(prompt_ids))`) -- correct when every layer advances in lockstep,
    but a skipped layer's cache never advances past 0 (models/qwen3.py's
    `Transformer.__call__` never calls `.update()` on it), so fast-
    forwarding it the same way the active layers are fast-forwarded asks
    `KVCache.reset` to skip over data that was never written, which it
    correctly refuses.

    `_reset_cache` now takes its target cache list explicitly (one of
    several per-slot lists, no longer an implicit `self._cache`) -- these
    tests call it directly with a hand-built cache list, exercising its
    skip-layers logic in isolation from slot selection.
    """

    @staticmethod
    def _engine_with_divergent_offsets(*, skip_layer_indices: frozenset[int]):
        from mlx_engine.engine import InferenceEngine

        class FakeCache:
            def __init__(self, offset: int):
                self.offset = offset
                self.reserve_offsets: list[tuple[int, int]] = []

            def reset(self, new_offset: int = 0) -> None:
                if new_offset > self.offset:
                    raise ValueError(
                        f"Cannot advance KV cache from logical offset {self.offset} to "
                        f"{new_offset} without writing the intervening positions"
                    )
                self.offset = new_offset

            def reserve(self, length: int) -> None:
                self.reserve_offsets.append((self.offset, length))

        class FakeModel:
            def __init__(self):
                self.model = SimpleNamespace(skip_layers=skip_layer_indices)

        engine = InferenceEngine.__new__(InferenceEngine)
        engine.model = FakeModel()
        # Layer 0 already advanced by a prior call (mirrors an ACTIVE layer
        # after real generation); layer 1 is frozen at 0 (mirrors a SKIPPED
        # layer that has never had `.update()` called on it).
        caches = [FakeCache(offset=8), FakeCache(offset=0)]
        return engine, caches

    def test_reset_cache_never_fast_forwards_a_skipped_layer(self):
        engine, caches = self._engine_with_divergent_offsets(skip_layer_indices=frozenset({1}))

        # This exact call (_prefill's exact-hit branch calling
        # _reset_cache(cache, len(prompt_ids))) is what crashed for real:
        # layer 1 is skipped and frozen at 0, but the uniform pre-fix
        # implementation asked it to advance to 8 anyway.
        engine._reset_cache(caches, 8)

        self.assertEqual(caches[0].offset, 8)  # active layer: fast-forwarded
        self.assertEqual(caches[1].offset, 0)  # skipped layer: left alone

    def test_reset_cache_with_empty_skip_layers_matches_stock_behavior(self):
        """Empty skip_layers (the default -- no model opts in) must fast-
        forward every layer uniformly, exactly as before this fix existed."""
        engine, caches = self._engine_with_divergent_offsets(skip_layer_indices=frozenset())
        caches[1].offset = 8  # both layers already at 8, stock-style

        engine._reset_cache(caches, 8)

        self.assertEqual(caches[0].offset, 8)
        self.assertEqual(caches[1].offset, 8)

    def test_reset_cache_tolerates_a_model_without_a_nested_model_attribute(self):
        """Test doubles elsewhere in this suite (e.g. test_kv_pool_hardening.py's
        _FakeModel) stub out InferenceEngine.model without a nested `.model`
        at all -- this must default to empty skip_layers, not raise."""
        from mlx_engine.engine import InferenceEngine

        class BareFakeModel:
            pass

        class FakeCache:
            def __init__(self):
                self.offset = 3

            def reset(self, new_offset: int = 0) -> None:
                self.offset = new_offset

        engine = InferenceEngine.__new__(InferenceEngine)
        engine.model = BareFakeModel()
        caches = [FakeCache()]

        engine._reset_cache(caches, 0)  # must not raise AttributeError

        self.assertEqual(caches[0].offset, 0)


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is not installed")
class PromptCacheSlotBudgetTests(unittest.TestCase):
    """Task test (e): RAM-cap slot-count math
    (`_resolve_prompt_cache_slot_count`) is a pure function of model shape,
    context length, and the two env knobs -- tested directly, no engine
    construction/model weights needed.
    """

    @staticmethod
    def _model_config(**overrides):
        from pathlib import Path

        from mlx_engine.config import ModelConfig

        defaults = dict(
            model_path=Path("/stub/model"),
            model_type="qwen3",
            hidden_size=5120,
            intermediate_size=25600,
            num_hidden_layers=64,
            num_attention_heads=64,
            num_key_value_heads=8,
            vocab_size=151936,
            max_position_embeddings=40960,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000.0,
            head_dim=128,
            tie_word_embeddings=False,
            attention_bias=False,
            eos_token_id=151645,
            torch_dtype="bfloat16",
            kv_cache_bytes_per_element=2,
        )
        defaults.update(overrides)
        return ModelConfig(**defaults)

    def test_qwen3_32b_shape_costs_8gib_per_slot_at_32k_context(self):
        """Ground-truth check against the real mlx-community/Qwen3-32B-4bit
        config.json (64 layers, 8 KV heads, head_dim 128, bf16 KV): the
        formula this resolver budgets against
        (memory.py's estimate_kv_cache_bytes) must give exactly 8 GiB for
        one full 32768-token slot -- the number this file's own module
        docstring and _DEFAULT_PROMPT_CACHE_MAX_GIB's derivation are
        pinned to.
        """
        from mlx_engine.config import EngineConfig
        from mlx_engine.memory import _resolve_prompt_cache_slot_count

        model = self._model_config()
        engine_config = EngineConfig(context_length=32768)

        _, bytes_per_slot = _resolve_prompt_cache_slot_count(model, engine_config, env={})

        self.assertEqual(bytes_per_slot, 8 * 2**30)

    def test_default_budget_yields_two_slots_at_the_32k_default_context(self):
        from mlx_engine.config import EngineConfig
        from mlx_engine.memory import _resolve_prompt_cache_slot_count

        model = self._model_config()
        engine_config = EngineConfig(context_length=32768)

        num_slots, bytes_per_slot = _resolve_prompt_cache_slot_count(model, engine_config, env={})

        self.assertEqual(bytes_per_slot, 8 * 2**30)
        self.assertEqual(num_slots, 2)  # floor(16 GiB / 8 GiB) = 2, capped below the requested 4

    def test_default_budget_yields_all_four_requested_slots_at_16k_context(self):
        from mlx_engine.config import EngineConfig
        from mlx_engine.memory import _resolve_prompt_cache_slot_count

        model = self._model_config()
        engine_config = EngineConfig(context_length=16384)

        num_slots, bytes_per_slot = _resolve_prompt_cache_slot_count(model, engine_config, env={})

        self.assertEqual(bytes_per_slot, 4 * 2**30)
        self.assertEqual(num_slots, 4)  # floor(16 GiB / 4 GiB) = 4 == the requested default

    def test_env_overrides_are_honored(self):
        from mlx_engine.config import EngineConfig
        from mlx_engine.memory import (
            PROMPT_CACHE_MAX_GB_ENV_VAR,
            PROMPT_CACHE_SLOTS_ENV_VAR,
            _resolve_prompt_cache_slot_count,
        )

        model = self._model_config()
        engine_config = EngineConfig(context_length=32768)

        num_slots, _ = _resolve_prompt_cache_slot_count(
            model,
            engine_config,
            env={PROMPT_CACHE_SLOTS_ENV_VAR: "8", PROMPT_CACHE_MAX_GB_ENV_VAR: "32"},
        )

        self.assertEqual(num_slots, 4)  # floor(32 GiB / 8 GiB) = 4, capped below the requested 8

    def test_budget_never_yields_fewer_than_one_slot(self):
        from mlx_engine.config import EngineConfig
        from mlx_engine.memory import PROMPT_CACHE_MAX_GB_ENV_VAR, _resolve_prompt_cache_slot_count

        model = self._model_config()
        engine_config = EngineConfig(context_length=32768)

        num_slots, bytes_per_slot = _resolve_prompt_cache_slot_count(
            model, engine_config, env={PROMPT_CACHE_MAX_GB_ENV_VAR: "0.001"}
        )

        self.assertEqual(num_slots, 1)  # floor is 1, even though this under-serves the 0.001 GiB budget
        self.assertGreater(bytes_per_slot, 0)

    def test_malformed_slot_count_env_raises(self):
        from mlx_engine.config import EngineConfig
        from mlx_engine.memory import PROMPT_CACHE_SLOTS_ENV_VAR, _resolve_prompt_cache_slot_count

        model = self._model_config()
        engine_config = EngineConfig(context_length=32768)

        with self.assertRaises(ValueError):
            _resolve_prompt_cache_slot_count(
                model, engine_config, env={PROMPT_CACHE_SLOTS_ENV_VAR: "not-a-number"}
            )

    def test_malformed_max_gb_env_raises(self):
        from mlx_engine.config import EngineConfig
        from mlx_engine.memory import PROMPT_CACHE_MAX_GB_ENV_VAR, _resolve_prompt_cache_slot_count

        model = self._model_config()
        engine_config = EngineConfig(context_length=32768)

        with self.assertRaises(ValueError):
            _resolve_prompt_cache_slot_count(
                model, engine_config, env={PROMPT_CACHE_MAX_GB_ENV_VAR: "not-a-number"}
            )

    def test_zero_slots_requested_raises(self):
        from mlx_engine.config import EngineConfig
        from mlx_engine.memory import PROMPT_CACHE_SLOTS_ENV_VAR, _resolve_prompt_cache_slot_count

        model = self._model_config()
        engine_config = EngineConfig(context_length=32768)

        with self.assertRaises(ValueError):
            _resolve_prompt_cache_slot_count(
                model, engine_config, env={PROMPT_CACHE_SLOTS_ENV_VAR: "0"}
            )


if __name__ == "__main__":
    unittest.main()
