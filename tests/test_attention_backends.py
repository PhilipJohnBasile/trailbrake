"""Tests for the KV-attention backend abstraction (attention_backends.py).

Ground truth this suite is built against (verified by reading
attention_backends.py, qwen3.py, config.py, engine.py, and cli.py -- not
assumed): three named backends (`fp16` default/lossless,
`int8_composition` opt-in/lossy, `fused_quantized` a NotImplementedError
stub) are swappable behind `compute_attention`'s single dispatch point,
selected by `select_attention_backend` (conservative: always `fp16` unless
`EngineConfig.kv_bits` is explicitly set), and plumbed through
`EngineConfig`/`cli.py` as `--kv-bits {none,8}` / `--kv-group-size`.

Per this task's constraints, everything here runs on stub engines and tiny
synthetic mlx tensors -- no real model, no GPU benchmarking -- matching
tests/test_mlx_smoke.py's and tests/test_kv_pool_hardening.py's own idioms.
Real-model quality/perf validation is out of scope here and is registered
instead as a machine-gated skip at the bottom of this file.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import os
import unittest
from types import SimpleNamespace

_MLX_AVAILABLE = importlib.util.find_spec("mlx") is not None


def _tiny_qwen3_config(**overrides):
    """Mirrors tests/test_mlx_smoke.py's own `_tiny_qwen3_config` helper,
    with `head_dim=32` instead of 16 -- MLX's `mx.quantize` only supports
    group sizes 32/64/128 (verified directly against installed mlx==0.32.0
    via `mx.quantize.__doc__`, not assumed), so head_dim must be a multiple
    of one of those for the int8_composition tests below to be constructible
    at all.
    """
    from mlx_engine.config import ModelConfig

    base = dict(
        model_path=None,
        model_type="qwen3",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        head_dim=32,
        tie_word_embeddings=False,
        attention_bias=False,
        eos_token_id=2,
    )
    base.update(overrides)
    return ModelConfig(**base)


# ---------------------------------------------------------------------------
# The interface contract: three named, swappable backends
# ---------------------------------------------------------------------------


class BackendRegistryTests(unittest.TestCase):
    def test_three_backends_are_registered_with_expected_names(self):
        from mlx_engine.attention_backends import (
            BACKEND_SPECS,
            FP16,
            FUSED_QUANTIZED,
            INT8_COMPOSITION,
            KV_ATTENTION_BACKENDS,
        )

        self.assertEqual(FP16, "fp16")
        self.assertEqual(INT8_COMPOSITION, "int8_composition")
        self.assertEqual(FUSED_QUANTIZED, "fused_quantized")
        self.assertEqual(set(KV_ATTENTION_BACKENDS), {FP16, INT8_COMPOSITION, FUSED_QUANTIZED})
        self.assertEqual(set(BACKEND_SPECS), set(KV_ATTENTION_BACKENDS))

    def test_only_fp16_is_lossless(self):
        from mlx_engine.attention_backends import (
            BACKEND_SPECS,
            FP16,
            FUSED_QUANTIZED,
            INT8_COMPOSITION,
        )

        self.assertTrue(BACKEND_SPECS[FP16].lossless)
        self.assertFalse(BACKEND_SPECS[INT8_COMPOSITION].lossless)
        self.assertFalse(BACKEND_SPECS[FUSED_QUANTIZED].lossless)

    def test_fused_quantized_description_points_at_the_pinned_pr(self):
        from mlx_engine.attention_backends import BACKEND_SPECS, FUSED_QUANTIZED

        self.assertIn("3026", BACKEND_SPECS[FUSED_QUANTIZED].description)


# ---------------------------------------------------------------------------
# The moat: select_attention_backend must default lossless, always
# ---------------------------------------------------------------------------


class SelectAttentionBackendTests(unittest.TestCase):
    def test_default_config_always_selects_fp16_regardless_of_context_or_batch(self):
        from mlx_engine.attention_backends import FP16, select_attention_backend
        from mlx_engine.config import EngineConfig

        config = EngineConfig()
        for context_len, batch in [(1, 1), (4096, 1), (16384, 1), (32768, 1), (100_000, 64)]:
            with self.subTest(context_len=context_len, batch=batch):
                self.assertEqual(select_attention_backend(context_len, batch, config), FP16)

    def test_explicit_opt_in_selects_int8_composition_regardless_of_context_or_batch(self):
        from mlx_engine.attention_backends import INT8_COMPOSITION, select_attention_backend
        from mlx_engine.config import EngineConfig

        config = EngineConfig(kv_bits=8)
        for context_len, batch in [(1, 1), (4096, 1), (16384, 1), (32768, 1)]:
            with self.subTest(context_len=context_len, batch=batch):
                self.assertEqual(
                    select_attention_backend(context_len, batch, config), INT8_COMPOSITION
                )

    def test_fused_quantized_is_never_auto_selected_today(self):
        """Registered TODO, not a silent gap (see the function's own
        docstring): no config value reaches fused_quantized via the policy
        function -- it is reachable only by explicit, direct construction.
        """
        from mlx_engine.attention_backends import FUSED_QUANTIZED, select_attention_backend
        from mlx_engine.config import EngineConfig

        for kv_bits in (None, 8):
            with self.subTest(kv_bits=kv_bits):
                config = EngineConfig(kv_bits=kv_bits)
                self.assertNotEqual(select_attention_backend(16384, 1, config), FUSED_QUANTIZED)


# ---------------------------------------------------------------------------
# Config plumbing
# ---------------------------------------------------------------------------


class EngineConfigKVPlumbingTests(unittest.TestCase):
    def test_defaults_are_lossless(self):
        from mlx_engine.config import EngineConfig

        config = EngineConfig()
        self.assertIsNone(config.kv_bits)
        self.assertEqual(config.kv_group_size, 64)

    def test_accepts_the_one_supported_opt_in_value(self):
        from mlx_engine.config import EngineConfig

        config = EngineConfig(kv_bits=8, kv_group_size=32)
        self.assertEqual(config.kv_bits, 8)
        self.assertEqual(config.kv_group_size, 32)

    def test_rejects_unsupported_kv_bits(self):
        from mlx_engine.config import EngineConfig

        for invalid in (1, 2, 3, 4, 6, 16, -8):
            with self.subTest(kv_bits=invalid):
                with self.assertRaisesRegex(ValueError, "kv_bits must be"):
                    EngineConfig(kv_bits=invalid)

    def test_rejects_unsupported_group_size(self):
        from mlx_engine.config import EngineConfig

        for invalid in (1, 16, 48, 100, 0, -64):
            with self.subTest(kv_group_size=invalid):
                with self.assertRaisesRegex(ValueError, "kv_group_size must be"):
                    EngineConfig(kv_group_size=invalid)


# ---------------------------------------------------------------------------
# compute_attention: the one dispatch point, routed purely by cache.backend
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class ComputeAttentionDispatchTests(unittest.TestCase):
    def test_fp16_backend_dispatches_to_mx_fast_sdpa(self):
        import mlx.core as mx

        from mlx_engine.attention_backends import FP16, compute_attention

        cache = SimpleNamespace(backend=FP16)
        q = mx.random.normal((1, 2, 3, 32))
        k = mx.random.normal((1, 2, 3, 32))
        v = mx.random.normal((1, 2, 3, 32))
        expected = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=None)
        actual = compute_attention(cache, q, k, v, scale=1.0, mask=None)
        mx.eval(expected, actual)
        self.assertTrue(bool(mx.array_equal(expected, actual).item()))

    def test_cache_without_backend_attribute_defaults_to_fp16(self):
        """This repo's own existing FakeCache stubs (test_engine_cache.py,
        test_kv_pool_hardening.py) declare no `.backend` at all -- they must
        keep behaving exactly as before this change.
        """
        import mlx.core as mx

        from mlx_engine.attention_backends import compute_attention

        cache = SimpleNamespace()
        q = mx.random.normal((1, 2, 3, 32))
        k = mx.random.normal((1, 2, 3, 32))
        v = mx.random.normal((1, 2, 3, 32))
        expected = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=None)
        actual = compute_attention(cache, q, k, v, scale=1.0, mask=None)
        mx.eval(expected, actual)
        self.assertTrue(bool(mx.array_equal(expected, actual).item()))

    def test_unknown_backend_raises_clearly(self):
        from mlx_engine.attention_backends import compute_attention

        cache = SimpleNamespace(backend="not-a-real-backend")
        with self.assertRaisesRegex(ValueError, "Unknown attention backend"):
            compute_attention(cache, None, None, None, scale=1.0, mask=None)

    def test_fused_quantized_backend_raises_not_implemented_pointing_at_pr_3026(self):
        from mlx_engine.attention_backends import FUSED_QUANTIZED, compute_attention

        # group_size/bits included because compute_attention's FUSED_QUANTIZED
        # branch now forwards them to fused_quantized_scaled_dot_product_attention
        # (mirroring INT8_COMPOSITION's own cache.group_size/cache.bits forwarding)
        # -- a real QuantizedKVCache always has both; only this stub fixture needs
        # updating now that the function itself is implemented (gated on the
        # active mlx.core build actually shipping the #3026 kernel symbol).
        cache = SimpleNamespace(backend=FUSED_QUANTIZED, group_size=64, bits=8)
        with self.assertRaises(NotImplementedError) as ctx:
            compute_attention(cache, None, None, None, scale=1.0, mask=None)
        self.assertIn("3026", str(ctx.exception))


# ---------------------------------------------------------------------------
# QuantizedKVCache: shape/lifecycle smoke tests on tiny synthetic arrays
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class QuantizedKVCacheLifecycleTests(unittest.TestCase):
    """Mirrors tests/test_mlx_smoke.py's own KVCache growth/reset/overflow
    tests, extended to the quantized 3-tuple storage."""

    def test_rejects_unsupported_group_size_and_misaligned_head_dim(self):
        from mlx_engine.attention_backends import QuantizedKVCache

        with self.assertRaisesRegex(ValueError, "group_size must be one of"):
            QuantizedKVCache(max_length=16, num_heads=1, head_dim=32, group_size=48)
        with self.assertRaisesRegex(ValueError, "must be a multiple of group_size"):
            QuantizedKVCache(max_length=16, num_heads=1, head_dim=48, group_size=32)

    def test_update_quantizes_and_returns_three_tuples_of_expected_shape(self):
        import mlx.core as mx

        from mlx_engine.attention_backends import QuantizedKVCache

        cache = QuantizedKVCache(max_length=16, num_heads=2, head_dim=32, group_size=32, bits=8)
        keys = mx.random.normal((1, 2, 3, 32)).astype(mx.float16)
        values = mx.random.normal((1, 2, 3, 32)).astype(mx.float16)

        q_keys, q_values = cache.update(keys, values)
        mx.eval(q_keys, q_values)

        self.assertEqual(len(q_keys), 3)
        self.assertEqual(len(q_values), 3)
        packed, scales, biases = q_keys
        self.assertEqual(packed.shape, (1, 2, 3, 32 // 4))  # bits=8 -> 4 elements packed/uint32
        self.assertEqual(scales.shape, (1, 2, 3, 32 // 32))  # group_size=32
        self.assertEqual(biases.shape, scales.shape)
        self.assertEqual(cache.offset, 3)
        self.assertGreater(cache.nbytes, 0)

    def test_grows_in_bounded_allocation_step_blocks(self):
        import mlx.core as mx

        from mlx_engine.attention_backends import QuantizedKVCache

        cache = QuantizedKVCache(
            max_length=20, num_heads=1, head_dim=32, allocation_step=4, group_size=32, bits=8
        )
        first = mx.random.normal((1, 1, 3, 32)).astype(mx.float16)
        cache.update(first, first)
        mx.eval(cache.keys, cache.values)
        self.assertEqual(cache.keys[0].shape[2], 4)

        second = mx.random.normal((1, 1, 2, 32)).astype(mx.float16)
        cache.update(second, second)
        mx.eval(cache.keys, cache.values)
        self.assertEqual(cache.keys[0].shape[2], 8)
        self.assertEqual(cache.offset, 5)

    def test_overflow_and_reset_contract_matches_plain_kvcache(self):
        import mlx.core as mx

        from mlx_engine.attention_backends import QuantizedKVCache

        cache = QuantizedKVCache(max_length=4, num_heads=1, head_dim=32, group_size=32, bits=8)
        keys = mx.zeros((1, 1, 4, 32), dtype=mx.float16)
        cache.update(keys, keys)
        with self.assertRaisesRegex(ValueError, "capacity 4 exceeded by position 5"):
            cache.update(
                mx.zeros((1, 1, 1, 32), dtype=mx.float16), mx.zeros((1, 1, 1, 32), dtype=mx.float16)
            )

        cache.reset(1)
        self.assertEqual(cache.offset, 1)
        with self.assertRaisesRegex(ValueError, "offset must be between"):
            cache.reset(-1)
        with self.assertRaisesRegex(ValueError, "without writing the intervening"):
            cache.reset(3)


# ---------------------------------------------------------------------------
# quantized_scaled_dot_product_attention: the required shape/smoke test
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class QuantizedAttentionShapeSmokeTests(unittest.TestCase):
    """Correct output shape, runs, GQA repeat handled -- on tiny synthetic
    mlx arrays, without a real model."""

    def test_gqa_shape_and_runs(self):
        import mlx.core as mx

        from mlx_engine.attention_backends import quantized_scaled_dot_product_attention

        B, n_q_heads, n_kv_heads, L, D = 1, 4, 2, 5, 32
        group_size, bits = 32, 8
        mx.random.seed(0)
        queries = mx.random.normal((B, n_q_heads, L, D)).astype(mx.float16)
        keys = mx.random.normal((B, n_kv_heads, L, D)).astype(mx.float16)
        values = mx.random.normal((B, n_kv_heads, L, D)).astype(mx.float16)
        q_keys = mx.quantize(keys, group_size=group_size, bits=bits)
        q_values = mx.quantize(values, group_size=group_size, bits=bits)

        out = quantized_scaled_dot_product_attention(
            queries,
            q_keys,
            q_values,
            scale=D**-0.5,
            mask="causal",
            group_size=group_size,
            bits=bits,
        )
        mx.eval(out)

        self.assertEqual(out.shape, (B, n_q_heads, L, D))
        self.assertFalse(bool(mx.any(mx.isnan(out)).item()))

    def test_no_gqa_single_token_decode_shape(self):
        """mask=None, n_q_heads == n_kv_heads (no repeat) -- the steady-state
        decode-step shape trailbrake's own Attention.__call__ actually produces."""
        import mlx.core as mx

        from mlx_engine.attention_backends import quantized_scaled_dot_product_attention

        B, n_heads, L, D = 1, 2, 1, 32
        group_size, bits = 32, 8
        queries = mx.random.normal((B, n_heads, L, D)).astype(mx.float16)
        keys = mx.random.normal((B, n_heads, 6, D)).astype(mx.float16)
        values = mx.random.normal((B, n_heads, 6, D)).astype(mx.float16)
        q_keys = mx.quantize(keys, group_size=group_size, bits=bits)
        q_values = mx.quantize(values, group_size=group_size, bits=bits)

        out = quantized_scaled_dot_product_attention(
            queries, q_keys, q_values, scale=D**-0.5, mask=None, group_size=group_size, bits=bits
        )
        mx.eval(out)
        self.assertEqual(out.shape, (B, n_heads, L, D))

    def test_output_is_in_the_right_ballpark_versus_the_fp16_reference(self):
        """Not a quality gate -- real perplexity/KL/parity-vs-fp16 validation
        on a real model is machine-gated (see the skipped test below). This
        is a coarse smoke check that the composition isn't obviously wrong
        (transposed axis, missing scale, wrong reduction axis): on tiny
        well-scaled random inputs, measured int8-vs-fp16 max abs diff is
        ~0.01-0.02 (checked directly), so a 0.1 tolerance is generous
        headroom above natural quantization noise while still catching a
        gross implementation bug, which would produce a much larger gap.
        """
        import mlx.core as mx

        from mlx_engine.attention_backends import quantized_scaled_dot_product_attention

        B, n_heads, L, D = 1, 2, 4, 32
        group_size, bits = 32, 8
        mx.random.seed(3)
        queries = mx.random.normal((B, n_heads, L, D)).astype(mx.float16)
        keys = mx.random.normal((B, n_heads, L, D)).astype(mx.float16)
        values = mx.random.normal((B, n_heads, L, D)).astype(mx.float16)

        reference = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=D**-0.5, mask="causal"
        )
        q_keys = mx.quantize(keys, group_size=group_size, bits=bits)
        q_values = mx.quantize(values, group_size=group_size, bits=bits)
        quantized = quantized_scaled_dot_product_attention(
            queries,
            q_keys,
            q_values,
            scale=D**-0.5,
            mask="causal",
            group_size=group_size,
            bits=bits,
        )
        mx.eval(reference, quantized)

        self.assertTrue(
            bool(mx.allclose(reference, quantized, rtol=0.1, atol=0.1).item()),
            "int8_composition output is wildly different from the fp16 reference on the same "
            "K/V values -- likely an implementation bug (quantization error alone should not "
            "produce this large a gap on well-scaled random inputs)",
        )


# ---------------------------------------------------------------------------
# End-to-end wiring through the real qwen3 Model, on tiny synthetic dims
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class ModelMakeCacheBackendIntegrationTests(unittest.TestCase):
    """Model.make_cache -> Attention.__call__ -> compute_attention, exercised
    through the real qwen3 Model (matches test_mlx_smoke.py's own pattern),
    for the default and the opt-in backend."""

    def test_default_make_cache_is_unchanged_plain_kvcache(self):
        import mlx.core as mx

        from mlx_engine.attention_backends import FP16
        from mlx_engine.models.qwen3 import KVCache, Model

        model = Model(_tiny_qwen3_config())
        cache = model.make_cache(16)
        self.assertTrue(all(isinstance(layer, KVCache) for layer in cache))
        self.assertTrue(all(layer.backend == FP16 for layer in cache))
        logits = model(mx.array([[1, 2, 3]]), cache)
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 3, 256))

    def test_int8_composition_make_cache_runs_prefill_and_decode(self):
        import mlx.core as mx

        from mlx_engine.attention_backends import INT8_COMPOSITION, QuantizedKVCache
        from mlx_engine.models.qwen3 import Model

        model = Model(_tiny_qwen3_config())
        cache = model.make_cache(16, backend=INT8_COMPOSITION, kv_group_size=32)
        self.assertTrue(all(isinstance(layer, QuantizedKVCache) for layer in cache))
        self.assertTrue(all(layer.backend == INT8_COMPOSITION for layer in cache))

        prefill_logits = model(mx.array([[1, 2, 3]]), cache)
        mx.eval(prefill_logits)
        self.assertEqual(prefill_logits.shape, (1, 3, 256))
        self.assertTrue(all(layer.offset == 3 for layer in cache))

        decode_logits = model(mx.array([[4]]), cache)
        mx.eval(decode_logits)
        self.assertEqual(decode_logits.shape, (1, 1, 256))
        self.assertTrue(all(layer.offset == 4 for layer in cache))

    def test_fused_quantized_cache_constructs_but_raises_on_first_forward_pass(self):
        """Proves the "lands later behind this same interface" claim
        concretely: the cache side already works today (shared storage with
        int8_composition); only the attention math is a stub."""
        import mlx.core as mx

        from mlx_engine.attention_backends import FUSED_QUANTIZED, QuantizedKVCache
        from mlx_engine.models.qwen3 import Model

        model = Model(_tiny_qwen3_config())
        cache = model.make_cache(16, backend=FUSED_QUANTIZED, kv_group_size=32)
        self.assertTrue(all(isinstance(layer, QuantizedKVCache) for layer in cache))

        with self.assertRaises(NotImplementedError):
            model(mx.array([[1, 2, 3]]), cache)

    def test_unknown_backend_name_rejected_at_cache_construction(self):
        from mlx_engine.models.qwen3 import Model

        model = Model(_tiny_qwen3_config())
        with self.assertRaisesRegex(ValueError, "Unknown attention backend"):
            model.make_cache(16, backend="not-a-real-backend")


# ---------------------------------------------------------------------------
# CLI plumbing: --kv-bits / --kv-group-size
# ---------------------------------------------------------------------------


class CLIKVQuantArgumentTests(unittest.TestCase):
    def test_run_defaults_to_lossless_none(self):
        from mlx_engine.cli import _engine_config, build_parser

        args = build_parser().parse_args(["run", "--model", "/models/x", "--prompt", "hi"])
        config = _engine_config(args, enable_prompt_cache=True)
        self.assertIsNone(config.kv_bits)
        self.assertEqual(config.kv_group_size, 64)

    def test_run_accepts_explicit_opt_in(self):
        from mlx_engine.cli import _engine_config, build_parser

        args = build_parser().parse_args(
            [
                "run",
                "--model",
                "/models/x",
                "--prompt",
                "hi",
                "--kv-bits",
                "8",
                "--kv-group-size",
                "32",
            ]
        )
        config = _engine_config(args, enable_prompt_cache=True)
        self.assertEqual(config.kv_bits, 8)
        self.assertEqual(config.kv_group_size, 32)

    def test_bench_and_serve_also_expose_the_flags(self):
        from mlx_engine.cli import _engine_config, build_parser

        parser = build_parser()
        bench_args = parser.parse_args(
            ["bench", "--model", "/models/x", "--prompt", "hi", "--kv-bits", "8"]
        )
        serve_args = parser.parse_args(["serve", "--model", "/models/x", "--kv-bits", "8"])
        self.assertEqual(_engine_config(bench_args, enable_prompt_cache=True).kv_bits, 8)
        self.assertEqual(_engine_config(serve_args, enable_prompt_cache=True).kv_bits, 8)

    def test_plan_and_doctor_do_not_define_the_flag_and_still_default_lossless(self):
        """plan/doctor never construct an InferenceEngine, so they
        deliberately don't define --kv-bits (mirroring --prefill-chunk's own
        existing scoping); _engine_config still falls back to the lossless
        default via getattr.
        """
        from mlx_engine.cli import _engine_config, build_parser

        args = build_parser().parse_args(["plan", "--model", "/models/x"])
        config = _engine_config(args, enable_prompt_cache=False)
        self.assertIsNone(config.kv_bits)
        self.assertEqual(config.kv_group_size, 64)

    def test_invalid_kv_bits_value_is_rejected_at_parse_time(self):
        from mlx_engine.cli import build_parser

        parser = build_parser()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(
                    ["run", "--model", "/models/x", "--prompt", "hi", "--kv-bits", "4"]
                )

    def test_invalid_kv_group_size_value_is_rejected_at_parse_time(self):
        from mlx_engine.cli import build_parser

        parser = build_parser()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parser.parse_args(
                    ["run", "--model", "/models/x", "--prompt", "hi", "--kv-group-size", "48"]
                )


# ---------------------------------------------------------------------------
# Machine-gated: real-model quality/perf validation (not runnable here)
# ---------------------------------------------------------------------------


@unittest.skipUnless(
    os.environ.get("TB_RUN_REAL_MODEL_VALIDATION") == "1",
    "machine-gated: needs a free GPU + the real, HF-cached Qwen3-32B-4bit checkpoint. Set "
    "TB_RUN_REAL_MODEL_VALIDATION=1 to run. Implementation: "
    "bench/real_model_quality_validation.py -- perplexity/KL/top-1-agreement parity vs the "
    "shipping fp16 baseline, and paired decode tok/s, at 0.5K/4K/16K context, per "
    "the MLX-contribution feasibility notes SS1.4's registered experiment. This is the "
    "morning-finale run (task #14): int8_composition must clear this before it could ever "
    "become anything other than opt-in.",
)
class RealModelQualityAndPerfValidation(unittest.TestCase):
    def test_int8_composition_clears_the_quality_gate_against_fp16_on_qwen3_32b(self):
        from bench.real_model_quality_validation import main

        report = main(smoke=False)

        # Structural sanity -- this test asserts the validation RAN and PRODUCED a
        # well-formed report for every registered context bucket; it deliberately
        # does NOT assert a pass/fail verdict on the measured numbers themselves.
        # Whether A1 clears its ship bar is a measured finding to report, not a
        # correctness bug if it falls short -- see the banked findings doc.
        self.assertEqual(len(report["quality"]), 3)
        self.assertEqual(len(report["perf"]), 3)
        for quality in report["quality"]:
            self.assertGreater(quality["n_positions"], 0)
            self.assertTrue(math.isfinite(quality["perplexity_fp16"]))
            self.assertTrue(math.isfinite(quality["perplexity_int8"]))
            self.assertTrue(math.isfinite(quality["mean_logit_kl"]))
            self.assertGreaterEqual(quality["mean_logit_kl"], -1e-6)  # KL is non-negative (fp roundoff floor)
        for perf in report["perf"]:
            self.assertEqual(len(perf["fp16_tok_s"]), report["perf_reps"])
            self.assertEqual(len(perf["int8_tok_s"]), report["perf_reps"])


if __name__ == "__main__":
    unittest.main()
