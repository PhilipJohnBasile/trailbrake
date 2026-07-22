import importlib.util
import unittest


def _tiny_qwen3_config():
    from mlx_engine.config import ModelConfig

    return ModelConfig(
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
        head_dim=16,
        tie_word_embeddings=False,
        attention_bias=False,
        eos_token_id=2,
    )


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is not installed")
class MLXSmokeTests(unittest.TestCase):
    def test_tiny_qwen3_forward_uses_growing_cache(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import Model

        model = Model(_tiny_qwen3_config())
        cache = model.make_cache(16)
        logits = model(mx.array([[1, 2, 3]]), cache)
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 3, 256))
        self.assertTrue(all(layer.offset == 3 for layer in cache))

    def test_kv_cache_grows_in_bounded_blocks_and_preserves_values(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import KVCache

        cache = KVCache(max_length=10, num_heads=1, head_dim=2, allocation_step=4)
        first = mx.arange(6, dtype=mx.float32).reshape(1, 1, 3, 2)
        cache.update(first, first + 10)
        mx.eval(cache.keys, cache.values)
        self.assertEqual(cache.keys.shape[2], 4)

        second = mx.arange(4, dtype=mx.float32).reshape(1, 1, 2, 2) + 20
        keys, values = cache.update(second, second + 10)
        mx.eval(keys, values)

        self.assertEqual(cache.keys.shape[2], 8)
        self.assertTrue(bool(mx.array_equal(keys[:, :, :3], first).item()))
        self.assertTrue(bool(mx.array_equal(keys[:, :, 3:], second).item()))
        self.assertTrue(bool(mx.array_equal(values[:, :, :3], first + 10).item()))
        self.assertTrue(bool(mx.array_equal(values[:, :, 3:], second + 10).item()))

    def test_kv_cache_accepts_exact_boundary_and_rejects_overflow(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import KVCache

        cache = KVCache(max_length=4, num_heads=2, head_dim=3)
        keys = mx.zeros((1, 2, 4, 3))
        values = mx.ones((1, 2, 4, 3))

        cached_keys, cached_values = cache.update(keys, values)
        mx.eval(cached_keys, cached_values)
        self.assertEqual(cache.offset, 4)
        self.assertEqual(cached_keys.shape, (1, 2, 4, 3))
        self.assertGreater(cache.nbytes, 0)

        with self.assertRaisesRegex(ValueError, "capacity 4 exceeded by position 5"):
            cache.update(mx.zeros((1, 2, 1, 3)), mx.zeros((1, 2, 1, 3)))

    def test_kv_cache_reset_reuses_allocated_buffers(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import KVCache

        cache = KVCache(max_length=4, num_heads=2, head_dim=3)
        cache.update(mx.zeros((1, 2, 2, 3)), mx.zeros((1, 2, 2, 3)))
        allocated_keys = cache.keys
        allocated_values = cache.values
        allocated_bytes = cache.nbytes

        cache.reset(1)
        cache.update(mx.ones((1, 2, 3, 3)), mx.ones((1, 2, 3, 3)))
        self.assertEqual(cache.offset, 4)
        self.assertIs(cache.keys, allocated_keys)
        self.assertIs(cache.values, allocated_values)
        self.assertEqual(cache.nbytes, allocated_bytes)

        cache.reset()
        self.assertEqual(cache.offset, 0)
        self.assertEqual(cache.nbytes, allocated_bytes)
        for invalid_offset in (-1, 5):
            with self.subTest(offset=invalid_offset):
                with self.assertRaisesRegex(ValueError, "offset must be between"):
                    cache.reset(invalid_offset)

        unallocated = KVCache(max_length=4, num_heads=2, head_dim=3)
        with self.assertRaisesRegex(ValueError, "Cannot reuse an unallocated"):
            unallocated.reset(1)

        cache.update(mx.ones((1, 2, 1, 3)), mx.ones((1, 2, 1, 3)))
        with self.assertRaisesRegex(ValueError, "without writing the intervening"):
            cache.reset(2)

    def test_kv_cache_reserves_request_capacity_once(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import KVCache

        cache = KVCache(max_length=20, num_heads=1, head_dim=2, allocation_step=4)
        cache.reserve(10)
        self.assertEqual(cache.keys.shape[2], 12)
        allocated_keys = cache.keys
        cache.update(mx.ones((1, 1, 10, 2)), mx.ones((1, 1, 10, 2)))
        self.assertIs(cache.keys, allocated_keys)

        with self.assertRaisesRegex(ValueError, "reservation must be between"):
            cache.reserve(21)

    def test_chunked_prefill_matches_single_causal_forward(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import Model

        mx.random.seed(7)
        model = Model(_tiny_qwen3_config())
        tokens = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)

        full_logits = model(tokens, model.make_cache(16))
        chunk_cache = model.make_cache(16)
        chunk_outputs = []
        for chunk in (tokens[:, :2], tokens[:, 2:5], tokens[:, 5:]):
            output = model(chunk, chunk_cache)
            # Cache mutations are lazy in MLX, so each chunk must complete
            # before the next chunk reads the updated state.
            mx.eval(output)
            chunk_outputs.append(output)
        chunk_logits = mx.concatenate(chunk_outputs, axis=1)
        mx.eval(full_logits, chunk_logits)

        # SDPA uses different reduction shapes for full and chunked passes.
        # The small floating-point drift must not change greedy token choices.
        self.assertTrue(bool(mx.allclose(full_logits, chunk_logits, rtol=3e-3, atol=3e-3).item()))
        self.assertTrue(
            bool(
                mx.array_equal(
                    mx.argmax(full_logits, axis=-1), mx.argmax(chunk_logits, axis=-1)
                ).item()
            )
        )
        self.assertTrue(all(layer.offset == tokens.shape[1] for layer in chunk_cache))


if __name__ == "__main__":
    unittest.main()
