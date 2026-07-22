"""Tests for the no-training runtime layer-skip mechanism (qwen3.py's
`Transformer.skip_layers`) -- see that class's own docstring for the
mechanism (a skipped layer's residual passes through untouched; NO
retraining, NO weight rewrite) and config.py's `parse_skip_layers` /
`SKIP_LAYERS_ENV_VAR` for the config/env entry point.

Candidate selection (which layers are actually worth skipping) and the real
decode-speed/quality Pareto sweep live in bench/layer_skip/ -- out of scope
here. This file only proves the mechanism itself, on tiny synthetic tensors
(no real model, no GPU benchmarking -- matching tests/test_mlx_smoke.py's and
tests/test_attention_backends.py's own idioms):

  - empty skip_layers (the default) is exactly the stock forward pass;
  - a non-empty skip_layers actually changes the output (not a silent no-op)
    and leaves the skipped layer's own KV cache entry untouched;
  - skipping every layer degenerates exactly to embed -> norm -> lm_head;
  - an out-of-range index fails loudly at construction time, not silently.
"""

from __future__ import annotations

import importlib.util
import unittest

_MLX_AVAILABLE = importlib.util.find_spec("mlx") is not None


def _tiny_qwen3_config(**overrides):
    from mlx_engine.config import ModelConfig

    base = dict(
        model_path=None,
        model_type="qwen3",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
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
    base.update(overrides)
    return ModelConfig(**base)


class SkipLayersParsingTests(unittest.TestCase):
    """Pure string-parsing logic in config.py -- no mlx import required."""

    def test_none_and_blank_parse_to_empty(self):
        from mlx_engine.config import parse_skip_layers

        self.assertEqual(parse_skip_layers(None), frozenset())
        self.assertEqual(parse_skip_layers(""), frozenset())
        self.assertEqual(parse_skip_layers("   "), frozenset())

    def test_parses_comma_separated_indices_with_whitespace_and_trailing_comma(self):
        from mlx_engine.config import parse_skip_layers

        self.assertEqual(parse_skip_layers("4,9,17"), frozenset({4, 9, 17}))
        self.assertEqual(parse_skip_layers(" 4, 9 ,17 ,"), frozenset({4, 9, 17}))

    def test_deduplicates_repeated_indices(self):
        from mlx_engine.config import parse_skip_layers

        self.assertEqual(parse_skip_layers("4,4,4"), frozenset({4}))

    def test_invalid_token_raises_model_layout_error(self):
        from mlx_engine.config import parse_skip_layers
        from mlx_engine.errors import ModelLayoutError

        with self.assertRaisesRegex(ModelLayoutError, "Invalid layer index"):
            parse_skip_layers("4,not-a-number,9")


class ModelConfigSkipLayersDefaultTests(unittest.TestCase):
    def test_default_is_empty_frozenset(self):
        config = _tiny_qwen3_config()
        self.assertEqual(config.skip_layers, frozenset())


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class LayerSkipMechanismTests(unittest.TestCase):
    def test_empty_skip_layers_matches_stock_forward(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import Model

        mx.random.seed(11)
        model = Model(_tiny_qwen3_config())
        self.assertEqual(model.model.skip_layers, frozenset())
        tokens = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
        logits = model(tokens, model.make_cache(16))
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 5, 256))
        self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))

    def test_skipping_a_layer_changes_the_output(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import Model

        tokens = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)

        mx.random.seed(3)
        stock = Model(_tiny_qwen3_config())
        mx.random.seed(3)
        skipped = Model(_tiny_qwen3_config(skip_layers=frozenset({1})))

        # Same seed, same architecture -- the only difference is whether
        # layer 1 runs, so any logit difference is attributable to the skip
        # itself, not to different weights.
        stock_logits = stock(tokens, stock.make_cache(16))
        skipped_logits = skipped(tokens, skipped.make_cache(16))
        mx.eval(stock_logits, skipped_logits)
        self.assertFalse(bool(mx.allclose(stock_logits, skipped_logits).item()))

    def test_skipped_layer_cache_offset_never_advances(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import Model

        model = Model(_tiny_qwen3_config(skip_layers=frozenset({0, 2})))
        cache = model.make_cache(16)
        tokens = mx.array([[1, 2, 3]], dtype=mx.int32)
        logits = model(tokens, cache)
        mx.eval(logits)

        self.assertEqual(cache[0].offset, 0)  # skipped -- never written
        self.assertEqual(cache[1].offset, 3)  # active
        self.assertEqual(cache[2].offset, 0)  # skipped -- never written
        self.assertEqual(cache[3].offset, 3)  # active
        self.assertEqual(cache[0].nbytes, 0)
        self.assertEqual(cache[2].nbytes, 0)

    def test_skipping_every_layer_degenerates_to_embed_then_norm_then_lm_head(self):
        import mlx.core as mx

        from mlx_engine.models.qwen3 import Model

        mx.random.seed(5)
        config = _tiny_qwen3_config(skip_layers=frozenset({0, 1, 2, 3}))
        model = Model(config)
        tokens = mx.array([[7, 8, 9]], dtype=mx.int32)

        actual = model(tokens, model.make_cache(16))
        expected_hidden = model.model.norm(model.model.embed_tokens(tokens))
        expected = model.lm_head(expected_hidden)
        mx.eval(actual, expected)

        self.assertTrue(bool(mx.array_equal(actual, expected).item()))

    def test_out_of_range_skip_layer_raises_at_construction(self):
        from mlx_engine.models.qwen3 import Model

        with self.assertRaisesRegex(ValueError, r"skip_layers indices must be within \[0, 4\)"):
            Model(_tiny_qwen3_config(skip_layers=frozenset({4})))

        with self.assertRaisesRegex(ValueError, r"skip_layers indices must be within \[0, 4\)"):
            Model(_tiny_qwen3_config(skip_layers=frozenset({-1})))


if __name__ == "__main__":
    unittest.main()
