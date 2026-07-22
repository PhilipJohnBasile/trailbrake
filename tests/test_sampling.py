import importlib.util
import math
import unittest


@unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX is not installed")
class SamplingTests(unittest.TestCase):
    def test_sampling_validation_accepts_supported_boundaries(self):
        from mlx_engine.sampling import validate_sampling

        for temperature, top_p in ((0.0, 1.0), (1.0, 0.5), (0.25, 1e-6)):
            with self.subTest(temperature=temperature, top_p=top_p):
                validate_sampling(temperature=temperature, top_p=top_p)

    def test_sampling_validation_rejects_non_finite_and_out_of_range_values(self):
        from mlx_engine.sampling import validate_sampling

        invalid = (
            (-0.01, 1.0),
            (math.inf, 1.0),
            (math.nan, 1.0),
            (1.0, 0.0),
            (1.0, -0.01),
            (1.0, 1.01),
            (1.0, math.inf),
            (1.0, math.nan),
        )
        for temperature, top_p in invalid:
            with self.subTest(temperature=temperature, top_p=top_p):
                with self.assertRaises(ValueError):
                    validate_sampling(temperature=temperature, top_p=top_p)

    def test_greedy_sampling_excludes_eos_without_mutating_logits(self):
        import mlx.core as mx

        from mlx_engine.sampling import sample

        logits = mx.array([[1.0, 5.0, 10.0], [1.0, 9.0, 8.0]])
        sampled = sample(
            logits,
            temperature=0.0,
            top_p=1.0,
            excluded_token_ids=(2,),
        )
        mx.eval(sampled)

        self.assertEqual(sampled.tolist(), [1, 1])
        self.assertEqual(logits[:, 2].tolist(), [10.0, 8.0])

    def test_stochastic_sampling_is_reproducible_for_a_fixed_seed(self):
        import mlx.core as mx

        from mlx_engine.sampling import sample

        logits = mx.broadcast_to(mx.array([[0.0, 0.1, 0.2, 0.3, 0.4]]), (64, 5))

        mx.random.seed(123)
        first = sample(logits, temperature=0.8, top_p=0.85)
        mx.eval(first)
        mx.random.seed(123)
        second = sample(logits, temperature=0.8, top_p=0.85)
        mx.eval(second)
        mx.random.seed(124)
        third = sample(logits, temperature=0.8, top_p=0.85)
        mx.eval(third)

        self.assertTrue(bool(mx.array_equal(first, second).item()))
        self.assertFalse(bool(mx.array_equal(first, third).item()))

    def test_fp16_low_temperature_division_does_not_overflow_to_nan(self):
        """Regression test: dividing fp16 logits by a small (but validator-
        permitted) temperature used to overflow fp16's ~65504 max to +inf,
        which turned softmax/cumsum into all-NaN throughout the top-p
        pipeline. `sample()` fixes this by upcasting to float32 before
        dividing. This directly checks the same intermediate arithmetic
        `sample()` now performs (float32 division/softmax/cumsum/mask) for
        the exact reproduction numbers reported against the pre-fix code
        (fp16 logits [20, 15, 10, 5, 1], temperature 3e-4) and asserts none
        of it is NaN -- pre-fix, every one of these was NaN.
        """
        import mlx.core as mx

        logits = mx.array([[20.0, 15.0, 10.0, 5.0, 1.0]], dtype=mx.float16)
        temperature = 3e-4
        top_p = 0.9

        scaled = logits.astype(mx.float32) / temperature
        order = mx.argsort(scaled, axis=-1)[:, ::-1]
        sorted_logits = mx.take_along_axis(scaled, order, axis=-1)
        probabilities = mx.softmax(sorted_logits, axis=-1)
        cumulative = mx.cumsum(probabilities, axis=-1)
        masked = mx.where(cumulative - probabilities > top_p, -float("inf"), sorted_logits)
        mx.eval(probabilities, cumulative, masked)

        self.assertFalse(bool(mx.any(mx.isnan(probabilities)).item()))
        self.assertFalse(bool(mx.any(mx.isnan(cumulative)).item()))
        self.assertFalse(bool(mx.any(mx.isnan(masked)).item()))

    def test_fp16_low_temperature_top_p_sampling_is_not_forced_deterministic(self):
        """Regression test for the same overflow bug, exercised through the
        public `sample()` API: with a genuine tie between the top two fp16
        logits, the pre-fix code both overflowed to +inf *and* -- because a
        NaN cumulative sum makes the top-p mask comparison always False, and
        `mx.random.categorical` breaks an exact tie at +inf by always
        picking the same position -- silently collapsed "random" sampling
        into a fixed index regardless of the seed (confirmed directly:
        the pre-fix arithmetic reproduced here always returned index 1,
        never index 0, across 30 seeds). The fix must let both tied
        candidates actually get sampled.
        """
        import mlx.core as mx

        from mlx_engine.sampling import sample

        logits = mx.array([[20.0, 20.0, 10.0, 5.0, 1.0]], dtype=mx.float16)
        temperature = 3e-4
        top_p = 0.9

        seen: set[int] = set()
        for seed in range(30):
            mx.random.seed(seed)
            sampled = sample(logits, temperature=temperature, top_p=top_p)
            mx.eval(sampled)
            token = int(sampled.item())
            self.assertIn(token, (0, 1), "top-p(0.9) should only admit the tied top-2 candidates")
            seen.add(token)

        self.assertEqual(
            seen,
            {0, 1},
            "the tied top-2 candidates must both be reachable -- a single fixed index across "
            "every seed is exactly the pre-fix NaN-driven determinism this test guards against",
        )

    def test_bf16_normal_temperature_sampling_output_is_unchanged_by_the_float32_upcast(self):
        """The float32 upcast added to fix the fp16-overflow bug must be a
        no-op for the unaffected (bf16, ordinary-temperature) case this
        engine actually defaults to. bf16 -> float32 is a lossless
        widening (bf16 is exactly the top 16 bits of float32), so this pins
        the exact result cross-checked against the pre-fix (bf16-native
        division) arithmetic for this seed/logits/temperature/top_p
        combination -- they agree bit-for-bit.
        """
        import mlx.core as mx

        from mlx_engine.sampling import sample

        logits = mx.array([[0.5, 1.5, 2.0, -0.5, 0.1]], dtype=mx.bfloat16)

        mx.random.seed(7)
        sampled = sample(logits, temperature=0.8, top_p=0.9)
        mx.eval(sampled)
        # Cross-checked against the pre-fix (bf16-native, no upcast) code
        # path for this exact seed/input -- identical result.
        self.assertEqual(int(sampled.item()), 2)


if __name__ == "__main__":
    unittest.main()
