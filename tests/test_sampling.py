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


if __name__ == "__main__":
    unittest.main()
