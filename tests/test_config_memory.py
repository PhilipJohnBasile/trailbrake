import json
import tempfile
import unittest
from pathlib import Path

from mlx_engine.config import EngineConfig, ModelConfig
from mlx_engine.errors import ModelLayoutError, ModelNotSupported
from mlx_engine.hardware import HardwareProfile
from mlx_engine.memory import build_memory_plan, estimate_kv_cache_bytes


def _model_dir(root: Path, **overrides) -> Path:
    model = root / "model"
    model.mkdir()
    config = {
        "model_type": "qwen3",
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "max_position_embeddings": 32768,
        "eos_token_id": 2,
    }
    config.update(overrides)
    (model / "config.json").write_text(json.dumps(config))
    (model / "tokenizer.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"x" * 1024)
    return model


def _hardware() -> HardwareProfile:
    return HardwareProfile(
        chip_name="Apple M5 Max",
        generation=5,
        tier="Max",
        memory_bytes=128 * 2**30,
        cpu_count=16,
        machine="arm64",
        macos_version="27.0",
        metal_available=True,
    )


class ConfigMemoryTests(unittest.TestCase):
    def test_loads_qwen3_config(self):
        with tempfile.TemporaryDirectory() as directory:
            config = ModelConfig.load(_model_dir(Path(directory)).resolve())
            self.assertEqual(config.model_type, "qwen3")
            self.assertEqual(config.head_dim, 64)
            self.assertEqual(config.eos_token_id, 2)

    def test_memory_plan_keeps_os_and_app_headroom(self):
        with tempfile.TemporaryDirectory() as directory:
            model = ModelConfig.load(_model_dir(Path(directory)).resolve())
            hardware = _hardware()
            engine = EngineConfig(context_length=8192)
            plan = build_memory_plan(hardware, model, engine)
            self.assertTrue(plan.fits)
            self.assertEqual(plan.kv_cache_bytes, estimate_kv_cache_bytes(model, 8192))
            self.assertLessEqual(
                plan.mlx_memory_limit_bytes,
                hardware.memory_bytes - plan.os_app_reserve_bytes,
            )

    def test_fp32_kv_cache_planning_uses_four_bytes_per_element(self):
        with tempfile.TemporaryDirectory() as directory:
            model = ModelConfig.load(_model_dir(Path(directory), torch_dtype="float32").resolve())
            context_length = 4096
            expected = (
                2
                * model.num_hidden_layers
                * model.num_key_value_heads
                * context_length
                * model.head_dim
                * 4
            )

            self.assertEqual(model.torch_dtype, "float32")
            self.assertEqual(model.kv_cache_bytes_per_element, 4)
            self.assertEqual(estimate_kv_cache_bytes(model, context_length), expected)
            plan = build_memory_plan(
                _hardware(),
                model,
                EngineConfig(context_length=context_length),
            )
            self.assertEqual(plan.kv_cache_bytes, expected)

    def test_memory_plan_rejects_context_above_model_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            model = ModelConfig.load(
                _model_dir(Path(directory), max_position_embeddings=128).resolve()
            )
            engine = EngineConfig(context_length=129, prefill_chunk_size=128)

            with self.assertRaisesRegex(ModelLayoutError, "exceeds the model limit"):
                build_memory_plan(_hardware(), model, engine)

    def test_rejects_unimplemented_rope_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _model_dir(
                Path(directory),
                rope_scaling={"rope_type": "linear", "factor": 2.0},
            ).resolve()

            with self.assertRaisesRegex(ModelNotSupported, "rope_scaling is not implemented"):
                ModelConfig.load(path)

    def test_rejects_non_positive_model_dimensions(self):
        invalid_dimensions = {
            "hidden_size": 0,
            "intermediate_size": -1,
            "num_hidden_layers": 0,
            "num_key_value_heads": 0,
            "vocab_size": 0,
            "max_position_embeddings": -1,
            "head_dim": -1,
        }
        for name, value in invalid_dimensions.items():
            with self.subTest(dimension=name), tempfile.TemporaryDirectory() as directory:
                path = _model_dir(Path(directory), **{name: value}).resolve()

                with self.assertRaisesRegex(ModelLayoutError, "dimensions must be positive"):
                    ModelConfig.load(path)

    def test_rejects_invalid_grouped_attention_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _model_dir(
                Path(directory),
                num_attention_heads=6,
                num_key_value_heads=4,
            ).resolve()

            with self.assertRaisesRegex(ModelLayoutError, "must be divisible"):
                ModelConfig.load(path)


if __name__ == "__main__":
    unittest.main()
