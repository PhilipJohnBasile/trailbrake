"""Tests for the opt-in external-drafter speculative-decoding path
(src/mlx_engine/speculative.py). Every test here mocks the drafter/model --
none loads a real checkpoint, imports real mlx_lm, or touches a GPU (see
SpeculativeEngine's `loader`/`generate_fn` injection seam, purpose-built for
this). The one exception (`test_real_lazy_import_path_is_opt_in_only`)
deliberately exercises the REAL lazy-import branch to prove mlx-lm is not a
hidden hard dependency -- it asserts a clean ModuleNotFoundError, never
imports a model.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mlx_engine.config import EngineConfig, ModelConfig
from mlx_engine.hardware import HardwareProfile
from mlx_engine.speculative import (
    DRAFT_MODEL_ENV_VAR,
    NUM_DRAFT_TOKENS_ENV_VAR,
    SpeculativeConfig,
    SpeculativeEngine,
    _reconstruct_acceptance_rate,
)


def _model_dir(root: Path, name: str = "model") -> Path:
    """Minimal on-disk fixture satisfying ModelConfig.load's parsing --
    mirrors tests/test_config_memory.py's own `_model_dir` helper (small,
    deliberate duplication rather than reaching into that module's private
    name -- same convention this codebase already documents elsewhere,
    e.g. bench/kv_resume/common.py's DEFAULT_CHECKPOINT comment)."""
    model = root / name
    model.mkdir()
    config = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 1000,
        "max_position_embeddings": 32768,
        "eos_token_id": 2,
    }
    (model / "config.json").write_text(json.dumps(config))
    (model / "tokenizer.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"x" * 64)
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


class _FakeTokenizer:
    def __init__(self, *, vocab_size: int = 1000, bos_token: str | None = None) -> None:
        self.vocab_size = vocab_size
        self.bos_token = bos_token
        self.encode_calls: list[tuple[str, bool]] = []

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        self.encode_calls.append((text, add_special_tokens))
        return list(range(1, len(text.split()) + 1))


def _response(text: str, token: int, *, from_draft: bool, finish_reason: str | None = None):
    return SimpleNamespace(text=text, token=token, from_draft=from_draft, finish_reason=finish_reason)


def _make_fake_generate_fn(responses):
    calls: list[dict] = []

    def _fake(model, tokenizer, prompt, *, max_tokens, draft_model, num_draft_tokens):
        calls.append(
            {
                "model": model,
                "tokenizer": tokenizer,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "draft_model": draft_model,
                "num_draft_tokens": num_draft_tokens,
            }
        )
        yield from responses

    _fake.calls = calls
    return _fake


def _make_fake_loader(models: dict):
    calls: list[str] = []

    def _loader(path):
        calls.append(path)
        return models[path]

    _loader.calls = calls
    return _loader


class SpeculativeConfigTests(unittest.TestCase):
    def test_unset_env_is_disabled_with_default_num_draft_tokens(self):
        config = SpeculativeConfig.from_env({})
        self.assertFalse(config.enabled)
        self.assertIsNone(config.draft_model_path)
        self.assertEqual(config.num_draft_tokens, 3)

    def test_blank_draft_model_env_is_disabled(self):
        config = SpeculativeConfig.from_env({DRAFT_MODEL_ENV_VAR: "   "})
        self.assertFalse(config.enabled)

    def test_absolute_draft_model_path_enables_it(self):
        config = SpeculativeConfig.from_env({DRAFT_MODEL_ENV_VAR: "/models/qwen3-0.6b-4bit"})
        self.assertTrue(config.enabled)
        self.assertEqual(config.draft_model_path, Path("/models/qwen3-0.6b-4bit"))

    def test_relative_draft_model_path_raises(self):
        with self.assertRaises(ValueError):
            SpeculativeConfig.from_env({DRAFT_MODEL_ENV_VAR: "relative/path"})

    def test_tilde_is_expanded(self):
        config = SpeculativeConfig.from_env({DRAFT_MODEL_ENV_VAR: "~/models/draft"})
        assert config.draft_model_path is not None
        self.assertTrue(config.draft_model_path.is_absolute())
        self.assertNotIn("~", str(config.draft_model_path))

    def test_custom_num_draft_tokens_is_parsed(self):
        config = SpeculativeConfig.from_env(
            {DRAFT_MODEL_ENV_VAR: "/models/draft", NUM_DRAFT_TOKENS_ENV_VAR: "5"}
        )
        self.assertEqual(config.num_draft_tokens, 5)

    def test_non_integer_num_draft_tokens_raises(self):
        with self.assertRaises(ValueError):
            SpeculativeConfig.from_env({NUM_DRAFT_TOKENS_ENV_VAR: "three"})

    def test_zero_or_negative_num_draft_tokens_raises(self):
        for value in ("0", "-1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SpeculativeConfig.from_env({NUM_DRAFT_TOKENS_ENV_VAR: value})

    def test_reads_real_os_environ_by_default(self):
        # No env override passed -- from_env() must fall back to os.environ
        # rather than requiring every caller to pass one explicitly.
        config = SpeculativeConfig.from_env()
        self.assertIsInstance(config, SpeculativeConfig)


class ReconstructAcceptanceRateTests(unittest.TestCase):
    """Same three scenarios bench/spec_decode/run_spec_decode.py's own
    --self-test hand-traces against mlx-lm's real round shape (see that
    file's Step 3) -- this is the identical algorithm, ported for module
    independence (see _reconstruct_acceptance_rate's docstring)."""

    def test_scenario_all_draft_tokens_accepted(self):
        flags = [True, True, True, False, True, True, True, False, True]
        rate = _reconstruct_acceptance_rate(flags, num_draft_tokens=3, max_tokens=9)
        self.assertEqual(rate, 1.0)

    def test_scenario_mixed_accept_reject(self):
        flags = [True, True, False, False, True, True, True, False, True, False]
        rate = _reconstruct_acceptance_rate(flags, num_draft_tokens=3, max_tokens=10)
        self.assertAlmostEqual(rate, 6 / 11)

    def test_scenario_all_rejected(self):
        flags = [False, False, False, False, False, False]
        rate = _reconstruct_acceptance_rate(flags, num_draft_tokens=2, max_tokens=6)
        self.assertEqual(rate, 0.0)

    def test_malformed_stream_returns_none_instead_of_raising(self):
        # Two True's back to back where a single target correction/bonus
        # token was expected -- bench's own compute_acceptance_stats raises
        # ValueError on this; the serving version must not crash a request
        # over a telemetry accounting mismatch (see docstring).
        rate = _reconstruct_acceptance_rate([True, True], num_draft_tokens=1, max_tokens=10)
        self.assertIsNone(rate)

    def test_zero_tokens_proposed_returns_none_not_nan(self):
        rate = _reconstruct_acceptance_rate([], num_draft_tokens=3, max_tokens=0)
        self.assertIsNone(rate)


class SpeculativeEngineConstructionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.model_config = ModelConfig.load(_model_dir(Path(self.tempdir.name), "target"))
        self.engine_config = EngineConfig(context_length=4096)
        self.hardware = _hardware()

    def test_disabled_config_is_rejected(self):
        disabled = SpeculativeConfig(draft_model_path=None, num_draft_tokens=3)
        with self.assertRaises(ValueError):
            SpeculativeEngine(
                self.model_config, self.engine_config, self.hardware, disabled,
                loader=_make_fake_loader({}), generate_fn=_make_fake_generate_fn([]),
            )

    def test_vocab_mismatch_between_target_and_draft_raises(self):
        draft_path = Path(self.tempdir.name) / "draft-marker"
        spec_config = SpeculativeConfig(draft_model_path=draft_path, num_draft_tokens=3)
        loader = _make_fake_loader(
            {
                str(self.model_config.model_path): (object(), _FakeTokenizer(vocab_size=1000)),
                str(draft_path): (object(), _FakeTokenizer(vocab_size=999)),
            }
        )
        with self.assertRaises(ValueError):
            SpeculativeEngine(
                self.model_config, self.engine_config, self.hardware, spec_config,
                loader=loader, generate_fn=_make_fake_generate_fn([]),
            )

    def test_construction_exposes_server_facing_surface(self):
        draft_path = Path(self.tempdir.name) / "draft-marker"
        spec_config = SpeculativeConfig(draft_model_path=draft_path, num_draft_tokens=3)
        loader = _make_fake_loader(
            {
                str(self.model_config.model_path): (object(), _FakeTokenizer()),
                str(draft_path): (object(), _FakeTokenizer()),
            }
        )
        engine = SpeculativeEngine(
            self.model_config, self.engine_config, self.hardware, spec_config,
            loader=loader, generate_fn=_make_fake_generate_fn([]),
        )
        self.assertIs(engine.model_config, self.model_config)
        self.assertIs(engine.hardware, self.hardware)
        self.assertIs(engine.engine_config, self.engine_config)
        self.assertEqual(engine.cache_entries, [])
        self.assertFalse(engine._last_prompt_cache_hit)
        self.assertEqual(sorted(loader.calls), sorted([str(self.model_config.model_path), str(draft_path)]))


class SpeculativeEngineGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        model_config = ModelConfig.load(_model_dir(Path(self.tempdir.name), "target"))
        engine_config = EngineConfig(context_length=4096)
        draft_path = Path(self.tempdir.name) / "draft-marker"
        spec_config = SpeculativeConfig(draft_model_path=draft_path, num_draft_tokens=3)
        self.tokenizer = _FakeTokenizer()
        loader = _make_fake_loader(
            {
                str(model_config.model_path): (object(), self.tokenizer),
                str(draft_path): (object(), self.tokenizer),
            }
        )
        self.engine = SpeculativeEngine(
            model_config, engine_config, _hardware(), spec_config,
            loader=loader, generate_fn=lambda *a, **k: iter(()),
        )

    def _set_responses(self, responses) -> None:
        self.engine._generate_fn = _make_fake_generate_fn(responses)

    def test_stream_generate_yields_text_and_token_and_sets_last_state(self):
        # 2 accepted draft tokens then 1 target token, matching num_draft_tokens=3
        # exactly -- a single complete accepted round (no separate correction).
        self._set_responses(
            [
                _response("Hello", 10, from_draft=True),
                _response(" world", 11, from_draft=True),
                _response("!", 12, from_draft=False, finish_reason="length"),
            ]
        )
        chunks = list(self.engine.stream_generate("one two three", max_tokens=3))
        self.assertEqual(chunks, [("Hello", 10), (" world", 11), ("!", 12)])
        self.assertEqual(self.engine._last_finish_reason, "length")
        self.assertEqual(self.engine._last_prompt_tokens, 3)  # "one two three" -> 3 words
        self.assertFalse(self.engine._last_prompt_cache_hit)
        self.assertAlmostEqual(self.engine._last_draft_acceptance_rate, 2 / 3)

    def test_generate_fn_receives_target_draft_and_num_draft_tokens(self):
        self._set_responses([_response("hi", 1, from_draft=False, finish_reason="stop")])
        list(self.engine.stream_generate("one two", max_tokens=1))
        [call] = self.engine._generate_fn.calls
        self.assertIs(call["model"], self.engine._target_model)
        self.assertIs(call["draft_model"], self.engine._draft_model)
        self.assertEqual(call["num_draft_tokens"], 3)
        self.assertEqual(call["max_tokens"], 1)
        self.assertEqual(call["prompt"], "one two")

    def test_max_tokens_zero_yields_nothing_and_never_calls_generate_fn(self):
        self._set_responses([_response("should not appear", 1, from_draft=False)])
        chunks = list(self.engine.stream_generate("one two", max_tokens=0))
        self.assertEqual(chunks, [])
        self.assertEqual(self.engine._generate_fn.calls, [])

    def test_empty_prompt_raises(self):
        self._set_responses([])
        with self.assertRaises(ValueError):
            list(self.engine.stream_generate("", max_tokens=5))

    def test_prompt_plus_max_tokens_over_context_length_raises(self):
        self._set_responses([])
        # "one two three" -> 3 prompt tokens; context_length=4096, so ask for
        # more than that combined.
        with self.assertRaises(ValueError):
            list(self.engine.stream_generate("one two three", max_tokens=10_000))

    def test_stop_on_eos_false_is_rejected(self):
        with self.assertRaises(ValueError):
            list(self.engine.stream_generate("one two", max_tokens=1, stop_on_eos=False))

    def test_min_tokens_greater_than_zero_is_rejected(self):
        with self.assertRaises(ValueError):
            list(self.engine.stream_generate("one two", max_tokens=5, min_tokens=1))

    def test_non_greedy_sampling_is_rejected(self):
        with self.assertRaises(ValueError):
            list(self.engine.stream_generate("one two", max_tokens=1, temperature=0.7))
        with self.assertRaises(ValueError):
            list(self.engine.stream_generate("one two", max_tokens=1, top_p=0.9))

    def test_negative_max_tokens_is_rejected(self):
        with self.assertRaises(ValueError):
            list(self.engine.stream_generate("one two", max_tokens=-1))

    def test_generate_with_stats_reports_draft_acceptance_rate(self):
        self._set_responses(
            [
                _response("Hello", 10, from_draft=True),
                _response(" world", 11, from_draft=False, finish_reason="stop"),
            ]
        )
        text, stats = self.engine.generate_with_stats("one two", max_tokens=2)
        self.assertEqual(text, "Hello world")
        self.assertEqual(stats.finish_reason, "stop")
        self.assertEqual(stats.generated_tokens, 2)
        self.assertEqual(stats.prompt_tokens, 2)
        self.assertFalse(stats.prompt_cache_hit)
        # num_draft_tokens=3 (setUp) but only max_tokens=2 budget remains, so
        # round 1's num_draft is budget-capped to min(2, 3)=2 -- the round's
        # forward pass really did verify 2 draft positions in one batched
        # call, so both are credited as "proposed" per
        # _reconstruct_acceptance_rate's docstring, even though the stream
        # stops after 1 accept + 1 correction (2 emitted tokens total).
        # accepted=1, proposed=2 -> 0.5, not 1.0.
        self.assertEqual(stats.draft_acceptance_rate, 0.5)
        self.assertIsInstance(stats.decode_tokens_per_second, float)
        self.assertIsInstance(stats.time_to_first_token_seconds, float)


class RealLazyImportTests(unittest.TestCase):
    """Confirms mlx-lm really is an opt-in-only dependency: constructing a
    SpeculativeEngine WITHOUT injected loader/generate_fn (the production
    default-argument branch) hits the real `import mlx_lm` and fails
    cleanly when it is not installed -- exactly the expected state of
    trailbrake's own venv (see pyproject.toml: mlx-lm is listed only
    under the `spec-decode` optional extra). No model is loaded and no GPU
    is touched either way."""

    def test_real_lazy_import_path_is_opt_in_only(self):
        try:
            import mlx_lm  # noqa: F401
        except ImportError:
            pass
        else:
            self.skipTest("mlx-lm is installed in this environment; opt-in-dependency check does not apply")

        with tempfile.TemporaryDirectory() as directory:
            model_config = ModelConfig.load(_model_dir(Path(directory), "target"))
            spec_config = SpeculativeConfig(
                draft_model_path=Path(directory) / "draft-marker", num_draft_tokens=3
            )
            with self.assertRaises(ModuleNotFoundError):
                SpeculativeEngine(model_config, EngineConfig(), _hardware(), spec_config)


if __name__ == "__main__":
    unittest.main()
