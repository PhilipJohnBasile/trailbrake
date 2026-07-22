"""build_memory_plan edge cases: the current single-model assumptions.

This file is a companion to tests/test_config_memory.py (which already
covers loading/fits/headroom/dtype/rope-scaling/dimension-validation for the
common cases). These tests instead document `build_memory_plan`'s *shape* --
what it assumes about there being exactly one resident model -- so a future
two-model generalization (a drafter and a verifier resident together) has a
concrete, asserted baseline to diff against and consciously break, rather
than an implicit one nobody wrote down.

Companion finding: tests/test_kv_pool_hardening.py's
`ModelNamespacingAndRollbackTests.test_global_memory_limits_are_not_namespaced_per_engine`
asserts the *desired* (currently false) contract as an `expectedFailure`.
This file instead asserts what `apply_memory_plan` actually does today, as a
plain passing/observational test -- the same finding from memory.py's own
side, deliberately not duplicated under the same pass/fail polarity twice.
"""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

from mlx_engine.config import EngineConfig, ModelConfig
from mlx_engine.hardware import HardwareProfile
from mlx_engine.memory import (
    PROMPT_CACHE_MAX_GB_ENV_VAR,
    PROMPT_CACHE_SLOTS_ENV_VAR,
    MemoryPlan,
    apply_memory_plan,
    build_memory_plan,
)


def _model_dir(path: Path, *, weight_bytes: int = 1024, **overrides) -> Path:
    path.mkdir(parents=True, exist_ok=True)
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
    (path / "config.json").write_text(json.dumps(config))
    (path / "tokenizer.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"x" * weight_bytes)
    return path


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


class BuildMemoryPlanSingleModelBaselineTests(unittest.TestCase):
    def test_signature_accepts_exactly_one_model_today(self):
        """Canary: the day this signature grows a second `ModelConfig`
        parameter (or a collection of models), this test's failure is the
        intended signal to update this baseline -- and the v0.3 registration
        doc's Section 1.7 forcing function -- together, rather than let the
        generalization land silently.
        """
        signature = inspect.signature(build_memory_plan)
        self.assertEqual(list(signature.parameters), ["hardware", "model", "engine", "batch_size"])
        self.assertEqual(signature.parameters["batch_size"].default, 1)

    def test_two_independently_built_plans_each_assume_the_full_budget(self):
        """`build_memory_plan` has no concept of "another model is also
        resident": each call's `mlx_memory_limit_bytes` / `headroom_bytes` is
        computed as though it alone owns the machine. Concretely: naively
        summing two real models' plans' `headroom_bytes` overstates the true
        combined headroom by exactly one extra `mlx_memory_limit_bytes` (the
        second plan re-counts the *whole* limit instead of what would be left
        after the first model's own share), rather than raising or warning.
        This is the quantified version of the gap Section 1.7 names.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            drafter = ModelConfig.load(
                _model_dir(root / "drafter", num_hidden_layers=28, weight_bytes=2048).resolve()
            )
            verifier = ModelConfig.load(
                _model_dir(root / "verifier", num_hidden_layers=64, weight_bytes=4096).resolve()
            )
            hardware = _hardware()
            engine = EngineConfig(context_length=4096)

            plan_drafter = build_memory_plan(hardware, drafter, engine)
            plan_verifier = build_memory_plan(hardware, verifier, engine)

            # Both plans are computed against the *same* hardware limit --
            # each independently assumes it alone gets the whole thing.
            self.assertEqual(
                plan_drafter.mlx_memory_limit_bytes, plan_verifier.mlx_memory_limit_bytes
            )
            self.assertNotEqual(plan_drafter.kv_cache_bytes, plan_verifier.kv_cache_bytes)

            naive_combined_headroom = plan_drafter.headroom_bytes + plan_verifier.headroom_bytes

            def _required(plan: MemoryPlan) -> int:
                # `kv_cache_bytes` is one prompt-cache slot's worth; the plan
                # actually budgets `prompt_cache_slots` of them (see
                # memory.py's own MemoryPlan field comment and
                # BuildMemoryPlanPromptCacheSlotAwarenessTests below) -- this
                # local recomputation has to mirror that multiplication or it
                # silently drifts from what build_memory_plan itself used to
                # compute headroom_bytes, independent of this test's own
                # two-model point.
                return (
                    plan.model_file_bytes
                    + plan.kv_cache_bytes * plan.prompt_cache_slots
                    + plan.runtime_reserve_bytes
                    + plan.mlx_cache_bytes
                )

            true_combined_required = _required(plan_drafter) + _required(plan_verifier)
            true_combined_headroom = plan_drafter.mlx_memory_limit_bytes - true_combined_required

            self.assertEqual(
                naive_combined_headroom - true_combined_headroom,
                plan_drafter.mlx_memory_limit_bytes,
                "each independently-built plan assumes it alone owns the full memory limit; "
                "there is no two-model-aware accounting yet in build_memory_plan",
            )

    def test_apply_memory_plan_has_no_cross_engine_namespacing(self):
        """Observes (and passes against) today's actual behavior: applying a
        second plan unconditionally overwrites the first engine's global MLX
        allocator limits, with no accumulation or reconciliation step.
        Mocked so this test cannot leave process-global MLX state changed for
        whatever runs after it in the same test process.
        """
        plan_a = MemoryPlan(
            unified_memory_bytes=128 * 2**30,
            model_file_bytes=1,
            kv_cache_bytes=1,
            runtime_reserve_bytes=1,
            os_app_reserve_bytes=1,
            mlx_cache_bytes=1,
            mlx_memory_limit_bytes=80 * 2**30,
            wired_limit_bytes=78 * 2**30,
            fits=True,
            headroom_bytes=1,
            context_length=4096,
        )
        plan_b = MemoryPlan(
            unified_memory_bytes=128 * 2**30,
            model_file_bytes=1,
            kv_cache_bytes=1,
            runtime_reserve_bytes=1,
            os_app_reserve_bytes=1,
            mlx_cache_bytes=1,
            mlx_memory_limit_bytes=4 * 2**30,
            wired_limit_bytes=2 * 2**30,
            fits=True,
            headroom_bytes=1,
            context_length=4096,
        )
        with (
            mock.patch("mlx.core.set_memory_limit") as set_memory_limit,
            mock.patch("mlx.core.set_cache_limit"),
            mock.patch("mlx.core.set_wired_limit"),
        ):
            apply_memory_plan(plan_a)
            apply_memory_plan(plan_b)

            self.assertEqual(
                [call.args[0] for call in set_memory_limit.call_args_list],
                [plan_a.mlx_memory_limit_bytes, plan_b.mlx_memory_limit_bytes],
            )
            # The second call's limit is strictly smaller and still wins
            # outright -- confirming there is no "effective limit is the
            # union/max of everything applied so far" behavior anywhere.
            self.assertLess(plan_b.mlx_memory_limit_bytes, plan_a.mlx_memory_limit_bytes)

    def test_build_memory_plan_does_not_validate_batch_size(self):
        """Documents a real, currently-unvalidated edge case: `batch_size`
        flows straight into `estimate_kv_cache_bytes`'s multiplication with
        no positivity check anywhere in `build_memory_plan`. `batch_size=0`
        silently zeroes the KV term instead of raising. Worth having a
        baseline for, because v0.3's two-model plan will need a real
        batch_size contract at these call sites (drafter and verifier may
        reasonably need different batch sizes).
        """
        with tempfile.TemporaryDirectory() as directory:
            model = ModelConfig.load(_model_dir(Path(directory) / "model").resolve())
            hardware = _hardware()
            engine = EngineConfig(context_length=4096)

            plan_zero = build_memory_plan(hardware, model, engine, batch_size=0)
            plan_one = build_memory_plan(hardware, model, engine, batch_size=1)

            self.assertEqual(plan_zero.kv_cache_bytes, 0)
            self.assertGreater(plan_one.kv_cache_bytes, 0)
            self.assertGreater(plan_zero.headroom_bytes, plan_one.headroom_bytes)


class BuildMemoryPlanPromptCacheSlotAwarenessTests(unittest.TestCase):
    """`build_memory_plan` must budget for the SAME multi-slot prompt cache
    `InferenceEngine.__init__` actually builds, not a single cache (the gap
    the multi-slot prompt-cache work left open: the engine allocates
    `prompt_cache_slots` independent full-sized KV caches -- see
    `_resolve_prompt_cache_slot_count` and `InferenceEngine.__init__` in
    engine.py, which resolves and builds every slot unconditionally,
    regardless of `EngineConfig.enable_prompt_cache` -- but the plan's own
    `required`/`headroom_bytes`/`fits` used to size against `kv_cache_bytes`
    alone, understating the true footprint whenever more than one slot is
    resolved).

    Companion to tests/test_engine_cache.py's `PromptCacheSlotBudgetTests`,
    which tests `_resolve_prompt_cache_slot_count` directly against the real
    mlx-community/Qwen3-32B-4bit shape (64 layers, 8 KV heads, head_dim 128,
    bf16 KV -- 8 GiB per slot at the engine's 32768-token default context).
    This class reuses that exact shape so the numbers pinned here
    (8 GiB/slot, 32 GiB for 4 slots, 16 GiB default MAX_GB cap) are the same
    ground truth, not a re-derivation that could quietly drift from it.
    """

    @staticmethod
    def _qwen3_32b_model(directory: Path) -> ModelConfig:
        return ModelConfig.load(
            _model_dir(
                Path(directory) / "model",
                hidden_size=5120,
                intermediate_size=25600,
                num_hidden_layers=64,
                num_attention_heads=64,
                num_key_value_heads=8,
                head_dim=128,
                vocab_size=151936,
                max_position_embeddings=40960,
                torch_dtype="bfloat16",
                eos_token_id=151645,
            ).resolve()
        )

    def _plan(self, *, context_length: int, env: dict[str, str]) -> MemoryPlan:
        """Build a real plan for the Qwen3-32B shape with exactly `env` set
        for the two TB_PROMPT_CACHE_* knobs -- both are cleared first so
        this is hermetic regardless of whatever the real shell's own
        environment happens to have, then restored on exit by `patch.dict`
        regardless of what this mutates inside. `build_memory_plan` has no
        `env=` override of its own (see
        `test_signature_accepts_exactly_one_model_today` above -- the
        pinned signature this task deliberately did NOT extend); it always
        reads the real `os.environ`, exactly like `InferenceEngine.__init__`
        does, so real env mutation is the only way to drive its slot
        resolution deterministically from a test.
        """
        with tempfile.TemporaryDirectory() as directory:
            model = self._qwen3_32b_model(directory)
            hardware = _hardware()
            engine = EngineConfig(context_length=context_length)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop(PROMPT_CACHE_SLOTS_ENV_VAR, None)
                os.environ.pop(PROMPT_CACHE_MAX_GB_ENV_VAR, None)
                os.environ.update(env)
                return build_memory_plan(hardware, model, engine)

    def test_slots_1_is_exactly_legacy_single_cache_equivalent(self):
        """Forcing exactly one slot must reproduce the pre-this-task formula
        bit for bit: `prompt_cache_total_bytes == kv_cache_bytes` (no
        multiplication), and `headroom_bytes`/`fits` match `required =
        model_file_bytes + kv_cache_bytes (once) + runtime_reserve_bytes +
        mlx_cache_bytes` -- the exact sum `build_memory_plan` used before
        this fix.
        """
        plan = self._plan(context_length=32768, env={PROMPT_CACHE_SLOTS_ENV_VAR: "1"})

        self.assertEqual(plan.prompt_cache_slots, 1)
        self.assertEqual(plan.prompt_cache_total_bytes, plan.kv_cache_bytes)

        legacy_required = (
            plan.model_file_bytes
            + plan.kv_cache_bytes
            + plan.runtime_reserve_bytes
            + plan.mlx_cache_bytes
        )
        legacy_headroom = plan.mlx_memory_limit_bytes - legacy_required
        self.assertEqual(plan.headroom_bytes, legacy_headroom)
        self.assertEqual(plan.fits, legacy_headroom >= 0)

    def test_four_slots_at_32k_context_totals_32gib_the_real_pinned_per_slot_number(self):
        """Ground truth this is pinned against: `test_engine_cache.py`'s
        `test_qwen3_32b_shape_costs_8gib_per_slot_at_32k_context` (8 GiB for
        one full 32768-token slot on this exact model shape) and the
        multi-slot merge commit's own message (c0156b0): 4 requested slots
        at the 32K default context need a 32 GiB budget for all 4 to fit.
        This is the concrete "N slots x context_length x ~256KiB/token for
        Qwen3-32B" number the memory-plan gap named -- now a first-class
        line item instead of a silent under-count.
        """
        plan = self._plan(
            context_length=32768,
            env={PROMPT_CACHE_SLOTS_ENV_VAR: "4", PROMPT_CACHE_MAX_GB_ENV_VAR: "32"},
        )

        self.assertEqual(plan.kv_cache_bytes, 8 * 2**30)
        self.assertEqual(plan.prompt_cache_slots, 4)
        self.assertEqual(plan.prompt_cache_total_bytes, 32 * 2**30)

    def test_default_16gib_max_gb_caps_slots_below_the_requested_default(self):
        """Ground truth: `test_engine_cache.py`'s
        `test_default_budget_yields_two_slots_at_the_32k_default_context` --
        the DEFAULT `TB_PROMPT_CACHE_MAX_GB` (16 GiB) only affords 2 of
        the 4 default-requested slots at this model's real 8 GiB/slot cost
        at the engine's own 32768-token default context, so the plan's
        total must reflect the CAPPED count (2 x 8 GiB = 16 GiB, exactly
        the configured budget), not the naively-requested 4 x 8 GiB = 32
        GiB -- the resolver's own affordability floor, carried through.
        """
        plan = self._plan(context_length=32768, env={})

        self.assertEqual(plan.prompt_cache_slots, 2)
        self.assertEqual(plan.prompt_cache_total_bytes, 16 * 2**30)

    def test_multi_slot_headroom_is_smaller_than_the_pre_fix_single_slot_formula(self):
        """Direct regression guard for the bug this task fixes: with more
        than one slot, `headroom_bytes` must be smaller than what the
        (pre-fix) single-slot formula would have reported by exactly
        `(prompt_cache_slots - 1) * kv_cache_bytes` -- i.e. the preflight no
        longer silently under-states the true footprint.
        """
        plan = self._plan(
            context_length=32768,
            env={PROMPT_CACHE_SLOTS_ENV_VAR: "4", PROMPT_CACHE_MAX_GB_ENV_VAR: "32"},
        )

        pre_fix_single_slot_headroom = plan.mlx_memory_limit_bytes - (
            plan.model_file_bytes
            + plan.kv_cache_bytes
            + plan.runtime_reserve_bytes
            + plan.mlx_cache_bytes
        )
        self.assertLess(plan.headroom_bytes, pre_fix_single_slot_headroom)
        self.assertEqual(
            pre_fix_single_slot_headroom - plan.headroom_bytes,
            plan.kv_cache_bytes * (plan.prompt_cache_slots - 1),
        )


if __name__ == "__main__":
    unittest.main()
