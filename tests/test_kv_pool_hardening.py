"""KV-pool hardening stress/property suite (v0.3 prep).

Ground truth this suite is built against (verified by reading engine.py,
qwen3.py, memory.py, and server.py -- not assumed; cross-referenced against
a design-review table this file's test grouping mirrors):

- `InferenceEngine` is a **multi-slot, longest-common-prefix** prompt cache
  (engine.py's `_PromptCacheSlot` / `_prefill` / `_best_slot_match`) -- N
  independent KV-cache slots (`TB_PROMPT_CACHE_SLOTS`, RAM-capped by
  `TB_PROMPT_CACHE_MAX_GB`; see `_resolve_prompt_cache_slot_count`), each
  holding its own `token_ids`. A request is matched against every slot's
  longest safely-reusable common token-id prefix; the best match wins and
  only the unmatched suffix is prefilled. A non-matching prompt evicts the
  LEAST RECENTLY USED slot (`slot.last_used`), not "the" single slot -- this
  supersedes the single-slot design's own prior "any non-matching prompt
  unconditionally evicts it" behavior (see this file's git history for that
  design, since replaced).
- The cache key is `tuple(prompt_ids)` per slot (`slot.token_ids`) -- still
  no model/tokenizer/RoPE component, safe for the same reason as before
  (exactly one model/tokenizer/RoPE config per process).
- A match need not be a full-length equality anymore: `_match_slot` accepts
  a genuine prefix (see `_MIN_REUSE_MATCH_TOKENS`/`_MIN_REUSE_MATCH_FRACTION`
  and the two floating-point-safety "checkpoint" positions documented in
  engine.py's own module docstring) -- reintroducing, deliberately and with
  a stated safety argument, the prefix-reuse path an earlier design
  (documented in this file's git history) removed after observing that
  arbitrary chunk-boundary changes could flip greedy tokens via
  floating-point drift. The new design avoids that specific failure mode by
  only ever reusing a span that was written with the SAME absolute prefill-
  chunk boundaries a cold recompute of that span would use (an interior
  match is rounded down to a `prefill_chunk_size` multiple), or a span that
  is provably a pure decode continuation (a "checkpoint" match, reused
  unrounded) -- see engine.py's module docstring for the design this
  implements and the full argument.
- The per-layer `KVCache` (qwen3.py) is a high-water-mark allocation: it
  grows in `allocation_step`-sized blocks up to `max_length`
  (== `context_length`) and never shrinks for the life of the process.
  `reset()` only moves the logical `.offset` pointer; it does not clear the
  underlying buffer. Unchanged by the multi-slot cache -- each slot owns one
  full such set of per-layer caches.

Each test below is named, carries one clear pass criterion, and -- per this
task's brief -- genuine gaps are asserted as the *desired* contract and
marked `@unittest.expectedFailure` (with a comment citing the exact code),
rather than weakened into a passing assertion of the gap. Tests that need
real tokenizer/BPE behavior no synthetic stub can reproduce are marked
`@unittest.skip("needs-real-model: ...")`. Tests that are pre-registered N/A
because the relevant capability does not exist in this architecture at all
(not merely "needs a checkpoint") are marked `@unittest.skip("not-applicable...")`
instead, to keep those two "cannot run" reasons distinguishable in reports.
"""

from __future__ import annotations

import gc
import importlib.util
import random
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace

_MLX_AVAILABLE = importlib.util.find_spec("mlx") is not None
_STUB_VOCAB_SIZE = 8


def _tiny_tokenizer():
    """A real (non-checkpoint) `tokenizers.Tokenizer` built entirely in memory.

    No model weights or checkpoint files are involved -- this is standard
    fixture construction using the `tokenizers` library's own Python API,
    exactly as one would build a minimal tokenizer for a from-scratch model.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"hello": 0, "world": 1, "w2": 2, "w3": 3, "w4": 4, "w5": 5, "w6": 6, "unk": 7}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer


def _stub_engine(
    *, max_length, n_layers=2, allocation_step=64, chunk_size=256, step_delay=0.0, num_slots=1
):
    """An `InferenceEngine.__new__` instance wired to *real* `qwen3.KVCache`
    layers (so real allocation_step/growth/reset semantics are under test)
    plus a trivial deterministic FakeModel and a tiny in-memory tokenizer --
    enough to drive `_prefill` / `stream_generate` / cache bookkeeping for
    real, with zero model weights. Mirrors tests/test_engine_cache.py's own
    `InferenceEngine.__new__` + FakeCache/FakeModel pattern, generalized to
    N layers and to the full `stream_generate` path.

    `num_slots` defaults to 1 -- every test written before the multi-slot
    cache existed keeps its original single-slot meaning unchanged; tests
    that specifically exercise multi-slot LRU eviction or cross-conversation
    interleaving pass a larger value explicitly.

    The FakeModel always returns constant (zero) logits, so greedy sampling
    (temperature=0, this suite's default) is fully deterministic regardless
    of cache history -- exactly what a controlled cancellation/replay test
    needs.
    """
    import time as _time

    import mlx.core as mx
    from mlx_engine.engine import InferenceEngine, _PromptCacheSlot
    from mlx_engine.models.qwen3 import KVCache

    class _FakeModel:
        def __init__(self):
            self.calls: list[int] = []

        def __call__(self, tokens, caches):
            length = tokens.shape[1]
            self.calls.append(length)
            if step_delay:
                _time.sleep(step_delay)
            for cache in caches:
                cache.offset += length
            return mx.zeros((1, length, _STUB_VOCAB_SIZE), dtype=mx.float32)

    engine = InferenceEngine.__new__(InferenceEngine)
    engine.hardware = SimpleNamespace(chip_name="Stub")
    engine.model_config = SimpleNamespace(
        model_path=Path("/stub/models/kv-pool-hardening-test"),
        eos_token_id=None,
    )
    engine.engine_config = SimpleNamespace(
        enable_prompt_cache=True,
        prefill_chunk_size=chunk_size,
        context_length=max_length,
        seed=0,
    )
    engine.tokenizer = _tiny_tokenizer()
    engine.model = _FakeModel()
    engine._slots = [
        _PromptCacheSlot(
            cache=[
                KVCache(max_length=max_length, num_heads=1, head_dim=2, allocation_step=allocation_step)
                for _ in range(n_layers)
            ]
        )
        for _ in range(num_slots)
    ]
    engine._active_slot = None
    engine._last_prompt_tokens = 0
    engine._last_matched_prefix_tokens = 0
    engine._last_prefilled_tokens = 0
    engine._last_prompt_cache_hit = False
    engine._last_finish_reason = "length"
    return engine


# ---------------------------------------------------------------------------
# Task item 1: cache-key completeness
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class CacheKeyCompletenessTests(unittest.TestCase):
    def test_two_engine_instances_have_fully_independent_cache_identity(self):
        """(a)+(b): model path / tokenizer identity are not part of the cache
        key (`slot.token_ids` only), but this is safe today because every
        `InferenceEngine`'s `_slots` list is a per-instance attribute
        assigned in `__init__`, never class-level state. A regression guard
        for the coming two-engines-in-one-process world (v0.3 Section 1),
        not a new capability -- matches doc Section 2 item 1's own framing.
        """
        engine_a = _stub_engine(max_length=2048, allocation_step=64)
        engine_b = _stub_engine(max_length=2048, allocation_step=64)

        engine_a._prefill([1, 2, 3], required_length=10)

        self.assertEqual(engine_b._slots[0].token_ids, ())
        self.assertIsNot(engine_a._slots[0].cache, engine_b._slots[0].cache)
        self.assertIsNot(engine_a._slots[0].cache[0], engine_b._slots[0].cache[0])

        # A colliding prompt on B must still MISS against B's own (empty)
        # slot -- it is never somehow satisfied by A's cache.
        engine_b._prefill([1, 2, 3], required_length=10)
        self.assertFalse(engine_b._last_prompt_cache_hit)

    def test_prompt_byte_discrimination_single_token_perturbation_always_misses(self):
        """Doc Section 2 item 2's own pass criterion, executed directly:
        single-token perturbations at the first/middle/last position of a
        cached prompt must all register a cache MISS. True here for two
        independent reasons: a perturbation at position 0 or 2 breaks the
        common-prefix match entirely (raw match 0 or 2), and even the
        position-4 (last-token) case, which leaves a 4-token raw match, is
        far below this stub's chunk_size=256 -- interior matches round down
        to a chunk_size multiple (engine.py's floating-point safety
        argument), so a 4-token match floors to 0 regardless.
        """
        base = (10, 11, 12, 13, 14)
        engine = _stub_engine(max_length=2048, allocation_step=64)
        engine._prefill(list(base), required_length=20)
        cached_logits = engine._active_slot.logits

        for position, label in ((0, "first"), (2, "middle"), (4, "last")):
            with self.subTest(position=label):
                perturbed = list(base)
                perturbed[position] = 999  # not present anywhere in `base`
                engine._prefill(perturbed, required_length=20)
                self.assertFalse(engine._last_prompt_cache_hit)
                self.assertIsNot(engine._active_slot.logits, cached_logits)
                # Re-seed the cache with `base` before perturbing the next position.
                engine._prefill(list(base), required_length=20)
                cached_logits = engine._active_slot.logits

    def test_identical_token_count_but_different_ids_never_falsely_reuses(self):
        """Task item (d): prompt-byte variation at *identical token count*
        must never reuse another session's entry. Operationalized as a
        property over the real `prompt_key == self._cached_prompt_ids` tuple
        check (engine.py `_prefill`): many same-length, randomly-differing
        token-id tuples against one fixed cached tuple -- none may register a
        hit.
        """
        cached = tuple(range(1, 21))  # 20 tokens
        engine = _stub_engine(max_length=4096, allocation_step=64)
        engine._prefill(list(cached), required_length=30)

        rng = random.Random(2026)
        misses = 0
        for _ in range(200):
            candidate = list(cached)
            index = rng.randrange(len(candidate))
            candidate[index] = rng.choice([v for v in range(1, 21) if v != candidate[index]])
            engine._prefill(candidate, required_length=30)
            self.assertFalse(engine._last_prompt_cache_hit)
            misses += 1
            engine._prefill(list(cached), required_length=30)  # reseed for the next draw

        self.assertEqual(misses, 200)

    @unittest.skip(
        "not-applicable today: RoPE identity (ModelConfig.rope_theta) is fixed at "
        "Model/InferenceEngine construction time (qwen3.py Attention.__init__ bakes "
        "`base=args.rope_theta` into nn.RoPE); two different RoPE configs necessarily mean two "
        "different engine instances in the current architecture, and there is no live-reload / "
        "shared-cache-across-configs capability for a single cache slot to ever be asked to serve "
        "two RoPE identities. Doc Section 2 item 3 pre-registers this as vacuous by construction "
        "-- re-open the day live model/config reload without a process restart is proposed."
    )
    def test_rope_config_identity_is_not_independently_testable(self):
        pass

    @unittest.skip(
        "not-applicable today: no LoRA/adapter concept exists anywhere in config.py (no such "
        "field on ModelConfig at all). Doc Section 2 item 4 records this as a named gap, not a "
        "silent omission -- re-open when adapter support is proposed."
    )
    def test_adapter_identity_is_not_applicable(self):
        pass

    @unittest.skip(
        "needs-real-model: whether two *different* raw prompt byte strings can tokenize to the "
        "identical id sequence (the one way prompt_key's tuple-of-ids equality could be fooled by "
        "prompt bytes it never literally saw) depends on a real tokenizer's actual BPE merge rules "
        "and unicode normalization -- not reproducible with the synthetic WordLevel stub this "
        "suite uses elsewhere, and no real tokenizer.json is available without a checkpoint."
    )
    def test_byte_level_tokenizer_collision_is_not_stub_testable(self):
        pass


# ---------------------------------------------------------------------------
# Task item 2: exact-reuse correctness
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class ExactReuseCorrectnessTests(unittest.TestCase):
    def test_prefix_extension_now_partially_hits_strict_shorter_prefix_still_misses(self):
        """SUPERSEDES this test's own pre-multi-slot version (see this
        file's git history): that version proved a strict prefix OR a
        one-token extension of a cached prompt both MISS, because the old
        single-slot design's `exact_hit` check was plain tuple equality
        with no prefix-reuse path at all (deliberately removed after
        observing that arbitrary chunk-boundary changes could flip greedy
        tokens via floating-point drift).

        The multi-slot cache deliberately reintroduces prefix reuse, but
        only via the two floating-point-safe "checkpoint" positions
        engine.py's module docstring documents (never an arbitrary interior
        offset) -- so the two cases diverge from the old test on purpose:

        - A strict prefix (one token SHORTER than the cached entry) still
          MISSES here -- not because prefix reuse is categorically refused
          anymore, but because the resulting 2-token match is an interior
          (non-checkpoint) match against a 3-token slot, which rounds down
          to this stub's chunk_size=256 and floors to 0.
        - A one-token EXTENSION now HITS: the cached entry's own full
          length (3) is exactly a checkpoint (`raw == slot.prompt_len ==
          len(slot.token_ids)`), reused unrounded -- this is precisely the
          "shared prefix + new suffix" case (task test (b)) the multi-slot
          cache exists to serve, so only the one new token is prefilled.

        Positive control (identical prompt IS a full, zero-recompute hit)
        is unchanged from before.
        """
        engine = _stub_engine(max_length=4096, allocation_step=64)
        engine._prefill([1, 2, 3], required_length=20)
        calls_after_seed = len(engine.model.calls)

        # A strict prefix (one token shorter than the cached entry) still misses
        # -- floored by chunk-alignment, not by "no prefix path exists" anymore.
        engine._prefill([1, 2], required_length=20)
        self.assertFalse(engine._last_prompt_cache_hit)
        self.assertGreater(len(engine.model.calls), calls_after_seed)

        # Re-seed with the 3-token prompt.
        engine._prefill([1, 2, 3], required_length=20)
        calls_after_reseed = len(engine.model.calls)

        # One token *longer*: the cached prompt is now a checkpoint match
        # (its own full length) -- a genuine partial HIT, only the new
        # 4th token is prefilled.
        engine._prefill([1, 2, 3, 4], required_length=20)
        self.assertTrue(engine._last_prompt_cache_hit)
        self.assertEqual(engine._last_matched_prefix_tokens, 3)
        self.assertEqual(engine._last_prefilled_tokens, 1)
        self.assertEqual(len(engine.model.calls), calls_after_reseed + 1)

        # Positive control: the exact same prompt IS a full, zero-recompute hit.
        calls_before_hit = len(engine.model.calls)
        engine._prefill([1, 2, 3, 4], required_length=20)
        self.assertTrue(engine._last_prompt_cache_hit)
        self.assertEqual(engine._last_prefilled_tokens, 0)
        self.assertEqual(len(engine.model.calls), calls_before_hit)


# ---------------------------------------------------------------------------
# Task item 3: eviction under pressure
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class EvictionUnderPressureTests(unittest.TestCase):
    """engine.py's KV structure is a multi-slot, longest-common-prefix
    cache: each slot tracks its own `token_ids`; a request with no match
    clearing the reuse floor against ANY slot evicts the LEAST RECENTLY USED
    one (`slot.last_used`) -- see `_best_slot_match` / `min(self._slots,
    key=...)` in `_prefill`. With `num_slots=1` (this class's default,
    matching every test written before the multi-slot cache existed), "the
    LRU slot" is trivially always the same one slot, so these tests'
    original single-slot behavior is preserved unchanged; `test_c_...`
    below is the dedicated multi-slot (N>1) LRU eviction test (task test
    (c)). The only real capacity ceiling is each layer's `KVCache.max_length`
    (== `context_length`), which grows in `allocation_step`-sized blocks
    (fresh alloc at offset 0, `mx.concatenate` growth otherwise) and never
    shrinks. "Filling the pool past its cap" therefore means: requesting a
    `required_length` that exceeds the *currently allocated* capacity,
    and/or exceeds `context_length` itself.
    """

    def test_non_matching_request_evicts_the_only_slot(self):
        engine = _stub_engine(max_length=4096, allocation_step=64)
        engine._prefill([1, 2, 3], required_length=10)
        first_cached = engine._active_slot.token_ids
        self.assertEqual(first_cached, (1, 2, 3))

        engine._prefill([9, 9, 9], required_length=10)
        self.assertEqual(engine._active_slot.token_ids, (9, 9, 9))
        self.assertNotEqual(engine._active_slot.token_ids, first_cached)

    def test_c_divergent_prompt_across_multiple_slots_evicts_the_lru_one(self):
        """Task test (c): with several slots populated by genuinely
        different conversations, a prompt sharing nothing with any of them
        is a miss, and evicts specifically the LEAST recently used slot --
        not an arbitrary one, and not the most recently used one.
        """
        engine = _stub_engine(max_length=4096, allocation_step=64, num_slots=3)

        # Populate all 3 slots, oldest first: slot content order becomes the
        # LRU order (last_used is a monotonic timestamp assigned in the
        # order each _prefill call finishes).
        engine._prefill([1, 1, 1], required_length=10)
        oldest_slot = engine._active_slot
        engine._prefill([2, 2, 2], required_length=10)
        engine._prefill([3, 3, 3], required_length=10)
        self.assertEqual({slot.token_ids for slot in engine._slots}, {(1, 1, 1), (2, 2, 2), (3, 3, 3)})

        # A prompt sharing nothing with any of the three populated slots.
        engine._prefill([9, 9, 9, 9], required_length=10)

        self.assertIs(engine._active_slot, oldest_slot)
        self.assertEqual(oldest_slot.token_ids, (9, 9, 9, 9))
        self.assertFalse(engine._last_prompt_cache_hit)
        # The other two slots -- NOT evicted -- keep their own content.
        remaining = {slot.token_ids for slot in engine._slots} - {(9, 9, 9, 9)}
        self.assertEqual(remaining, {(2, 2, 2), (3, 3, 3)})

    def test_alternating_above_and_below_high_water_mark_never_crashes_or_corrupts(self):
        """Doc Section 2 item 5's pass criterion: a sequence of requests that
        alternate above/below the current high-water mark must trigger a
        clean grow-or-reset every time, never a crash or a silently-wrong
        reuse.
        """
        engine = _stub_engine(max_length=4096, allocation_step=64, chunk_size=512)
        sizes = [50, 400, 30, 900, 10, 900, 5, 1500, 1]
        rng = random.Random(0)
        for size in sizes:
            tokens = [rng.randrange(1, 1000) for _ in range(size)]
            engine._prefill(tokens, required_length=size + 10)
            for layer in engine._slots[0].cache:
                self.assertGreaterEqual(layer.keys.shape[2], size + 10)
                self.assertLessEqual(layer.keys.shape[2], 4096)
                self.assertEqual(layer.offset, size)

    def test_request_exceeding_context_length_raises_instead_of_corrupting(self):
        engine = _stub_engine(max_length=128, allocation_step=32, n_layers=3)
        with self.assertRaises(ValueError):
            engine._prefill([1] * 10, required_length=129)

        # A legitimate in-bounds request afterward must still succeed cleanly
        # -- the out-of-bounds attempt must not leave the engine unusable or
        # its layers out of lockstep with one another.
        engine._prefill([1, 2], required_length=64)
        self.assertFalse(engine._last_prompt_cache_hit)
        self.assertEqual(engine._last_prefilled_tokens, 2)
        self.assertEqual(engine._active_slot.token_ids, (1, 2))
        for layer in engine._active_slot.cache:
            self.assertEqual(layer.offset, 2)
            self.assertGreaterEqual(layer.keys.shape[2], 64)


# ---------------------------------------------------------------------------
# Task test (d): multi-conversation interleaving -- "the whole point"
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class MultiSlotConversationContinuityTests(unittest.TestCase):
    """Task test (d), the scenario this entire feature exists for: two
    independent conversations (A and B) interleaved on a multi-slot engine.
    A's second turn -- issued after a full turn of B has run on the OTHER
    slot in between -- must still find all of A's own first turn (prompt
    plus generated response) sitting in A's slot as a ready-made prefix.
    """

    def test_a_b_a_second_turn_of_a_still_hits_after_b_runs_between(self):
        engine = _stub_engine(max_length=4096, allocation_step=64, chunk_size=64, num_slots=2)

        prompt_a1 = "hello world w2"
        _, stats_a1 = engine.generate_with_stats(prompt_a1, max_tokens=3, stop_on_eos=False)
        self.assertEqual(stats_a1.generated_tokens, 3)
        slot_a = engine._active_slot
        self.assertGreater(len(slot_a.token_ids), len(engine.tokenizer.encode(prompt_a1).ids))

        # A full turn of a completely different conversation B runs on the
        # OTHER slot in between -- this is the "interleaved" part.
        prompt_b1 = "w3 w4 w5"
        engine.generate_with_stats(prompt_b1, max_tokens=3, stop_on_eos=False)
        slot_b = engine._active_slot
        self.assertIsNot(slot_b, slot_a)
        self.assertNotEqual(slot_a.token_ids, slot_b.token_ids)
        slot_b_tokens_before = slot_b.token_ids

        # Turn 2 of conversation A: whatever A's slot actually holds
        # (prompt + generated response), plus new content -- built at the
        # token-id level so this test does not also depend on the tiny
        # WordLevel tokenizer's own decode/re-encode round-trip fidelity,
        # which is a separate concern from what this test checks. This is
        # exactly what a real client's reconstructed chat-template prompt
        # looks like: turn 1 in full, plus a new user turn.
        a1_full = list(slot_a.token_ids)
        new_suffix = engine.tokenizer.encode("w6").ids
        prompt_a2_ids = a1_full + new_suffix

        logits = engine._prefill(prompt_a2_ids, required_length=len(prompt_a2_ids) + 10)

        self.assertIs(engine._active_slot, slot_a, "A's second turn must land back in A's own slot")
        self.assertTrue(engine._last_prompt_cache_hit)
        # The ENTIRE first turn (prompt + generated) was reused unrounded
        # (a "whole slot" checkpoint match -- see engine.py's module
        # docstring); only the genuinely new suffix was prefilled.
        self.assertEqual(engine._last_matched_prefix_tokens, len(a1_full))
        self.assertEqual(engine._last_prefilled_tokens, len(new_suffix))
        self.assertIsNotNone(logits)

        # B's own slot is untouched by A's second turn.
        self.assertEqual(slot_b.token_ids, slot_b_tokens_before)
        self.assertIn(slot_b, engine._slots)


# ---------------------------------------------------------------------------
# Task item 4: mid-stream cancellation
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class MidStreamCancellationTests(unittest.TestCase):
    """Doc Section 2 item 6. `server.py` only catches
    `(BrokenPipeError, ConnectionResetError)` around stream writes;
    `stream_generate` has no explicit `GeneratorExit`/`finally` handling. This
    class converts that "reasoning from the code" into an executed result, at
    both the generator level and the real HTTP path.
    """

    def test_generator_abandonment_mid_stream_leaves_cache_consistent(self):
        engine = _stub_engine(max_length=64, n_layers=2)
        generator = engine.stream_generate("hello world", max_tokens=20)
        consumed = [next(generator) for _ in range(3)]
        self.assertEqual(len(consumed), 3)

        generator.close()  # simulate the caller abandoning the generator mid-stream

        offsets = {layer.offset for layer in engine._active_slot.cache}
        self.assertEqual(len(offsets), 1, "cache layers diverged after abandonment")

        reference = _stub_engine(max_length=64, n_layers=2)
        expected = list(reference.stream_generate("hello world", max_tokens=5))

        replay = list(engine.stream_generate("hello world", max_tokens=5))
        self.assertEqual(replay, expected)
        # Confirms this replay actually exercised the reuse path (not merely
        # a fresh recompute that happened to agree).
        self.assertTrue(engine._last_prompt_cache_hit)

    def test_server_disconnect_mid_stream_then_fresh_request_succeeds(self):
        """Doc Section 2 item 6's own literal scenario: cancel a client
        mid-decode by closing the socket, then confirm a fresh request still
        succeeds -- no hang, no crash, correct output.
        """
        import http.client
        import json
        import socket
        import threading
        import time
        from http.server import ThreadingHTTPServer

        from mlx_engine.server import make_handler

        engine = _stub_engine(max_length=256, n_layers=2, step_delay=0.03)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            port = server.server_address[1]
            body = json.dumps({"prompt": "hello world", "max_tokens": 40, "stream": True}).encode(
                "utf-8"
            )
            request = (
                b"POST /v1/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
                b"Connection: close\r\n\r\n"
            ) + body

            sock = socket.create_connection(("127.0.0.1", port), timeout=2)
            buffer = b""
            try:
                sock.sendall(request)
                deadline = time.monotonic() + 2
                while b"text/event-stream" not in buffer and time.monotonic() < deadline:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    buffer += chunk
            except OSError:
                pass
            finally:
                sock.close()  # abrupt client disconnect mid-decode, well before 40 tokens are sent

            self.assertIn(b"text/event-stream", buffer, "streaming response never started")

            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                connection.request(
                    "POST",
                    "/v1/completions",
                    body=json.dumps({"prompt": "hello world", "max_tokens": 3}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                status = response.status
                payload = json.loads(response.read())
            finally:
                connection.close()

            self.assertEqual(status, 200)
            self.assertEqual(payload["choices"][0]["finish_reason"], "length")
            self.assertEqual(payload["usage"]["completion_tokens"], 3)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


# ---------------------------------------------------------------------------
# Task item 5: fragmentation / long-session
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class FragmentationLongSessionTests(unittest.TestCase):
    """Doc Section 2 item 8: the per-layer KVCache is a high-water-mark
    allocation -- capacity grows (in `allocation_step` blocks) up to the
    largest `required_length` ever requested, and never shrinks. Pass
    criterion: capacity is monotonically non-decreasing across a long, varied
    -size request sequence, and plateaus once the running maximum has been
    served -- "still climbing after the largest request" is the failure mode.
    """

    def test_capacity_is_monotonic_and_plateaus_at_the_running_maximum(self):
        # required_length == size here (i.e. an implied max_tokens=0) is a
        # deliberate simplification to isolate `_reserve_cache`'s growth
        # policy from full request semantics.
        engine = _stub_engine(max_length=4096, allocation_step=256, chunk_size=1024)
        rng = random.Random(12345)
        sizes = [rng.randrange(1, 3000) for _ in range(300)]
        running_max = 0
        capacities = []
        for size in sizes:
            engine._prefill([1] * size, required_length=size)
            running_max = max(running_max, size)
            capacity = engine._slots[0].cache[0].keys.shape[2]
            capacities.append(capacity)
            expected_capacity = min(-(-running_max // 256) * 256, 4096)
            self.assertEqual(capacity, expected_capacity)

        # Monotonic non-decreasing across the whole run (never shrinks).
        self.assertEqual(capacities, sorted(capacities))
        # Plateaus after the running max is reached: force the tail of the
        # sequence to be small requests and confirm capacity stops changing.
        for size in (2, 7, 1, 3):
            engine._prefill([1] * size, required_length=size)
            self.assertEqual(engine._slots[0].cache[0].keys.shape[2], capacities[-1])

    def test_evicted_prompt_logits_array_is_garbage_collected_not_retained(self):
        """Explicit pool-size / retention accounting via weakref, per this
        task's own suggestion: once a prompt is evicted, nothing in the
        engine may still hold its logits tensor alive.
        """
        engine = _stub_engine(max_length=4096, allocation_step=64)
        engine._prefill([1, 2, 3], required_length=10)
        old_logits_ref = weakref.ref(engine._active_slot.logits)

        engine._prefill([4, 5, 6], required_length=10)  # evicts the old entry
        gc.collect()

        self.assertIsNone(
            old_logits_ref(),
            "evicted prompt logits tensor is still referenced somewhere -- a pool leak",
        )


# ---------------------------------------------------------------------------
# Task item 6: prompt remanence
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class PromptRemanenceTests(unittest.TestCase):
    def test_evicted_prompt_ids_and_logits_drop_their_python_references(self):
        """The Python-level handle is dropped cleanly on eviction: this part
        of the contract holds today. `clear_prompt_cache` now clears EVERY
        slot (generalizing the pre-multi-slot single-cache version of this
        method one-for-one), asserted here across all of them, not just one.
        """
        engine = _stub_engine(max_length=4096, allocation_step=64, num_slots=2)
        engine._prefill([1, 2, 3], required_length=10)
        self.assertNotEqual(engine._active_slot.token_ids, ())
        self.assertIsNotNone(engine._active_slot.logits)

        engine.clear_prompt_cache()

        for slot in engine._slots:
            self.assertEqual(slot.token_ids, ())
            self.assertEqual(slot.prompt_len, 0)
            self.assertIsNone(slot.logits)

    @unittest.expectedFailure
    def test_evicted_kv_buffer_should_not_retain_stale_prompt_data(self):
        """Desired contract: once a prompt's KV state is evicted/invalidated,
        its content must not be recoverable from the pool's object graph.

        FALSIFIED TODAY, verified directly (not assumed): `KVCache.reset()`
        (qwen3.py, `KVCache.reset`) only rewinds the logical `.offset`
        pointer; `KVCache.update()` (qwen3.py, `KVCache.update`) only
        overwrites the slice `[offset:end]` that the *new* request actually
        writes. Neither zeroes the tail of the underlying `mx.array` buffer.
        This test writes a 6-token "sensitive" pattern, evicts it exactly the
        way `_reset_cache()` does (`reset(0)`), writes a shorter 3-token
        replacement, and shows the buffer's positions [3:6] -- beyond the new
        logical offset, inside the same physical array -- still equal the
        original "sensitive" values byte-for-byte.

        This is currently benign (doc Section 2 item 9: no session/tenant
        boundary exists anywhere in v0.2.1/v0.3's API surface, so nothing
        today reads another logical request's stale tail), but it is a real,
        latent gap: nothing currently zeroes or otherwise scrubs evicted KV
        content, so no remediation exists for the day a session/tenant/model
        boundary is introduced and something *does* read raw cache buffers
        across that boundary.
        """
        import mlx.core as mx
        from mlx_engine.models.qwen3 import KVCache

        cache = KVCache(max_length=16, num_heads=1, head_dim=2, allocation_step=8)
        sensitive = mx.arange(12, dtype=mx.float32).reshape(1, 1, 6, 2) + 1000.0
        cache.update(sensitive, sensitive + 0.5)
        mx.eval(cache.keys, cache.values)

        # Simulate eviction to a shorter, unrelated subsequent request -- the
        # same reset() + update() sequence `_prefill`'s miss branch performs.
        cache.reset(0)
        replacement = mx.zeros((1, 1, 3, 2), dtype=mx.float32)
        cache.update(replacement, replacement)
        mx.eval(cache.keys, cache.values)

        stale_region = cache.keys[:, :, 3:6, :]
        self.assertTrue(
            bool(mx.array_equal(stale_region, mx.zeros_like(stale_region)).item()),
            "evicted prompt's KV content is still physically present in the buffer",
        )


# ---------------------------------------------------------------------------
# Task item 7: model/role namespacing + atomic rollback
# ---------------------------------------------------------------------------


@unittest.skipUnless(_MLX_AVAILABLE, "MLX is not installed")
class ModelNamespacingAndRollbackTests(unittest.TestCase):
    """External review's "coming two-models-one-process world" additions.

    NOTE ON DRIFT: a later external review round landed while this suite was
    being written (after the base design-review table this file's other
    classes cite, which this file was already grounded in) and formalizes
    exactly this pair as numbered tests -- **Test 10 (model/role
    namespacing)** and **Test 11 (atomic commit/rollback)** -- independently
    converging on the same two gaps already flagged for this suite. Test 10's
    pass criterion ("a drafter-role and verifier-role instance never satisfy
    each other's exact-hit check even under a contrived matching-token-id
    scenario") is the *passing* regression guard already covered by
    CacheKeyCompletenessTests.test_two_engine_instances_have_fully_independent_cache_identity
    -- each InferenceEngine's `_cached_prompt_ids` / `_cached_prompt_logits` /
    `_cache` are plain instance attributes, so isolation already holds. What
    Test 10 additionally asks for -- an *explicit* role/identity tag backing
    that isolation by design, not by accident of Python attributes -- does
    NOT exist, which is what this class's role-identity test documents. This
    class covers the things that are NOT already safe, all written as
    `expectedFailure` contract specs ("if the pool has no namespacing today,
    write the tests as expected-failure specs that define the contract")
    rather than weakened into a passing assertion of the gap.
    """

    @unittest.expectedFailure
    def test_global_memory_limits_are_not_namespaced_per_engine(self):
        """Desired contract: constructing a second engine (e.g. a v0.3
        drafter alongside a resident verifier) must not silently change the
        first engine's effective memory ceiling.

        FALSIFIED TODAY: `apply_memory_plan` (memory.py) calls the
        process-global `mx.set_memory_limit` / `set_cache_limit` /
        `set_wired_limit` unconditionally from each `MemoryPlan`, and
        `InferenceEngine.__init__` calls it once per engine construction with
        no knowledge of any other engine's plan. The second engine
        constructed in a process therefore overwrites the first's limits
        outright. See also tests/test_memory_plan.py's
        `test_apply_memory_plan_has_no_cross_engine_namespacing`, which
        documents the same finding (as a passing, observational test) from
        memory.py's own side.
        """
        import unittest.mock as mock

        from mlx_engine.memory import MemoryPlan, apply_memory_plan

        def _plan(limit_bytes: int) -> MemoryPlan:
            return MemoryPlan(
                unified_memory_bytes=128 * 2**30,
                model_file_bytes=1,
                kv_cache_bytes=1,
                runtime_reserve_bytes=1,
                os_app_reserve_bytes=1,
                mlx_cache_bytes=1,
                mlx_memory_limit_bytes=limit_bytes,
                wired_limit_bytes=limit_bytes,
                fits=True,
                headroom_bytes=1,
                context_length=128,
            )

        with (
            mock.patch("mlx.core.set_memory_limit") as set_memory_limit,
            mock.patch("mlx.core.set_cache_limit"),
            mock.patch("mlx.core.set_wired_limit"),
        ):
            apply_memory_plan(_plan(80 * 2**30))  # engine A (verifier) applies its plan
            apply_memory_plan(_plan(4 * 2**30))  # engine B (drafter) applies its own plan

            # Desired: engine A's own limit should still be honored (or the
            # two reconciled into a combined budget). Neither happens; the
            # last call unconditionally wins.
            self.assertEqual(
                set_memory_limit.call_args_list[0],
                set_memory_limit.call_args_list[-1],
                "engine B's construction silently overwrote engine A's global memory limit",
            )

    @unittest.expectedFailure
    def test_engine_has_no_model_or_role_identity_to_namespace_by(self):
        """Desired contract: an engine/config object exposes SOME identity
        (model path, role such as "drafter"/"verifier", or an explicit
        namespace key) that a future shared registry could key on.

        FALSIFIED TODAY: neither `ModelConfig` nor `EngineConfig` has any
        `role` / `name` / `namespace` field at all -- confirmed by field
        introspection, not by guessing attribute names.
        """
        from dataclasses import fields

        from mlx_engine.config import EngineConfig, ModelConfig

        namespace_like = {"role", "name", "namespace", "model_id", "id"}
        model_fields = {f.name for f in fields(ModelConfig)}
        engine_fields = {f.name for f in fields(EngineConfig)}

        self.assertTrue(
            namespace_like & (model_fields | engine_fields),
            "no model/role namespace field exists on ModelConfig or EngineConfig",
        )

    @unittest.expectedFailure
    def test_reset_cache_rollback_is_atomic_across_layers(self):
        """Desired contract (== Amendment 1 Ruling 4's Test 11), relevant the
        moment a rejected speculative-decode round needs to roll every
        layer's cache back to the last-accepted position (the v0.3 draft's
        own note that `KVCache.reset(offset)` is
        "a plausible reuse to confirm during implementation" for exactly
        this): a rollback across all layers must be all-or-nothing.

        FALSIFIED TODAY: `InferenceEngine._reset_cache` is a plain Python
        loop with no transaction of its own --

            def _reset_cache(self, cache, offset=0):
                for layer_cache in cache:
                    layer_cache.reset(offset)

        If any one layer's `.reset(offset)` raises, the layers visited before
        it are already mutated and the layers after it are not: a torn,
        non-atomic state. Not reachable today (every layer always shares one
        offset in this single-model design), which is exactly why this is
        registered as a forward-looking contract rather than a bug against
        current behavior.
        """
        engine = _stub_engine(max_length=4096, allocation_step=64, n_layers=3)
        engine._prefill([1, 2, 3, 4, 5], required_length=20)
        cache = engine._active_slot.cache
        offsets_before = [layer.offset for layer in cache]

        # Make the middle layer refuse this rollback, standing in for a
        # future failure mode (e.g. a layer whose offset has drifted out of
        # lockstep during a not-yet-built rollback path).
        def _poisoned_reset(offset):
            raise ValueError("simulated mid-rollback failure")

        cache[1].reset = _poisoned_reset

        with self.assertRaises(ValueError):
            engine._reset_cache(cache, 2)

        offsets_after = [layer.offset for layer in cache]
        self.assertEqual(
            offsets_before,
            offsets_after,
            "a partial rollback occurred: some layers moved, others did not",
        )


if __name__ == "__main__":
    unittest.main()
