"""Shared infrastructure for the layer-skip Pareto sweep. See package
docstring (__init__.py) for the experiment this supports.

Deliberately mirrors bench/sinq_eval's own conventions wherever this
package's needs are the same (GPU-clear gate, teacher-forced forward pass,
summarize_kl) rather than reinventing them -- see each function's docstring
for exactly what it borrows from where.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LAYER_SKIP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = LAYER_SKIP_DIR / "results"

CORPUS_PATH = REPO_ROOT / "bench" / "sinq_eval" / "corpus" / "pinned_mixed_corpus.json"
CAMPAIGN2_TASKS_DIR = REPO_ROOT / "bench" / "campaign2" / "tasks"

MODEL_PATH = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/"
    "snapshots/bcaaf7f538adf166c1080a2befdb4f6019f66639"
).expanduser()

# Exact pattern named in the design brief -- matches the concurrent capability
# experiment's own processes (campaign2's ttc_experiment client, the
# mlx_engine serve process it drives, and any similarly-shaped heavy job).
# None of this package's own scripts match it (no "mlx_engine serve", no
# "campaign2", no "test.time"/"self.consist", and "python.*qwen" only
# matches a process whose argv contains "qwen", e.g. a *served* model path
# -- this package talks to the model in-process, never via argv).
GPU_POLL_PATTERN = "campaign2|test.time|self.consist|python.*qwen|mlx_engine serve"


# ---------------------------------------------------------------------------
# GPU-clear gate -- mirrors bench/sinq_eval/run_heavy_sweep.py's
# poll_gpu_clear/wait_for_gpu_clear almost exactly, parameterized on pattern.
# ---------------------------------------------------------------------------


def poll_gpu_clear(pattern: str = GPU_POLL_PATTERN) -> str | None:
    """Returns None if clear, else the matching process line (truthy ->
    caller must not proceed)."""
    result = subprocess.run(["pgrep", "-fl", pattern], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    return None


def wait_for_gpu_clear(
    pattern: str = GPU_POLL_PATTERN,
    *,
    timeout_seconds: int = 0,
    interval_seconds: int = 30,
    on_wait: Callable[[str], None] | None = None,
) -> bool:
    """Blocks until poll_gpu_clear returns None. `timeout_seconds <= 0`
    means wait forever (the default -- we do not know how long the
    concurrent capability experiment will run, and guessing a timeout would
    just risk starting contended, lying timing numbers anyway). Returns
    False only on a real timeout (>0 and exceeded)."""
    deadline = None if timeout_seconds <= 0 else time.time() + timeout_seconds
    while True:
        hit = poll_gpu_clear(pattern)
        if hit is None:
            return True
        message = f"GPU busy (matched: {hit.splitlines()[0]!r}), waiting..."
        if on_wait:
            on_wait(message)
        else:
            print(message, file=sys.stderr)
        if deadline is not None and time.time() >= deadline:
            return False
        time.sleep(interval_seconds)


# ---------------------------------------------------------------------------
# Model loading / skip_layers toggling
# ---------------------------------------------------------------------------


def load_model(skip_layers: frozenset[int] = frozenset()):
    """Loads trailbrake's own Qwen3-32B-4bit checkpoint directly (bypassing the
    HTTP server), with `skip_layers` baked into the ModelConfig at
    construction time. Mirrors bench/sinq_eval/mlx_forward.py's
    `_load_model`, plus the skip_layers override. Returns (model,
    model_config)."""
    import mlx.core as mx

    from mlx_engine.config import ModelConfig
    from mlx_engine.hardware import detect_hardware, require_supported_hardware
    from mlx_engine.models import create_model
    from mlx_engine.weights import load_mlx_weights

    require_supported_hardware(detect_hardware())
    model_config = ModelConfig.load(MODEL_PATH)
    model_config = replace(model_config, skip_layers=frozenset(skip_layers))
    model = create_model(model_config)
    model.prepare_for_quantized_weights()
    load_mlx_weights(model, model_config.model_path)
    model.eval()
    mx.eval(model.parameters())
    return model, model_config


def set_skip_layers(model, skip_layers: Iterable[int]) -> None:
    """Fast in-process toggle: mutate the already-loaded model's live
    `skip_layers` attribute directly (see qwen3.py's `Transformer` docstring
    -- this is a plain attribute, invisible to the weight tree, so mutating
    it never disturbs loaded weights) instead of reloading ~17GB of weights
    per candidate. Used by select_candidates.py's greedy ablation loop and
    run_sweep.py's per-drop-count phases on ONE loaded model/engine."""
    resolved = frozenset(skip_layers)
    num_layers = len(model.model.layers)
    invalid = sorted(i for i in resolved if i < 0 or i >= num_layers)
    if invalid:
        raise ValueError(f"skip_layers indices out of range [0, {num_layers}): {invalid}")
    model.model.skip_layers = resolved


def reset_engine_state(engine) -> None:
    """Clears the prompt cache and resets every layer's KV cache offset to 0
    -- call after changing an already-built InferenceEngine's skip_layers
    (via set_skip_layers(engine.model, ...)) so the next request starts
    clean, without reloading the ~17GB of weights that a fresh
    InferenceEngine construction would repeat.

    Resets every slot in the multi-slot prompt cache (engine.py), not just
    one -- this engine is built with enable_prompt_cache=False (see
    build_engine's own docstring), so only slot 0 is ever actually used by
    _prefill, but resetting all of them is cheap and keeps this helper
    correct even if that ever changes."""
    engine.clear_prompt_cache()
    for slot in engine._slots:
        for layer_cache in slot.cache:
            layer_cache.reset(0)


def build_engine(*, context_length: int, prefill_chunk_size: int = 2048):
    """Builds one InferenceEngine (stock skip_layers=frozenset()) for reuse
    across every drop-count in the sweep -- see reset_engine_state /
    set_skip_layers for how a caller toggles it between phases without
    paying for a second weight load.

    `enable_prompt_cache=False` -- REQUIRED, not a style choice, once
    skip_layers is non-empty. `InferenceEngine._prefill`'s exact-repeat-
    prompt-cache-hit optimization (engine.py's `exact_hit` branch) calls
    `self._reset_cache(len(prompt_ids))`, which fast-forwards EVERY layer's
    cache offset to the SAME target uniformly -- an assumption that only
    holds when every layer actually advances in lockstep. A skipped layer's
    offset is permanently frozen at 0 (qwen3.py's Transformer never calls
    `.update()` on it), so the second identical-prompt call in a row (e.g.
    run_sweep.py's own tok/s warmup+repeat loop, which deliberately reuses
    one prompt) tries to advance a frozen-at-0 layer straight to a nonzero
    offset, and `KVCache.reset` correctly refuses ("Cannot advance KV cache
    from logical offset 0 to N without writing the intervening positions")
    -- confirmed directly: this crashed the first real drop_count=4 sweep
    attempt at exactly this line. Disabling prompt-cache-reuse sidesteps it
    entirely (the cold-prefill path always resets to offset=0 uniformly,
    always safe) at zero cost to this experiment's own metrics --
    `decode_tokens_per_second` is measured from first-token-onward regardless
    of prefill caching, and every other phase (perplexity's forward_logp,
    task-score/reasoning-check/long-gen's distinct per-call prompts) never
    relied on an exact repeat anyway. This also matches cli.py's own `bench`
    command's DEFAULT (`--reuse-prompt-cache` is opt-in, off unless passed),
    so it is not even a departure from this repo's established tok/s
    methodology, just an explicit rather than incidental match to it.
    """
    from mlx_engine.config import EngineConfig, ModelConfig
    from mlx_engine.engine import InferenceEngine
    from mlx_engine.hardware import detect_hardware, require_supported_hardware

    hardware = require_supported_hardware(detect_hardware())
    model_config = ModelConfig.load(MODEL_PATH)
    engine_config = EngineConfig(
        context_length=context_length,
        prefill_chunk_size=prefill_chunk_size,
        enable_prompt_cache=False,
    )
    return InferenceEngine(hardware, model_config, engine_config)


# ---------------------------------------------------------------------------
# Forward passes: teacher-forced logp (ablation ranking / perplexity) and
# hidden-state capture (cosine prefilter)
# ---------------------------------------------------------------------------


def _cache_state(cache) -> list:
    state = []
    for layer in cache:
        if layer.keys is None:
            continue
        if isinstance(layer.keys, tuple):
            state.extend(layer.keys)
            state.extend(layer.values)
        else:
            state.append(layer.keys)
            state.append(layer.values)
    return state


def forward_logp(model, token_ids: list[int]):
    """One independent teacher-forced forward pass (no KV reuse across
    documents) -- mirrors bench/sinq_eval/mlx_forward.py's `_forward_logp`
    exactly (same FP16 cache backend, same no-cross-document-reuse
    contract), so ablation-ranking NLL/KL numbers are computed the same way
    the sinq_eval quality harness already computes them elsewhere in this
    repo. Returns (logp, argmax_ids) -- logp is the full (T, vocab)
    log-probability array (fp32), argmax_ids a plain python list."""
    import mlx.core as mx

    from mlx_engine.attention_backends import FP16

    inputs = token_ids[:-1]
    total = len(inputs)
    cache = model.make_cache(max(total, 1), backend=FP16)
    for layer_cache in cache:
        layer_cache.reserve(total)
    tokens = mx.array([inputs], dtype=mx.int32)
    logits = model(tokens, cache)[0].astype(mx.float32)
    mx.eval(logits, *_cache_state(cache))
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    argmax_ids = mx.argmax(logits, axis=-1)
    mx.eval(logp, argmax_ids)
    mx.clear_cache()
    return logp, argmax_ids.tolist()


def forward_layer_hidden_states(model, token_ids: list[int]):
    """Reimplements Transformer.__call__'s loop (never modifies qwen3.py's
    hot path -- this is calibration-only tooling, not trailbrake's serving path)
    to capture each decoder layer's (input, output) hidden-state pair, for
    the cosine-similarity redundancy prefilter. Returns a list of
    `(input, output)` mx.array pairs, one per layer in order, each shaped
    (T, hidden_size) (batch dim squeezed). Uses the model's CURRENT
    skip_layers (normally frozenset() -- the prefilter must see what every
    layer actually does, not a partially-skipped model)."""
    import mlx.core as mx

    from mlx_engine.attention_backends import FP16

    transformer = model.model
    total = len(token_ids)
    cache = model.make_cache(max(total, 1), backend=FP16)
    for layer_cache in cache:
        layer_cache.reserve(total)
    tokens = mx.array([token_ids], dtype=mx.int32)

    x = transformer.embed_tokens(tokens)
    pairs = []
    for index, (layer, layer_cache) in enumerate(zip(transformer.layers, cache, strict=True)):
        layer_input = x
        if index in transformer.skip_layers:
            pairs.append((layer_input[0], layer_input[0]))
            continue
        x = layer(x, layer_cache)
        pairs.append((layer_input[0], x[0]))
    mx.eval(*(t for pair in pairs for t in pair))
    mx.clear_cache()
    return pairs


def per_layer_cosine_similarity(pairs) -> list[float]:
    """Per-layer mean cosine similarity between a layer's input and output
    hidden states across all token positions in one document. High
    similarity (near 1.0) means the layer changes its input very little --
    the cheap 'near-identity' redundancy signal this protocol prefilters on
    BEFORE the expensive real ablation-loss ranking (the external reviewer: cosine-alone is
    unsafe; this is the first, non-load-bearing pass, never the final
    ranking)."""
    import mlx.core as mx

    sims = []
    for layer_input, layer_output in pairs:
        a = layer_input.astype(mx.float32)
        b = layer_output.astype(mx.float32)
        dot = mx.sum(a * b, axis=-1)
        norm_a = mx.sqrt(mx.sum(a * a, axis=-1))
        norm_b = mx.sqrt(mx.sum(b * b, axis=-1))
        cos = dot / mx.maximum(norm_a * norm_b, 1e-12)
        mx.eval(cos)
        sims.append(float(mx.mean(cos).item()))
    return sims


# ---------------------------------------------------------------------------
# Corpus: load + deterministic, stratified, DISJOINT calibration/held-out split
# ---------------------------------------------------------------------------


def load_corpus_documents() -> list[dict]:
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"{CORPUS_PATH} is not shipped in this repo. The original pinned corpus "
            "drew on internal design docs and is not publicly regenerable; provide "
            "your own corpus JSON (same schema) to run the layer-skip sweep."
        )
    payload = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    return payload["documents"]


def split_corpus(
    documents: list[dict],
    *,
    cosine_docs_per_domain: int,
    ablation_docs_per_domain: int,
    held_out_docs_per_domain: int,
    seed: int = 0,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Deterministic, stratified-by-domain, mutually DISJOINT three-way
    split:

      - cosine set    -- select_candidates.py's one-time hidden-state
                         capture pass (runs once; can afford to be larger).
      - ablation set  -- select_candidates.py's greedy ablation-ranking loop
                         (runs O(pool_size^2) times; kept small on purpose).
      - held_out set  -- run_sweep.py's perplexity metric, at each of the 5
                         drop-counts (disjoint from BOTH selection sets on
                         purpose: ranking must not be graded on the same
                         documents its own selection was tuned against).

    Same seeded shuffle-then-slice per domain as bench/sinq_eval's own
    corpus is built with (deterministic, reproducible, not cherry-picked).
    """
    by_domain: dict[str, list[dict]] = {}
    for doc in documents:
        by_domain.setdefault(doc.get("domain", "?"), []).append(doc)

    cosine_docs: list[dict] = []
    ablation_docs: list[dict] = []
    held_out_docs: list[dict] = []
    rng = random.Random(seed)
    for domain, docs in sorted(by_domain.items()):
        ordered = sorted(docs, key=lambda d: d["doc_id"])
        rng.shuffle(ordered)
        a, b = cosine_docs_per_domain, cosine_docs_per_domain + ablation_docs_per_domain
        c = b + held_out_docs_per_domain
        cosine_docs.extend(ordered[:a])
        ablation_docs.extend(ordered[a:b])
        held_out_docs.extend(ordered[b:c])
    return cosine_docs, ablation_docs, held_out_docs


def corpus_summary(documents: list[dict]) -> dict[str, Any]:
    from collections import Counter

    domains = Counter(doc.get("domain", "?") for doc in documents)
    return {
        "n_documents": len(documents),
        "n_tokens": sum(doc["n_tokens"] for doc in documents),
        "per_domain": dict(domains),
        "doc_ids": [doc["doc_id"] for doc in documents],
    }


# ---------------------------------------------------------------------------
# campaign2 task loading + chat-template rendering (reuses server.py's
# private chat-template renderer rather than reinventing Qwen3's template)
# ---------------------------------------------------------------------------


def load_campaign2_tasks(task_ids: Iterable[str] | None = None) -> list[dict]:
    manifest = json.loads((CAMPAIGN2_TASKS_DIR / "manifest.json").read_text(encoding="utf-8"))
    ids = list(task_ids) if task_ids is not None else manifest["task_ids_in_order"]
    tasks = []
    for task_id in ids:
        path = CAMPAIGN2_TASKS_DIR / f"{task_id}.json"
        tasks.append(json.loads(path.read_text(encoding="utf-8")))
    return tasks


def render_chat_prompt(
    model_config, prompt: str, *, system_prompt: str = "", enable_thinking: bool | None = False
) -> str:
    """Renders one user turn through the checkpoint's own chat template --
    reuses server.py's `_render_qwen3_chat`/`_load_chat_template` (the same
    code trailbrake's HTTP server and campaign2 exercise) rather than reinventing
    Qwen3's chat format.

    `enable_thinking=False` by default -- DELIBERATE, and NOT what
    scoring.py's own docstring assumes ("thinking OFF by default" when
    unset). The concurrent capability agent's own same-day finding
    (bench/campaign2/the TTC experiment harness, from --diagnose-determinism)
    corrects that: `enable_thinking` UNSET renders as "leave it open, model's
    choice", not "force off" -- and this checkpoint spontaneously opens a
    `<think>` block even for trivial prompts and did not close it within 64
    tokens on their probe. Left unset, that would make task-score failures
    at every drop-count an artifact of `--max-task-tokens` being consumed by
    unbounded, highly variable thinking rather than a real layer-skip
    quality signal -- exactly the confound this experiment must not have.
    Forcing `enable_thinking=False` (the template's empty `<think>\\n\\n
    </think>\\n\\n` scaffold) keeps generation length bounded, deterministic,
    and comparable across all 5 drop-counts. Overridable for callers that
    want the other behavior."""
    from mlx_engine.server import _load_chat_template, _render_qwen3_chat

    template = _load_chat_template(model_config.model_path)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return _render_qwen3_chat(messages, template=template, enable_thinking=enable_thinking)


# ---------------------------------------------------------------------------
# Long-generation degeneration heuristic (dependency-free)
# ---------------------------------------------------------------------------


def detect_repetition(text: str, *, ngram_size: int = 8, window: int = 400) -> dict[str, Any]:
    """Cheap, dependency-free long-generation degeneration heuristic:
    distinct-n-gram ratio over a trailing window (lower -> more
    repetitive/looping; the same family of diagnostic Holtzman et al.'s
    nucleus-sampling paper and most degeneration studies use) PLUS an exact-
    loop detector (does any trailing ngram_size-word span exactly repeat an
    earlier span in the same generation). Word-level (not token-level) so
    it works on decoded text regardless of tokenizer."""
    words = text.split()
    tail = words[-window:] if len(words) > window else words
    if len(tail) < ngram_size:
        return {
            "n_words": len(words),
            "distinct_ngram_ratio": 1.0,
            "exact_loop_detected": False,
        }
    ngrams = [tuple(tail[i : i + ngram_size]) for i in range(len(tail) - ngram_size + 1)]
    distinct_ratio = len(set(ngrams)) / len(ngrams)
    seen: set[tuple[str, ...]] = set()
    exact_loop = False
    for gram in ngrams:
        if gram in seen:
            exact_loop = True
            break
        seen.add(gram)
    return {
        "n_words": len(words),
        "distinct_ngram_ratio": distinct_ratio,
        "exact_loop_detected": exact_loop,
    }


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
