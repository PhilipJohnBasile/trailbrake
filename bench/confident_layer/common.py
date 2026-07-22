"""Confident (Layer) Decoding's mechanism (see package docstring for the
full derivation and citations): logit lens, entropy, the conservative
backward-search layer selection, one-forward-pass-per-document capture, and
a pure-stdlib threshold-sweep aggregation. Deliberately reuses
bench/layer_skip/common.py's GPU-clear gate, model loading, and corpus
helpers rather than reinventing them (see run_sweep.py's own imports) --
this module holds only what is NEW for this experiment.

SCOPE REMINDER (see package docstring for the full statement): entropy is a
SELECTION signal, never a correctness oracle. `select_exit_layer` below
decides which layer's logits to read using ONLY relative confidence between
layers -- it has no access to, and makes no claim about, whether the
resulting answer is actually right. Every function here that CAN check
correctness (aggregate_thresholds) does so against a real ground-truth
token, never against entropy. Mock-data self-tests of this module (see
run_sweep.py) prove the arithmetic below is correct; they say nothing about
whether the mechanism helps on real quality or real latency -- only the
GPU-gated real path in run_sweep.py can answer that.
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIDENT_LAYER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = CONFIDENT_LAYER_DIR / "results"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Logit lens: the model's OWN final norm + unembedding, reused unchanged
# ---------------------------------------------------------------------------


def logit_lens(model, hidden):
    """Applies the model's real final RMSNorm and real unembedding matrix
    (tied embedding or lm_head) to an ARBITRARY decoder-layer hidden state
    -- the standard "logit lens" (nostalgebraist 2020), and exactly what
    the paper's own p_t^(ell) = softmax(W_U . RMSNorm_L(x_t^(ell))) formula
    specifies (see package docstring). Mirrors
    src/mlx_engine/models/qwen3.py's `Model.__call__` two-line
    norm-then-unembed branch verbatim -- reused, not reimplemented
    differently -- so a logit-lens read AT the true final layer is
    byte-identical to the model's own real output (see run_sweep.py
    --self-test's `test_logit_lens_matches_real_model_at_final_layer` for
    the check that proves this on a real, if tiny, qwen3.Model).

    IMPORTANT CAVEAT (why this is an "approximation" per the design brief,
    not a claim that early layers were independently trained as exit
    heads): RMSNorm_L's learned scale and W_U were only ever trained
    against the TRUE final layer's residual stream. Applying them to an
    earlier layer's hidden state is a documented, standard approximation
    of "what the model would say if asked here" -- not a hypothetical
    model that actually ends at that depth. This is also why CLD needs no
    new weights: reusing these two already-loaded tensors is the entire
    "0 extra memory" claim.

    Never imports mlx_engine at module scope -- only reachable once a
    caller already has a loaded `model` (the real, GPU-gated path)."""
    normed = model.model.norm(hidden)
    if model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(normed)
    return model.lm_head(normed)


def entropy_and_logp_from_logits(logits):
    """Numerically-stable Shannon entropy (NATS) + log-softmax from raw
    logits. `logp = logits - logsumexp(logits)` mirrors
    bench/layer_skip/common.py's own forward_logp exactly (same backend,
    same log base) -- chosen for consistency with this repo's existing
    NLL/perplexity numbers. The paper does not pin a log base for its own
    entropy formula; base only rescales every H_t^(ell) by the same
    constant (log2(e) =~ 1.4427), which cannot change WHICH layer the
    backward search's strict-monotonicity comparisons select -- it only
    changes the natural UNITS or an absolute `threshold`'s scale, both of
    which are stated in nats throughout this package.

    Returns (entropy, logp): `entropy` has logits' shape minus the last
    (vocab) axis; `logp` has logits' full shape."""
    import mlx.core as mx

    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    probs = mx.exp(logp)
    entropy = -mx.sum(probs * logp, axis=-1)
    return entropy, logp


# ---------------------------------------------------------------------------
# The decision algorithm itself -- pure Python, no mlx/model dependency,
# hence directly self-testable on a mock per-layer entropy stream.
# ---------------------------------------------------------------------------


def select_exit_layer(
    entropies: dict,
    *,
    final_layer: int,
    window: int,
    threshold: float | None,
) -> tuple:
    """Confident Decoding's own selection rule (arXiv:2606.21906; see
    package docstring), PLUS one addition this package layers on top (the
    `threshold` gate -- see below).

    Paper's rule: ell*_t = min{ell in [L-K+1, L] : H(ell) < H(ell+1) < ...
    < H(L)}. Scanning backward from the final layer L (`final_layer`),
    extend the "valley" exactly as long as each shallower candidate's
    entropy is STRICTLY lower than the current chain's shallowest-so-far
    entropy (transitively equivalent to the full strict chain in the
    formula, by induction); freeze at the first layer where that fails --
    the paper's own words, "frozen as soon as moving one layer shallower
    fails to strictly decrease H_t^(ell)." Only layers in the candidate
    window [final_layer - window + 1, final_layer] are ever consulted
    (`window` is the paper's K, default 10 in their experiments); a layer
    outside it is never looked at even if this token's chain would
    otherwise have reached it -- "conservative" in exactly this sense, not
    just in the threshold below.

    NOTE ON WHAT THIS FUNCTION DOES NOT DO: it has no access to a ground-
    truth token and makes no claim that the returned layer's prediction is
    CORRECT -- only that it is a local entropy minimum relative to its
    neighbors. A confidently wrong intermediate layer can and does get
    selected (see aggregate_thresholds's "regression" outcome) -- entropy
    is a selection signal, not a correctness oracle.

    `threshold` is NOT part of the paper's own rule (which has no absolute
    confidence gate at all -- it always emits from wherever the backward
    search lands, however uncertain). It exists so this harness has a
    genuinely sweepable, quality-gating knob per the design brief:
      - `None` (or the caller's "inf") recovers the bare paper rule.
      - A finite value additionally requires the selected valley's OWN
        entropy to clear (be strictly below) `threshold` before the
        override is used; otherwise the stock `final_layer` reading is
        kept.
      - `threshold <= 0` degenerates to "never override" -- entropy is
        never negative, so the gate essentially always fails -- an exact
        stock-decoding control point for free at one end of any sweep.

    Returns `(selected_layer, n_extra_checks)`. `n_extra_checks` counts how
    many layers beyond the mandatory `final_layer` this token's backward
    search actually inspected before freezing or exhausting the window --
    the paper's own "extra unembedding projections per token" cost unit
    (see estimate_overhead). By construction this count does NOT depend on
    `threshold` (the search always runs to completion before the gate is
    even consulted) -- only which layer's reading is USED depends on
    `threshold`, not how many layers had to be checked to find it."""
    lo = final_layer - window + 1
    if final_layer not in entropies:
        raise KeyError(f"entropies missing the mandatory final_layer={final_layer}")

    current = final_layer
    n_extra_checks = 0
    probe = final_layer - 1
    while probe >= lo:
        if probe not in entropies:
            raise KeyError(
                f"entropies missing candidate layer {probe} (window=[{lo}, {final_layer}])"
            )
        n_extra_checks += 1
        if entropies[probe] < entropies[current]:
            current = probe
            probe -= 1
        else:
            break

    raw_valley = current
    if threshold is not None and entropies[raw_valley] >= threshold:
        return final_layer, n_extra_checks
    return raw_valley, n_extra_checks


# ---------------------------------------------------------------------------
# Offline (config.json-only, no weights read) FLOPs/bandwidth cost proxy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchDims:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int


# Read directly from trailbrake's real checkpoint's config.json on 2026-07-19 --
# a small sidecar JSON file in the HF snapshot directory (see
# bench/layer_skip/common.py's MODEL_PATH for the exact snapshot), NO
# weights loaded. Kept as a literal constant (not re-read from disk at
# import time) so this module never touches the filesystem outside of
# --self-test's own tiny mock dims, and stays correct even if the cached
# snapshot is later evicted.
QWEN3_32B_4BIT_DIMS = ArchDims(
    hidden_size=5120,
    intermediate_size=25600,
    num_hidden_layers=64,
    num_attention_heads=64,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=151936,
)

# mlx's 4-bit quantized nn.Linear layout at group_size=64: 64 weights packed
# as 64*4 bits = 32 bytes, plus one fp16 scale + one fp16 bias PER GROUP (2
# + 2 bytes) = 36 bytes / 64 weights = 0.5625 bytes/weight. Cross-check:
# total_model_params(QWEN3_32B_4BIT_DIMS) * this constant =~ 17.8 GB (see
# --self-test), the same order of magnitude this repo's own docs repeatedly
# cite ("~17GB") for the whole checkpoint, arrived at independently here.
QUANT_BYTES_PER_PARAM_4BIT_G64 = 36.0 / 64.0


def _linear_params(in_features: int, out_features: int) -> int:
    return in_features * out_features


def per_layer_params(dims: ArchDims) -> int:
    """One decoder layer's q/k/v/o + gate/up/down projection weight count.
    RMSNorms are O(hidden_size), negligible next to these -- omitted."""
    attn = (
        _linear_params(dims.hidden_size, dims.num_attention_heads * dims.head_dim)
        + 2 * _linear_params(dims.hidden_size, dims.num_key_value_heads * dims.head_dim)
        + _linear_params(dims.num_attention_heads * dims.head_dim, dims.hidden_size)
    )
    mlp = 2 * _linear_params(dims.hidden_size, dims.intermediate_size) + _linear_params(
        dims.intermediate_size, dims.hidden_size
    )
    return attn + mlp


def unembed_params(dims: ArchDims) -> int:
    """The W_U matrix logit_lens re-applies at every extra candidate layer
    -- same shape as embed_tokens (untied for this checkpoint; see
    qwen3.py's `Model.sanitize`)."""
    return _linear_params(dims.hidden_size, dims.vocab_size)


def total_model_params(dims: ArchDims) -> int:
    return (
        dims.num_hidden_layers * per_layer_params(dims)
        + unembed_params(dims)  # lm_head
        + unembed_params(dims)  # embed_tokens (same shape, untied)
    )


def estimate_overhead(dims: ArchDims, *, window: int, mean_extra_checks_per_token: float) -> dict:
    """OFFLINE cost proxy for the logit-lens backward search -- config-only
    arithmetic, deliberately computable without loading any of the 17GB of
    quantized weights or touching the GPU. NOT a measured number; see the
    "empirical" vs "worst_case" split below for why a real timing
    measurement (the ready-to-fire GPU command) is still the thing that
    actually answers "does this cost latency."

    Reports TWO units:
      - flops_overhead_percent: 2xparams-touched proxy, relative to one
        full stock forward pass -- the paper's own reported unit ("+0.87%
        FLOPs... vs. worst-case +74.6%"), so this harness's number is
        directly comparable to theirs.
      - bandwidth_overhead_percent_worst_case_no_reuse: quantized BYTES
        read, assuming NO reuse of the unembedding weight across a single
        token's sequential candidate checks (i.e. each check re-streams
        the full ~unembed_params*bytes/param matrix from unified memory).
        This is the metric bench/layer_skip/__init__.py's own framing says
        actually governs decode latency on trailbrake's hardware ("decode on
        this box is bandwidth-bound by the ~17GB weight read"). A FLOPs
        proxy alone could understate real cost here if MLX/Metal cannot
        keep the (repeatedly re-read, same-array) unembedding matrix
        resident across a token's sequential checks -- plausible, NOT
        measured. Whether Metal actually reuses it (making the true cost
        far closer to the FLOPs number) is exactly what the ready-to-fire
        GPU command's own wall-clock timing must resolve; this function
        only brackets the honest worst case.

    Both units are reported at `mean_extra_checks_per_token` (the empirical
    average a real capture would produce for a given corpus) AND at the
    window-exhausting worst case (window - 1 extra checks every token),
    mirroring the paper's own empirical-vs-worst-case framing."""
    full_forward_params = dims.num_hidden_layers * per_layer_params(dims) + unembed_params(dims)
    one_check_params = unembed_params(dims)
    total_bytes = total_model_params(dims) * QUANT_BYTES_PER_PARAM_4BIT_G64
    one_check_bytes = one_check_params * QUANT_BYTES_PER_PARAM_4BIT_G64

    def _pct(extra_checks: float) -> dict:
        return {
            "extra_checks_per_token": extra_checks,
            "flops_overhead_percent": 100.0 * extra_checks * one_check_params / full_forward_params,
            "bandwidth_overhead_percent_worst_case_no_reuse": (
                100.0 * extra_checks * one_check_bytes / total_bytes
            ),
        }

    return {
        "window": window,
        "full_forward_params": full_forward_params,
        "unembed_params": one_check_params,
        "total_model_params": total_model_params(dims),
        "total_model_bytes_estimate": total_bytes,
        "empirical": _pct(mean_extra_checks_per_token),
        "worst_case": _pct(window - 1),
    }


def arch_dims_as_dict(dims: ArchDims) -> dict:
    return asdict(dims)


# ---------------------------------------------------------------------------
# Real-model capture: ONE forward pass per document. EXACT, not simulated --
# see docstring for why (nothing is actually skipped).
# ---------------------------------------------------------------------------


def capture_document(model, token_ids: list, *, window: int) -> dict:
    """ONE teacher-forced forward pass -- mirrors
    bench/layer_skip/common.py's forward_layer_hidden_states (the
    embed -> per-layer loop) and forward_logp (the FP16-cache /
    eval-then-clear_cache convention) -- that ALSO applies logit_lens to
    the last `window` decoder layers' hidden states as they are produced,
    capturing everything a later threshold sweep needs at every candidate
    layer for every token position, without storing all `num_hidden_layers`
    layers' full hidden-state tensors (only the last `window` layers'
    DERIVED per-token scalars are kept).

    WHY THIS IS EXACT, NOT AN ORACLE/SIMULATED APPROXIMATION: because
    Confident Decoding never actually skips a layer (see package
    docstring), this IS the model's stock forward pass -- byte-identical
    to what bench/layer_skip/run_sweep.py's measure_perplexity already
    computes elsewhere in this repo. The logit-lens taps are read-only side
    channels on top of it, not a different computation. Every candidate
    layer's hidden state really did see the full, correct, un-truncated
    context up to that token, exactly as it would in real decoding -- so
    its logit-lens reading is not a guess about what WOULD happen under
    truncation, it is what DOES happen.

    This function NEVER touches skip_layers (assumes the model was loaded
    stock, skip_layers=frozenset(), via bench/layer_skip/common.py's own
    load_model default -- this package has no reason to combine with the
    layer-skip experiment and does not attempt to).

    Returns a JSON-serializable dict: `per_layer_entropy` /
    `per_layer_true_logp` / `per_layer_correct`, each
    `{str(layer_index): [T floats/bools]}` for layer_index in
    [final_layer - window + 1, final_layer], plus n_tokens / final_layer /
    window for bookkeeping. `per_layer_correct` is the layer's OWN argmax
    equalling the corpus's real next token -- a ground-truth check, not an
    entropy-based guess (see module docstring's scope reminder)."""
    import mlx.core as mx

    from mlx_engine.attention_backends import FP16

    inputs = token_ids[:-1]
    targets = token_ids[1:]
    total = len(inputs)
    num_layers = len(model.model.layers)
    final_layer = num_layers - 1
    if total < 1:
        return {
            "n_tokens": 0,
            "final_layer": final_layer,
            "window": window,
            "per_layer_entropy": {},
            "per_layer_true_logp": {},
            "per_layer_correct": {},
        }

    transformer = model.model
    lo = max(0, num_layers - window)

    cache = model.make_cache(max(total, 1), backend=FP16)
    for layer_cache in cache:
        layer_cache.reserve(total)
    tokens = mx.array([inputs], dtype=mx.int32)
    target_arr = mx.array(targets, dtype=mx.int32)

    x = transformer.embed_tokens(tokens)
    per_layer_entropy: dict = {}
    per_layer_true_logp: dict = {}
    per_layer_correct: dict = {}
    for index, (layer, layer_cache) in enumerate(zip(transformer.layers, cache, strict=True)):
        x = layer(x, layer_cache)
        if index >= lo:
            logits = logit_lens(model, x[0]).astype(mx.float32)
            entropy, logp = entropy_and_logp_from_logits(logits)
            true_logp = mx.take_along_axis(logp, target_arr[:, None], axis=-1)[:, 0]
            argmax_ids = mx.argmax(logits, axis=-1)
            correct = argmax_ids == target_arr
            per_layer_entropy[index] = entropy
            per_layer_true_logp[index] = true_logp
            per_layer_correct[index] = correct

    to_eval = (
        list(per_layer_entropy.values())
        + list(per_layer_true_logp.values())
        + list(per_layer_correct.values())
    )
    mx.eval(*to_eval)

    result = {
        "n_tokens": total,
        "final_layer": final_layer,
        "window": window,
        "per_layer_entropy": {str(k): v.tolist() for k, v in per_layer_entropy.items()},
        "per_layer_true_logp": {str(k): v.tolist() for k, v in per_layer_true_logp.items()},
        "per_layer_correct": {
            str(k): [bool(b) for b in v.tolist()] for k, v in per_layer_correct.items()
        },
    }
    mx.clear_cache()
    return result


# ---------------------------------------------------------------------------
# Threshold-sweep aggregation: pure stdlib, no model, no GPU -- re-runnable
# for free over any number of thresholds once captures exist.
# ---------------------------------------------------------------------------


def aggregate_thresholds(captures: list, *, thresholds: list) -> dict:
    """Pure-stdlib post-process over one or more capture_document() outputs
    -- no model, no mlx, no GPU (this is why capture and sweep are separate
    phases: re-running this over new/more thresholds costs nothing once a
    capture exists). For EACH threshold, replays select_exit_layer per
    token from the ALREADY-captured per-layer entropies (never re-invokes
    the model), then aggregates:

      - mean_selected_layer / override_rate / mean_extra_checks_per_token
        ("mean_selected_layer" is the mean READ-OUT layer, i.e. which
        layer's logits were used to emit/score a token -- NOT a compute-
        truncation depth; see package docstring for why no compute is
        ever actually skipped)
      - perplexity_final vs perplexity_selected (nats -> exp, matching
        bench/layer_skip/run_sweep.py's own measure_perplexity convention)
      - token-level rescue / regression / neutral_override / no_change
        counts, each checked against the corpus's REAL next token (never
        against entropy -- see module docstring's scope reminder):
          * rescue: final layer's argmax was WRONG, selected layer's is
            RIGHT
          * regression: final layer's argmax was RIGHT, selected layer's
            is WRONG -- a confidently-wrong override; the mechanism's own
            downside risk, made visible, not assumed away
          * neutral_override: overridden, but same right/wrong-ness either
            way
          * no_change: the backward search never overrode this token
        `net_token_accuracy_delta` = (rescue - regression) / n_tokens, a
        single signed headline number: positive means net token-level
        correctness improvement, negative means net harm, AT THIS
        threshold, on THIS corpus.
      - a WIN/LOSS/TIE/INSUFFICIENT_DATA verdict (bench/analysis.py's
        PairedDelta/bootstrap_ci/verdict_from_bootstrap, reused not
        reinvented) on the per-DOCUMENT mean-NLL delta (selected vs final;
        lower NLL is better). NOTE: `PairedDelta`'s field names
        (`primary_value`/`other_value`) are this shared dataclass's generic
        naming, reused as-is -- `primary_value` here means "CLD-selected
        reading," `other_value` means "stock final-layer reading," not a
        reference to the "trailbrake" engine name used elsewhere in this repo.

    IMPORTANT: mean_extra_checks_per_token does NOT vary with `threshold`
    by construction (see select_exit_layer's own docstring) -- it is
    reported per-threshold anyway so each row is self-contained, and as an
    implicit consistency check (it should come out identical across every
    row for a fixed `window`)."""
    from bench.analysis import PairedDelta, bootstrap_ci, verdict_from_bootstrap

    per_threshold = {}
    for threshold in thresholds:
        key = "none" if threshold is None else f"{threshold:g}"
        n_tokens = 0
        sum_nll_final = 0.0
        sum_nll_selected = 0.0
        sum_selected_layer = 0
        sum_extra_checks = 0
        override_count = 0
        rescue = regression = neutral_override = no_change = 0
        doc_deltas: list = []

        for doc in captures:
            final_layer = doc["final_layer"]
            window = doc["window"]
            doc_n = doc["n_tokens"]
            if doc_n == 0:
                continue
            entropy_by_layer = {int(k): v for k, v in doc["per_layer_entropy"].items()}
            true_logp_by_layer = {int(k): v for k, v in doc["per_layer_true_logp"].items()}
            correct_by_layer = {int(k): v for k, v in doc["per_layer_correct"].items()}

            doc_nll_final = 0.0
            doc_nll_selected = 0.0
            for t in range(doc_n):
                entropies_t = {layer: entropy_by_layer[layer][t] for layer in entropy_by_layer}
                selected, n_extra = select_exit_layer(
                    entropies_t, final_layer=final_layer, window=window, threshold=threshold
                )
                nll_final = -true_logp_by_layer[final_layer][t]
                nll_selected = -true_logp_by_layer[selected][t]
                correct_final = correct_by_layer[final_layer][t]
                correct_selected = correct_by_layer[selected][t]

                n_tokens += 1
                sum_nll_final += nll_final
                sum_nll_selected += nll_selected
                sum_selected_layer += selected
                sum_extra_checks += n_extra
                doc_nll_final += nll_final
                doc_nll_selected += nll_selected

                if selected == final_layer:
                    no_change += 1
                else:
                    override_count += 1
                    if correct_selected and not correct_final:
                        rescue += 1
                    elif correct_final and not correct_selected:
                        regression += 1
                    else:
                        neutral_override += 1

            doc_deltas.append(
                PairedDelta(
                    primary_value=doc_nll_selected / doc_n,
                    other_value=doc_nll_final / doc_n,
                    higher_is_better=False,
                )
            )

        if n_tokens == 0:
            per_threshold[key] = {"threshold": threshold, "n_tokens": 0}
            continue

        bootstrap = bootstrap_ci(doc_deltas)
        verdict = verdict_from_bootstrap(bootstrap, threshold_percent=5.0)

        per_threshold[key] = {
            "threshold": threshold,
            "n_tokens": n_tokens,
            "n_documents": len(doc_deltas),
            "mean_selected_layer": sum_selected_layer / n_tokens,
            "override_rate": override_count / n_tokens,
            "mean_extra_checks_per_token": sum_extra_checks / n_tokens,
            "perplexity_final": math.exp(sum_nll_final / n_tokens),
            "perplexity_selected": math.exp(sum_nll_selected / n_tokens),
            "mean_nll_final_nats": sum_nll_final / n_tokens,
            "mean_nll_selected_nats": sum_nll_selected / n_tokens,
            "rescue_count": rescue,
            "regression_count": regression,
            "neutral_override_count": neutral_override,
            "no_change_count": no_change,
            "rescue_rate": rescue / n_tokens,
            "regression_rate": regression / n_tokens,
            "net_token_accuracy_delta": (rescue - regression) / n_tokens,
            "nll_delta_bootstrap": {
                "median_percent_delta": bootstrap.median_percent_delta,
                "ci_low": bootstrap.ci_low,
                "ci_high": bootstrap.ci_high,
                "ci_level": bootstrap.ci_level,
                "verdict": verdict,
            },
        }
    return per_threshold
