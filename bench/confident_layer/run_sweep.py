"""THE CLI for the Confident (Layer) Decoding falsifier (see package
docstring for the mechanism, the correction from this task's own opening
brief, and citations).

SCOPE, restated because it is the single most important thing about this
file (see package docstring for the full statement):

  - `--self-test` proves the decision algorithm (select_exit_layer's
    backward search) and the aggregation arithmetic (aggregate_thresholds,
    estimate_overhead) are correctly implemented, against HAND- AND CODE-
    VERIFIED mock per-layer logit/entropy streams. No model, no GPU, no
    real corpus. It is a plumbing proof, nothing more -- it cannot and does
    not show that Confident Decoding helps quality or costs/saves latency
    on trailbrake's real checkpoint.
  - The real path below (default, no `--self-test`) is what can actually
    answer that: it loads trailbrake's real Qwen3-32B-4bit model, captures
    genuine per-token per-candidate-layer entropy/NLL/argmax-correctness
    from real held-out text (bench/sinq_eval's pinned corpus), and scores
    every candidate layer's answer against the corpus's REAL next token --
    never against entropy itself (entropy only ever decides WHICH layer to
    read; a separate ground-truth check decides whether that reading was
    right). This task did not execute this path (GPU occupied by a
    concurrent experiment) -- see the module-level USAGE block below for
    the exact command to run once it is free.

Usage (real run, GPU-gated -- mirrors bench/layer_skip/common.py's
GPU_POLL_PATTERN/wait_for_gpu_clear exactly, reused not reinvented):

    .venv/bin/python -m bench.confident_layer.run_sweep \\
        --thresholds 0,0.5,1.0,1.5,2.0,3.0,inf --window 10 \\
        --poll-timeout-seconds 0 --poll-interval-seconds 30

    # re-sweep more/different thresholds later at ~zero cost, no GPU, no
    # model load, once a capture already exists:
    .venv/bin/python -m bench.confident_layer.run_sweep --thresholds 0.75,1.25

Self-test (no model, no GPU, mock per-layer logit/entropy streams):

    .venv/bin/python -m bench.confident_layer.run_sweep --self-test
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench.confident_layer import common  # noqa: E402
from bench.layer_skip import common as layer_skip_common  # noqa: E402

SELF_TEST_SCOPE_NOTE = (
    "This self-test validates ONLY the decision-algorithm (select_exit_layer's "
    "backward search) and aggregation arithmetic (aggregate_thresholds, "
    "estimate_overhead) against mock per-layer logit/entropy streams. It proves "
    "the harness's PLUMBING is trustworthy. It proves NOTHING about whether "
    "Confident Decoding helps quality or costs/saves latency on trailbrake's real "
    "model -- that requires the real, GPU-gated path (run this module without "
    "--self-test once the GPU is free)."
)


def _parse_thresholds(raw: str) -> list:
    out = []
    for token in raw.split(","):
        token = token.strip().lower()
        if token in ("inf", "+inf", "none", ""):
            out.append(None)
        else:
            out.append(float(token))
    return out


# ---------------------------------------------------------------------------
# --self-test: no model, no GPU, mock per-layer logit/entropy streams with
# hand- and code-verified expected outcomes.
# ---------------------------------------------------------------------------


def _check_select_exit_layer_cases() -> list:
    """Hand-traced backward-search cases -- see common.select_exit_layer's
    own docstring for the rule these encode. Each `expected` was walked
    through by hand (see this task's own working notes / commit message);
    together they cover: no-override, single-step override, full-window
    exhaustion (the paper's own "worst case"), a valley followed by a rise
    (must freeze AT the valley, not be misled by what's further back), the
    threshold gate both passing and vetoing an identical raw search, exact
    ties (strict "<" must not extend the chain), `threshold<=0` as an exact
    "never override" control point, and one case at this repo's REAL scale
    (64 layers, window=10) rather than only toy sizes."""
    failures = []

    def expect(name, entropies, *, final_layer, window, threshold, expected):
        got = common.select_exit_layer(
            entropies, final_layer=final_layer, window=window, threshold=threshold
        )
        if got != expected:
            failures.append(f"select_exit_layer[{name}]: expected {expected}, got {got}")

    expect(
        "no_override_immediate_break",
        {7: 1.0, 6: 1.2, 5: 0.5, 4: 0.3, 3: 0.1},
        final_layer=7, window=5, threshold=None, expected=(7, 1),
    )
    expect(
        "single_step_override",
        {7: 1.0, 6: 0.4, 5: 0.6},
        final_layer=7, window=5, threshold=None, expected=(6, 2),
    )
    expect(
        "full_window_exhaustion",
        {7: 1.0, 6: 0.8, 5: 0.6, 4: 0.4, 3: 0.2},
        final_layer=7, window=5, threshold=None, expected=(3, 4),
    )
    expect(
        "valley_then_rise_freezes_at_valley",
        {7: 1.0, 6: 0.7, 5: 0.3, 4: 0.5, 3: 0.9},
        final_layer=7, window=5, threshold=None, expected=(5, 3),
    )
    expect(
        "threshold_gate_passes",
        {7: 1.0, 6: 0.8, 5: 0.6, 4: 0.4, 3: 0.2},
        final_layer=7, window=5, threshold=0.5, expected=(3, 4),
    )
    expect(
        "threshold_gate_vetoes_same_raw_search",
        {7: 1.0, 6: 0.8, 5: 0.6, 4: 0.4, 3: 0.2},
        final_layer=7, window=5, threshold=0.1, expected=(7, 4),
    )
    expect(
        "tie_breaks_immediately",
        {7: 1.0, 6: 1.0},
        final_layer=7, window=5, threshold=None, expected=(7, 1),
    )
    expect(
        "threshold_zero_is_never_override_control_point",
        {7: 1.0, 6: 0.1, 5: 0.05, 4: 0.5, 3: 0.9},
        final_layer=7, window=5, threshold=0.0, expected=(7, 3),
    )
    # Realistic scale: 64 layers (this repo's real checkpoint), window=10
    # (the paper's own default), entropy strictly increasing with layer
    # index across the whole window -> full override to the window edge.
    real_entropies = {54 + i: 0.1 * i for i in range(10)}
    expect(
        "realistic_scale_64_layers_window_10",
        real_entropies,
        final_layer=63, window=10, threshold=None, expected=(54, 9),
    )
    return failures


def _check_entropy_and_logit_lens() -> list:
    """Exercises the REAL entropy/log-softmax function against hand-picked
    probabilities (logits constructed as log(p), so softmax(logits)
    reproduces p exactly, letting expected entropy/logp be computed
    directly from p by plain math -- independent of this function's own
    internals), and exercises the REAL logit_lens against a real (tiny,
    randomly-initialized, no GPU) qwen3.Model -- proving a logit-lens read
    AT the true final layer exactly reproduces the model's own real
    output, not merely approximates it."""
    import mlx.core as mx

    failures = []

    probs = [0.7, 0.1, 0.1, 0.05, 0.05]
    logits = mx.array([math.log(p) for p in probs])
    entropy, logp = common.entropy_and_logp_from_logits(logits)
    mx.eval(entropy, logp)
    expected_entropy = -sum(p * math.log(p) for p in probs)
    got_entropy = float(entropy.item())
    if abs(got_entropy - expected_entropy) > 1e-5:
        failures.append(
            f"entropy_and_logp_from_logits: entropy {got_entropy!r} != expected {expected_entropy!r}"
        )
    expected_true_logp = math.log(probs[0])
    got_true_logp = float(logp[0].item())
    if abs(got_true_logp - expected_true_logp) > 1e-5:
        failures.append(
            f"entropy_and_logp_from_logits: logp[0] {got_true_logp!r} != expected {expected_true_logp!r}"
        )

    sharp_probs = [0.999, 0.00025, 0.00025, 0.00025, 0.00025]
    sharp_logits = mx.array([math.log(p) for p in sharp_probs])
    sharp_entropy, _ = common.entropy_and_logp_from_logits(sharp_logits)
    mx.eval(sharp_entropy)
    got_sharp = float(sharp_entropy.item())
    if not (0.0 <= got_sharp < 0.02):
        failures.append(f"entropy_and_logp_from_logits: near-one-hot entropy {got_sharp!r} not near 0")

    from mlx_engine.config import ModelConfig
    from mlx_engine.models.qwen3 import Model

    tiny_config = ModelConfig(
        model_path=None,
        model_type="qwen3",
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=48,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        head_dim=8,
        tie_word_embeddings=False,
        attention_bias=False,
        eos_token_id=2,
    )
    mx.random.seed(1234)
    model = Model(tiny_config)
    tokens = mx.array([[3, 5, 7, 2]], dtype=mx.int32)
    real_logits = model(tokens, model.make_cache(16))
    mx.eval(real_logits)

    # Reimplement the forward loop manually (mirrors common.capture_document
    # / bench/layer_skip/common.py's forward_layer_hidden_states) to get
    # the TRUE final hidden state on a FRESH cache, then confirm logit_lens
    # applied there exactly reproduces the model's own real output.
    cache2 = model.make_cache(16)
    x = model.model.embed_tokens(tokens)
    for layer, layer_cache in zip(model.model.layers, cache2):
        x = layer(x, layer_cache)
    relogited = common.logit_lens(model, x[0])
    mx.eval(relogited)
    if not bool(mx.allclose(relogited, real_logits[0], atol=1e-4).item()):
        failures.append(
            "logit_lens at the true final layer does not reproduce the real model's own output"
        )
    return failures


def _check_overhead_estimate() -> list:
    """Tiny, hand-computable ArchDims (see inline arithmetic in comments)
    plus a sane-range cross-check of the REAL Qwen3-32B-4bit dims' implied
    total checkpoint size against this repo's own oft-cited "~17GB"."""
    failures = []
    tiny_dims = common.ArchDims(
        hidden_size=10, intermediate_size=20, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=2, head_dim=5, vocab_size=100,
    )
    # per_layer: attn = q(10*10) + k(10*10) + v(10*10) + o(10*10) = 400
    #            (num_attention_heads*head_dim = 2*5 = 10 = hidden_size)
    #            mlp = 2*(10*20) + (20*10) = 600 ; total = 1000
    # unembed: 10*100 = 1000
    expected_per_layer = 1000
    expected_unembed = 1000
    expected_full_forward = 4 * expected_per_layer + expected_unembed  # 5000

    got_per_layer = common.per_layer_params(tiny_dims)
    if got_per_layer != expected_per_layer:
        failures.append(f"per_layer_params: expected {expected_per_layer}, got {got_per_layer}")
    got_unembed = common.unembed_params(tiny_dims)
    if got_unembed != expected_unembed:
        failures.append(f"unembed_params: expected {expected_unembed}, got {got_unembed}")

    result = common.estimate_overhead(tiny_dims, window=5, mean_extra_checks_per_token=2.0)
    if result["full_forward_params"] != expected_full_forward:
        failures.append(
            f"estimate_overhead full_forward_params: expected {expected_full_forward}, "
            f"got {result['full_forward_params']}"
        )
    expected_empirical_pct = 100.0 * 2.0 * expected_unembed / expected_full_forward  # 40.0
    got_empirical_pct = result["empirical"]["flops_overhead_percent"]
    if abs(got_empirical_pct - expected_empirical_pct) > 1e-9:
        failures.append(
            f"estimate_overhead empirical flops%: expected {expected_empirical_pct}, got {got_empirical_pct}"
        )
    expected_worst_case_pct = 100.0 * (5 - 1) * expected_unembed / expected_full_forward  # 80.0
    got_worst_case_pct = result["worst_case"]["flops_overhead_percent"]
    if abs(got_worst_case_pct - expected_worst_case_pct) > 1e-9:
        failures.append(
            f"estimate_overhead worst_case flops%: expected {expected_worst_case_pct}, got {got_worst_case_pct}"
        )

    real_total_bytes = (
        common.total_model_params(common.QWEN3_32B_4BIT_DIMS) * common.QUANT_BYTES_PER_PARAM_4BIT_G64
    )
    real_total_gb = real_total_bytes / 1e9
    if not (10.0 < real_total_gb < 30.0):
        failures.append(
            f"QWEN3_32B_4BIT_DIMS implied checkpoint size {real_total_gb:.1f}GB is outside the sane "
            "[10, 30]GB range for a repo that repeatedly cites '~17GB' -- dims or byte/param constant wrong"
        )
    return failures


def _check_aggregate_thresholds() -> list:
    """Two hand-designed mock document captures (final_layer=7, window=5)
    -- one token per document that never overrides, one that does (a
    RESCUE in doc A, a REGRESSION in doc B). Every expected value below is
    either hand-traced through select_exit_layer's own rule (see the
    inline comments) or computed via an auditable Python expression using
    the same inputs (never a bare, un-derivable magic literal), to avoid
    the exact kind of manual-arithmetic transcription error this task's
    own working notes caught and corrected once already while deriving
    these cases."""
    failures = []
    doc_a = {
        "final_layer": 7, "window": 5, "n_tokens": 2,
        "per_layer_entropy": {
            "7": [2.0, 3.0], "6": [2.5, 2.0], "5": [2.6, 1.0], "4": [2.7, 1.5], "3": [2.8, 1.6],
        },
        "per_layer_true_logp": {
            "7": [-1.0, -2.0], "6": [-3.0, -2.5], "5": [-3.0, -0.2], "4": [-3.0, -1.0], "3": [-3.0, -1.0],
        },
        "per_layer_correct": {
            "7": [True, False], "6": [False, False], "5": [False, True], "4": [False, False], "3": [False, False],
        },
    }
    doc_b = {
        "final_layer": 7, "window": 5, "n_tokens": 2,
        "per_layer_entropy": {
            "7": [1.5, 0.8], "6": [1.6, 0.3], "5": [1.7, 0.9], "4": [1.8, 1.0], "3": [1.9, 1.1],
        },
        "per_layer_true_logp": {
            "7": [-0.5, -0.2], "6": [-4.0, -2.0], "5": [-4.0, -9.0], "4": [-4.0, -9.0], "3": [-4.0, -9.0],
        },
        "per_layer_correct": {
            "7": [True, True], "6": [False, False], "5": [False, False], "4": [False, False], "3": [False, False],
        },
    }
    # Token-by-token trace (final_layer=7, window=5, lo=3):
    #   DocA t0: entropies[6]=2.5 not< entropies[7]=2.0 -> break immediately.
    #            selected=7 (n_extra=1) at EVERY threshold. no_change.
    #   DocA t1: 6(2.0)<7(3.0) ok, 5(1.0)<6(2.0) ok, 4(1.5)<5(1.0) FAILS ->
    #            raw_valley=5, n_extra=3. final(7) wrong, layer5 right ->
    #            a RESCUE whenever the gate allows it (valley entropy 1.0).
    #   DocB t0: entropies[6]=1.6 not< entropies[7]=1.5 -> break immediately.
    #            selected=7 (n_extra=1). no_change.
    #   DocB t1: 6(0.3)<7(0.8) ok, 5(0.9)<6(0.3) FAILS -> raw_valley=6,
    #            n_extra=2. final(7) right, layer6 wrong -> a REGRESSION
    #            whenever the gate allows it (valley entropy 0.3).
    expected_mean_extra_checks = (1 + 3 + 1 + 2) / 4  # invariant across every threshold below

    result = common.aggregate_thresholds([doc_a, doc_b], thresholds=[None, 0.15, 0.5])

    def check(key, field, expected, tol=1e-9):
        got = result[key][field]
        if abs(got - expected) > tol:
            failures.append(f"aggregate_thresholds[{key}][{field}]: expected {expected!r}, got {got!r}")

    # threshold=None: ungated -- both the rescue (DocA) and the regression
    # (DocB) apply. They happen to exactly cancel in nll terms here.
    check("none", "n_tokens", 4)
    check("none", "mean_selected_layer", (7 + 5 + 7 + 6) / 4)
    check("none", "override_rate", 2 / 4)
    check("none", "mean_extra_checks_per_token", expected_mean_extra_checks)
    check("none", "mean_nll_final_nats", (1.0 + 2.0 + 0.5 + 0.2) / 4)
    check("none", "mean_nll_selected_nats", (1.0 + 0.2 + 0.5 + 2.0) / 4)
    check("none", "rescue_count", 1)
    check("none", "regression_count", 1)
    check("none", "no_change_count", 2)
    check("none", "net_token_accuracy_delta", 0.0)

    # threshold=0.15: strict enough to veto BOTH the rescue (valley entropy
    # 1.0 >= 0.15) and the regression (valley entropy 0.3 >= 0.15) -- exact
    # stock-decoding recovery. n_extra_checks unchanged (search still ran).
    check("0.15", "override_rate", 0.0)
    check("0.15", "mean_extra_checks_per_token", expected_mean_extra_checks)
    check("0.15", "mean_nll_selected_nats", (1.0 + 2.0 + 0.5 + 0.2) / 4)
    check("0.15", "rescue_count", 0)
    check("0.15", "regression_count", 0)
    check("0.15", "net_token_accuracy_delta", 0.0)

    # threshold=0.5: permissive enough to let DocB's regression through
    # (0.3 < 0.5) while STILL vetoing DocA's rescue (1.0 >= 0.5) -- a NET
    # NEGATIVE outcome. This is the harness's most important case to get
    # right: it must be able to show a threshold making things WORSE, not
    # just optimistic cases.
    check("0.5", "override_rate", 1 / 4)
    check("0.5", "mean_extra_checks_per_token", expected_mean_extra_checks)
    check("0.5", "mean_nll_selected_nats", (1.0 + 2.0 + 0.5 + 2.0) / 4)
    check("0.5", "rescue_count", 0)
    check("0.5", "regression_count", 1)
    check("0.5", "net_token_accuracy_delta", (0 - 1) / 4)

    for key in ("none", "0.15", "0.5"):
        row = result[key]
        if abs(row["perplexity_final"] - math.exp(row["mean_nll_final_nats"])) > 1e-9:
            failures.append(f"aggregate_thresholds[{key}]: perplexity_final inconsistent with its own nats mean")
        if abs(row["perplexity_selected"] - math.exp(row["mean_nll_selected_nats"])) > 1e-9:
            failures.append(f"aggregate_thresholds[{key}]: perplexity_selected inconsistent with its own nats mean")

    valid_verdicts = {"WIN", "LOSS", "TIE", "INSUFFICIENT_DATA"}
    for key in ("none", "0.15", "0.5"):
        b = result[key]["nll_delta_bootstrap"]
        if b["verdict"] not in valid_verdicts:
            failures.append(f"aggregate_thresholds[{key}]: invalid bootstrap verdict {b['verdict']!r}")
        if not (b["ci_low"] - 1e-9 <= b["median_percent_delta"] <= b["ci_high"] + 1e-9):
            failures.append(f"aggregate_thresholds[{key}]: bootstrap median outside its own reported CI")
    if result["none"]["n_documents"] != 2:
        failures.append(f"aggregate_thresholds[none]: n_documents expected 2, got {result['none']['n_documents']}")

    # median_percent_delta is exactly (not resampled) statistics.median of
    # the two per-document percent-deltas when n=2 (bench/analysis.py's own
    # bootstrap_ci computes it directly from the raw values) -- computed
    # here via the same formula PairedDelta.percent_delta uses, not a bare
    # literal: DocA trailbrake(selected mean)=0.6 other(final mean)=1.5; DocB
    # trailbrake=1.25 other=0.35.
    doc_a_pct = (1.5 - 0.6) / abs(1.5) * 100.0
    doc_b_pct = (0.35 - 1.25) / abs(0.35) * 100.0
    expected_median_pct = statistics.median([doc_a_pct, doc_b_pct])
    got_median_pct = result["none"]["nll_delta_bootstrap"]["median_percent_delta"]
    if abs(got_median_pct - expected_median_pct) > 1e-6:
        failures.append(
            f"aggregate_thresholds[none]: median_percent_delta {got_median_pct!r} != "
            f"expected {expected_median_pct!r}"
        )
    return failures


def run_self_test() -> None:
    print("=== bench.confident_layer.run_sweep --self-test (no model, no GPU) ===", file=sys.stderr)
    print(SELF_TEST_SCOPE_NOTE, file=sys.stderr)
    print(file=sys.stderr)

    sections = [
        ("select_exit_layer (backward-search decision algorithm)", _check_select_exit_layer_cases),
        ("entropy_and_logp_from_logits + logit_lens (vs a real tiny qwen3.Model)", _check_entropy_and_logit_lens),
        ("estimate_overhead (offline FLOPs/bandwidth cost proxy)", _check_overhead_estimate),
        ("aggregate_thresholds (threshold-sweep statistics)", _check_aggregate_thresholds),
    ]
    all_failures: list = []
    section_results = []
    for name, check_fn in sections:
        failures = check_fn()
        status = "PASS" if not failures else "FAIL"
        print(f"  [{status}] {name}", file=sys.stderr)
        for failure in failures:
            print(f"         - {failure}", file=sys.stderr)
        section_results.append({"section": name, "status": status, "failures": failures})
        all_failures.extend(failures)

    out_path = common.RESULTS_DIR / "self_test_results.json"
    layer_skip_common.write_json(
        out_path,
        {
            "scope_note": SELF_TEST_SCOPE_NOTE,
            "sections": section_results,
            "passed": not all_failures,
        },
    )
    print(f"\nreport: {out_path}", file=sys.stderr)

    if all_failures:
        raise SystemExit(
            f"SELF-TEST FAILED ({len(all_failures)} failure(s)):\n  " + "\n  ".join(all_failures)
        )
    print(
        "\nSELF-TEST PASSED -- decision-algorithm and aggregation-arithmetic plumbing verified. "
        "This does NOT mean Confident Decoding helps on trailbrake's real model -- see scope note above.",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# Real run: GPU-gated capture (checkpointed per document) + free re-sweep.
# ---------------------------------------------------------------------------


def _load_or_init_capture(capture_out: Path, *, window: int, force_recapture: bool) -> dict:
    if capture_out.exists() and not force_recapture:
        existing = layer_skip_common.read_json(capture_out)
        if existing.get("window") == window:
            return existing
        print(
            f"existing capture at {capture_out} used window={existing.get('window')}, "
            f"requested window={window} -- rebuilding (pass --force-recapture to silence this)",
            file=sys.stderr,
        )
    return {"window": window, "documents": {}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--thresholds", default="0,0.5,1.0,1.5,2.0,3.0,inf",
        help="comma-separated nats thresholds. 'inf'/'none' = bare paper rule (always take the raw "
        "valley); 0 = never override (exact stock-decoding control point). log(vocab_size)=~11.93 "
        "nats is the theoretical per-token max for this checkpoint's 151936-token vocabulary.",
    )
    parser.add_argument("--window", type=int, default=10, help="K, candidate near-final layer window (paper default)")
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--capture-out", type=Path, default=common.RESULTS_DIR / "capture.json")
    parser.add_argument("--out", type=Path, default=common.RESULTS_DIR / "sweep_results.json")
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate")
    parser.add_argument("--force-recapture", action="store_true", help="rebuild the capture even if one exists")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    parser.add_argument(
        "--self-test", action="store_true",
        help="no model, no GPU -- validate the decision-algorithm/aggregation plumbing only "
        "(see this module's docstring for exactly what this does and does not prove)",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    thresholds = _parse_thresholds(args.thresholds)

    documents = layer_skip_common.load_corpus_documents()
    if args.max_docs is not None:
        documents = documents[: args.max_docs]
    expected_doc_ids = {doc["doc_id"] for doc in documents}

    capture_state = _load_or_init_capture(args.capture_out, window=args.window, force_recapture=args.force_recapture)
    captured_ids = set(capture_state["documents"].keys())
    remaining = [doc for doc in documents if doc["doc_id"] not in captured_ids]

    if remaining:
        if not args.force:
            clear = layer_skip_common.wait_for_gpu_clear(
                timeout_seconds=args.poll_timeout_seconds, interval_seconds=args.poll_interval_seconds
            )
            if not clear:
                raise SystemExit(
                    f"GPU-clear gate: BUSY (pgrep -fl {layer_skip_common.GPU_POLL_PATTERN!r} matched) and "
                    "poll timed out. Re-run once clear, or pass --force after manually confirming."
                )
        print("GPU-clear gate: CLEAR (or --force). Proceeding.", file=sys.stderr)

        t0 = time.time()
        print("loading model (stock, skip_layers=frozenset() -- this package never touches layer-skip)...", file=sys.stderr)
        model, _model_config = layer_skip_common.load_model()
        print(f"  loaded in {time.time() - t0:.1f}s", file=sys.stderr)

        for i, doc in enumerate(remaining):
            if not args.force and layer_skip_common.poll_gpu_clear() is not None:
                raise SystemExit(
                    f"GPU became busy before document {doc['doc_id']} -- aborting rather than "
                    f"capturing under contention. Partial results already checkpointed at {args.capture_out}."
                )
            t_doc = time.time()
            capture = common.capture_document(model, doc["token_ids"], window=args.window)
            capture_state["documents"][doc["doc_id"]] = {"domain": doc.get("domain", "?"), **capture}
            layer_skip_common.write_json(args.capture_out, capture_state)
            print(
                f"  [{i + 1}/{len(remaining)}] captured {doc['doc_id']} ({capture['n_tokens']} tokens) "
                f"in {time.time() - t_doc:.1f}s",
                file=sys.stderr,
            )
    else:
        print(
            f"capture already complete for {len(documents)} documents at {args.capture_out} -- "
            "skipping the GPU-clear gate and model load entirely.",
            file=sys.stderr,
        )

    captures = [
        {"doc_id": doc_id, **payload}
        for doc_id, payload in capture_state["documents"].items()
        if doc_id in expected_doc_ids
    ]
    print(f"aggregating {len(captures)} document capture(s) over {len(thresholds)} threshold(s)...", file=sys.stderr)
    per_threshold = common.aggregate_thresholds(captures, thresholds=thresholds)
    for row in per_threshold.values():
        if row.get("n_tokens", 0) > 0:
            row["overhead_estimate"] = common.estimate_overhead(
                common.QWEN3_32B_4BIT_DIMS,
                window=args.window,
                mean_extra_checks_per_token=row["mean_extra_checks_per_token"],
            )

    results = {
        "scope_note": (
            "Quality numbers below are scored against the real corpus's ground-truth next token, "
            "never against entropy itself. overhead_estimate is an OFFLINE config-derived proxy, not "
            "a measured latency -- see common.estimate_overhead's own docstring for why a real timing "
            "run is still required to know true wall-clock cost on this hardware."
        ),
        "model_path": str(layer_skip_common.MODEL_PATH),
        "window": args.window,
        "n_documents": len(captures),
        "corpus_summary": layer_skip_common.corpus_summary(documents),
        "architecture_dims_used_for_overhead_estimate": common.arch_dims_as_dict(common.QWEN3_32B_4BIT_DIMS),
        "thresholds": per_threshold,
    }
    layer_skip_common.write_json(args.out, results)

    print("\n" + "=" * 100, file=sys.stderr)
    print(
        f"{'threshold':>10} {'mean_exit':>10} {'override%':>10} {'ppl_final':>10} {'ppl_cld':>10} "
        f"{'rescue':>7} {'regress':>8} {'net_delta%':>11} {'verdict':>10}",
        file=sys.stderr,
    )
    for row in per_threshold.values():
        if row.get("n_tokens", 0) == 0:
            continue
        print(
            f"{str(row['threshold']):>10} {row['mean_selected_layer']:>10.2f} "
            f"{100 * row['override_rate']:>9.2f}% {row['perplexity_final']:>10.4f} "
            f"{row['perplexity_selected']:>10.4f} {row['rescue_count']:>7} {row['regression_count']:>8} "
            f"{100 * row['net_token_accuracy_delta']:>10.3f}% {row['nll_delta_bootstrap']['verdict']:>10}",
            file=sys.stderr,
        )
    print("=" * 100, file=sys.stderr)
    print(f"\nfull results at {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
