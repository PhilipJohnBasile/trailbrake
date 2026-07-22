"""A CHEAP LOCAL FALSIFIER for "Confident (Layer) Decoding" (CLD) on trailbrake's
own Qwen3-32B-4bit checkpoint -- does entropy-guided layer selection actually
buy anything (quality, cost) on OUR model, at OUR quantization?

THIS PACKAGE IS A HARNESS, NOT EVIDENCE THAT CLD WORKS. Two scope limits,
stated once here and repeated at every point they matter:

  1. Entropy/confidence is NOT a correctness oracle. The backward search
     below picks a layer because it is LOCALLY MORE CONFIDENT than its
     neighbors -- confidence is a property of the model's own distribution,
     not a check against reality. Every quality number this package reports
     (NLL, perplexity, "rescue"/"regression") is scored against the actual
     ground-truth next token in a pinned corpus, NEVER against entropy
     itself -- entropy only decides WHICH layer's logits get read; a
     separate, real reference decides whether that reading was right. A
     "regression" (confident wrong answer overriding a correct one) is
     exactly the failure mode this design makes visible rather than
     hiding -- see common.py's aggregate_thresholds.
  2. `--self-test` (no model, no GPU) validates ONLY the decision algorithm
     (select_exit_layer's backward search) and the aggregation/statistics
     arithmetic (aggregate_thresholds, estimate_overhead) against hand- and
     code-verified mock per-layer logit/entropy streams. It proves the
     PLUMBING is correct. It proves NOTHING about whether CLD helps quality
     or costs/saves latency on trailbrake's real 64-layer 4-bit checkpoint --
     that requires the real, GPU-gated run (run_sweep.py's default mode),
     which was explicitly NOT executed while building this harness (GPU
     occupied by a concurrent experiment at the time). Do not
     read a passing self-test as "CLD works on our model" -- it only means
     "this harness's arithmetic is trustworthy enough to go find out."

---------------------------------------------------------------------------
THE MECHANISM, CORRECTED FROM THE ORIGINAL OPENING BRIEF
---------------------------------------------------------------------------

The original brief motivating this package describes CLD as an early-exit
SPEEDUP lever ("skips the remaining layers for THAT token... does
entropy-gated early-exit actually buy latency"). Having fetched the actual
paper (arXiv:2606.21906, "Deeper is Not Always Better: Mitigating the
Alignment Tax via Confident Layer Decoding") plus its HF papers-page summary
and its reference implementation (github.com/QwenLM/Confident-Decoding, a
vLLM overlay), that framing does not match the mechanism. Corrected
understanding, load-bearing for everything below:

  - NO layer is ever skipped and NO compute is ever saved. Quoting the
    paper directly: "Confident Decoding never truncates the transformer.
    The model executes all L blocks at every step." KV cache, prefix
    caching, and continuous-batching scheduling are all "unchanged" --
    every layer still runs, for every token, exactly as in stock decoding.
  - What changes is WHICH layer's logits are used to emit/score a token.
    At each decode step, for a window of the last K near-final layers
    (paper default K=10), the method computes the "logit lens" projection
    at each candidate layer ell: p_t^(ell) = softmax(W_U . RMSNorm_L(x_t^(ell)))
    -- i.e. the model's OWN, real, final RMSNorm and OWN, real unembedding
    matrix W_U (tied embedding or lm_head), reused UNCHANGED and untrained
    for any layer but the true final one. Shannon entropy
    H_t^(ell) = -sum_v p_t^(ell)(v) log p_t^(ell)(v) is the confidence
    signal.
  - Layer selection is a CONSERVATIVE BACKWARD SEARCH from the final layer
    L: ell*_t = min{ell in [L-K+1, L] : H_t^(ell) < H_t^(ell+1) < ... <
    H_t^(L)}, i.e. scan backward from L, keep going shallower exactly as
    long as entropy strictly decreases, and freeze at the first break --
    "the first local entropy valley encountered while scanning from
    ell=L backward." This is a THRESHOLD-FREE, purely relative rule in the
    paper itself.
  - Motivation ("Guess-Refine-Perturb"): early layers guess coarsely,
    intermediate layers refine toward a correct, confident answer, and the
    true final layers can then PERTURB that refined answer toward
    generic/alignment-preferred (RLHF-shaped) tokens -- an "alignment tax."
    The backward search's entropy valley is a proxy for "the point before
    that late perturbation sets in." This is why gains concentrate on
    reasoning/knowledge benchmarks (LiveCodeBench, GPQA-Diamond,
    Omni-MATH, HLE), scale with task difficulty, and are near-zero on
    long-context/safety benchmarks -- and why the reported cost is a tiny
    FLOPS/latency ADDITION (empirical +0.87% FLOPs, <2% latency per token,
    driven by however many EXTRA logit-lens checks the backward search
    needs before it freezes -- "average 0.116 extra unembedding
    projections per token," because ~88.5% of tokens already break on the
    very first backward check), not a saving.

Given (1), this package's core mechanism requires NO engine hooks and NO
changes to src/mlx_engine/*.py: it needs per-layer hidden states from one
NORMAL, unmodified forward pass (bench/layer_skip/common.py's own
forward_layer_hidden_states already reimplements exactly this loop in
bench-only code -- precedent this package follows, not a new pattern) plus
the model's already-public model.model.norm / model.lm_head /
model.model.embed_tokens.as_linear attributes for the logit lens itself.
Neither trailbrake's own src/mlx_engine/models/qwen3.py nor a local mlx-lm
clone's `mlx_lm/models/qwen3.py` (checked directly) exposes an intermediate-hidden-state hook on the
public Model.__call__ interface; both architectures are structurally
identical (embed_tokens -> layers -> final norm -> lm_head/tied-embedding),
and bench-level loop reimplementation is the established, correct
integration point in THIS codebase, not a workaround.

One addition THIS package layers on top of the bare paper rule, because the
design goal explicitly calls for a sweepable "confidence threshold" so the
lever is "per-workload quality-GATED, never default-on": an optional
absolute entropy gate `threshold` (see common.select_exit_layer). The
paper's own rule has no such gate -- it always emits from wherever the
backward search lands, however uncertain that layer actually was.
`threshold=None` (or "inf") recovers the bare paper rule exactly.
`threshold<=0` degenerates to "never override," an exact stock-decoding
control point available for free at one end of any sweep. This addition,
and only this addition, is this package's own invention; everything else
above is a direct transcription of the cited paper/reference
implementation.

---------------------------------------------------------------------------
FILES
---------------------------------------------------------------------------

  - common.py     -- the mechanism (logit_lens, entropy, select_exit_layer),
                      the one-forward-pass-per-document capture
                      (capture_document -- exact, not a simulated/oracle
                      approximation, precisely because nothing is actually
                      skipped: every candidate layer really did see the
                      full, correct context, so ITS logit-lens reading is
                      the same number real decoding would have produced),
                      the pure-stdlib threshold-sweep aggregation
                      (aggregate_thresholds, reusing bench/analysis.py's
                      bootstrap CI rather than reinventing significance
                      testing), and an offline (config.json-only, no
                      weights read) FLOPs/bandwidth overhead estimator.
  - run_sweep.py  -- the CLI. `--self-test`: no model, no GPU, mock
                      per-layer logit/entropy streams with hand- and
                      code-verified expected outcomes (see its own
                      docstring for the full list of cases). Real path:
                      GPU-gated (reuses bench/layer_skip/common.py's
                      wait_for_gpu_clear/GPU_POLL_PATTERN verbatim, per
                      this task's own instruction), loads trailbrake's real
                      model (bench/layer_skip/common.py's load_model,
                      also reused verbatim, skip_layers always empty --
                      this package never touches that mechanism), captures
                      per-document per-candidate-layer data ONCE
                      (checkpointed per document), then sweeps
                      `--thresholds` against that single cached capture at
                      near-zero additional cost (no model, no GPU needed
                      to re-sweep more thresholds later).

Sources (fetched 2026-07-19/20, past this session's knowledge cutoff --
verify independently if precision matters beyond this falsifier's needs):
  - https://arxiv.org/abs/2606.21906 and https://arxiv.org/html/2606.21906
  - https://huggingface.co/papers/2606.21906
  - https://github.com/QwenLM/Confident-Decoding (reference vLLM overlay;
    confirms the same backward-search-over-a-candidate-window structure,
    "trough_utils.py")
"""

from __future__ import annotations
