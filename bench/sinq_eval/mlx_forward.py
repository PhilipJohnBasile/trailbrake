"""MLX-side teacher-forced forward-pass runner (trailbrake's own Qwen3
model code, the same implementation the shipping int4 comparison already
uses -- NOT mlx-lm, so there is exactly one MLX Qwen3 code path in this whole
harness).

Two modes:

  solo    one model, per-document per-token NLL + argmax ids. Used for the
          fp16 cross-framework control (run_fp16_control.py): a small pinned
          document run through this AND torch_forward.py's solo mode, then
          diffed by run_fp16_control.py itself.

  paired  two models loaded at once (a quantized checkpoint + its own-
          framework fp16 reference) so per-document KL(fp16 || quantized) can
          be computed exactly, in-process, without ever writing a full-vocab
          logit array to disk (would be ~0.9GB per document at this
          tokenizer's 151,936-token vocab -- fine for one document, not for a
          166-document corpus x multiple model pairs). Only the reduced
          per-document stats (NLL, argmax agreement, KL mean/p50/p95/p99/max)
          are written out. Mirrors bench/real_model_quality_validation.py's
          own run_quality_pass, generalized from "one model, two cache
          backends" to "two independently-loaded weight sets."

Run from the trailbrake repo root with its own .venv (has mlx +
this package's own src/mlx_engine as an editable install):

    .venv/bin/python -m bench.sinq_eval.mlx_forward solo \\
        --model ~/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-bf16/snapshots/<hash> \\
        --label mlx_fp16_0.6b --corpus bench/sinq_eval/corpus/fp16_control_doc.json \\
        --out bench/sinq_eval/results/mlx_fp16_0.6b_solo.jsonl

    .venv/bin/python -m bench.sinq_eval.mlx_forward paired \\
        --model ~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/snapshots/<hash> --label mlx_int4_32b \\
        --reference <path-to-mlx-fp16-32b> --reference-label mlx_fp16_32b \\
        --corpus bench/sinq_eval/corpus/pinned_mixed_corpus.json \\
        --out bench/sinq_eval/results/mlx_int4_vs_fp16_32b.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

from mlx_engine.config import ModelConfig
from mlx_engine.hardware import detect_hardware, require_supported_hardware
from mlx_engine.models import create_model
from mlx_engine.weights import load_mlx_weights

from bench.sinq_eval.common import summarize_kl


def _load_model(model_path: Path):
    require_supported_hardware(detect_hardware())
    model_config = ModelConfig.load(model_path)
    model = create_model(model_config)
    model.prepare_for_quantized_weights()
    load_mlx_weights(model, model_config.model_path)
    model.eval()
    mx.eval(model.parameters())
    return model, model_config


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


def _forward_logp(model, token_ids: list[int]) -> tuple[mx.array, list[int]]:
    """One independent teacher-forced forward pass over token_ids (no KV
    reuse across documents -- each document is scored in complete isolation,
    exactly as a document-level ΔNLL/KL comparison requires)."""
    from mlx_engine.attention_backends import FP16

    inputs = token_ids[:-1]
    total = len(inputs)
    cache = model.make_cache(max(total, 1), backend=FP16)
    for layer in cache:
        layer.reserve(total)
    tokens = mx.array([inputs], dtype=mx.int32)
    logits = model(tokens, cache)[0].astype(mx.float32)
    mx.eval(logits, *_cache_state(cache))
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    argmax_ids = mx.argmax(logits, axis=-1)
    mx.eval(logp, argmax_ids)
    mx.clear_cache()
    return logp, argmax_ids.tolist()


def run_solo(model_path: Path, label: str, documents: list[dict]) -> list[dict]:
    model, _ = _load_model(model_path)
    rows = []
    for doc in documents:
        token_ids = doc["token_ids"]
        targets = mx.array(token_ids[1:], dtype=mx.int32)
        logp, argmax_ids = _forward_logp(model, token_ids)
        tgt_logp = mx.take_along_axis(logp, targets[:, None], axis=-1)[:, 0]
        mx.eval(tgt_logp)
        per_token_nll = (-tgt_logp).tolist()
        del logp
        mx.clear_cache()
        rows.append({
            "doc_id": doc["doc_id"],
            "domain": doc.get("domain"),
            "framework": "mlx",
            "label": label,
            "n_positions": len(per_token_nll),
            "sum_nll": sum(per_token_nll),
            "per_token_nll": per_token_nll,
            "argmax_ids": argmax_ids,
        })
        print(f"  [{label}] {doc['doc_id']}: n={len(per_token_nll)} "
              f"mean_nll={sum(per_token_nll)/max(len(per_token_nll),1):.4f}", file=sys.stderr)
    return rows


def run_paired(
    quant_path: Path, quant_label: str, ref_path: Path, ref_label: str, documents: list[dict],
) -> list[dict]:
    quant_model, _ = _load_model(quant_path)
    ref_model, _ = _load_model(ref_path)
    rows = []
    for doc in documents:
        token_ids = doc["token_ids"]
        targets = mx.array(token_ids[1:], dtype=mx.int32)

        logp_ref, argmax_ref = _forward_logp(ref_model, token_ids)
        logp_quant, argmax_quant = _forward_logp(quant_model, token_ids)

        tgt_logp_ref = mx.take_along_axis(logp_ref, targets[:, None], axis=-1)[:, 0]
        tgt_logp_quant = mx.take_along_axis(logp_quant, targets[:, None], axis=-1)[:, 0]
        p_ref = mx.exp(logp_ref)
        kl_chunk = mx.sum(p_ref * (logp_ref - logp_quant), axis=-1)
        agree_chunk = (mx.array(argmax_ref) == mx.array(argmax_quant)).astype(mx.float32)
        mx.eval(tgt_logp_ref, tgt_logp_quant, kl_chunk, agree_chunk)

        nll_ref = (-tgt_logp_ref).tolist()
        nll_quant = (-tgt_logp_quant).tolist()
        kl_values = kl_chunk.tolist()
        n = len(nll_ref)
        agree = float(mx.sum(agree_chunk).item())

        del logp_ref, logp_quant, p_ref, kl_chunk, agree_chunk
        mx.clear_cache()

        rows.append({
            "doc_id": doc["doc_id"],
            "domain": doc.get("domain"),
            "framework": "mlx",
            "quant_label": quant_label,
            "reference_label": ref_label,
            "n_positions": n,
            "sum_nll_quant": sum(nll_quant),
            "sum_nll_reference": sum(nll_ref),
            "delta_nll": (sum(nll_quant) - sum(nll_ref)) / n,  # per-token, own-framework
            "argmax_agreement_rate": agree / n,
            "kl_quant_vs_reference": summarize_kl(kl_values),
        })
        print(f"  [{quant_label} vs {ref_label}] {doc['doc_id']}: n={n} "
              f"delta_nll/tok={rows[-1]['delta_nll']:.5f} "
              f"agree={rows[-1]['argmax_agreement_rate']:.4f}", file=sys.stderr)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_solo = sub.add_parser("solo")
    p_solo.add_argument("--model", type=Path, required=True)
    p_solo.add_argument("--label", type=str, required=True)
    p_solo.add_argument("--corpus", type=Path, required=True)
    p_solo.add_argument("--out", type=Path, required=True)
    p_solo.add_argument("--max-docs", type=int, default=None)

    p_paired = sub.add_parser("paired")
    p_paired.add_argument("--model", type=Path, required=True)
    p_paired.add_argument("--label", type=str, required=True)
    p_paired.add_argument("--reference", type=Path, required=True)
    p_paired.add_argument("--reference-label", type=str, required=True)
    p_paired.add_argument("--corpus", type=Path, required=True)
    p_paired.add_argument("--out", type=Path, required=True)
    p_paired.add_argument("--max-docs", type=int, default=None)

    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text())
    documents = corpus["documents"]
    if args.max_docs:
        documents = documents[: args.max_docs]

    started = time.time()
    if args.mode == "solo":
        rows = run_solo(args.model.expanduser(), args.label, documents)
    else:
        rows = run_paired(
            args.model.expanduser(), args.label,
            args.reference.expanduser(), args.reference_label,
            documents,
        )
    elapsed = time.time() - started

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows to {args.out} in {elapsed:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
