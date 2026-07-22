"""PyTorch-side teacher-forced forward-pass runner: plain HF checkpoints
(``--kind hf``, the fp16/bf16 reference) or SINQ-quantized checkpoints
(``--kind sinq``, via ``sinq.patch_model.AutoSINQHFModel``).

Same solo/paired contract as mlx_forward.py (see that module's docstring);
run under a venv with torch + transformers (+ sinq, for --kind sinq) -- NOT
trailbrake's own .venv, which has neither. This repo's .venv
deliberately doesn't carry torch (trailbrake is pure-MLX, see its
README's opening line), so this script is designed to be run from any
separate venv you point at it; it imports nothing from mlx_engine.

KNOWN BUG, load-bearing for --kind sinq (see this package's __init__.py
docstring for the full trace): SINQ's own ``Quantizer.dequantize``
(sinq/quantizer.py:243) defaults ``compute_dtype`` to ``torch.float16``
whenever a checkpoint's meta dict omits one, regardless of what dtype the
caller actually loaded the model with -- this produces a dtype mismatch
against bfloat16-stored scale/zero tensors. This script refuses
``--dtype float16`` for ``--kind sinq`` outright rather than let that bug
silently corrupt a quality number; use ``--dtype bfloat16`` (the working
configuration on both CPU and MPS).

Run:

    python -m bench.sinq_eval.torch_forward solo \\
        --model Qwen/Qwen3-0.6B --kind hf --dtype bfloat16 --device mps \\
        --label pytorch_fp16_0.6b --corpus bench/sinq_eval/corpus/fp16_control_doc.json \\
        --out bench/sinq_eval/results/pytorch_fp16_0.6b_solo.jsonl

    python -m bench.sinq_eval.torch_forward paired \\
        --model huawei-csl/Qwen3-32B-3bit-SINQ --kind sinq --label sinq_int3 \\
        --reference Qwen/Qwen3-32B --reference-kind hf --reference-label pytorch_fp16_32b \\
        --dtype bfloat16 --device mps \\
        --corpus bench/sinq_eval/corpus/pinned_mixed_corpus.json \\
        --out bench/sinq_eval/results/sinq_int3_vs_fp16_32b.jsonl

Note: this module must be run with PYTHONPATH including the trailbrake
repo root so ``bench.sinq_eval.common`` resolves (e.g. invoke as
``PYTHONPATH=/path/to/trailbrake <venv>/bin/python -m bench.sinq_eval.torch_forward ...``
from that root), matching mlx_forward.py's own ``-m`` invocation convention.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from bench.sinq_eval.common import summarize_kl

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _load_model(model_path: str, kind: str, device: str, dtype_name: str):
    dtype = _DTYPES[dtype_name]
    if kind == "sinq" and dtype_name == "float16":
        raise SystemExit(
            "Refusing --kind sinq --dtype float16: known dequantize dtype bug "
            "(sinq/quantizer.py Quantizer.dequantize defaults compute_dtype to "
            "torch.float16 regardless of load dtype, mismatching bfloat16-stored "
            "scale/zero tensors -- see this package's __init__.py docstring). "
            "Use --dtype bfloat16."
        )
    if kind == "sinq":
        from sinq.patch_model import AutoSINQHFModel

        model = AutoSINQHFModel.from_quantized_safetensors(
            model_path, device=device, compute_dtype=dtype
        )
    elif kind == "hf":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    model.eval()
    return model


def _sync(device: str) -> None:
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _forward_logp(model, token_ids: list[int], device: str):
    ids = torch.tensor([token_ids[:-1]], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(ids).logits[0].float()
    _sync(device)
    logp = torch.log_softmax(logits, dim=-1)
    argmax_ids = logits.argmax(dim=-1)
    return logp, argmax_ids


def run_solo(model, label: str, documents: list[dict], device: str) -> list[dict]:
    rows = []
    for doc in documents:
        token_ids = doc["token_ids"]
        targets = torch.tensor(token_ids[1:], dtype=torch.long, device=device)
        with torch.inference_mode():
            logp, argmax_ids = _forward_logp(model, token_ids, device)
            tgt_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        per_token_nll = (-tgt_logp).tolist()
        argmax_list = argmax_ids.tolist()
        del logp
        rows.append({
            "doc_id": doc["doc_id"],
            "domain": doc.get("domain"),
            "framework": "pytorch",
            "label": label,
            "n_positions": len(per_token_nll),
            "sum_nll": sum(per_token_nll),
            "per_token_nll": per_token_nll,
            "argmax_ids": argmax_list,
        })
        print(f"  [{label}] {doc['doc_id']}: n={len(per_token_nll)} "
              f"mean_nll={sum(per_token_nll)/max(len(per_token_nll),1):.4f}", file=sys.stderr)
    return rows


def run_paired(
    quant_model, quant_label: str, ref_model, ref_label: str, documents: list[dict], device: str,
) -> list[dict]:
    rows = []
    for doc in documents:
        token_ids = doc["token_ids"]
        targets = torch.tensor(token_ids[1:], dtype=torch.long, device=device)
        with torch.inference_mode():
            logp_ref, argmax_ref = _forward_logp(ref_model, token_ids, device)
            logp_quant, argmax_quant = _forward_logp(quant_model, token_ids, device)

            tgt_logp_ref = logp_ref.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            tgt_logp_quant = logp_quant.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            p_ref = logp_ref.exp()
            kl_chunk = (p_ref * (logp_ref - logp_quant)).sum(dim=-1)
            agree_chunk = (argmax_ref == argmax_quant).float()

        nll_ref = (-tgt_logp_ref).tolist()
        nll_quant = (-tgt_logp_quant).tolist()
        kl_values = kl_chunk.tolist()
        n = len(nll_ref)
        agree = float(agree_chunk.sum().item())

        del logp_ref, logp_quant, p_ref, kl_chunk, agree_chunk

        rows.append({
            "doc_id": doc["doc_id"],
            "domain": doc.get("domain"),
            "framework": "pytorch",
            "quant_label": quant_label,
            "reference_label": ref_label,
            "n_positions": n,
            "sum_nll_quant": sum(nll_quant),
            "sum_nll_reference": sum(nll_ref),
            "delta_nll": (sum(nll_quant) - sum(nll_ref)) / n,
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
    p_solo.add_argument("--model", required=True)
    p_solo.add_argument("--kind", choices=["hf", "sinq"], default="hf")
    p_solo.add_argument("--label", required=True)
    p_solo.add_argument("--device", default="mps")
    p_solo.add_argument("--dtype", choices=list(_DTYPES), default="bfloat16")
    p_solo.add_argument("--corpus", type=Path, required=True)
    p_solo.add_argument("--out", type=Path, required=True)
    p_solo.add_argument("--max-docs", type=int, default=None)

    p_paired = sub.add_parser("paired")
    p_paired.add_argument("--model", required=True)
    p_paired.add_argument("--kind", choices=["hf", "sinq"], default="sinq")
    p_paired.add_argument("--label", required=True)
    p_paired.add_argument("--reference", required=True)
    p_paired.add_argument("--reference-kind", choices=["hf", "sinq"], default="hf")
    p_paired.add_argument("--reference-label", required=True)
    p_paired.add_argument("--device", default="mps")
    p_paired.add_argument("--dtype", choices=list(_DTYPES), default="bfloat16")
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
        model = _load_model(args.model, args.kind, args.device, args.dtype)
        rows = run_solo(model, args.label, documents, args.device)
    else:
        ref_model = _load_model(args.reference, args.reference_kind, args.device, args.dtype)
        quant_model = _load_model(args.model, args.kind, args.device, args.dtype)
        rows = run_paired(
            quant_model, args.label, ref_model, args.reference_label, documents, args.device,
        )
    elapsed = time.time() - started

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows to {args.out} in {elapsed:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
