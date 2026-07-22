"""STEP 3 -- THE HELD, GPU-GATED PAIRED ΔNLL SWEEP. Do not run this while the
concurrent #3026 GPU-timing benchmark owns the GPU: it would both slow this
sweep down for no reason and, more importantly, contaminate #3026's timing
measurements with concurrent GPU contention. This script enforces that gate
itself (see poll_gpu_clear below) rather than relying on whoever invokes it
to remember -- refuses to run unless the gate is clear or ``--force`` is
passed after a human has confirmed it's safe.

Methodology (the external reviewer's brief): paired ΔNLL = quantized - own-framework-fp16,
computed independently for both arms, then compared document-by-document with
a bootstrap CI over the *difference of deltas* (bootstrap_raw.py) --
"broad document-level wins", not a single-sample number.

Resource-scoped design (read before assuming this is bit-for-bit the external reviewer's
literal spec -- this section reflects a real mid-run correction, not the
original plan): the external reviewer's brief wants MLX-fp16-Qwen3-32B as the int4 arm's own-
framework reference too. mlx-community/Qwen3-32B-bf16 (65.5GB) does exist and
COULD be fetched for that -- this script deliberately does not, to avoid
pushing a disk already at ~94% capacity (shared with other concurrent
workstreams on this machine) to ~97%. Instead both arms share ONE fp16
reference (Qwen/Qwen3-32B, PyTorch-native bf16, already fetched as this
script's own precondition):

    delta_sinq(doc) = NLL_pytorch(SINQ int3, doc)  - NLL_pytorch(fp16, doc)   [same framework]
    delta_int4(doc) = NLL_mlx(int4, doc)           - NLL_pytorch(fp16, doc)   [cross-framework]

First attempt at this loaded SINQ int3 (~16GB) AND the fp16 reference (~65GB)
into ONE torch process (torch_forward.py's ``paired`` mode) so per-token KL
could be computed in-process. Measured result: severe MPS/memory contention --
SINQ's own dequant throughput dropped from ~90 it/s (solo, see the smoke-test
timing in this module's development log) to ~2-4 it/s with both models
resident (system pages-free fell to ~255MB out of 128GB+ unified memory).
Killed mid-run and switched to what's actually below: THREE independent solo
passes (MLX int4, SINQ int3, PyTorch fp16 reference), each loading exactly one
model, none contending with another -- and each arm's ΔNLL computed
afterward from the two relevant solo dumps' per-document NLL sums. This is
slower per-token than a true in-process KL pass would have been (extra
whole-corpus forward pass for the shared reference) but is now symmetric
across both arms (neither gets exact KL; both get a per-token ΔNLL computed
at matching positions) and, critically, actually completes in tractable time.
The tail-quality diagnostic this produces is per-token ΔNLL percentiles
(mean/p50/p95/p99/max of quantized-minus-reference NLL at each token), not
literal KL divergence -- reported as such, not oversold as KL.

Usage:

    .venv/bin/python -m bench.sinq_eval.run_heavy_sweep \\
        --torch-python /path/to/torch-venv/bin/python
    # add --force only after manually confirming #3026 is done; add
    # --poll-timeout-seconds N to have this script itself wait up to N
    # seconds (polling every --poll-interval-seconds) for the GPU to clear.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from bench.sinq_eval.bootstrap_raw import (  # noqa: E402
    DocumentDelta,
    bootstrap_raw_ci,
    verdict_from_bootstrap,
)
from bench.sinq_eval.common import CORPUS_DIR, RESULTS_DIR, require_canonical_tokenizer  # noqa: E402

GPU_POLL_PATTERN = "mlx-quant-sdpa|3026|attention.*bench"

MLX_INT4_32B = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/"
    "snapshots/bcaaf7f538adf166c1080a2befdb4f6019f66639"
).expanduser()
SINQ_INT3_32B = Path(
    "~/.cache/huggingface/hub/models--huawei-csl--Qwen3-32B-3bit-SINQ/"
    "snapshots/f3294602109470dd80ea09a52ddfbd8178d69a5e"
).expanduser()
PYTORCH_FP16_32B = "Qwen/Qwen3-32B"  # resolved via the standard HF cache by transformers
PYTORCH_FP16_32B_MIN_BYTES = 60_000_000_000  # sanity floor; real repo is 65.5GB


def poll_gpu_clear() -> str | None:
    """Returns None if clear, else the matching process line (truthy ->
    caller must not proceed). Exactly the pattern named in the design brief."""
    result = subprocess.run(
        ["pgrep", "-fl", GPU_POLL_PATTERN], capture_output=True, text=True
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    return None


def wait_for_gpu_clear(timeout_seconds: int, interval_seconds: int) -> bool:
    deadline = time.time() + timeout_seconds
    while True:
        hit = poll_gpu_clear()
        if hit is None:
            return True
        print(f"  GPU busy (matched: {hit.splitlines()[0]!r}), waiting...", file=sys.stderr)
        if time.time() >= deadline:
            return False
        time.sleep(interval_seconds)


def _check_reference_ready() -> None:
    import glob

    candidates = glob.glob(
        os.path.expanduser(
            "~/.cache/huggingface/hub/models--Qwen--Qwen3-32B/snapshots/*/model.safetensors.index.json"
        )
    )
    if not candidates:
        raise SystemExit(
            "Qwen/Qwen3-32B (PyTorch bf16 reference) not found in the HF cache yet -- "
            "the background download (kicked off at the start of this task) may still "
            "be running. Check: du -sh ~/.cache/huggingface/hub/models--Qwen--Qwen3-32B"
        )
    snapshot_dir = Path(candidates[0]).parent
    total = sum(f.stat().st_size for f in snapshot_dir.glob("*.safetensors"))
    if total < PYTORCH_FP16_32B_MIN_BYTES:
        raise SystemExit(
            f"Qwen/Qwen3-32B snapshot at {snapshot_dir} looks incomplete "
            f"({total/1e9:.1f}GB, expected ~65.5GB) -- download still in progress."
        )


def run_mlx_int4_solo(corpus_path: Path, out_path: Path, max_docs: int | None) -> None:
    from bench.sinq_eval.mlx_forward import run_solo

    documents = json.loads(corpus_path.read_text())["documents"]
    if max_docs:
        documents = documents[:max_docs]
    rows = run_solo(MLX_INT4_32B, "mlx_int4_32b", documents)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def run_torch_solo(
    torch_python: str, model: str, kind: str, label: str,
    corpus_path: Path, out_path: Path, max_docs: int | None,
) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        torch_python, "-m", "bench.sinq_eval.torch_forward", "solo",
        "--model", model, "--kind", kind, "--label", label,
        "--device", "mps", "--dtype", "bfloat16",
        "--corpus", str(corpus_path), "--out", str(out_path),
    ]
    if max_docs:
        cmd += ["--max-docs", str(max_docs)]
    print(f"+ {' '.join(cmd)}", file=sys.stderr)
    result = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    if result.returncode != 0:
        raise RuntimeError(f"torch_forward solo subprocess failed (exit {result.returncode})")


def _per_token_deltas(quant_row: dict, ref_row: dict) -> list[float]:
    q, r = quant_row["per_token_nll"], ref_row["per_token_nll"]
    if len(q) != len(r):
        raise RuntimeError(f"position mismatch for {quant_row['doc_id']}: {len(q)} vs {len(r)}")
    return [a - b for a, b in zip(q, r)]


def combine(
    mlx_int4_rows: list[dict], sinq_rows: list[dict], reference_rows: list[dict],
) -> tuple[list[DocumentDelta], dict]:
    """Three independent solo dumps over the SAME corpus (same doc_ids, same
    pinned token ids per doc) -> per-document ΔNLL for both arms against the
    one shared PyTorch fp16 reference, plus pooled per-token ΔNLL tail
    percentiles as the (honestly-labeled, NOT literal KL) tail-quality
    diagnostic -- see module docstring for why this replaced in-process KL."""
    from bench.sinq_eval.common import summarize_kl

    ref_by_doc = {r["doc_id"]: r for r in reference_rows}
    sinq_by_doc = {r["doc_id"]: r for r in sinq_rows}

    deltas: list[DocumentDelta] = []
    int4_token_deltas: list[float] = []
    sinq_token_deltas: list[float] = []
    skipped: list[str] = []

    for mlx_row in mlx_int4_rows:
        doc_id = mlx_row["doc_id"]
        ref_row = ref_by_doc.get(doc_id)
        sinq_row = sinq_by_doc.get(doc_id)
        if ref_row is None or sinq_row is None:
            skipped.append(doc_id)
            continue
        n = mlx_row["n_positions"]
        delta_int4 = (mlx_row["sum_nll"] - ref_row["sum_nll"]) / n
        delta_sinq = (sinq_row["sum_nll"] - ref_row["sum_nll"]) / sinq_row["n_positions"]
        deltas.append(DocumentDelta(
            doc_id=doc_id, domain=mlx_row.get("domain", "?"),
            delta_int4=delta_int4, delta_sinq=delta_sinq,
        ))
        int4_token_deltas.extend(_per_token_deltas(mlx_row, ref_row))
        sinq_token_deltas.extend(_per_token_deltas(sinq_row, ref_row))

    diagnostics = {
        "n_documents_matched": len(deltas),
        "n_documents_skipped": len(skipped),
        "skipped_doc_ids": skipped[:20],
        "tail_delta_nll_int4_vs_fp16_reference": summarize_kl(int4_token_deltas),
        "tail_delta_nll_sinq_vs_fp16_reference": summarize_kl(sinq_token_deltas),
        "tail_diagnostic_note": (
            "These are per-token (quantized NLL - reference NLL) percentiles, "
            "NOT KL divergence -- both arms are solo forward passes (no shared "
            "in-process logit pair), so exact KL isn't computable under this "
            "run's memory-contention-driven design (see module docstring). A "
            "large positive tail value means specific tokens where the "
            "quantized model is much more surprised than the fp16 reference -- "
            "the same failure mode tail-KL would have been watching for."
        ),
    }
    return deltas, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--torch-python", default=os.environ.get("SINQ_EVAL_TORCH_PYTHON"))
    parser.add_argument("--corpus", type=Path, default=CORPUS_DIR / "pinned_mixed_corpus.json")
    parser.add_argument("--max-docs", type=int, default=None, help="debug: cap documents processed")
    parser.add_argument("--force", action="store_true", help="skip the GPU-clear gate (confirm #3026 is done first)")
    parser.add_argument("--poll-timeout-seconds", type=int, default=0)
    parser.add_argument("--poll-interval-seconds", type=int, default=30)
    args = parser.parse_args()

    if not args.torch_python:
        raise SystemExit("No --torch-python given and SINQ_EVAL_TORCH_PYTHON unset.")

    if not args.force:
        if args.poll_timeout_seconds > 0:
            clear = wait_for_gpu_clear(args.poll_timeout_seconds, args.poll_interval_seconds)
        else:
            clear = poll_gpu_clear() is None
        if not clear:
            raise SystemExit(
                f"GPU-clear gate: BUSY (pgrep -fl {GPU_POLL_PATTERN!r} matched). "
                "Refusing to run the heavy sweep -- it would contaminate #3026's "
                "GPU-timing benchmark. Re-run once clear, or pass --force after "
                "manually confirming it's safe."
            )
    print("GPU-clear gate: CLEAR (or --force). Proceeding.", file=sys.stderr)

    require_canonical_tokenizer()
    _check_reference_ready()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mlx_out = RESULTS_DIR / "sweep_mlx_int4_solo.jsonl"
    sinq_out = RESULTS_DIR / "sweep_sinq_int3_solo.jsonl"
    reference_out = RESULTS_DIR / "sweep_pytorch_fp16_reference_solo.jsonl"

    t0 = time.time()
    print("[1/3] running MLX int4-32b solo pass over the pinned corpus...", file=sys.stderr)
    run_mlx_int4_solo(args.corpus, mlx_out, args.max_docs)
    print(f"  done in {time.time()-t0:.1f}s", file=sys.stderr)

    # Re-check the gate between each pass -- a long gap can open up between
    # the top-of-script check and here, and each remaining pass is long.
    if not args.force and poll_gpu_clear() is not None:
        raise SystemExit("GPU became busy after the MLX pass -- aborting before the torch passes.")

    t1 = time.time()
    print("[2/3] running PyTorch SINQ-int3-32b solo pass...", file=sys.stderr)
    run_torch_solo(
        args.torch_python, str(SINQ_INT3_32B), "sinq", "sinq_int3_32b",
        args.corpus, sinq_out, args.max_docs,
    )
    print(f"  done in {time.time()-t1:.1f}s", file=sys.stderr)

    if not args.force and poll_gpu_clear() is not None:
        raise SystemExit("GPU became busy after the SINQ pass -- aborting before the reference pass.")

    t2 = time.time()
    print("[3/3] running PyTorch fp16-32b reference solo pass (the big one: "
          "true bf16 weights, no dequant, but 65GB)...", file=sys.stderr)
    run_torch_solo(
        args.torch_python, PYTORCH_FP16_32B, "hf", "pytorch_fp16_32b",
        args.corpus, reference_out, args.max_docs,
    )
    print(f"  done in {time.time()-t2:.1f}s", file=sys.stderr)

    mlx_rows = [json.loads(line) for line in open(mlx_out)]
    sinq_rows = [json.loads(line) for line in open(sinq_out)]
    reference_rows = [json.loads(line) for line in open(reference_out)]
    deltas, diagnostics = combine(mlx_rows, sinq_rows, reference_rows)

    values = [d.sinq_advantage for d in deltas]
    boot = bootstrap_raw_ci(values)
    verdict = verdict_from_bootstrap(boot)

    per_domain: dict[str, list[float]] = {}
    for d in deltas:
        per_domain.setdefault(d.domain, []).append(d.sinq_advantage)
    per_domain_summary = {
        domain: {"n": len(vals), "win_fraction": sum(1 for v in vals if v > 0) / len(vals)}
        for domain, vals in per_domain.items()
    }

    report = {
        "verdict": verdict,
        "interpretation": {
            "SINQ_BETTER": "SINQ int3 reliably degrades LESS than MLX int4 (vs each one's own fp16) -- competitive/beats int4, document-bootstrap CI excludes zero in SINQ's favor.",
            "SINQ_WORSE": "SINQ int3 reliably degrades MORE than MLX int4 -- the overnight single-sample win was very likely an artifact.",
            "SINQ_COMPETITIVE": "CI straddles zero -- cannot statistically separate the two quantizers on this corpus.",
            "INCONCLUSIVE": "fewer than 2 matched documents.",
        }[verdict],
        "bootstrap": {
            "n_documents": boot.n, "median_nats_advantage_for_sinq": boot.median,
            "ci_low": boot.ci_low, "ci_high": boot.ci_high, "ci_level": boot.ci_level,
            "win_fraction": boot.win_fraction,
        },
        "per_domain": per_domain_summary,
        "diagnostics": diagnostics,
        "corpus": str(args.corpus),
    }

    report_path = RESULTS_DIR / "heavy_sweep_verdict.json"
    report_path.write_text(json.dumps(report, indent=2))
    print("\n" + "=" * 70)
    print(f"PAIRED ΔNLL SWEEP VERDICT: {verdict}")
    print("=" * 70)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
