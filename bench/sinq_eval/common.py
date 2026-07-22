"""Framework-agnostic helpers shared by the MLX-side and PyTorch-side runners.

Deliberately has no ``mlx`` or ``torch`` import -- both ``mlx_forward.py`` (runs
under trailbrake's own ``.venv``) and ``torch_forward.py`` (runs under a
separate torch+transformers+sinq venv, see ``TORCH_PYTHON`` resolution below)
import this module, and the two venvs do not share either heavy dependency.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SINQ_EVAL_DIR = Path(__file__).resolve().parent
CORPUS_DIR = SINQ_EVAL_DIR / "corpus"
RESULTS_DIR = SINQ_EVAL_DIR / "results"

# Canonical tokenizer -- byte-identical (sha256-verified, see run log) across
# every Qwen3 dense checkpoint used in this harness: mlx-community's 0.6B/32B
# 4bit and bf16 conversions, Qwen's own 0.6B/32B originals, and huawei-csl's
# SINQ int3 checkpoint. Pinning one canonical copy means every script in this
# package can tokenize once and pass raw integer ids to every model -- nobody
# re-tokenizes text per framework, which is the failure mode this harness
# exists to rule out.
CANONICAL_TOKENIZER_JSON = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit/"
    "snapshots/bcaaf7f538adf166c1080a2befdb4f6019f66639/tokenizer.json"
).expanduser()
CANONICAL_TOKENIZER_SHA256 = (
    "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_ids(token_ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(token_ids).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_canonical_tokenizer() -> Path:
    actual = sha256_file(CANONICAL_TOKENIZER_JSON)
    if actual != CANONICAL_TOKENIZER_SHA256:
        raise RuntimeError(
            "Canonical tokenizer.json changed on disk (sha256 "
            f"{actual} != pinned {CANONICAL_TOKENIZER_SHA256}); every pinned "
            "corpus/fixture token id in this package was tokenized against the "
            "pinned hash. Re-derive fixtures before trusting any comparison."
        )
    return CANONICAL_TOKENIZER_JSON


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile, no numpy dependency (matches bench/analysis.py's
    own no-numpy stdlib-only convention elsewhere in this repo)."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def summarize_kl(kl_values: list[float]) -> dict[str, float]:
    """Mean + tail percentiles. Task spec explicitly wants 'acceptable tail
    KL', not just a mean that could hide a handful of catastrophic tokens."""
    if not kl_values:
        return {"mean": float("nan"), "p50": float("nan"), "p95": float("nan"),
                "p99": float("nan"), "max": float("nan")}
    return {
        "mean": statistics.fmean(kl_values),
        "p50": percentile(kl_values, 50),
        "p95": percentile(kl_values, 95),
        "p99": percentile(kl_values, 99),
        "max": max(kl_values),
    }


def env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))
