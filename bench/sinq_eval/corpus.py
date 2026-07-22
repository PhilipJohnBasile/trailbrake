"""Pin a mixed-domain corpus for the paired SINQ-int3-vs-MLX-int4 ΔNLL sweep.

Deliberately NOT ``bench/prompt_gen.py``'s fixtures: those tile one fixed seed
paragraph to hit an exact token count, which is the right design for Division
A's throughput ladder (content is a controlled variable, not the thing under
test) but the wrong one here -- self-repeating text lets a model predict later
tokens from an in-context copy of earlier ones, which artificially deflates
(or, for a model that handles repetition worse, inflates) perplexity relative
to genuinely novel continuations, a pitfall external review called out by name.

Every document here is real, independently-authored text pulled from sources
already cached locally (no network fetch; ``HF_HUB_OFFLINE=1`` is set below to
make that a hard guarantee, not a hope) spanning four domains:

  - code       mbpp (google-research-datasets/mbpp): problem + reference solution
  - qa         gsm8k (openai/gsm8k): grade-school math word problem + worked answer
  - prose      this repo's own README.md + docs/ARCHITECTURE.md
  - technical  this repo's own the frontier design notes (dense ML-systems writing)

Tokenized ONCE with the canonical Qwen3 tokenizer (see common.py) and frozen to
disk with sha256-pinned token ids -- the frozen JSON, not this generator, is
the fairness/reproducibility artifact (same convention as prompt_gen.py).

Usage (from trailbrake repo root, needs `tokenizers` + `pandas`; the
scratchpad sinq-venv has both, or install into any venv):

    python -m bench.sinq_eval.corpus --tokens-per-domain 8000 \\
        --out bench/sinq_eval/corpus/pinned_mixed_corpus.json
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from tokenizers import Tokenizer  # noqa: E402

from bench.sinq_eval.common import (  # noqa: E402
    CANONICAL_TOKENIZER_SHA256,
    REPO_ROOT,
    require_canonical_tokenizer,
    sha256_ids,
    sha256_text,
)

MIN_DOC_TOKENS = 24
MAX_DOC_TOKENS = 1536

MBPP_PARQUET = Path(
    "~/.cache/huggingface/hub/datasets--google-research-datasets--mbpp/"
    "snapshots/4bb6404fdc6cacfda99d4ac4205087b89d32030c/full/train-00000-of-00001.parquet"
).expanduser()
GSM8K_PARQUET = Path(
    "~/.cache/huggingface/hub/datasets--openai--gsm8k/"
    "snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet"
).expanduser()
PROSE_FILES = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "ARCHITECTURE.md",
    REPO_ROOT / "docs" / "COMPETITIVE_VALIDATION.md",
]
# The technical-domain corpus sources were internal design docs not shipped in
# this public release, so the original pinned corpus is not publicly regenerable.
# Provide your own technical-domain files here (same schema) to rebuild it.
TECHNICAL_FILES: list = []


def _make_doc(tok: Tokenizer, doc_id: str, domain: str, source: str, text: str) -> dict | None:
    ids = tok.encode(text).ids
    if len(ids) < MIN_DOC_TOKENS:
        return None
    if len(ids) > MAX_DOC_TOKENS:
        ids = ids[:MAX_DOC_TOKENS]
        text = tok.decode(ids)
    return {
        "doc_id": doc_id,
        "domain": domain,
        "source": source,
        "n_tokens": len(ids),
        "token_ids": ids,
        "decoded_text": text,
        "token_ids_sha256": sha256_ids(ids),
        "decoded_text_sha256": sha256_text(text),
    }


def _code_docs(tok: Tokenizer, token_budget: int) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(MBPP_PARQUET)
    docs, total = [], 0
    for i, row in df.iterrows():
        if total >= token_budget:
            break
        text = f"Problem: {row['text']}\n\n```python\n{row['code']}\n```"
        doc = _make_doc(tok, f"code-mbpp-{row['task_id']}", "code", "google-research-datasets/mbpp:train", text)
        if doc:
            docs.append(doc)
            total += doc["n_tokens"]
    return docs


def _qa_docs(tok: Tokenizer, token_budget: int) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(GSM8K_PARQUET)
    docs, total = [], 0
    for i, row in df.iterrows():
        if total >= token_budget:
            break
        text = f"Question: {row['question']}\nAnswer: {row['answer']}"
        doc = _make_doc(tok, f"qa-gsm8k-{i:05d}", "qa", "openai/gsm8k:train", text)
        if doc:
            docs.append(doc)
            total += doc["n_tokens"]
    return docs


def _chunk_markdown(tok: Tokenizer, text: str, target_tokens: int) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for p in paragraphs:
        n = len(tok.encode(p).ids)
        if buf and buf_tokens + n > target_tokens:
            chunks.append("\n\n".join(buf))
            buf, buf_tokens = [], 0
        buf.append(p)
        buf_tokens += n
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _file_docs(tok: Tokenizer, files: list[Path], domain: str, token_budget: int, id_prefix: str) -> list[dict]:
    docs, total = [], 0
    for f in files:
        if total >= token_budget:
            break
        raw = f.read_text(encoding="utf-8")
        for j, chunk in enumerate(_chunk_markdown(tok, raw, target_tokens=900)):
            if total >= token_budget:
                break
            doc = _make_doc(tok, f"{id_prefix}-{f.stem}-{j:03d}", domain, str(f.relative_to(REPO_ROOT)), chunk)
            if doc:
                docs.append(doc)
                total += doc["n_tokens"]
    return docs


def build_corpus(tokens_per_domain: int) -> dict:
    tokenizer_path = require_canonical_tokenizer()
    tok = Tokenizer.from_file(str(tokenizer_path))

    documents = []
    documents += _code_docs(tok, tokens_per_domain)
    documents += _qa_docs(tok, tokens_per_domain)
    documents += _file_docs(tok, PROSE_FILES, "prose", tokens_per_domain, "prose")
    documents += _file_docs(tok, TECHNICAL_FILES, "technical", tokens_per_domain, "technical")

    per_domain = {}
    for d in documents:
        per_domain.setdefault(d["domain"], {"n_docs": 0, "n_tokens": 0})
        per_domain[d["domain"]]["n_docs"] += 1
        per_domain[d["domain"]]["n_tokens"] += d["n_tokens"]

    return {
        "generator": "bench/sinq_eval/corpus.py",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer_sha256": CANONICAL_TOKENIZER_SHA256,
        "tokens_per_domain_target": tokens_per_domain,
        "min_doc_tokens": MIN_DOC_TOKENS,
        "max_doc_tokens": MAX_DOC_TOKENS,
        "n_documents": len(documents),
        "total_tokens": sum(d["n_tokens"] for d in documents),
        "per_domain": per_domain,
        "note": (
            "Real, independently-authored text across 4 domains (code/qa/prose/"
            "technical), NOT repeating-seed-paragraph fixtures -- see module "
            "docstring. Each document gets its own independent teacher-forced "
            "forward pass (no cross-document attention bleed); document-level "
            "ΔNLL is the unit the paired bootstrap (bootstrap_raw.py) resamples."
        ),
        "documents": documents,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens-per-domain", type=int, default=8000)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "corpus" / "pinned_mixed_corpus.json",
    )
    args = parser.parse_args()

    corpus = build_corpus(args.tokens_per_domain)

    import json

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(corpus, indent=2))
    print(f"wrote {args.out}")
    print(f"n_documents={corpus['n_documents']} total_tokens={corpus['total_tokens']}")
    for domain, stats in corpus["per_domain"].items():
        print(f"  {domain:10s} n_docs={stats['n_docs']:3d} n_tokens={stats['n_tokens']}")


if __name__ == "__main__":
    main()
