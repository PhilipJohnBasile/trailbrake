"""Deterministic, committed prompt fixtures for campaign 1.

Fairness control (registration doc, "Fairness controls"): every contender must
see byte-identical prompt content per context cell. Rather than trust each
runtime's tokenizer to agree at request time, this module tokenizes a fixed
seed passage ONCE with the shared checkpoint's tokenizer (Qwen3-0.6B-4bit and
Qwen3-32B-4bit ship byte-identical tokenizer.json files -- verified by sha256
before this module was written) and freezes the resulting token ids to disk
under bench/prompts/. The committed files, not this generator, are the
fairness artifact; re-running this script must reproduce them exactly
(no randomness, no network access).

Each fixture is tiled from a fixed engineering-flavored seed paragraph so the
content is realistic prose rather than degenerate repetition, then sliced to
an exact token count. Token counts are prompt-only; the 256 generated tokens
are added on top by the runner and checked against each checkpoint's
max_position_embeddings before a cell is attempted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

# Any Qwen3 MLX checkpoint's tokenizer.json works here -- the 0.6B snapshot is
# smallest/fastest to load and is byte-identical (sha256) to the 32B snapshot's
# tokenizer.json, confirmed at build time. See the campaign notes.
_DEFAULT_TOKENIZER_SOURCE = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/"
    "snapshots/73e3e38d981303bc594367cd910ea6eb48349da8/tokenizer.json"
).expanduser()

# Fixed seed passage. Content is arbitrary; what matters is that it is FIXED
# (never regenerated from randomness) and long enough to tile up to 64K tokens
# without needing to repeat the same sentence more than a few dozen times.
_SEED_PARAGRAPH = """\
Benchmarking an inference engine honestly means holding everything constant \
except the one variable under test. A paired ladder fixes the checkpoint, the \
tokenizer, the sampler, and the prompt, then varies only which runtime answers \
the request. Cold time-to-first-token starts a fresh server process and times \
the very first request against it, so process launch and weight loading are \
part of the number rather than hidden behind a warmup. Cached time-to-first- \
token instead repeats an identical prompt against a server that is already \
warm, and only counts as a genuine cache hit when the runtime's own counters \
or logs confirm that the prefix was reused rather than recomputed. Decode \
throughput is measured over a fixed number of generated tokens with greedy \
sampling so the token sequence is reproducible across repeated runs on the \
same runtime and comparable, token id for token id, across different \
runtimes. Peak memory is reported both as the runtime's own active or peak \
unified-memory counter, when the runtime exposes one, and as the change in \
resident set size measured from outside the process, since not every server \
surfaces an internal memory gauge. None of these numbers mean much on their \
own; what matters is the paired delta between two runtimes measured under \
identical conditions, repeated enough times that a bootstrap confidence \
interval on that delta excludes zero before anyone calls the result a win. \
A runtime that cannot serve a given context length, or cannot be coaxed into \
emitting an exact token count, should be recorded as skipped with the precise \
reason, never quietly worked around, because a benchmark that hides its own \
failure modes is not a benchmark that anyone should trust the wins from \
either. Randomizing which runtime goes first, second, third, or fourth in \
each block guards against thermal drift or memory fragmentation silently \
favoring whichever contender happens to run earliest in a long session, and \
recording the thermal state and power source before each block turns that \
guard into an auditable fact instead of an assumption.
"""

# Registered ladder labels -> target PROMPT token counts (registration doc:
# "contexts {0.5K, 4K, 16K, 64K}"). 64K (65536) intentionally exceeds this
# checkpoint family's native max_position_embeddings (40960); the runner
# detects that and records a uniform, checkpoint-level SKIP for every
# contender at that cell rather than silently substituting a smaller number.
CONTEXT_LADDER: dict[str, int] = {
    "0.5K": 512,
    "4K": 4096,
    "16K": 16384,
    "64K": 65536,
}


@dataclass(frozen=True, slots=True)
class PromptFixture:
    label: str
    target_tokens: int
    token_ids: tuple[int, ...]
    decoded_text: str
    token_ids_sha256: str
    decoded_text_sha256: str
    tokenizer_sha256: str
    seed_paragraph_sha256: str

    def to_json(self) -> dict:
        return {
            "label": self.label,
            "target_tokens": self.target_tokens,
            "actual_tokens": len(self.token_ids),
            "token_ids": list(self.token_ids),
            "decoded_text": self.decoded_text,
            "token_ids_sha256": self.token_ids_sha256,
            "decoded_text_sha256": self.decoded_text_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "seed_paragraph_sha256": self.seed_paragraph_sha256,
            "generator": "bench/prompt_gen.py",
        }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sha256_token_ids(token_ids: Iterable[int]) -> str:
    canonical = json.dumps(list(token_ids), separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(canonical)


def _tile_to_token_count(tokenizer, target_tokens: int) -> list[int]:
    """Tile the seed paragraph until it encodes to >= target_tokens, then slice."""
    ids: list[int] = []
    # Encode the paragraph once and reuse its ids for tiling; re-encoding the
    # concatenation from scratch each iteration (rather than concatenating
    # already-encoded id lists) keeps subword merges honest across the
    # paragraph boundary instead of assuming the boundary never merges.
    paragraph_ids = tokenizer.encode(_SEED_PARAGRAPH).ids
    if not paragraph_ids:
        raise ValueError("Seed paragraph encoded to zero tokens")
    text = _SEED_PARAGRAPH
    while len(ids) < target_tokens:
        text = text + _SEED_PARAGRAPH
        ids = tokenizer.encode(text).ids
    return ids[:target_tokens]


def generate_fixture(tokenizer, label: str, target_tokens: int, tokenizer_source: Path) -> PromptFixture:
    token_ids = _tile_to_token_count(tokenizer, target_tokens)
    if len(token_ids) != target_tokens:
        raise ValueError(
            f"{label}: expected exactly {target_tokens} tokens, got {len(token_ids)}"
        )
    decoded_text = tokenizer.decode(token_ids, skip_special_tokens=False)
    return PromptFixture(
        label=label,
        target_tokens=target_tokens,
        token_ids=tuple(token_ids),
        decoded_text=decoded_text,
        token_ids_sha256=_sha256_token_ids(token_ids),
        decoded_text_sha256=_sha256_bytes(decoded_text.encode("utf-8")),
        tokenizer_sha256=_sha256_file(tokenizer_source),
        seed_paragraph_sha256=_sha256_bytes(_SEED_PARAGRAPH.encode("utf-8")),
    )


def write_all(tokenizer_source: Path = _DEFAULT_TOKENIZER_SOURCE, out_dir: Path = _PROMPTS_DIR) -> dict:
    from tokenizers import Tokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_source))
    manifest = {
        "tokenizer_source": str(tokenizer_source),
        "tokenizer_sha256": _sha256_file(tokenizer_source),
        "seed_paragraph_sha256": _sha256_bytes(_SEED_PARAGRAPH.encode("utf-8")),
        "fixtures": {},
    }
    for label, target_tokens in CONTEXT_LADDER.items():
        fixture = generate_fixture(tokenizer, label, target_tokens, tokenizer_source)
        file_name = f"ctx_{target_tokens:06d}.json"
        (out_dir / file_name).write_text(
            json.dumps(fixture.to_json(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        manifest["fixtures"][label] = {
            "file": file_name,
            "target_tokens": target_tokens,
            "token_ids_sha256": fixture.token_ids_sha256,
            "decoded_text_sha256": fixture.decoded_text_sha256,
        }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def load_fixture(label: str, prompts_dir: Path = _PROMPTS_DIR) -> PromptFixture:
    manifest = json.loads((prompts_dir / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["fixtures"][label]
    payload = json.loads((prompts_dir / entry["file"]).read_text(encoding="utf-8"))
    fixture = PromptFixture(
        label=payload["label"],
        target_tokens=payload["target_tokens"],
        token_ids=tuple(payload["token_ids"]),
        decoded_text=payload["decoded_text"],
        token_ids_sha256=payload["token_ids_sha256"],
        decoded_text_sha256=payload["decoded_text_sha256"],
        tokenizer_sha256=payload["tokenizer_sha256"],
        seed_paragraph_sha256=payload["seed_paragraph_sha256"],
    )
    # Re-verify on every load: a committed fixture that was hand-edited or bit-rotted
    # must fail loudly rather than silently feed a drifted prompt into the campaign.
    if _sha256_token_ids(fixture.token_ids) != fixture.token_ids_sha256:
        raise ValueError(f"{label}: token_ids_sha256 mismatch against committed file")
    if _sha256_bytes(fixture.decoded_text.encode("utf-8")) != fixture.decoded_text_sha256:
        raise ValueError(f"{label}: decoded_text_sha256 mismatch against committed file")
    return fixture


def all_labels(prompts_dir: Path = _PROMPTS_DIR) -> list[str]:
    manifest = json.loads((prompts_dir / "manifest.json").read_text(encoding="utf-8"))
    return list(manifest["fixtures"].keys())


if __name__ == "__main__":
    written = write_all()
    print(json.dumps(written, indent=2))
