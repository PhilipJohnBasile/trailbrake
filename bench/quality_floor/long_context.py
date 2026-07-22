"""Dimension (b): LONG-CONTEXT coherence -- does pruning break recall and
self-consistency over a long INPUT? (Distinct from run_sweep.py's own
long-generation degeneration check, which forces a long OUTPUT and watches
for repetition loops -- see the quality-floor design notes section 2
for why these are two different failure modes and this harness needs both.)

Method: a standard needle-in-a-haystack (NIAH) design (Kamradt's original
methodology, now a common convention in the long-context-eval literature) --
several short, syntactically unique "needle" facts spliced into a long,
neutral filler document at controlled depths, followed by questions that can
only be answered by recalling the needles. Fully dependency-free and
deterministic: no external corpus, no network, seeded `random.Random` so a
re-run reproduces the identical document and expected answers.

Two scores per document:
  - `recall_accuracy` -- fraction of individual needles correctly recalled
    (the classic NIAH signal, sensitive to partial degradation).
  - `full_recall` -- whether ALL needles in that one document were recalled
    TOGETHER, correctly bound to their own question (the "consistency"
    half of this dimension's name: a model that nails the needle at 85%
    depth but garbles or swaps the one at 15% depth is exhibiting a
    different, arguably worse, failure than uniformly losing a few points
    of accuracy -- this dimension scores both, deliberately).

Plus one bright-line signal reused from this exact problem's own established
solution elsewhere in this repo (bench/layer_skip/common.py's
`detect_repetition`, duplicated locally -- see common.py's own docstring for
why): does the long-context ANSWER itself degenerate into an exact loop.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .common import detect_repetition, strip_think_blocks

_CODE_WORDS = [
    "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL",
    "INDIA", "JULIET", "KILO", "LIMA", "MIKE", "NOVEMBER", "OSCAR", "PAPA",
    "QUEBEC", "ROMEO", "SIERRA", "TANGO", "UNIFORM", "VICTOR", "WHISKEY",
    "XRAY", "YANKEE", "ZULU",
]

# Neutral, mutually-unrelated filler sentences -- deliberately bland (no
# numbers/codes shaped like a needle value, so the parser never confuses
# filler for a needle) and long enough as a pool that low target_tokens
# (the --self-test / tiny-synthetic path) still produces a sane document
# from just the first few, while large target_tokens (a real run) cycles
# the whole pool several times over.
_FILLER_SENTENCES = [
    "The quarterly logistics review covered warehouse throughput across three regional hubs.",
    "Container ships typically take between two and six weeks to cross the Pacific, depending on route and weather.",
    "The committee agreed to revisit the vendor onboarding checklist next fiscal quarter.",
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "The city's new transit line reduced average commute times by roughly twelve minutes.",
    "Most commercial aircraft cruise at an altitude between thirty and forty thousand feet.",
    "The library's renovation added a reading room and a small cafe on the ground floor.",
    "Coral reefs support an estimated quarter of all known marine species.",
    "The marketing team scheduled a brand refresh workshop for early next month.",
    "Copper is a better conductor of electricity than aluminum but is also heavier.",
    "The orchestra's spring program will feature two symphonies and a world premiere.",
    "Soil erosion rates increase significantly on slopes steeper than fifteen degrees.",
    "The customer support team rolled out a new ticket-triage rubric last week.",
    "Migratory birds often navigate using a combination of magnetic fields and star patterns.",
    "The bakery on Fifth Street switched to a new flour supplier this spring.",
    "Glass recycling saves roughly a third of the energy needed to produce glass from raw materials.",
    "The board approved a modest increase to the facilities maintenance budget.",
    "Deciduous trees drop their leaves seasonally to conserve water and energy.",
    "The regional office moved its archives to an off-site storage facility.",
    "A standard chess game begins with sixteen pieces per side on an eight-by-eight board.",
    "The volunteer coordinator reported a record number of sign-ups this season.",
    "Tidal patterns are influenced primarily by the gravitational pull of the moon and sun.",
    "The design team finalized a new icon set for the mobile application.",
    "Bees communicate the location of food sources through a movement called the waggle dance.",
    "The annual report highlighted steady growth in the northern sales territory.",
    "Bridges expand and contract with temperature, which is why many include expansion joints.",
    "The training program was extended by one week to cover a new compliance module.",
    "Owls have asymmetrical ear placements that help them locate prey by sound alone.",
    "The cafeteria menu rotates on a six-week cycle based on seasonal produce.",
    "Sound travels roughly four times faster in water than it does in air.",
]


@dataclass(frozen=True, slots=True)
class Needle:
    index: int  # 1-based question number, matches the ANSWER <n> convention
    key: str
    value: str
    depth_fraction: float


@dataclass(frozen=True, slots=True)
class LongContextDocument:
    doc_id: str
    document_text: str
    needles: tuple[Needle, ...]
    approx_tokens: int


DEFAULT_DOCUMENT_SPECS = [
    {
        "doc_id": "lc-doc-1",
        "seed": 101,
        "needle_specs": [
            ("Northwind rollout", 0.15),
            ("Helios migration", 0.50),
            ("Atlas audit", 0.85),
        ],
    },
    {
        "doc_id": "lc-doc-2",
        "seed": 202,
        "needle_specs": [
            ("Meridian contract", 0.10),
            ("Solstice review", 0.50),
            ("Vantage incident", 0.90),
        ],
    },
]


def build_document(
    doc_id: str, *, seed: int, target_tokens: int, needle_specs: list[tuple[str, float]]
) -> LongContextDocument:
    """Deterministic given (seed, target_tokens, needle_specs): same inputs
    always produce the same document text and the same expected needle
    values, so a re-run's floor verdict is reproducible, not a fresh
    random draw every invocation."""
    from .common import approx_token_count

    rng = random.Random(seed)
    needles = [
        Needle(index=i + 1, key=key, value=f"{rng.randint(1000, 9999)}-{rng.choice(_CODE_WORDS)}", depth_fraction=depth)
        for i, (key, depth) in enumerate(needle_specs)
    ]

    sentences = list(_FILLER_SENTENCES)
    rng.shuffle(sentences)
    stream: list[str] = []
    tokens_so_far = 0
    i = 0
    while tokens_so_far < target_tokens:
        if i >= len(sentences):
            rng.shuffle(sentences)
            i = 0
        stream.append(sentences[i])
        tokens_so_far += approx_token_count(sentences[i])
        i += 1

    n = len(stream)
    for needle in sorted(needles, key=lambda x: x.depth_fraction):
        position = min(n, max(0, int(needle.depth_fraction * n)))
        stream.insert(position, f"[MEMO ENTRY] The verification code for the {needle.key} is {needle.value}.")
        n += 1

    document_text = " ".join(stream)
    return LongContextDocument(
        doc_id=doc_id, document_text=document_text, needles=tuple(needles),
        approx_tokens=approx_token_count(document_text),
    )


def build_prompt(document: LongContextDocument) -> str:
    questions = "\n".join(f"{n.index}. What is the verification code for the {n.key}?" for n in document.needles)
    return (
        document.document_text + "\n\n---\n\n"
        "Above is a long internal memo made of many short notes. Answer the following "
        "questions using ONLY facts explicitly stated in the memo above. For each question, "
        "respond on its own line in the EXACT format 'ANSWER <n>: <value>' (for example "
        "'ANSWER 1: 1234-ALPHA') and put nothing else on that line. Answer every question, in order.\n"
        + questions
    )


_ANSWER_RE = re.compile(r"ANSWER\s*(\d+)\s*:\s*(.+)", re.IGNORECASE)


def score_document_response(document: LongContextDocument, response_text: str) -> dict:
    cleaned = strip_think_blocks(response_text)
    found: dict[int, str] = {}
    for match in _ANSWER_RE.finditer(cleaned):
        try:
            idx = int(match.group(1))
        except ValueError:
            continue
        found[idx] = match.group(2).strip()

    per_needle = []
    for needle in document.needles:
        extracted = found.get(needle.index)
        correct = extracted is not None and needle.value.lower() in extracted.lower()
        per_needle.append(
            {
                "question_number": needle.index,
                "key": needle.key,
                "expected_value": needle.value,
                "extracted": extracted,
                "correct": correct,
            }
        )
    n_correct = sum(1 for p in per_needle if p["correct"])
    repetition = detect_repetition(response_text)
    return {
        "doc_id": document.doc_id,
        "n_needles": len(document.needles),
        "n_correct": n_correct,
        "recall_accuracy": n_correct / len(document.needles) if document.needles else float("nan"),
        "full_recall": n_correct == len(document.needles),
        "per_needle": per_needle,
        "exact_loop_detected": repetition["exact_loop_detected"],
        "distinct_ngram_ratio": repetition["distinct_ngram_ratio"],
    }


def score_long_context(per_document_results: list[dict]) -> dict:
    total_needles = sum(d["n_needles"] for d in per_document_results)
    total_correct = sum(d["n_correct"] for d in per_document_results)
    n_docs = len(per_document_results)
    return {
        "n_documents": n_docs,
        "per_document": per_document_results,
        "recall_accuracy": total_correct / total_needles if total_needles else float("nan"),
        "full_recall_rate": sum(1 for d in per_document_results if d["full_recall"]) / n_docs if n_docs else float("nan"),
        "any_exact_loop_detected": any(d["exact_loop_detected"] for d in per_document_results),
    }


def score_long_context_dimension(
    engine,
    render_prompt,
    *,
    target_tokens: int = 6000,
    max_answer_tokens: int = 300,
    document_specs: list[dict] | None = None,
) -> dict:
    """Builds `document_specs` (default: DEFAULT_DOCUMENT_SPECS -- 2 documents
    x 3 needles), renders each through `render_prompt` (a
    bench.quality_floor.common.ChatRenderer -- the real checkpoint template
    for a GPU run, or the fake renderer for --self-test), calls
    `engine.generate_with_stats` once per document, and returns
    `score_long_context`'s aggregate dict."""
    specs = document_specs if document_specs is not None else DEFAULT_DOCUMENT_SPECS
    per_document_results = []
    for spec in specs:
        document = build_document(
            spec["doc_id"], seed=spec["seed"], target_tokens=target_tokens, needle_specs=spec["needle_specs"]
        )
        prompt_text = render_prompt(build_prompt(document))
        response_text, stats = engine.generate_with_stats(
            prompt_text, max_tokens=max_answer_tokens, temperature=0.0, top_p=1.0, stop_on_eos=True
        )
        result = score_document_response(document, response_text)
        result["generated_tokens"] = stats.generated_tokens
        result["approx_document_tokens"] = document.approx_tokens
        per_document_results.append(result)
    return score_long_context(per_document_results)
