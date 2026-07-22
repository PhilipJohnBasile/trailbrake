"""Shared, dependency-light helpers for the quality-floor harness.

Nothing in this module imports mlx (or anything that transitively imports
mlx) AT MODULE LOAD TIME -- the one function that needs the checkpoint's own
chat template (`render_chat_prompt`) imports `mlx_engine.server` lazily,
inside the function body, exactly like bench/layer_skip/common.py's own
functions do it. That keeps every dimension scorer (coding.py,
long_context.py, tool_format.py) and this module itself importable
and unit-testable with zero model/GPU dependency; only actually CALLING
`render_chat_prompt` (or building a real engine, which run_quality_floor.py
does separately) touches mlx.

`render_chat_prompt` is a deliberate near-duplicate of bench/layer_skip/
common.py's function of the same name, not an edit of that module: it adds
`tools=` passthrough (needed for dimension (c)'s tool-call-adherence check;
bench/layer_skip/common.py has no reason to support tools and is owned by a
concurrently-running sweep this task must not disturb), and duplicating
~10 lines here is cheaper and safer than editing a file another agent has
open. See that module's own docstring for why `enable_thinking=False` is the
right default for a bounded, comparable-across-candidates regression check
(the same reasoning applies here verbatim: this checkpoint has been observed
to open an unbounded `<think>` block even for trivial prompts, which would
turn a token-budget cutoff into a confound rather than a real quality
signal).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol


class ChatRenderer(Protocol):
    def __call__(
        self, prompt: str, *, system_prompt: str = "", tools: list | None = None
    ) -> str: ...


def render_chat_prompt(
    model_path: Path, prompt: str, *, system_prompt: str = "", tools: list | None = None
) -> str:
    from mlx_engine.server import _load_chat_template, _render_qwen3_chat

    template = _load_chat_template(model_path)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return _render_qwen3_chat(messages, template=template, tools=tools, enable_thinking=False)


def make_real_chat_renderer(model_path: Path) -> ChatRenderer:
    """Closure over a real checkpoint path -- the render path run_quality_floor.py
    uses for an actual GPU run."""

    def _render(prompt: str, *, system_prompt: str = "", tools: list | None = None) -> str:
        return render_chat_prompt(model_path, prompt, system_prompt=system_prompt, tools=tools)

    return _render


def make_fake_chat_renderer() -> ChatRenderer:
    """No template, no tokenizer_config.json, no mlx_engine import at all --
    trivial message concatenation. Used by `--self-test`: the self-test
    validates scoring/floor/selection plumbing on scripted responses, not
    prompt rendering, and must run in any environment regardless of whether
    a real checkpoint happens to be cached on disk."""

    def _render(prompt: str, *, system_prompt: str = "", tools: list | None = None) -> str:
        parts = []
        if system_prompt:
            parts.append(f"[system]\n{system_prompt}")
        if tools:
            parts.append(f"[tools]\n{tools!r}")
        parts.append(f"[user]\n{prompt}")
        parts.append("[assistant]")
        return "\n".join(parts)

    return _render


def approx_token_count(text: str) -> int:
    """chars/4 heuristic -- deliberately not a real tokenizer count, matching
    bench/campaign2's own established convention for this exact same
    approximation problem (the campaign-2 pre-registration
    point G: "Per-cell prompt-token estimates use a chars/4 heuristic ...
    deliberately ... approximate, not a real tokenizer count")."""
    return max(1, len(text) // 4)


def detect_repetition(text: str, *, ngram_size: int = 8, window: int = 400) -> dict:
    """Word-level distinct-n-gram ratio + exact-loop detector over a trailing
    window. Deliberately mirrors bench/layer_skip/common.py's function of the
    same name line-for-line (same algorithm, same defaults) rather than
    importing it, to keep this package's module-import graph independent of
    a concurrently-active sibling package -- see this module's own docstring.
    Used here as dimension (b)'s bright-line degeneration check: a genuinely
    "collapsed" long-context answer often loops, which is a stronger,
    unambiguous signal than a partial recall miss."""
    words = text.split()
    tail = words[-window:] if len(words) > window else words
    if len(tail) < ngram_size:
        return {"n_words": len(words), "distinct_ngram_ratio": 1.0, "exact_loop_detected": False}
    ngrams = [tuple(tail[i : i + ngram_size]) for i in range(len(tail) - ngram_size + 1)]
    distinct_ratio = len(set(ngrams)) / len(ngrams)
    seen: set[tuple[str, ...]] = set()
    exact_loop = False
    for gram in ngrams:
        if gram in seen:
            exact_loop = True
            break
        seen.add(gram)
    return {"n_words": len(words), "distinct_ngram_ratio": distinct_ratio, "exact_loop_detected": exact_loop}


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    """Deliberately mirrors bench/campaign2/scoring.py's function of the same
    name (same regex) -- duplicated rather than imported for the same
    module-decoupling reason as `detect_repetition` above. campaign2's
    scoring module is far more stable/finished than bench/layer_skip's (it
    is fully committed, not concurrently edited), so importing it directly
    IS done elsewhere in this package (coding.py); this one is duplicated
    only because it is a two-line regex and pulling in the whole scoring
    module from every dimension file that needs think-stripping was judged
    more coupling than the duplication is worth."""
    return _THINK_BLOCK_RE.sub("", text)


class _ScriptedStats:
    __slots__ = ("generated_tokens", "finish_reason")

    def __init__(self, generated_tokens: int, finish_reason: str) -> None:
        self.generated_tokens = generated_tokens
        self.finish_reason = finish_reason


class ScriptedEngine:
    """Fake engine for `run_quality_floor.py --self-test`: returns
    pre-scripted (text, stats) pairs in call order, ignoring the actual
    prompt text. This validates that the CLI's own orchestration (call every
    dimension's scorer in the right order, feed candidate + baseline scores
    into floor_spec.evaluate_floor, pick the least-pruned passing point) is
    wired together correctly end-to-end -- it does NOT re-prove each
    scorer's own correctness (that is tests/test_quality_floor.py's job,
    against hand-written canned strings per function, independent of call
    order). Deliberately queue-based rather than prompt-sniffing: matching
    on substrings of a rendered prompt would couple this fake to exact
    fixture wording, which is more fragile than the harness author (who
    also wrote the call order in run_quality_floor.py) simply providing
    responses in the order they will be requested.
    """

    def __init__(self, responses: list[tuple[str, dict]]):
        self._responses = list(responses)
        self._index = 0

    def generate_with_stats(self, prompt: str, *, max_tokens: int, **_kwargs):
        if self._index >= len(self._responses):
            raise AssertionError(
                f"ScriptedEngine ran out of canned responses at call {self._index} "
                f"(only {len(self._responses)} scripted) -- the caller's request order "
                "no longer matches how this ScriptedEngine was built."
            )
        text, overrides = self._responses[self._index]
        self._index += 1
        stats = _ScriptedStats(
            generated_tokens=overrides.get("generated_tokens", max(1, len(text.split()))),
            finish_reason=overrides.get("finish_reason", "stop"),
        )
        return text, stats

    @property
    def calls_remaining(self) -> int:
        return len(self._responses) - self._index


def read_json(path: Path):
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
