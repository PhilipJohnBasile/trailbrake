"""Shared infrastructure for the external-drafter speculative-decoding
bench. See package docstring (__init__.py) for the experiment this
supports.

Nothing in this module imports mlx (or anything that transitively imports
mlx) AT MODULE LOAD TIME -- mirrors bench/quality_floor/common.py's own
documented convention exactly, for the same reason: it keeps every pure
function here (the accounting/arithmetic/comparison logic --self-test
exercises) importable and unit-testable with zero mlx/mlx-lm/model/GPU
dependency. The one function that needs a real checkpoint's chat template
(`render_bench_prompt`) imports `mlx_engine` lazily, inside the function
body, exactly like bench/layer_skip/common.py's own functions do it; only
actually CALLING it (never done by --self-test) touches mlx. Generation
itself never happens in this process at all -- see `run_worker`'s and
_mlx_lm_worker.py's own docstrings for why (trailbrake deliberately
has no mlx-lm dependency).
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SPEC_DECODE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SPEC_DECODE_DIR / "results"
WORKER_SCRIPT_PATH = SPEC_DECODE_DIR / "_mlx_lm_worker.py"

# Registered drafter (see __init__.py: "66-72% acceptance expected per prior
# registration"): mlx-community/Qwen3-0.6B-4bit, same quantization family as
# the target. Pinned to the exact locally-cached snapshot hash -- same
# reproducibility convention as bench/layer_skip/common.py's own MODEL_PATH
# (the target's snapshot) and the removed safety-confirm harness 
# the safety-confirm harness's BASE_MODEL_SNAPSHOT_REVISION.
DRAFT_MODEL_PATH = Path(
    "~/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/"
    "snapshots/73e3e38d981303bc594367cd910ea6eb48349da8"
).expanduser()

# Matches mlx_lm.generate's own CLI default (mlx_lm/generate.py
# setup_arg_parser: `--num-draft-tokens`, default=3) -- not an independently
# invented number. Overridable via --num-draft-tokens.
DEFAULT_NUM_DRAFT_TOKENS = 3

# Mirrors bench/contenders/mlx_lm_baseline.py's own `_UV_RUN_PREFIX` exactly
# (same tool, same justification -- see that file's docstring, quoted in
# this package's __init__.py): `uv run --with mlx-lm` resolves an isolated,
# cached mlx-lm environment on every launch, so trailbrake's own
# venv/pyproject.toml never needs mlx-lm as a dependency. Duplicated here
# (not imported from bench.contenders) for the same module-decoupling
# reason bench/quality_floor/common.py gives for its own small duplications
# from sibling packages: this constant is two lines, and importing a whole
# unrelated, concurrently-active package just for it would be more coupling
# than the duplication is worth.
UV_RUN_MLX_LM_PREFIX = ["uv", "run", "--with", "mlx-lm", "python"]


# ---------------------------------------------------------------------------
# Decode-speed arithmetic -- mirrors src/mlx_engine/engine.py's
# InferenceEngine.generate_with_stats / GenerationStats.decode_tokens_per_second
# formula EXACTLY (read directly, not guessed): the first emitted token is
# the anchor that marks "prefill is over, decode has started" -- its own
# production time is what starts the decode clock, so it is excluded from
# the numerator (`measured_decode_tokens = count - 1`) while the clock runs
# from right after it to right after the last token.
# ---------------------------------------------------------------------------


def decode_tokens_per_second(generated_tokens: int, decode_seconds: float) -> float:
    """`generated_tokens` is the TOTAL token count for one generation call
    (what src/mlx_engine/engine.py calls `count`); this performs the same
    `- 1` internally that function does, so callers pass the same raw total
    either place uses. Guarded against `decode_seconds <= 0` (a single-token
    generation has no measurable decode interval) exactly like that
    function's own `if decode_seconds > 0 else 0.0` branch."""
    measured_decode_tokens = max(0, generated_tokens - 1)
    return measured_decode_tokens / decode_seconds if decode_seconds > 0 else 0.0


def summarize_speed_runs(rows: list[dict]) -> dict:
    """Mirrors bench/layer_skip/run_sweep.py's own `measure_tokens_per_second`
    summary shape exactly (median/mean/min/max/CoV over repeated runs) --
    not reinvented, just applied to spec-decode's own with/without-drafter
    rows. `rows` entries must each have a `decode_tokens_per_second` key."""
    speeds = [row["decode_tokens_per_second"] for row in rows]
    mean_speed = statistics.mean(speeds)
    return {
        "runs": len(rows),
        "median_tokens_per_second": statistics.median(speeds),
        "mean_tokens_per_second": mean_speed,
        "min_tokens_per_second": min(speeds),
        "max_tokens_per_second": max(speeds),
        "coefficient_of_variation": (
            statistics.pstdev(speeds) / mean_speed if mean_speed > 0 else 0.0
        ),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Acceptance-rate accounting -- exact reconstruction from mlx-lm's own
# speculative_generate_step output stream.
# ---------------------------------------------------------------------------


def compute_acceptance_stats(
    from_draft_flags: list[bool], *, num_draft_tokens: int, max_tokens: int
) -> dict:
    """Exact accepted/proposed accounting from mlx-lm's own
    `speculative_generate_step` output stream (one bool per yielded token --
    see mlx_lm/generate.py lines 464-645 in a local `ml-explore/mlx-lm`
    clone, read directly at authoring time, not guessed).

    Per round, `speculative_generate_step` drafts exactly
    `num_draft = min(remaining_budget, num_draft_tokens)` tokens with the
    draft model, then verifies ALL of them in ONE target-model forward call
    (`_step(model, model_cache, y, num_draft + 1)`) -- so `num_draft` tokens
    are always genuinely "proposed" that round, however many of them are
    then accepted. The round yields `from_draft=True` for each accepted
    draft token in order (0..num_draft of them), then, UNLESS max_tokens was
    hit exactly among those, exactly one more `from_draft=False` token: a
    correction (the target's own token at the first rejected position, if
    n < num_draft) or a "bonus" token (one extra position the same forward
    pass verified beyond the last accepted draft, if n == num_draft, i.e.
    every drafted token that round was accepted). Both cases look identical
    from outside (some True's then one False) and BOTH cost exactly
    `num_draft` proposed tokens either way -- so this function does not need
    to (and does not try to) distinguish "correction" from "bonus" to get an
    exact count; it only needs `num_draft_tokens`/`max_tokens` (which the
    caller already knows -- they are exactly what was passed to the
    generation call that produced this stream) to reconstruct each round's
    `num_draft` in lockstep with the flags.

    A stream shorter than `max_tokens` implies (e.g. a caller upstream
    stopped consuming early) is handled gracefully: the round in progress
    when the flags run out simply ends there, crediting that round's full
    `num_draft` as proposed (the target's one forward call really did
    verify all of them, even if not all of the accept/reject outcomes were
    ever observed downstream) while `accepted`/`total_tokens_emitted`
    reflect only what was actually seen.

    A stream that violates the "some True's then one False" round shape
    (e.g. two True's where a single target-produced token was expected)
    raises `ValueError` rather than silently miscounting -- this can only
    happen if `from_draft_flags` was not actually produced by
    `speculative_generate_step` with these exact `num_draft_tokens`/
    `max_tokens`, which is a caller bug worth surfacing loudly, not
    masking.

    Returns `rounds`, `proposed_draft_tokens`, `accepted_draft_tokens`,
    `acceptance_rate` (accepted/proposed), `total_tokens_emitted` (a
    reconstructed count, independent of `len(from_draft_flags)`, as a
    self-check), and `mean_accepted_per_round`.
    """
    ntoks = 0
    accepted = 0
    proposed = 0
    rounds = 0
    index = 0
    total = len(from_draft_flags)
    while ntoks < max_tokens and index < total:
        num_draft = min(max_tokens - ntoks, num_draft_tokens)
        rounds += 1
        proposed += num_draft
        accepted_this_round = 0
        while accepted_this_round < num_draft and index < total and from_draft_flags[index]:
            accepted_this_round += 1
            accepted += 1
            ntoks += 1
            index += 1
        if ntoks >= max_tokens:
            break
        if index < total:
            if from_draft_flags[index]:
                raise ValueError(
                    f"malformed from_draft stream at index {index}: expected a "
                    "target-produced (from_draft=False) correction/bonus token "
                    f"immediately after a draft run of length {accepted_this_round} "
                    f"(num_draft={num_draft})"
                )
            ntoks += 1
            index += 1
    return {
        "rounds": rounds,
        "proposed_draft_tokens": proposed,
        "accepted_draft_tokens": accepted,
        "acceptance_rate": accepted / proposed if proposed else float("nan"),
        "total_tokens_emitted": ntoks,
        "mean_accepted_per_round": accepted / rounds if rounds else float("nan"),
    }


# ---------------------------------------------------------------------------
# Losslessness: exact token-id sequence comparison.
# ---------------------------------------------------------------------------


def compare_token_sequences(baseline_tokens: list[int], candidate_tokens: list[int]) -> dict:
    """Compares two greedy-decoded token-id sequences for exact (lossless)
    equality. On a mismatch, reports the first differing index and both
    tokens there, so a real failure is immediately diagnosable rather than
    just "not equal". A length mismatch with an otherwise-matching prefix is
    reported as diverging at the shorter sequence's length."""
    length = min(len(baseline_tokens), len(candidate_tokens))
    for index in range(length):
        if baseline_tokens[index] != candidate_tokens[index]:
            return {
                "identical": False,
                "baseline_length": len(baseline_tokens),
                "candidate_length": len(candidate_tokens),
                "first_divergence_index": index,
                "baseline_token_at_divergence": baseline_tokens[index],
                "speculative_token_at_divergence": candidate_tokens[index],
            }
    if len(baseline_tokens) != len(candidate_tokens):
        return {
            "identical": False,
            "baseline_length": len(baseline_tokens),
            "candidate_length": len(candidate_tokens),
            "first_divergence_index": length,
            "baseline_token_at_divergence": None,
            "speculative_token_at_divergence": None,
        }
    return {
        "identical": True,
        "baseline_length": len(baseline_tokens),
        "candidate_length": len(candidate_tokens),
        "first_divergence_index": None,
        "baseline_token_at_divergence": None,
        "speculative_token_at_divergence": None,
    }


def evaluate_losslessness(
    baseline_token_lists: list[list[int]], speculative_token_lists: list[list[int]]
) -> dict:
    """THE losslessness check: every baseline (target-only) run must agree
    with the first baseline run (proving the baseline itself is
    deterministic -- greedy decoding, no drafter involved, has no reason not
    to be), and every speculative (target+drafter) run must ALSO agree with
    that same reference -- the actual claim under test ("drafted+verified
    output == plain greedy target output on the same prompt+seed"). Uses
    `compare_token_sequences` for every comparison so a failure is
    immediately localized to a specific run and token index, not just a
    boolean."""
    baseline_ref = baseline_token_lists[0]
    checks = []
    for i, tokens in enumerate(baseline_token_lists):
        checks.append({"comparison": f"baseline[0] vs baseline[{i}]", **compare_token_sequences(baseline_ref, tokens)})
    for i, tokens in enumerate(speculative_token_lists):
        checks.append({"comparison": f"baseline[0] vs speculative[{i}]", **compare_token_sequences(baseline_ref, tokens)})
    return {"all_identical": all(c["identical"] for c in checks), "checks": checks}


# ---------------------------------------------------------------------------
# End-to-end aggregation of one variant's (baseline or speculative) repeat
# runs -- pure post-processing of already-collected raw results (see
# _mlx_lm_worker.py's output schema), so it is directly self-testable on
# hand-built fake worker output without invoking the worker at all.
# ---------------------------------------------------------------------------


def aggregate_variant_results(
    raw_results: list[dict], *, num_draft_tokens: int | None, max_tokens: int
) -> dict:
    """`raw_results`: one variant's list of per-run records, each shaped
    like _mlx_lm_worker.py's output (`run`, `generated_tokens`,
    `decode_seconds`, `from_draft`). Returns `{"speed": ...}` always
    (summarize_speed_runs over this variant's runs), plus `{"acceptance":
    ...}` when `num_draft_tokens is not None` (the speculative variant --
    the baseline variant has no draft model, so no acceptance rate to
    report)."""
    speed_rows = [
        {
            "run": r["run"],
            "generated_tokens": r["generated_tokens"],
            "decode_seconds": r["decode_seconds"],
            "decode_tokens_per_second": decode_tokens_per_second(r["generated_tokens"], r["decode_seconds"]),
        }
        for r in raw_results
    ]
    result: dict[str, Any] = {"speed": summarize_speed_runs(speed_rows)}
    if num_draft_tokens is not None:
        per_run_acceptance = [
            {
                "run": r["run"],
                **compute_acceptance_stats(r["from_draft"], num_draft_tokens=num_draft_tokens, max_tokens=max_tokens),
            }
            for r in raw_results
        ]
        total_accepted = sum(a["accepted_draft_tokens"] for a in per_run_acceptance)
        total_proposed = sum(a["proposed_draft_tokens"] for a in per_run_acceptance)
        result["acceptance"] = {
            "per_run": per_run_acceptance,
            "overall_accepted_draft_tokens": total_accepted,
            "overall_proposed_draft_tokens": total_proposed,
            "overall_acceptance_rate": total_accepted / total_proposed if total_proposed else float("nan"),
        }
    return result


# ---------------------------------------------------------------------------
# Subprocess boundary to the mlx-lm worker -- see _mlx_lm_worker.py's module
# docstring for why generation happens in a separate `uv run --with mlx-lm`
# process rather than an in-process import. `parse_worker_output` is pure
# (string in, dict out or raises) and IS exercised by --self-test;
# `run_worker` actually shells out and is NOT (it needs `uv`, network/cache
# access, and the real checkpoints).
# ---------------------------------------------------------------------------


def parse_worker_output(stdout: str, *, command: list[str]) -> dict:
    """Parses one worker subprocess's stdout. _mlx_lm_worker.py's own module
    docstring commits to printing exactly one JSON object and sending
    everything else (including any stray library print) to stderr instead,
    but this parses defensively anyway: it takes the LAST non-empty stdout
    line, so a stray stdout print from some transitively-imported library
    ahead of the real payload does not break parsing. Raises `RuntimeError`
    (with the raw output attached) on a missing/non-JSON line or a payload
    with `ok: False`, so a real run fails loudly rather than silently
    treating garbage as an empty result."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"worker produced no stdout output (command: {command!r})")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"worker's last stdout line was not valid JSON: {error}\n"
            f"line: {lines[-1]!r}\ncommand: {command!r}"
        ) from error
    if not payload.get("ok"):
        raise RuntimeError(f"worker reported failure: {payload.get('error')!r} (command: {command!r})")
    return payload


def run_worker(
    *,
    target_model: str,
    draft_model: str | None,
    num_draft_tokens: int | None,
    max_tokens: int,
    prompt: str,
    seed: int,
    warmups: int,
    runs: int,
    timeout_seconds: float = 1800.0,
) -> dict:
    """Invokes _mlx_lm_worker.py via `uv run --with mlx-lm` (see that
    file's + this package's __init__.py's docstrings for why) and returns
    its parsed JSON payload. Loads the model(s) ONCE inside the worker
    process, which then runs `warmups` discarded plus `runs` measured
    generations before exiting -- see _mlx_lm_worker.py.

    NOT exercised by --self-test (needs `uv`, network/cache access, and the
    real checkpoints) -- only `parse_worker_output`'s pure parsing/
    validation logic is."""
    command = [
        *UV_RUN_MLX_LM_PREFIX,
        str(WORKER_SCRIPT_PATH),
        "--target-model", str(target_model),
        "--max-tokens", str(max_tokens),
        "--prompt", prompt,
        "--seed", str(seed),
        "--warmups", str(warmups),
        "--runs", str(runs),
    ]
    if draft_model is not None:
        command += ["--draft-model", str(draft_model), "--num-draft-tokens", str(num_draft_tokens)]
    print(f"  $ {' '.join(command[:-1])} --prompt '...'", file=sys.stderr)
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds)
    if completed.returncode != 0 and not completed.stdout.strip():
        raise RuntimeError(
            f"worker exited {completed.returncode} with no stdout output (command: {command!r})\n"
            f"stderr tail:\n{completed.stderr[-4000:]}"
        )
    return parse_worker_output(completed.stdout, command=command)


# ---------------------------------------------------------------------------
# Chat-template rendering -- reuses bench/layer_skip/common.py's own
# render_chat_prompt (which itself reuses mlx_engine.server's chat-template
# renderer) rather than reinventing Qwen3's chat format. Lazy mlx_engine
# import, exactly like that module's own functions -- never touched by
# --self-test.
# ---------------------------------------------------------------------------


def render_bench_prompt(target_model_path: str | Path, prompt: str) -> str:
    """`ModelConfig.load` reads only config.json + checks file existence
    (src/mlx_engine/config.py) -- no weights touched, so this is cheap even
    though it lives outside the worker subprocess (it needs `mlx_engine`,
    available in this repo's own venv, NOT the ephemeral `uv run --with
    mlx-lm` environment the worker runs in)."""
    from mlx_engine.config import ModelConfig

    from bench.layer_skip import common as layer_skip_common

    model_config = ModelConfig.load(target_model_path)
    return layer_skip_common.render_chat_prompt(model_config, prompt)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
