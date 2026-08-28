from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from .config import EngineConfig, ModelConfig
from .errors import EngineError
from .hardware import detect_hardware, require_supported_hardware
from .memory import build_memory_plan


def _gib(value: int) -> str:
    return f"{value / 2**30:.2f} GiB"


def _hardware():
    return require_supported_hardware(detect_hardware())


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _port(value: str) -> int:
    parsed = int(value)
    if not 1 <= parsed <= 65535:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
    return parsed


def _kv_bits(value: str) -> int | None:
    if value == "none":
        return None
    if value == "8":
        return 8
    raise argparse.ArgumentTypeError("must be 'none' or '8'")


def _kv_group_size(value: str) -> int:
    parsed = int(value)
    if parsed not in (32, 64, 128):
        raise argparse.ArgumentTypeError("must be one of 32, 64, 128")
    return parsed


def _engine_config(args, *, enable_prompt_cache: bool) -> EngineConfig:
    requested_chunk = int(getattr(args, "prefill_chunk", 2048))
    return EngineConfig(
        context_length=args.context,
        prefill_chunk_size=min(requested_chunk, args.context),
        enable_prompt_cache=enable_prompt_cache,
        kv_bits=getattr(args, "kv_bits", None),
        kv_group_size=getattr(args, "kv_group_size", 64),
    )


def _memory_summary(rows: list[dict]) -> dict[str, int | None]:
    def maximum(field: str) -> int | None:
        readings = [row[field] for row in rows if isinstance(row.get(field), int)]
        return max(readings) if readings else None

    return {
        "max_mlx_active_plus_cache_bytes": maximum("mlx_active_plus_cache_bytes"),
        "max_process_phys_footprint_bytes": maximum("process_phys_footprint_bytes"),
        "max_process_lifetime_max_phys_footprint_bytes": maximum(
            "process_lifetime_max_phys_footprint_bytes"
        ),
    }


def _add_kv_quant_arguments(parser: argparse.ArgumentParser) -> None:
    """Shared --kv-bits/--kv-group-size flags for the subcommands that build
    an engine (run/bench/serve). Opt-in only: omitting --kv-bits keeps the
    default lossless fp16 attention path with unchanged output.
    """
    parser.add_argument(
        "--kv-bits",
        type=_kv_bits,
        default=None,
        metavar="{none,8}",
        help=(
            "KV-cache attention precision. 'none' (default) is the lossless "
            "fp16 path with unchanged output. '8' opts into int8-quantized KV "
            "attention (the 'int8_composition' backend): lower KV read "
            "bandwidth, but outputs change (lossy) -- opt-in only."
        ),
    )
    parser.add_argument(
        "--kv-group-size",
        type=_kv_group_size,
        default=64,
        help="Quantization group size used when --kv-bits 8 is set (32, 64, or 128; default 64).",
    )


def doctor(_args) -> int:
    profile = _hardware()
    print(json.dumps(profile.to_dict(), indent=2))
    return 0


def plan(args) -> int:
    hardware = _hardware()
    model = ModelConfig.load(args.model)
    config = _engine_config(args, enable_prompt_cache=False)
    memory = build_memory_plan(hardware, model, config)
    payload = memory.to_dict()
    payload["model_file"] = _gib(memory.model_file_bytes)
    payload["kv_cache"] = _gib(memory.kv_cache_bytes)
    # Line item the multi-slot prompt cache adds on top of "kv_cache" above:
    # the engine builds `prompt_cache_slots` independent full-sized KV caches
    # (see InferenceEngine.__init__), not just one, regardless of whether
    # this particular `plan` invocation itself enables the prompt cache --
    # report the real total so this preflight doesn't understate it.
    payload["prompt_cache_slots"] = memory.prompt_cache_slots
    payload["prompt_cache_total"] = _gib(memory.prompt_cache_total_bytes)
    payload["headroom"] = _gib(memory.headroom_bytes)
    print(json.dumps(payload, indent=2))
    return 0 if memory.fits else 2


def run(args) -> int:
    from .engine import load_engine

    engine = load_engine(
        _hardware(),
        args.model,
        _engine_config(args, enable_prompt_cache=not args.no_prompt_cache),
    )
    for text, _ in engine.stream_generate(
        args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    ):
        print(text, end="", flush=True)
    print()
    return 0


def bench(args) -> int:
    from .engine import load_engine

    engine = load_engine(
        _hardware(),
        args.model,
        _engine_config(args, enable_prompt_cache=args.reuse_prompt_cache),
    )
    for _ in range(args.warmups):
        engine.generate_with_stats(args.prompt, max_tokens=args.tokens, stop_on_eos=False)
    rows = []
    for index in range(args.runs):
        _, stats = engine.generate_with_stats(
            args.prompt, max_tokens=args.tokens, stop_on_eos=False
        )
        if stats.generated_tokens != args.tokens:
            raise RuntimeError(
                f"Benchmark run emitted {stats.generated_tokens} tokens; expected {args.tokens}"
            )
        row = {"run": index + 1, **stats.to_dict()}
        rows.append(row)
        print(json.dumps(row), flush=True)
    speeds = [row["decode_tokens_per_second"] for row in rows]
    mean_speed = statistics.mean(speeds)
    summary = {
        "tokens_per_run": args.tokens,
        "runs": args.runs,
        "prompt_cache_enabled": args.reuse_prompt_cache,
        "median_tokens_per_second": statistics.median(speeds),
        "min_tokens_per_second": min(speeds),
        "max_tokens_per_second": max(speeds),
        "coefficient_of_variation": (
            statistics.pstdev(speeds) / mean_speed if mean_speed > 0 else 0.0
        ),
        "median_ttft_seconds": statistics.median(
            row["time_to_first_token_seconds"] for row in rows
        ),
        # Legacy MLX active-only high-water, retained for comparability with
        # earlier receipts. It is not an OOM-safety signal because it excludes
        # the Metal allocator pool.
        "max_peak_memory_bytes": max(row["peak_memory_bytes"] for row in rows),
        **_memory_summary(rows),
    }
    print(json.dumps({"summary": summary}, separators=(",", ":")))
    return 0


def serve_command(args) -> int:
    from .server import serve
    from .speculative import SpeculativeConfig

    engine_config = _engine_config(args, enable_prompt_cache=not args.no_prompt_cache)
    spec_config = SpeculativeConfig.from_env()
    if spec_config.enabled:
        from .speculative import load_speculative_engine

        print(
            f"TB_DRAFT_MODEL set -- serving with the opt-in speculative-decoding drafter "
            f"({spec_config.draft_model_path}, num_draft_tokens={spec_config.num_draft_tokens}). "
            "Greedy decoding only; quality-equivalent (not bit-identical) to the dense baseline "
            "-- see src/mlx_engine/speculative.py's module docstring.",
            flush=True,
        )
        engine = load_speculative_engine(_hardware(), args.model, engine_config, spec_config)
    else:
        from .engine import load_engine

        engine = load_engine(_hardware(), args.model, engine_config)
    serve(engine, args.host, args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trailbrake")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor_parser = sub.add_parser("doctor", help="Verify the M5 Max+ hardware floor")
    doctor_parser.set_defaults(handler=doctor)

    plan_parser = sub.add_parser("plan", help="Calculate unified-memory capacity")
    plan_parser.add_argument("--model", type=Path, required=True)
    plan_parser.add_argument("--context", type=_positive_int, default=32768)
    plan_parser.set_defaults(handler=plan)

    run_parser = sub.add_parser("run", help="Run one streaming completion")
    run_parser.add_argument("--model", type=Path, required=True)
    run_parser.add_argument("--prompt", required=True)
    run_parser.add_argument("--max-tokens", type=_non_negative_int, default=256)
    run_parser.add_argument("--context", type=_positive_int, default=32768)
    run_parser.add_argument("--prefill-chunk", type=_positive_int, default=2048)
    run_parser.add_argument("--temperature", type=float, default=0.0)
    run_parser.add_argument("--top-p", type=float, default=1.0)
    run_parser.add_argument("--no-prompt-cache", action="store_true")
    _add_kv_quant_arguments(run_parser)
    run_parser.set_defaults(handler=run)

    bench_parser = sub.add_parser("bench", help="Run repeated deterministic benchmarks")
    bench_parser.add_argument("--model", type=Path, required=True)
    bench_parser.add_argument("--prompt", required=True)
    bench_parser.add_argument("--tokens", type=_positive_int, default=112)
    bench_parser.add_argument("--warmups", type=_non_negative_int, default=2)
    bench_parser.add_argument("--runs", type=_positive_int, default=5)
    bench_parser.add_argument("--context", type=_positive_int, default=32768)
    bench_parser.add_argument("--prefill-chunk", type=_positive_int, default=2048)
    bench_parser.add_argument(
        "--reuse-prompt-cache",
        action="store_true",
        help="Measure exact repeated-prompt cache hits instead of cold prefill",
    )
    _add_kv_quant_arguments(bench_parser)
    bench_parser.set_defaults(handler=bench)

    server_parser = sub.add_parser("serve", help="Start the loopback completion API")
    server_parser.add_argument("--model", type=Path, required=True)
    server_parser.add_argument("--host", default="127.0.0.1")
    server_parser.add_argument("--port", type=_port, default=8080)
    server_parser.add_argument("--context", type=_positive_int, default=32768)
    server_parser.add_argument("--prefill-chunk", type=_positive_int, default=2048)
    server_parser.add_argument(
        "--no-prompt-cache",
        action="store_true",
        help="Disable exact repeated-prompt KV reuse for strict cold benchmarks",
    )
    _add_kv_quant_arguments(server_parser)
    server_parser.set_defaults(handler=serve_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except (EngineError, MemoryError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
