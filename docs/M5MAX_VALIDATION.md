# Native M5 Max validation checklist

Run these on the target Mac after installing the package. Do not accept
benchmark results from a non-Max chip or from a thermally inconsistent run.
The host must also be idle; record and resolve unrelated CPU/GPU/model-conversion
work before treating results as competitive evidence.

## Static checks

```bash
trailbrake doctor
python -m pytest
ruff check .
```

## Model readiness

```bash
trailbrake plan --model "$MODEL" --context 32768
```

The command must report `fits: true` and positive headroom before inference.

## Correctness

Use a small unquantized Qwen3 checkpoint first.

1. Compare greedy token IDs for a fixed prompt against the same checkpoint in
   the reference implementation.
2. Compare first-step and tenth-step logits with explicit tolerances.
3. Verify cached decoding matches a single full forward pass.
4. Repeat with the intended quantized checkpoint.
5. Run at least one prompt that reaches the configured KV boundary.
6. Hash and compare all 112 greedy output token IDs, not only decoded text.
7. Verify exact-repeat cache output against a fresh engine, and verify a
   partially shared prompt is safely recomputed rather than reported as a hit.

## Performance

```bash
trailbrake bench \
  --model "$MODEL" \
  --prompt "Implement an LRU cache in Python" \
  --tokens 112 \
  --warmups 2 \
  --runs 5 | tee benchmark.jsonl
```

Run cache-hit behavior as a separately labeled track:

```bash
trailbrake bench \
  --model "$MODEL" \
  --prompt "Implement an LRU cache in Python" \
  --tokens 112 \
  --warmups 2 \
  --runs 5 \
  --reuse-prompt-cache | tee benchmark-cache.jsonl
```

Never mix cold-prefill and cache-hit rows in one summary. For competitor A/B
work, use the strict parity flags and matrix in `COMPETITIVE_VALIDATION.md`.

Record power mode, ambient temperature, macOS build, MLX version, model hash,
context length, TTFT, median decode tokens/s, range, and peak memory.
