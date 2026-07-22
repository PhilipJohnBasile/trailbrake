#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${MODEL:-}" ]]; then
  echo "Usage: MODEL=/absolute/path/to/qwen3-mlx bash scripts/demo_sequence.sh" >&2
  exit 2
fi

trailbrake doctor
trailbrake plan --model "${MODEL}" --context 32768
trailbrake run \
  --model "${MODEL}" \
  --prompt "Give me a five-point checklist for profiling a Metal inference kernel." \
  --max-tokens 160 \
  --context 32768

