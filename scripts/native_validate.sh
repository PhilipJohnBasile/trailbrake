#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${MODEL:-}" ]]; then
  echo "Set MODEL to one explicit absolute Qwen3 MLX model directory." >&2
  exit 2
fi

if [[ "${MODEL}" != /* ]]; then
  echo "MODEL must be an absolute path." >&2
  exit 2
fi

python3 -m unittest discover -s tests -v
trailbrake doctor
trailbrake plan --model "${MODEL}" --context "${CONTEXT:-32768}"
trailbrake bench \
  --model "${MODEL}" \
  --prompt "Implement an LRU cache in Python" \
  --tokens 112 \
  --warmups 2 \
  --runs 5 \
  --context "${CONTEXT:-32768}" \
  | tee benchmark-m5max.jsonl
