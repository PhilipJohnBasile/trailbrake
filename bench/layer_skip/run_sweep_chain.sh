#!/bin/zsh
# Reliable chain: wait for the full-scale select_candidates (PID passed as $1) to
# finish writing candidate_ranking.json, then fire run_sweep.py. This exists
# because select_candidates kept getting launched and left parked without ever
# firing the sweep -- this closes that gap deterministically.
set -u
# Resolve the repo root relative to this script's own location (bench/layer_skip/),
# so this works from any checkout -- override with TB_REPO_ROOT if needed.
SCRIPT_DIR="${0:A:h}"
REPO_ROOT="${TB_REPO_ROOT:-${SCRIPT_DIR:h:h}}"
cd "$REPO_ROOT" || exit 2
PY="$REPO_ROOT/.venv/bin/python"
LOG=bench/layer_skip/results/sweep_chain.log
SELECT_PID="${1:-}"

echo "=== chain start $(date) (waiting on select_candidates PID=$SELECT_PID) ===" >> "$LOG"

# 1. Wait up to 2h for select_candidates to finish (30s poll, 240 iters).
if [[ -n "$SELECT_PID" ]]; then
  for i in {1..240}; do
    kill -0 "$SELECT_PID" 2>/dev/null || break
    sleep 30
  done
fi
echo "select_candidates no longer running at $(date)" >> "$LOG"

# 2. Verify candidate_ranking.json now carries full drop-sets (0/4/8/12/16).
$PY - <<'PYEOF' >> "$LOG" 2>&1
import json, sys
d = json.load(open("bench/layer_skip/results/candidate_ranking.json"))
gdo = d.get("greedy_drop_order", [])
sds = d.get("sweep_drop_sets", {})
print(f"  candidate_ranking.json: greedy_drop_order len={len(gdo)}, sweep_drop_sets keys={sorted(sds, key=int)}")
if len(gdo) < 16:
    print(f"  WARNING: only {len(gdo)} layers in greedy order -- sweep will cover only available drop-counts")
PYEOF

# 3. Fire the sweep. run_sweep has its own GPU-clear gate + per-drop-count
#    checkpointing, so an interruption loses at most one in-flight drop-count.
echo "=== firing run_sweep at $(date) ===" >> "$LOG"
$PY -m bench.layer_skip.run_sweep --poll-timeout-seconds 3600 --poll-interval-seconds 30 >> "$LOG" 2>&1
RC=$?
echo "=== run_sweep exited rc=$RC at $(date) ===" >> "$LOG"

# 4. Signal completion for the watcher.
if [[ -f bench/layer_skip/results/sweep_results.json ]]; then
  echo "SWEEP_RESULTS_WRITTEN $(date)" >> "$LOG"
fi
