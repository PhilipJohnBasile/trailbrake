"""Shared constants for the drop-12 certification harness. See package
docstring (__init__.py) for the experiment this supports.

Deliberately thin, and deliberately import-light (stdlib ``pathlib`` only --
no ``bench.layer_skip``, no ``mlx``): every other module in this package,
including ``run_certify.py --self-test``, imports this module, so it must
stay safe to import with nothing else installed or loaded. The GPU-clear
gate, model/engine loading, skip_layers toggling, and the shared bench
prompt are NOT reimplemented here -- run_certify.py imports
``bench.layer_skip.common`` and ``bench.layer_skip.run_sweep`` directly,
right where they are actually used, exactly as written there. The task this
package exists to serve is re-measuring the SAME mechanism more rigorously,
not re-deriving its plumbing.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CERTIFY_DIR = Path(__file__).resolve().parent
RESULTS_DIR = CERTIFY_DIR / "results"

# The exact skip-set the red-team ruled WOUNDED and this harness certifies.
# Matches bench/layer_skip's own drop_count=12 candidate (12 of
# Qwen3-32B-4bit's 64 decoder layers) -- NOT re-derived here; see
# bench/layer_skip/select_candidates.py for how this set was chosen.
SKIP_SET = frozenset({10, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 29})

DENSE = "dense"
PRUNED = "pruned"

DEFAULT_LENGTHS = (128, 512, 2048)
