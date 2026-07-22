"""Campaign 2: the capability frontier.

Implements the campaign-2 pre-registration -- trailbrake
(Qwen3-32B-4bit) vs iliria (GLM-5.2 744B, its own OpenAI-compatible serve
mode) across 24 tasks x {1, 5, 15}-minute wall-clock budgets, scored by
fully-automated verifiers (bench/campaign2/scoring.py). See
bench/campaign2/run_campaign2.py for the runner and
the campaign notes for usage.
"""

from __future__ import annotations
