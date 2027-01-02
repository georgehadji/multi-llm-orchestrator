"""
Values that several modules share and that belong to no single one.

Everything here must have a reader (tests/contracts/test_single_source_of_truth.py
checks it). A value that one module uses belongs in that module; per-task-type
limits and thresholds are in ``config/limits.json`` and ``config/thresholds.json``,
and budget defaults are in ``config.py``.
"""

from __future__ import annotations

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = f"{OPENROUTER_API_BASE}/models"

# Output limit for a task whose type sets none of its own.
DEFAULT_MAX_TOKENS = 1500
