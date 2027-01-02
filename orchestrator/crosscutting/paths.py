"""
Where the orchestrator keeps its files: the only place the cache root is named.

Set ``ORCH_CACHE_HOME`` to move every database, log and snapshot together.
"""

from __future__ import annotations

import os
from pathlib import Path

CACHE_HOME_ENV = "ORCH_CACHE_HOME"


def cache_root() -> Path:
    """Return the cache root directory, without creating it."""
    override = os.environ.get(CACHE_HOME_ENV, "")
    return Path(override) if override else Path.home() / ".orchestrator_cache"
