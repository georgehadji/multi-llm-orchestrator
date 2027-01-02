"""How an on/off environment variable is read: one rule for every opt-in switch."""

from __future__ import annotations

import os

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def env_enabled(name: str) -> bool:
    """True if the variable is set to 1, true, yes or on, in any case."""
    return os.getenv(name, "").strip().lower() in _TRUTHY
