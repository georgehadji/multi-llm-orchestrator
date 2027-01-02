"""
ara_integration — Backward-compatibility shim
The canonical implementation lives in orchestrator/reasoning/ara_integration.py.
New code should import from `orchestrator.reasoning.ara_integration` directly.
"""

from .reasoning.ara_integration import *  # noqa: F401, F403
