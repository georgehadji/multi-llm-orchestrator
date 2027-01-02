"""
command_center_integration — Backward-compatibility shim
The canonical implementation lives in orchestrator/commands/integration.py.
New code should import from `orchestrator.commands.integration` directly.
"""

from .commands.integration import *  # noqa: F401, F403
