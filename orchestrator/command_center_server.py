"""
command_center_server — Backward-compatibility shim
The canonical implementation lives in orchestrator/commands/server.py.
New code should import from `orchestrator.commands.server` directly.
"""

from .commands.server import *  # noqa: F401, F403
