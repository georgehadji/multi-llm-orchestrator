"""
git_sync — Backward-compatibility shim
The canonical implementation lives in orchestrator/vcs/sync.py.
New code should import from `orchestrator.vcs.sync` directly.
"""

from .vcs.sync import *  # noqa: F401, F403
