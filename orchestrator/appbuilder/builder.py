"""
AppBuilder — Backward-compatibility shim
==========================================
The canonical implementation is in orchestrator/app_builder.py. The full copy that
used to live here had to receive every fix twice (DA-20).
"""

from ..app_builder import *  # noqa: F401, F403
