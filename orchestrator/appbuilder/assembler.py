"""
AppAssembler — Backward-compatibility shim
============================================
The canonical implementation is in orchestrator/app_assembler.py. The full copy that
used to live here would have missed the path check added there (DA-16).
"""

from ..app_assembler import *  # noqa: F401, F403
