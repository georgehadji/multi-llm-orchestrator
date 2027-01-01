"""
OutputOrganizer — Backward-compatibility shim
===============================================
The canonical implementation is in orchestrator/output_organizer.py. The full copy
that used to live here had already missed the formatting and security-scan steps
added there (DA-41).
"""

from ..output_organizer import *  # noqa: F401, F403
