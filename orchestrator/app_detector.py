"""
app_detector — Backward-compatibility shim
The canonical implementation lives in orchestrator/appbuilder/detector.py.
New code should import from `orchestrator.appbuilder.detector` directly.
"""

from .appbuilder.detector import *  # noqa: F401, F403
