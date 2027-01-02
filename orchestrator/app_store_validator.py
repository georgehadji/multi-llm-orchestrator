"""
app_store_validator — Backward-compatibility shim
The canonical implementation lives in orchestrator/appbuilder/store_validator.py.
New code should import from `orchestrator.appbuilder.store_validator` directly.
"""

from .appbuilder.store_validator import *  # noqa: F401, F403
