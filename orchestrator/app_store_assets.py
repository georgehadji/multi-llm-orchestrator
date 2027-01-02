"""
app_store_assets — Backward-compatibility shim
The canonical implementation lives in orchestrator/appbuilder/store_assets.py.
New code should import from `orchestrator.appbuilder.store_assets` directly.
"""

from .appbuilder.store_assets import *  # noqa: F401, F403
