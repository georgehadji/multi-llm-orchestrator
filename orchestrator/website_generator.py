"""
website_generator — Backward-compatibility shim
The canonical implementation lives in orchestrator/generators/website_generator.py.
New code should import from `orchestrator.generators.website_generator` directly.
"""

from .generators.website_generator import *  # noqa: F401, F403
